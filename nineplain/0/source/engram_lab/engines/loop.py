"""Fresh online speculative decoding; target predictions are never loaded from files."""
import hashlib
import time


def ids(value):
    return [int(x) for x in (value.tolist() if hasattr(value, 'tolist') else value)]


class OnlineLoop:
    def __init__(self, proposer, verifier, selector, synchronize=lambda: None, profile_stages=False, record_proposals=False):
        self.proposer, self.verifier, self.selector = proposer, verifier, selector
        self.synchronize, self.profile_stages = synchronize, profile_stages
        self.stop = set(verifier.stop)
        self.record_proposals = record_proposals

    def generate(self, row, method, cap, record_temperature=False, record_candidate_coverage=False):
        if method not in ('native', 'unary', 'engram') or cap < 1:
            raise ValueError('Expected native/unary/engram method and a positive token cap')
        if record_temperature and method!='unary':
            raise ValueError('Temperature probes run only on the frozen unary draft path')
        if record_candidate_coverage and method == 'native':
            raise ValueError('Candidate coverage requires explicit draft candidate rows')
        prompt = list(row['prompt'])
        import os
        if not prompt or len(prompt)+cap+8 > int(os.environ.get("ENGRAM_EVAL_CONTEXT",8192)):
            raise ValueError('Prompt plus response exceeds fixed8 context capacity')
        if method=='engram' and hasattr(self.selector,'begin_sequence'):self.selector.begin_sequence()
        timing = {key: 0. for key in ('prefill', 'draft', 'selection', 'verify', 'cache_update')}

        def stamp():
            if self.profile_stages:
                self.synchronize()
            return time.perf_counter()

        def elapsed(key, start):
            value = stamp()-start
            if self.profile_stages:
                timing[key] += value

        self.synchronize()
        began = time.perf_counter()
        start = stamp()
        first, hidden, cache = self.verifier.prefill(prompt)
        context = self.proposer.context(hidden)
        response = [int(first[0])]
        elapsed('prefill', start)
        lengths, proposed = [], []
        calibration = []
        coverage = [] if record_candidate_coverage else None
        proposal_hash = hashlib.sha256() if self.record_proposals else None
        selector_hash = hashlib.sha256() if self.record_proposals else None
        prepare_round = getattr(self.selector, 'prepare_round', None) if method=='engram' else None
        while len(response) < cap and response[-1] not in self.stop:
            seq = prompt+response
            anchor = len(seq)-1
            if cache.get_seq_length() != anchor or self.proposer.cache_length(context) != anchor:
                raise RuntimeError('Draft and verifier caches are not aligned with the actual accepted prefix')
            horizon = min(7, cap-len(response))
            if prepare_round is not None:
                prepare_round(seq)
            start = stamp()
            result = self.proposer.propose(seq, context, native=method == 'native')
            elapsed('draft', start)
            if method == 'native':
                path = ids(result[:horizon])
            else:
                candidates, unary = result
                if coverage is not None:
                    coverage.append(candidates[:horizon].tolist())
                start = stamp()
                if method == 'unary':
                    # Proposer rows are ordered by descending unary, then token ID.
                    path = ids(candidates[:horizon, 0])
                else:
                    selected, _ = self.selector.choose(candidates[:horizon], unary[:horizon], seq)
                    path = ids(selected)
                elapsed('selection', start)
            if not 1 <= len(path) <= horizon:
                raise RuntimeError('Selector returned an empty or oversized path')
            if selector_hash is not None:
                selector_hash.update((','.join(map(str,path))+';').encode())
            for j, token in enumerate(path):
                if token in self.stop:
                    path = path[:j+1]
                    break
            if proposal_hash is not None:
                proposal_hash.update((','.join(map(str,path))+';').encode())
            start = stamp()
            if record_temperature:
                verdict,hidden,trial,teacher=self.verifier.verify_temperature([seq[-1]]+path,cache,candidates[0])
                calibration.append(dict(anchor=anchor,candidates=ids(candidates[0]),
                    draft_logits=unary[0].float().cpu().tolist(),teacher_logits=teacher.cpu().tolist()))
            else:
                verdict,hidden,trial=self.verifier.verify([seq[-1]]+path,cache)
            if len(verdict) != len(path)+1:
                raise RuntimeError('Verifier did not score every proposal and its possible bonus token')
            accepted = next((j for j, (x, y) in enumerate(zip(path, verdict)) if x != y), len(path))
            response.extend(path[:accepted])
            if len(response) < cap and response[-1] not in self.stop:
                response.append(int(verdict[accepted]))
            lengths.append(accepted)
            proposed.append(len(path))
            elapsed('verify', start)
            if len(response) >= cap or response[-1] in self.stop:
                break
            start = stamp()
            cache = self.verifier.commit(trial, anchor, accepted+1)
            context = self.proposer.append_context(context, hidden[:accepted+1], anchor)
            if method=='engram' and hasattr(self.selector,'accept_verified'):
                self.selector.accept_verified(accepted,self.verifier.last_verdict_device)
            elapsed('cache_update', start)
        self.synchronize()
        duration = time.perf_counter()-began
        result = {
            'cid': row['cid'], 'method': method, 'y': response, 'generated_tokens': len(response),
            'lengths': lengths, 'proposed': proposed, 'accepted': sum(lengths), 'rounds': len(lengths),
            'mean_acceptance': sum(lengths)/max(1, len(lengths)),
            'elapsed_s': duration, 'tokens_per_second': len(response)/duration,
            'ended_eos': response[-1] in self.stop,
            'output_sha256': hashlib.sha256(','.join(map(str, response)).encode()).hexdigest(),
            'profile_stages': self.profile_stages, 'timing_s': timing if self.profile_stages else None,
            'depth': {
                'proposed': [sum(p > j for p in proposed) for j in range(7)],
                'reached': [sum(p > j and a >= j for p, a in zip(proposed, lengths)) for j in range(7)],
                'accepted': [sum(a > j for a in lengths) for j in range(7)],
            },
        }
        if proposal_hash is not None:
            result['proposal_paths_sha256'] = proposal_hash.hexdigest()
            result['selector_paths_sha256'] = selector_hash.hexdigest()
        if record_temperature:
            result['temperature_probe']=calibration
        if coverage is not None:
            result['candidate_coverage'] = candidate_coverage(coverage, response, lengths)
        return result


def candidate_coverage(candidate_blocks, response, accepted_lengths):
    """Measure candidate ceilings on anchors visited during live verification."""
    by_width = {width: [0] * 7 for width in (1, 6, 8, 16)}
    locked_first = [0] * 7
    comparable = [0] * 7
    anchor = 0
    for candidates, accepted in zip(candidate_blocks, accepted_lengths, strict=True):
        gold = response[anchor + 1:anchor + 1 + len(candidates)]
        for step in range(len(gold)):
            comparable[step] += 1
        ranks = [row.index(token) + 1 if token in row else float('inf') for row, token in zip(candidates, gold)]
        rank_max = 0
        for step, rank in enumerate(ranks):
            rank_max = max(rank_max, rank)
            for width, counts in by_width.items():
                counts[step] += rank_max <= width
            locked_first[step] += ranks[0] == 1 and rank_max <= 16
        anchor += accepted + 1
    return dict(comparable=comparable, oracle_by_width=by_width, oracle_top16_locked_first=locked_first)
