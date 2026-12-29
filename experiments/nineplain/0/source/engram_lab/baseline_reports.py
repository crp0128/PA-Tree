"""Audit complete paired baseline sweeps before reporting fresh-online metrics."""
import hashlib
import math

from .spec import digest


VARIANTS = {(method, k) for method in ('native', 'unary') for k in (8, 16)}


def aggregate_baselines(shards, prompts, certificate):
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(certificate.get('passed') is True, 'Engineering gate did not pass')
    require(len(prompts) == 64 and len({str(r['cid']) for r in prompts}) == 64, 'Expected DEV64')
    require(digest(prompts) == certificate['prompt_sha256'], 'Prompt identity changed')
    require(bool(shards), 'No completed workers')
    workers = shards[0]['workers']
    require(type(workers) is int and 1 <= workers <= 64, 'Invalid worker count')
    require(len(shards) == workers and {s['worker'] for s in shards} == set(range(workers)), 'Incomplete/duplicate workers')
    identity = ('code', 'prompt_sha256', 'weights_audit_sha256', 'device_names', 'verifier_protocol', 'native_protocol', 'draft_sha256')
    groups = {variant: [] for variant in VARIANTS}
    for shard in shards:
        require(shard.get('complete') is True and shard.get('mode') == 'fresh_online' and shard.get('cap') == 2048, 'Nonformal/incomplete worker')
        require(shard['workers'] == workers, 'Worker partition changed')
        require(all(shard[k] == certificate[k] for k in identity), 'Worker protocol or artifact identity changed')
        require(shard['stop_ids'] == shards[0]['stop_ids'] and bool(shard['stop_ids']), 'EOS protocol changed')
        expected = {str(prompts[i]['cid']) for i in range(shard['worker'], 64, workers)}
        found = set()
        responses = {}
        for record in shard['records']:
            variant = record['method'], record['topk']
            key = str(record['cid']), variant
            require(variant in VARIANTS and key not in found and key[0] in expected, 'Unexpected/duplicate prompt method')
            found.add(key)
            require(record['cap'] == 2048 and record['worker'] == shard['worker'], 'Record allocation changed')
            y, lengths, proposed = record['y'], record['lengths'], record['proposed']
            require(y and all(type(t) is int and t >= 0 for t in y), 'Invalid output token IDs')
            require(record['generated_tokens'] == len(y) <= 2048, 'Truncated/invalid output count')
            require(len(lengths) == len(proposed) == record['rounds'], 'Round count differs')
            require(all(type(a) is int and type(p) is int and 0 <= a <= p <= 7 and p >= 1 for a, p in zip(lengths, proposed)), 'Invalid accepted/proposed lengths')
            accepted = sum(lengths)
            require(record['accepted'] == accepted, 'Accepted numerator differs')
            require(len(y) in (1+accepted+len(lengths), accepted+len(lengths)), 'Bonus-token accounting differs')
            require(math.isclose(record['mean_acceptance'], accepted/max(1, len(lengths)), abs_tol=1e-12), 'Stored AL differs')
            elapsed = record['elapsed_s']
            require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0, 'Invalid elapsed time')
            require(record['profile_stages'] is False, 'Profiling synchronization changes timing protocol')
            stop = set(shard['stop_ids'])
            require(not any(t in stop for t in y[:-1]), 'Generated after natural EOS')
            require(record['ended_eos'] == (y[-1] in stop), 'EOS flag differs')
            require(record['ended_eos'] or len(y) == 2048, 'Incomplete response')
            require(record['output_sha256'] == hashlib.sha256(','.join(map(str, y)).encode()).hexdigest(), 'Output hash differs')
            depth = dict(proposed=[sum(p > j for p in proposed) for j in range(7)],
                         reached=[sum(p > j and a >= j for p, a in zip(proposed, lengths)) for j in range(7)],
                         accepted=[sum(a > j for a in lengths) for j in range(7)])
            require(record['depth'] == depth, 'Depth counters differ')
            if key[0] in responses:
                require(responses[key[0]] == y, 'Paired baseline outputs differ')
            responses[key[0]] = y
            groups[variant].append(record)
        require(found == {(cid, variant) for cid in expected for variant in VARIANTS}, 'Missing method for prompt')
    metrics = {}
    for (method, width), records in sorted(groups.items()):
        rounds = sum(r['rounds'] for r in records)
        accepted = sum(r['accepted'] for r in records)
        elapsed = sum(r['elapsed_s'] for r in records)
        tokens = sum(r['generated_tokens'] for r in records)
        depth = {key: [sum(r['depth'][key][j] for r in records) for j in range(7)] for key in ('proposed', 'reached', 'accepted')}
        metrics[f'{method}-top{width}'] = dict(prompts=len(records), rounds=rounds, accepted=accepted,
            mean_acceptance=accepted/max(1, rounds), generated_tokens=tokens, emitted_tokens_per_round=tokens/max(1, rounds),
            summed_instance_elapsed_s=elapsed, pooled_per_instance_tokens_per_second=tokens/elapsed,
            natural_eos_prompts=sum(r['ended_eos'] for r in records), depth=depth,
            conditional_acceptance=[a/r if r else None for a, r in zip(depth['accepted'], depth['reached'])],
            prefix_survival=[a/rounds if rounds else None for a in depth['accepted']])
    return dict(complete=True, prompts=64, cap=2048, paired_outputs_equal=True, metrics=metrics,
                identity={k: certificate[k] for k in identity},
                throughput_scope='Sum tokens / sum instance request times; cluster throughput not measured')
