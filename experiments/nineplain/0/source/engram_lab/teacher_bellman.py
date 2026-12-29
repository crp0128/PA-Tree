"""Exact hard Bellman hinge with bounded no-grad search and path recomputation."""

import torch


@torch.no_grad()
def shared_paths(search_probabilities, anchor, candidates, real_tokens, lengths, gold, stop, order):
    """Solve all real anchors in one lattice with an extra real-token state slot."""
    batch, horizon, width = candidates.shape
    radix = width + 1
    augmented = torch.cat((candidates, real_tokens[..., None]), -1)
    match = candidates == real_tokens[..., None]
    real_rank = torch.where(match.any(-1), match.long().argmax(-1), width)
    root_indices = [torch.zeros(batch, dtype=torch.long, device=candidates.device)]
    for step in range(1, horizon):
        root_indices.append((root_indices[-1] * radix + real_rank[:, step - 1]) %
                            (radix ** min(step, order)))
    policy = [None] * horizon
    alternative = [None] * horizon
    rows = torch.arange(batch, device=candidates.device)
    value = None
    for step in range(horizon - 1, -1, -1):
        count = radix ** min(step, order)
        q = search_probabilities(anchor, augmented, step)
        if value is not None:
            states = torch.arange(count, device=candidates.device)
            transition = (states[:, None] * radix + torch.arange(width, device=candidates.device)) % value.shape[1]
            q = q * (1 + value[:, transition].masked_fill(stop[:, step, None], 0))
        q = q.masked_fill((lengths <= step)[:, None, None], 0)
        value, policy[step] = q.max(-1)
        root_q = q[rows, root_indices[step]]
        alternative[step] = root_q.scatter(1, gold[:, step, None], -torch.inf).argmax(-1)
    paths = []
    for start in range(horizon):
        choices = [torch.stack((gold[:, start], alternative[start]), -1)]
        state = root_indices[start][:, None]
        for step in range(start + 1, horizon):
            state = (state * radix + choices[-1]) % policy[step].shape[1]
            choices.append(policy[step].gather(1, state))
        padded = [torch.zeros_like(choices[0])] * start + choices
        paths.append(torch.stack(padded, -1))
    return torch.stack(paths, 1)


def _shared_values(path, probability, sequence, candidates, stop, lengths):
    """Recompute all selected paths; each row retains all candidate logits."""
    batch, horizon, _, _ = path.shape
    history = sequence[:, None, :4].expand(-1, 2*horizon, -1)
    selected = []
    for step in range(horizon):
        root_mask = (torch.arange(horizon, device=sequence.device) == step).repeat_interleave(2)
        history = torch.where(root_mask[None, :, None], sequence[:, None, step:step+4], history)
        ranks = path[..., step].reshape(batch, -1)
        prob = probability(history, step).gather(-1, ranks[..., None]).squeeze(-1)
        token = candidates[:, step].gather(-1, ranks)
        selected.append((prob, stop[:, step].gather(-1, ranks)))
        history = torch.cat((history[..., 1:], token[..., None]), -1)
    value = selected[0][0].new_zeros((batch, 2*horizon))
    roots = torch.arange(horizon, device=sequence.device).repeat_interleave(2)
    values = []
    for step in range(horizon - 1, -1, -1):
        probability_at_step, stopped = selected[step]
        value = probability_at_step * (1 + value.masked_fill(stopped, 0))
        value = value.masked_fill((lengths <= step)[:, None] | (roots > step)[None], 0)
        values.append(value[:, 2*step:2*step+2])
    return torch.stack(values[::-1], 1)


def teacher_bellman_shared(head, sequence, prefix, candidates, lengths, teacher_argmax,
                           greedy_valid, base, other, stop_ids, chunk_size):
    """Use a common exact suffix lattice for all roots in each training block."""
    if not stop_ids or chunk_size < 1:
        raise ValueError("Bellman training requires the verifier EOS IDs and a positive chunk size")
    query = head.prepare_queries(prefix)
    order = max(head.orders) - 1
    matches = candidates == teacher_argmax[..., None]
    gold = matches.long().argmax(-1)
    eligible = greedy_valid.bool() & matches.any(-1) & (
        torch.arange(7, device=lengths.device) < lengths[:, None]
    )
    selected = torch.nonzero(eligible.any(-1), as_tuple=True)[0]
    total = query.sum() * 0
    for batch_rows in selected.split(chunk_size):
        used = len(batch_rows)
        if not used:
            continue
        rows = torch.cat((batch_rows, batch_rows[:1].expand(chunk_size-used)))
        ids, seq, valid_lengths = candidates[rows], sequence[rows], lengths[rows]
        row_query, row_base, row_other = query[rows], base[rows], other[rows]
        stop = (ids[..., None] == ids.new_tensor(stop_ids)).any(-1)

        def normalize(residual, step):
            logits = row_base[:, step, None] + residual
            outside = row_other[:, step, None, None].expand(-1, residual.shape[1], 1)
            return torch.cat((logits, outside), -1).softmax(-1)[..., :-1]

        def probability(history, step):
            states = history.shape[1]
            choices = ids[:, step, None].expand(-1, states, -1)
            q = row_query[:, step, None].expand(-1, states, -1)
            e = head.score_rows(history.reshape(-1, 4), choices.reshape(-1, ids.shape[-1]),
                                q.reshape(-1, 128)).reshape(chunk_size, states, -1)
            return normalize(e, step)

        def search(anchor, augmented, step):
            width = ids.shape[-1]
            count = augmented.shape[-1] ** min(step, order)
            states = torch.arange(count, device=ids.device)
            weights = head.mixture_weights()
            residual = row_base.new_zeros((chunk_size, count, width))
            for n in head.orders:
                history = _histories(anchor, augmented, step, n-1)
                local = history.shape[1]
                choices = ids[:, step, None].expand(-1, local, -1)
                q = row_query[:, step, None].expand(-1, local, -1)
                e = head.branches[str(n)](history.reshape(-1,4), choices.reshape(-1,width),
                                           q.reshape(-1,128), head.memory_norm)
                residual += weights[head.orders.index(n)] * e.reshape(chunk_size, local, width)[:, states % local]
            return normalize(residual, step)

        paths = shared_paths(search, seq[:, :4], ids, seq[:, 4:], valid_lengths, gold[rows], stop, order)
        values = _shared_values(paths, probability, seq, ids, stop, valid_lengths)
        loss = (.05 + values[..., 1] - values[..., 0]).clamp_min(0).masked_fill(~eligible[rows], 0)
        total = total + loss[:used].sum()
    return total


def _histories(anchor, candidates, step, order):
    depth = min(step, order)
    width = candidates.shape[-1]
    ranks = torch.arange(width ** depth, device=anchor.device)
    history = anchor[:, None, depth:].expand(-1, len(ranks), -1)
    for offset in range(depth):
        choice = (ranks // width ** (depth - 1 - offset)) % width
        tail = candidates[:, step - depth + offset, choice]
        history = torch.cat((history, tail[..., None]), -1)
    return history


@torch.no_grad()
def _best_paths(probability, anchor, candidates, lengths, gold_rank, stop, order):
    batch, horizon, width = candidates.shape
    policy = [None] * horizon
    value = None
    for step in range(horizon - 1, -1, -1):
        history = _histories(anchor, candidates, step, order)
        q = probability(history, step)
        if value is not None:
            states = torch.arange(history.shape[1], device=anchor.device)
            next_state = (states[:, None] * width + torch.arange(width, device=anchor.device)) % value.shape[1]
            continuation = value[:, next_state].masked_fill(stop[:, step, None], 0)
            q = q * (1 + continuation)
        q = q.masked_fill((lengths <= step)[:, None, None], 0)
        value, policy[step] = q.max(-1)
    other_rank = q[:, 0].scatter(1, gold_rank[:, None], -torch.inf).argmax(-1)
    path = [torch.stack((gold_rank, other_rank), -1)]
    state = path[0]
    for step in range(1, horizon):
        state = state % policy[step].shape[1]
        path.append(policy[step].gather(1, state))
        state = state * width + path[-1]
    return torch.stack(path, -1)


def bellman_pair_loss(probability, anchor, candidates, lengths, gold_rank, stop, order, margin=.05):
    """One loss per root. Recompute the complete distribution at visited states."""
    paths = _best_paths(probability, anchor, candidates, lengths, gold_rank, stop, order)
    history = anchor[:, None].expand(-1, 2, -1)
    continuation = []
    for step in range(candidates.shape[1]):
        rank = paths[:, :, step]
        p = probability(history, step).gather(-1, rank[..., None]).squeeze(-1)
        token = candidates[:, step].gather(-1, rank)
        history = torch.cat((history[..., 1:], token[..., None]), -1)
        continuation.append((p, stop[:, step].gather(-1, rank)))
    value = torch.zeros_like(continuation[0][0])
    for step in range(len(continuation) - 1, -1, -1):
        p, ended = continuation[step]
        value = (p * (1 + value.masked_fill(ended, 0))).masked_fill((lengths <= step)[:, None], 0)
    return (margin + value[:, 1] - value[:, 0]).clamp_min(0)


def teacher_bellman(head, sequence, prefix, candidates, lengths, teacher_argmax, greedy_valid,
                    base, other, stop_ids, chunk_size):
    """Train at the real anchor of each supported, greedy-valid root."""
    if not stop_ids or chunk_size < 1:
        raise ValueError("Bellman training requires the verifier EOS IDs and a positive chunk size")
    query = head.prepare_queries(prefix)
    stop = (candidates[..., None] == candidates.new_tensor(stop_ids)).any(-1)
    matches = candidates == teacher_argmax[..., None]
    eligible = greedy_valid.bool() & matches.any(-1)
    gold_ranks = matches.long().argmax(-1)
    total = query.sum() * 0
    for start in range(7):
        indices = torch.nonzero(eligible[:, start] & (lengths > start), as_tuple=True)[0]
        for rows in indices.split(chunk_size):
            count = len(rows)
            if not count:
                continue
            # Keep score and DP shapes fixed within each horizon on Ascend.
            rows = torch.cat((rows, rows[:1].expand(chunk_size - count)))
            tokens = candidates[rows, start:]
            roots = sequence[rows, start:start + 4]
            row_query, row_base, row_other = query[rows], base[rows], other[rows]

            def probability(history, relative_step):
                states = history.shape[1]
                step = start + relative_step
                ids = tokens[:, relative_step, None].expand(-1, states, -1)
                q = row_query[:, step, None].expand(-1, states, -1)
                e = head.score_rows(history.reshape(-1, 4), ids.reshape(-1, ids.shape[-1]),
                                    q.reshape(-1, 128)).reshape(chunk_size, states, -1)
                logits = row_base[:, step, None] + e
                outside = row_other[:, step, None, None].expand(-1, states, 1)
                return torch.cat((logits, outside), -1).softmax(-1)[..., :-1]

            losses = bellman_pair_loss(probability, roots, tokens, lengths[rows] - start,
                                      gold_ranks[rows, start], stop[rows, start:], max(head.orders) - 1)
            total = total + losses[:count].sum()
    return total
