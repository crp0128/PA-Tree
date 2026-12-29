"""Full-state expected-prefix selection with explicit EOS and deterministic ties."""
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=128)
def digits(k, depth):
    return (np.arange(k**depth)[:, None] // k**np.arange(depth-1, -1, -1)) % k


def local_order(feature):
    return 2 if feature['context'] == 'real_anchor2_local2' else feature['ngram'] - 1


def model_order(config):
    return max(local_order(f) for f in config['model']['features'])


@lru_cache(maxsize=128)
def layout(horizon, k, order):
    """Rows are lexicographic suffix states, independently for each proposal step."""
    result, offset = [], 0
    for step in range(horizon):
        count = k**min(step, order)
        result.append((offset, count))
        offset += count
    return tuple(result)


def histories(candidates, history, order):
    horizon, k = candidates.shape
    base = np.asarray(([-1] * 4 + list(history[-4:]))[-4:], np.int32)
    result, choices = [], []
    for j in range(horizon):
        depth = min(j, order)
        state = digits(k, depth)
        h = np.full((len(state), 4), -1, np.int32)
        if j < order:
            h[:, 4-order:4-j] = base[-order+j:]
        for col in range(depth):
            h[:, 4-depth+col] = candidates[j-depth+col, state[:, col]]
        result.append(h)
        choices.append(np.broadcast_to(candidates[j], (len(state), k)))
    return np.concatenate(result), np.concatenate(choices)


def feature_layout(feature, horizon, order):
    local = local_order(feature)
    candidates = np.arange(4, 4+horizon*8, dtype=np.int32).reshape(horizon, 8)
    history, choices = histories(candidates, [0, 1, 2, 3], local)
    context = (np.concatenate((np.broadcast_to([2, 3], (len(history), 2)), history[:, -2:]), -1)
               if feature['context'] == 'real_anchor2_local2' else history[:, -(feature['ngram']-1):])
    metadata = np.concatenate((np.repeat(context, 8, 0), choices.reshape(-1, 1)), -1).astype(np.int32)
    inverse = []
    for (offset, count), (_, total) in zip(layout(horizon, 8, local), layout(horizon, 8, order)):
        inverse.append(offset + np.arange(total) % count)
    return metadata, choices.shape, np.concatenate(inverse)


def solve(probabilities, candidates, order, stop=(), greedy=False):
    horizon, k = candidates.shape
    offsets = layout(horizon, k, order)
    policy = [None] * horizon
    value = None
    for j in range(horizon-1, -1, -1):
        offset, count = offsets[j]
        p = probabilities[offset:offset+count]
        if value is None or greedy:
            q = p
        else:
            index = (np.arange(count)[:, None] * k + np.arange(k)) % len(value)
            continuation = value[index]
            continuation[:, np.isin(candidates[j], list(stop))] = 0
            q = p * (1 + continuation)
        best_token = np.where(q == q.max(-1, keepdims=True), candidates[j], np.iinfo(np.int32).max).min(-1)
        chosen = (candidates[j] == best_token[:, None]).argmax(-1)
        policy[j] = chosen
        value = np.take_along_axis(q, chosen[:, None], -1)[:, 0]
    path, state, reward, weight = [], 0, 0., 1.
    for j in range(horizon):
        chosen = int(policy[j][state])
        path.append(int(candidates[j, chosen]))
        weight *= probabilities[offsets[j][0] + state, chosen]
        reward += weight
        if path[-1] in stop:
            break
        if j + 1 < horizon:
            state = (state * k + chosen) % offsets[j+1][1]
    return np.array(path, np.int32), float(reward)


class ReferenceSelector:
    def __init__(self, model, config, stop=()):
        self.model, self.config, self.stop = model, config, tuple(stop)
        self.order = model_order(config)

    @torch.inference_mode()
    def choose(self, candidates, unary, history):
        c = np.ascontiguousarray(candidates.cpu().numpy() if isinstance(candidates, torch.Tensor) else candidates, np.int32)
        u = np.asarray(unary.cpu().numpy() if isinstance(unary, torch.Tensor) else unary, np.float32)
        if c.ndim != 2 or u.shape != c.shape or not 1 <= len(c) <= 7 or (c < 0).any() or not np.isfinite(u).all():
            raise ValueError('Expected finite candidate scores for one to seven proposal steps')
        h, choices = histories(c, history, self.order)
        device = next(self.model.parameters()).device
        move = lambda x: torch.from_numpy(np.array(x, copy=True, order='C')).to(device)
        anchor = np.broadcast_to(np.array(([-1, -1] + list(history))[-2:], np.int32), (len(h), 2))
        score = self.model.score_rows(move(h), move(choices), move(anchor)).float().cpu().numpy()
        alpha = self.config['decoding']['alpha']
        probabilities = []
        for j, (offset, count) in enumerate(layout(len(c), c.shape[1], self.order)):
            # Preserve the original FP32 mixture, then FP64 exp and normalization.
            mixed = ((1-alpha) * u[j] + alpha * score[offset:offset+count]).astype(np.float64)
            mixed -= mixed.max(-1, keepdims=True)
            p = np.exp(mixed)
            probabilities.append(p / p.sum(-1, keepdims=True))
        return solve(np.concatenate(probabilities), c, self.order, self.stop,
                     self.config['decoding']['selector'] == 'greedy')


def prepare_inference(model):
    """Separate inference-owned model: retain legacy BF16-rounded parameter values."""
    for parameter in model.parameters():
        parameter.data = parameter.data.to(torch.bfloat16).float()
    for feature in model.branches.values():
        feature.table.to(torch.bfloat16)
    return model.eval().requires_grad_(False)
