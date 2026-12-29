"""Experimental Phase1 FP32 normalization and Bellman update for resident A5 tensors."""
import torch
import triton
import triton.language as tl


@triton.jit
def _step(LOGITS, OTHER, CANDIDATES, STOP, MASK, VALUES, POLICY,
          J: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr, ACTIVE: tl.constexpr,
          STRIDE: tl.constexpr, COUNT: tl.constexpr, NEXT: tl.constexpr,
          STOPS: tl.constexpr, HAS_OTHER: tl.constexpr, LOCKED: tl.constexpr,
          DISCOUNT: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, 32)
    valid = row < COUNT
    logits = tl.load(LOGITS + row[:, None] * WIDTH + lane[None, :],
                     valid[:, None] & (lane[None, :] < WIDTH), other=-float('inf'))
    if HAS_OTHER:
        logits = tl.where(lane[None, :] == WIDTH, tl.load(OTHER), logits)
    maximum = tl.max(logits, 1)
    # Even padded rows must have a defined reduction.
    maximum = tl.where(valid, maximum, 0.)
    weights = tl.exp(logits - maximum[:, None])
    p = weights / tl.sum(weights, 1)[:, None]
    if J + 1 < H:
        token = tl.load(CANDIDATES + J * WIDTH + lane, lane < ACTIVE, other=-1)
        eos = tl.full((32,), False, tl.int1)
        for i in tl.static_range(STOPS):
            eos = eos | (token == tl.load(STOP + i))
        index = (row[:, None] * ACTIVE + lane[None, :]) % NEXT
        continuation = tl.load(VALUES + (J + 1) * STRIDE + index,
                               valid[:, None] & (lane[None, :] < ACTIVE), other=0.)
        p = p * (1. + DISCOUNT * tl.where(eos[None, :], 0., continuation))
    p = tl.where(lane[None, :] < ACTIVE, p, -float('inf'))
    if J == 0 and LOCKED:
        eligible = tl.load(MASK + lane, lane < ACTIVE, other=False)
        p = tl.where(eligible[None, :], p, -float('inf'))
    best = tl.max(p, 1)
    rank = tl.min(tl.where(p == best[:, None], lane[None, :], 32), 1)
    tl.store(VALUES + J * STRIDE + row, best, valid)
    tl.store(POLICY + J * STRIDE + row, rank, valid)


@triton.jit
def _path(CANDIDATES, POLICY, PATH, H: tl.constexpr, WIDTH: tl.constexpr,
          ACTIVE: tl.constexpr, STRIDE: tl.constexpr, COUNTS: tl.constexpr):
    state = tl.full((), 0, tl.int32)
    for j in tl.static_range(H):
        rank = tl.load(POLICY + j * STRIDE + state)
        token = tl.load(CANDIDATES + j * WIDTH + rank)
        tl.store(PATH + j, token)
        if j + 1 < H:
            state = (state * ACTIVE + rank) % COUNTS[j + 1]


def select(logits, other, candidates, stop, active, mask, discount):
    """Return the selected token path and its untruncated Bellman value."""
    horizon, width = candidates.shape
    counts = tuple(len(layer) for layer in logits)
    stride = max(counts)
    values = torch.empty((horizon, stride), device=candidates.device, dtype=torch.float32)
    policy = torch.empty((horizon, stride), device=candidates.device, dtype=torch.int32)
    path = torch.empty(horizon, device=candidates.device, dtype=candidates.dtype)
    for j in range(horizon - 1, -1, -1):
        count = counts[j]
        _step[(triton.cdiv(count, 16),)](
            logits[j], other[j] if other is not None else values, candidates, stop,
            mask if mask is not None else stop, values, policy,
            j, horizon, width, active, stride, count, counts[j + 1] if j + 1 < horizon else 1,
            len(stop), other is not None, mask is not None, discount, 16, enable_fp_fusion=False,
        )
    _path[(1,)](candidates, policy, path, horizon, width, active, stride, counts)
    return path, values[0, 0]
