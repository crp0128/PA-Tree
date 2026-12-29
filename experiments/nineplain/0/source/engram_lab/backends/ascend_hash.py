"""Exact uint32 hashing on Ascend; embedding backward remains native autograd."""
import torch
import triton
import triton.language as tl


@triton.jit
def mix32(x):
    x = x.to(tl.int32)
    x = (x ^ ((x >> 16) & 0xffff)) * -2048144789
    x = (x ^ ((x >> 13) & 0x7ffff)) * -1028477387
    return x ^ ((x >> 16) & 0xffff)


@triton.jit
def hash_kernel(CONTEXT, CAND, SALTS, OUT, COUNT: tl.constexpr, K: tl.constexpr,
                N: tl.constexpr, HEADS: tl.constexpr, BUCKET: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = x < COUNT
    row = x // K
    heads = tl.arange(0, HEADS)
    salt = tl.load(SALTS + heads).to(tl.int32)
    first = (tl.load(CONTEXT + row * (N - 1), valid, other=-1) + 1).to(tl.int32)
    if N == 5:
        fp = mix32(salt[None, :] ^ first[:, None])
        for col in tl.static_range(1, 4):
            token = (tl.load(CONTEXT + row * 4 + col, valid, other=-1) + 1).to(tl.int32)
            fp = mix32(fp ^ token[:, None])
        token = (tl.load(CAND + x, valid, other=-1) + 1).to(tl.int32)
        key = mix32(fp ^ token[:, None])
    else:
        fp = mix32(first ^ (40 + N))
        for col in tl.static_range(1, N - 1):
            token = (tl.load(CONTEXT + row * (N - 1) + col, valid, other=-1) + 1).to(tl.int32)
            fp = mix32(fp ^ token)
        token = (tl.load(CAND + x, valid, other=-1) + 1).to(tl.int32)
        fp = mix32(fp ^ token)
        key = mix32(fp[:, None] ^ salt[None, :])
    result = (key & (BUCKET - 1)) + heads[None, :] * BUCKET
    tl.store(OUT + x[:, None] * HEADS + heads[None, :], result, valid[:, None])


def indices(context, candidates, salts, spec):
    if context.device.type != 'npu' or candidates.device != context.device:
        raise ValueError('Ascend hash requires all inputs on one NPU')
    heads, bucket = spec['hash_heads'], spec['buckets_per_hash']
    if heads & (heads - 1) or heads * bucket >= 2**31:
        raise ValueError('NPU hash requires power-of-two head count and signed-int32 table indices')
    result = torch.empty((*candidates.shape, heads), device=candidates.device, dtype=torch.int32)
    hash_kernel[(triton.cdiv(candidates.numel(), 128),)](
        context.contiguous(), candidates.contiguous(), salts, result,
        candidates.numel(), candidates.shape[1], spec['ngram'], heads, bucket, 128,
    )
    return result
