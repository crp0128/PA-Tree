"""Resident-input hash+lookup+MLP+normalization+DP in a captured NPU graph."""
import numpy as np
import torch
import triton
import triton.language as tl

from .ascend_dp import DeviceDP
from .ascend_hash import mix32
from ..selection import feature_layout, model_order


@triton.jit
def lookup_kernel(TOKENS, META, SALTS, TABLE, OUT, COUNT: tl.constexpr, N: tl.constexpr,
                  HEADS: tl.constexpr, DIM: tl.constexpr, TD: tl.constexpr,
                  BUCKET: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(1)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < COUNT
    heads = tl.arange(0, HEADS)
    TOKENS = TOKENS + batch * STRIDE
    OUT = OUT + batch * COUNT * HEADS * DIM
    index = tl.load(META + row*N, valid, other=0)
    x = (tl.load(TOKENS + index, valid, other=-1) + 1).to(tl.int32)
    salt = tl.load(SALTS + heads).to(tl.int32)
    if N == 5:
        fp = mix32(salt[None, :] ^ x[:, None])
        for col in tl.static_range(1, 4):
            index = tl.load(META + row*N + col, valid, other=0)
            x = (tl.load(TOKENS + index, valid, other=-1) + 1).to(tl.int32)
            fp = mix32(fp ^ x[:, None])
        index = tl.load(META + row*N + N-1, valid, other=0)
        x = (tl.load(TOKENS + index, valid, other=-1) + 1).to(tl.int32)
        key = mix32(fp ^ x[:, None])
    else:
        fp = mix32(x ^ (40+N))
        for col in tl.static_range(1, N-1):
            index = tl.load(META + row*N + col, valid, other=0)
            x = (tl.load(TOKENS + index, valid, other=-1) + 1).to(tl.int32)
            fp = mix32(fp ^ x)
        index = tl.load(META + row*N + N-1, valid, other=0)
        x = (tl.load(TOKENS + index, valid, other=-1) + 1).to(tl.int32)
        key = mix32(mix32(fp ^ x)[:, None] ^ salt[None, :])
    index = (key & (BUCKET-1)) + heads[None, :] * BUCKET
    col = tl.arange(0, TD)
    mask = valid[:, None, None] & (col[None, None, :] < DIM)
    emb = tl.load(TABLE + index[:, :, None]*DIM + col[None, None, :], mask, other=0)
    out_index = ((row[:, None, None]*HEADS + heads[None, :, None])*DIM + col[None, None, :])
    tl.store(OUT + out_index, emb.to(tl.bfloat16), mask)


class NPUSelector:
    def __init__(self, model, config, stop=()):
        self.model, self.config, self.stop = model, config, tuple(stop)
        self.device = next(model.parameters()).device
        if self.device.type != 'npu' or config['decoding']['topk'] != 8:
            raise ValueError('NPU selector requires resident NPU head and Top8')
        for feature in model.branches.values():
            heads = feature.spec['hash_heads']
            if heads & (heads-1) or feature.table.weight.dtype != torch.bfloat16:
                raise ValueError('Prepare BF16 inference tables and power-of-two hash heads before capture')
        self.order = model_order(config)
        self.weights = model.weights()
        self.entries = {}

    @torch.inference_mode()
    def warm(self, batch, horizon):
        if (batch, horizon) in self.entries:
            return
        if batch < 1 or not 1 <= horizon <= 7:
            raise ValueError('Invalid batch/horizon')
        device = self.device
        c = torch.zeros((batch, horizon, 8), device=device, dtype=torch.int32)
        u = torch.zeros_like(c, dtype=torch.float32)
        history = torch.full((batch, 4), -1, device=device, dtype=torch.int32)
        tokens = torch.empty((batch, 4+8*horizon), device=device, dtype=torch.int32)
        buffers = []
        for feature in self.model.branches.values():
            metadata, shape, inverse = feature_layout(feature.spec, horizon, self.order)
            heads, dim = feature.spec['hash_heads'], feature.spec['embedding_dim']
            emb = torch.empty((batch, *shape, heads*dim), device=device, dtype=torch.bfloat16)
            buffers.append((torch.from_numpy(metadata).to(device), emb, torch.from_numpy(inverse).to(device)))
        dp = DeviceDP(batch, horizon, self.order, device, self.stop,
                      self.config['decoding']['alpha'], self.config['decoding']['selector'] == 'greedy')

        def run():
            tokens[:, :4].copy_(history)
            tokens[:, 4:].copy_(c.flatten(1))
            scores = []
            for feature, (metadata, emb, inverse) in zip(self.model.branches.values(), buffers):
                f = feature.spec
                count = metadata.shape[0]
                lookup_kernel[(triton.cdiv(count, 32), batch)](
                    tokens, metadata, feature.salts, feature.table.weight, emb,
                    count, f['ngram'], f['hash_heads'], f['embedding_dim'],
                    triton.next_power_of_2(f['embedding_dim']), f['buckets_per_hash'], 4+8*horizon, 32,
                )
                xf = emb.float()
                x = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True)+1e-6) * feature.scale).to(torch.bfloat16)
                with torch.autocast(device_type='npu', dtype=torch.bfloat16):
                    score = feature.project(x).squeeze(-1).float()
                scores.append(score[:, inverse])
            if self.model.contextual:
                e = sum(self.weights[i]*s for i, s in enumerate(scores[:-1])) + self.weights[-1]*scores[-1]
            else:
                e = (torch.stack(scores)*self.weights[:, None, None, None]).sum(0)
            return (*dp(e, u, c), e)

        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(3):
                run()
        torch.npu.current_stream().wait_stream(stream)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = run()
        torch.npu.synchronize()
        self.entries[(batch, horizon)] = dict(c=c, u=u, history=history, tokens=tokens, buffers=buffers,
                                              dp=dp, graph=graph, result=result, stream=stream)

    @torch.inference_mode()
    def choose_tensor(self, c, u, history):
        if (c.device != self.device or u.device != self.device or history.device != self.device
                or c.dtype != torch.int32 or u.dtype != torch.float32 or history.dtype != torch.int32
                or c.ndim != 3 or c.shape[-1] != 8 or u.shape != c.shape or history.shape != (len(c), 4)):
            raise ValueError('Expected resident int32 candidates/history and FP32 unary[B,H,8]')
        entry = self.entries[(len(c), c.shape[1])]
        entry['c'].copy_(c)
        entry['u'].copy_(u)
        entry['history'].copy_(history)
        entry['graph'].replay()
        return entry['result'][:3]

    def choose(self, candidates, unary, history):
        h = torch.tensor([([-1]*4 + list(history[-4:]))[-4:]], device=self.device, dtype=torch.int32)
        path, _, reward = self.choose_tensor(candidates[None].contiguous(), unary[None].contiguous(), h)
        result = path[0].cpu().numpy()
        return result[result >= 0], float(reward[0].cpu())
