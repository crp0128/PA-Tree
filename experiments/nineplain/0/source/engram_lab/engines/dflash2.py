"""Qwen3.8-27B DFlash2 reference adapter for the two-device A5 evaluator.

The checkpoint's dynamic convolution and candidate lattice follow SGLang
fc22d8c1eb8d26f04722a45b9655ec0571e561cb (Apache-2.0) and Inco's DFlash2 note.
The attention and verification kernels are the experiment's A5 reference path.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from .dspine import DSpineProposer, ResidentDraftKV, norm
from .stable_candidates import stable_topk


DFLASH2_NATIVE_PROTOCOL = 'dflash2-2tap-swa2048-bf16-top16-greedy-v1;stable-token-id-topk'


def two_tap(hidden, delta, base):
    groups = delta.shape[-1]
    blocks = hidden.unflatten(-1, (groups, hidden.shape[-1] // groups))
    coefficients = base.reshape(2, *blocks.shape[-2:]) + delta.unsqueeze(-1)
    previous = F.pad(blocks[:, :-1], (0, 0, 0, 0, 1, 0))
    return (coefficients[:, :, 0] * blocks + coefficients[:, :, 1] * previous).flatten(-2)


def selector_scores(candidates, unary, anchors, projected, predecessor, successor):
    prev = torch.cat((anchors[:, None, None].expand(-1, 1, candidates.shape[-1]), candidates[:, :-1]), dim=1)
    a = predecessor[prev.long()] * projected[:, :, None]
    b = successor[candidates.long()]
    return unary[:, :, None] + torch.einsum('bhpr,bhcr->bhpc', a, b)


def greedy_path(candidates, scores):
    choices = scores.argmax(-1)
    previous = choices[:, 0, 0]
    indices = [previous]
    for step in range(1, candidates.shape[1]):
        previous = choices[:, step].gather(-1, previous[:, None]).squeeze(-1)
        indices.append(previous)
    return candidates.gather(-1, torch.stack(indices, dim=1)[..., None]).squeeze(-1)


class DFlash2Proposer(DSpineProposer):
    def __init__(self, weights, target_folder, device, max_positions=8192, topk=16):
        self.config = json.loads(Path(weights).with_name('config.json').read_text())
        c = self.config
        draft = c['dflash_config']
        expected = (8, 16, 2, 248070, 256, 16, [5, 19, 33, 47, 61])
        fields = ('block_size', 'conv_group_size', 'conv_kernel_size', 'mask_token_id',
                  'selector_rank', 'selector_top_k', 'target_layer_ids')
        if (topk != 16 or tuple(draft[k] for k in fields) != expected
                or (c['num_hidden_layers'], c['hidden_size'], c['num_attention_heads'], c['num_key_value_heads'],
                    c['head_dim'], c['vocab_size'], c['sliding_window'], c['is_causal'])
                != (5, 5120, 32, 8, 128, 248320, 2048, False)
                or c['layer_types'] != ['sliding_attention'] * 5
                or c['rope_parameters'] != {'rope_type': 'default', 'rope_theta': 10000000}):
            raise ValueError('Unexpected DFlash2 configuration')
        self.topk = topk
        self.device = torch.device(device)
        self.target_layers = tuple(draft['target_layer_ids'])
        self.window_left = c['sliding_window'] - 1  # The HF width includes the current token.
        self.mask_token = draft['mask_token_id']
        with safe_open(weights, framework='pt') as f:
            self.w = {name: f.get_tensor(name).to(device) for name in f.keys()}
        folder = Path(target_folder)
        index = json.loads((folder / 'model.safetensors.index.json').read_text())['weight_map']

        def load(name):
            with safe_open(folder / index[name], framework='pt') as f:
                return f.get_tensor(name).to(device)

        self.head = load('lm_head.weight')
        self.embed = load('model.language_model.embed_tokens.weight')
        inv = 1e7 ** (-torch.arange(0, 128, 2, dtype=torch.float32) / 128)
        phase = torch.outer(torch.arange(max_positions, dtype=torch.float32), inv).repeat(1, 2)
        self.cos = phase.cos().to(device=device, dtype=torch.bfloat16)
        self.sin = phase.sin().to(device=device, dtype=torch.bfloat16)

    def rope(self, value, positions):
        a, b = value.chunk(2, -1)
        return value * self.cos[positions][:, :, None] + torch.cat((-b, a), -1) * self.sin[positions][:, :, None]

    def conv_prepare(self, hidden, key):
        delta = F.linear(hidden, self.w[key + 'kernel_projection.weight']).unflatten(-1, (2, 2, 320))
        base = self.w[key + 'base_kernel']
        return two_tap(hidden, delta[:, :, 0], base[0]), delta[:, :, 1], base[1]

    def backbone(self, seq, anchors, kv):
        from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
        from types import SimpleNamespace

        anchor = self.cache_length(kv)
        if anchors.numel() != 1 or len(seq) != anchor + 1 or anchor + 8 > len(self.cos):
            raise ValueError('DFlash2 requires one anchor immediately after the verified cache')
        positions = anchors[:, None] + torch.arange(8, device=self.device)[None, :]
        tokens = torch.full((1, 8), self.mask_token, device=self.device, dtype=torch.long)
        tokens[:, 0] = seq[anchors]
        x = self.embed[tokens]
        context_start = max(0, anchor - self.window_left)
        key_positions = torch.arange(context_start, anchor + 8, device=self.device)
        allowed = positions[:, :, None] - key_positions[None, None, :] <= self.window_left
        mask = torch.zeros_like(allowed[:, None], dtype=torch.float32).masked_fill(~allowed[:, None], -torch.inf)
        resident=isinstance(kv,ResidentDraftKV)
        attention = SimpleNamespace(num_key_value_groups=1 if resident else 4, training=False)
        for layer, (ck, cv) in enumerate(kv.banks if resident else kv):
            key = f'layers.{layer}.'
            attn_key = key + 'self_attn.'
            z = norm(x, self.w[key + 'input_layernorm.weight'])
            z, delta, base = self.conv_prepare(z, key + 'attention_conv.')

            def project(name, heads):
                value = F.linear(z, self.w[attn_key + name + '_proj.weight']).reshape(1, 8, heads, 128)
                if name != 'v':
                    value = self.rope(norm(value, self.w[attn_key + name + '_norm.weight']), positions)
                return value.transpose(1, 2)

            q, k, v = project('q', 32), project('k', 8), project('v', 8)
            if resident:
                keys,values=kv.trial(layer,k,v,context_start)
            else:
                keys,values=torch.cat((ck[:,:,context_start:],k),2),torch.cat((cv[:,:,context_start:],v),2)
            states, _ = eager_attention_forward(attention, q, keys, values,
                                                attention_mask=mask, scaling=128 ** -.5, dropout=0.)
            x = x + two_tap(F.linear(states.reshape(1, 8, 4096), self.w[attn_key + 'o_proj.weight']), delta, base)
            z = norm(x, self.w[key + 'post_attention_layernorm.weight'])
            z, delta, base = self.conv_prepare(z, key + 'mlp_conv.')
            gate = F.silu(F.linear(z, self.w[key + 'mlp.gate_proj.weight']))
            up = F.linear(z, self.w[key + 'mlp.up_proj.weight'])
            x = x + two_tap(F.linear(gate * up, self.w[key + 'mlp.down_proj.weight']), delta, base)
        return norm(x[:, 1:], self.w['norm.weight'])

    def block(self, seq, anchors, kv, *, use_native_serial_correction=False):
        hidden = self.backbone(seq, anchors, kv)
        logits = F.linear(hidden, self.head).float()
        candidates = stable_topk(logits,self.topk,self.candidate_sort_chunk)
        unary = logits.gather(-1, candidates)
        if not use_native_serial_correction:
            return candidates.int(), unary
        key = 'candidate_selector.'
        projected = F.linear(hidden, self.w[key + 'hidden_projection.weight'])
        scores = selector_scores(candidates, unary, seq[anchors], projected,
                                 self.w[key + 'predecessor_codebook'], self.w[key + 'successor_codebook'])
        return greedy_path(candidates, scores).int()

    def check_context(self, sequence, hidden):
        """Check cache append and selector support on actual target features."""
        split = len(hidden) // 2
        if split == 0:
            raise ValueError('Engineering fixture needs at least two context tokens')
        full = self.context(hidden)
        appended = self.append_context(self.context(hidden[:split]), hidden[split:], split)
        a, u = self.propose(sequence, full)
        b, v = self.propose(sequence, appended)
        torch.testing.assert_close(u, v, rtol=0, atol=0)
        native = self.propose(sequence, full, native=True)
        if not torch.equal(a, b) or not (a == native.unsqueeze(-1)).any(-1).all():
            raise ValueError('DFlash2 cache append changed the lattice or native path left Top16')
        print('DFLASH2_CACHE_EXACT_TOP16_AND_NATIVE_SUPPORT', flush=True)
