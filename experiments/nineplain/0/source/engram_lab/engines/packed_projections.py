"""Opt-in grouped projections for the fixed8 Qwen A5 inference adapter."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


class PackedLinearGroup(nn.Module):
    def __init__(self, projections):
        super().__init__()
        first = projections[0].weight
        if any(layer.bias is not None or layer.weight.shape[1] != first.shape[1]
               or layer.weight.dtype != first.dtype or layer.weight.device != first.device for layer in projections):
            raise ValueError('Packed projections need bias-free, aligned input weights')
        self.widths = tuple(layer.out_features for layer in projections)
        self.register_buffer('weight', torch.cat([layer.weight.detach() for layer in projections]), persistent=False)
        self.packed = True

    def forward(self, hidden, *, packed=None):
        packed = self.packed if packed is None else packed
        if packed:
            return F.linear(hidden, self.weight).split(self.widths, dim=-1)
        return tuple(F.linear(hidden, weight) for weight in self.weight.split(self.widths, dim=0))


class PackedMLP(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.input_projections = PackedLinearGroup((original.gate_proj, original.up_proj))
        self.activation = original.act_fn
        self.down_proj = original.down_proj

    def forward(self, hidden):
        gate, up = self.input_projections(hidden)
        return self.down_proj(self.activation(gate) * up)


class PackedGDNInput(nn.Module):
    def __init__(self, qkv, z, b, a):
        super().__init__()
        self.wide = PackedLinearGroup((qkv, z))
        self.narrow = PackedLinearGroup((b, a))
        self.packed = True

    def forward(self, hidden):
        wide = self.wide(hidden, packed=self.packed)
        narrow = self.narrow(hidden, packed=self.packed)
        return (*wide, *narrow)


def packed_gdn_forward(source, namespace):
    statement = 'mixed_qkv = self.in_proj_qkv(hidden_states)'
    separate = ('z = self.in_proj_z(hidden_states)', 'b = self.in_proj_b(hidden_states)',
                'a = self.in_proj_a(hidden_states)')
    if source.count(statement) != 1 or any(source.count(line) != 1 for line in separate):
        raise ValueError('Unsupported GDN input projection layout')
    source = source.replace(statement, 'mixed_qkv, z, b, a = self.engram_input_projections(hidden_states)')
    for line in separate:
        source = source.replace(line, '')
    compiled = {}
    exec(compile(source, '<engram-packed-gdn>', 'exec'), namespace, compiled)
    return compiled['forward']


@torch.inference_mode()
def pack_gdn(module, forward):
    names = ('in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a')
    module.engram_input_projections = PackedGDNInput(*(getattr(module, name) for name in names))
    for name in names:
        delattr(module, name)
    module.forward = MethodType(forward, module)
    return module.engram_input_projections
