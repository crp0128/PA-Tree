"""Frozen inference constants; stored FP32 parameters and training stay unchanged."""
import torch
from torch import nn


def signature(tensor):
    if tensor is None:return None
    try:version=tensor._version
    except RuntimeError:version=None  # Inference tensors have no version counter.
    return tensor.data_ptr(),tensor.device,tensor.dtype,tuple(tensor.shape),tuple(tensor.stride()),version


def linear_constants(layer):
    cached=getattr(layer,'_engram_bf16_constants',None)
    if cached is None:return None
    if (layer.weight.requires_grad or (layer.bias is not None and layer.bias.requires_grad)
            or cached[:2]!=(signature(layer.weight),signature(layer.bias))):
        raise ValueError('Frozen linear changed; rebuild inference constants after reload/move')
    return cached[2:]


def mixture_weights(head):
    cached=getattr(head,'_engram_mixture_constants',None)
    if cached is None:return torch.cat((head.mix_logits,head.mix_logits.new_zeros(1))).softmax(0)
    if head.mix_logits.requires_grad or signature(head.mix_logits)!=cached[0]:
        raise ValueError('Frozen mixture changed; rebuild inference constants')
    return cached[1]


@torch.no_grad()
def prepare_frozen_constants(model):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Only an eval, frozen inference model may cache constants')
    # Call after final weight load/device placement. Inference-mode tensors have
    # no mutation counter: reloads or in-place edits must explicitly rebuild caches.
    for layer in model.modules():
        if isinstance(layer,nn.Linear):
            layer._engram_bf16_constants=(signature(layer.weight),signature(layer.bias),
                layer.weight.to(torch.bfloat16),None if layer.bias is None else layer.bias.to(torch.bfloat16))
    head=model.head
    value=torch.cat((head.mix_logits,head.mix_logits.new_zeros(1))).softmax(0)
    head._engram_mixture_constants=(signature(head.mix_logits),value)
    return model


def prepare_prime_lookup(model):
    """Enable exact integer hash/BF16 copies only after final frozen NPU placement."""
    if (model.training or any(p.requires_grad for p in model.parameters())
            or any(b.table.device.type!='npu' for b in model.head.branches.values())):
        raise ValueError('Fused prime lookup requires a frozen NPU inference model')
    from .backends.ascend_prime_lookup import lookup
    for branch in model.head.branches.values():branch._engram_prime_lookup=lookup
    return model


def prepare_vector_readout(model):
    if (model.training or any(p.requires_grad for p in model.parameters())
            or any(not b.vector or b.table.device.type!='npu' for b in model.head.branches.values())):
        raise ValueError('Fused vector readout requires a frozen vector NPU inference model')
    # Do not replace live BF16 constants underneath graphs already captured by
    # another selector. Explicit weight reloads still require a fresh selector.
    if (not hasattr(model.head,'_engram_mixture_constants')
            or any(linear_constants(layer) is None for layer in model.modules() if isinstance(layer,nn.Linear))):
        prepare_frozen_constants(model)
    from .backends.ascend_vector_readout import readout
    for branch in model.head.branches.values():branch._engram_vector_readout=readout
    return model


def prepare_greedy_step(model):
    if (model.training or any(p.requires_grad for p in model.parameters())
            or model.head.architecture!='token_context' or model.head.semantic is None
            or tuple(model.head.orders)!=(2,3,4)
            or next(model.parameters()).device.type!='npu'):
        raise ValueError('Fused greedy feedback requires a frozen semantic 2+3+4 NPU head')
    from .backends.ascend_greedy_step import step
    model.head._engram_greedy_step=step
    return model


def prepare_semantic_features(model):
    if (model.training or any(p.requires_grad for p in model.parameters())
            or model.head.semantic is None or model.head.semantic.device.type!='npu'):
        raise ValueError('Fused semantic features require a frozen NPU inference head')
    from .backends.ascend_semantic_features import features
    model.head._engram_semantic_features=features
    return model


def prepare_normalized_lookup(model):
    if (model.training or any(p.requires_grad for p in model.parameters())
            or any(b.table.device.type!='npu' for b in model.head.branches.values())):
        raise ValueError('Normalized prime lookup requires a frozen NPU inference head')
    from .backends.ascend_normalized_lookup import lookup_normalized
    for branch in model.head.branches.values():branch._engram_normalized_lookup=lookup_normalized
    return model
