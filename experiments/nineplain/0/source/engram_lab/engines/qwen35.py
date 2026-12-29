"""Qwen3.5-text fixed8 verifier with FP32 GDN state and exact prefix commit.

The source guards intentionally reject unsupported Transformers layouts. This port
requires fresh hardware composition/isolation verification before formal use.
"""
import copy
import functools
import hashlib
import inspect
import json
import textwrap
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors import safe_open

PROTOCOL = 'qwen35-fixed8-kv8192-fp32-state-v1'
TAPS = (1, 16, 31, 46, 61)
_QWEN = _ORIGINAL_EAGER = _ORIGINAL_LAZY = None
_GDN_FIXED8_SOURCE = None
_SPAN = 0
_GROUPED_ATTENTION = False


def grouped_eager_attention(query, key, value, mask, scaling):
    """Fold query heads into each KV group's row axis before the matmuls."""
    batch, heads, steps, features = query.shape
    kv_heads = key.shape[1]
    group_steps = (heads // kv_heads) * steps
    grouped_query = query.reshape(batch, kv_heads, group_steps, features)
    scores = (grouped_query @ key.transpose(-1, -2)).reshape(batch, heads, steps, key.shape[-2]) * scaling
    if mask is not None:
        scores = scores + mask
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    grouped_weights = weights.reshape(batch, kv_heads, group_steps, key.shape[-2])
    output = (grouped_weights @ value).reshape(batch, heads, steps, value.shape[-1])
    return output.transpose(1, 2).contiguous(), weights


def padded_attention(module, query, key, value, attention_mask, *args, **kwargs):
    if _SPAN:
        if query.shape[-2] != 8 or key.shape[-2] > _SPAN:
            raise ValueError('Fixed8 verifier attention shape changed')
        current = key.shape[-2]
        extra = _SPAN-current
        key, value = F.pad(key, (0, 0, 0, extra)), F.pad(value, (0, 0, 0, extra))
        if attention_mask is None:
            allowed = torch.arange(_SPAN, device=query.device)[None, :] <= current-8+torch.arange(8, device=query.device)[:, None]
            attention_mask = torch.full((1, 1, 8, _SPAN), torch.finfo(query.dtype).min, dtype=query.dtype, device=query.device)
            attention_mask = attention_mask.masked_fill(allowed[None, None], 0)
        else:
            attention_mask = F.pad(attention_mask[..., :current], (0, extra), value=torch.finfo(attention_mask.dtype).min)
        if _GROUPED_ATTENTION:
            if module.training or kwargs.get('dropout', 0.) != 0 or args:
                raise ValueError('Grouped verifier attention requires the fixed keyword-only inference path')
            return grouped_eager_attention(query, key, value, attention_mask, kwargs['scaling'])
    if (query.shape[1]==key.shape[1] and module.num_key_value_groups>1
            and query.shape[-2]==8):
        module=copy.copy(module)
        module.num_key_value_groups=1
    return _ORIGINAL_EAGER(module, query, key, value, attention_mask, *args, **kwargs)


def fp32_lazy(self, conv_states=None, recurrent_states=None):
    if conv_states is not None:
        _ORIGINAL_LAZY(self, conv_states=conv_states, recurrent_states=None)
    if recurrent_states is not None:
        self.recurrent_states = torch.zeros_like(recurrent_states, dtype=torch.float32, device=recurrent_states.device)
        if not hasattr(self, 'device'):
            self.device = recurrent_states.device
        if not hasattr(self, 'dtype'):
            self.dtype = recurrent_states.dtype
        if not torch._dynamo.is_compiling():
            torch._dynamo.mark_static_address(self.recurrent_states)
        self.is_recurrent_states_initialized = True


def recurrent(module, query, key, value, g, beta, initial_state, output_final_state,
              use_qk_l2norm_in_kernel=False):
    b, t, h, k = query.shape
    v = value.shape[-1]
    if b != 1 or not 1 <= t <= 8 or initial_state is None:
        raise ValueError('Verifier recurrent kernel requires one cached request and1..8 tokens')
    if not hasattr(module, 'accepted_state_slots'):
        module.accepted_state_slots = torch.empty((8, h, v, k), dtype=torch.float32, device=query.device)
        module.state_indices = torch.arange(8, dtype=torch.int32, device=query.device)
        module.accepted_one = torch.ones(1, dtype=torch.int32, device=query.device)
        module.seq_lengths = {n: torch.tensor([0, n], dtype=torch.int32, device=query.device) for n in range(1, 9)}
    state = module.accepted_state_slots
    state[0].copy_(initial_state[0].transpose(-1, -2))
    if use_qk_l2norm_in_kernel:
        query, key = _QWEN.l2norm(query), _QWEN.l2norm(key)
    backend = getattr(module, 'engram_recurrent_backend', 'vllm_custom')
    if backend == 'npu_native':
        import torch_npu
        operation = torch_npu.npu_recurrent_gated_delta_rule
        lengths = module.seq_lengths[t][1:]
    else:
        operation = torch.ops._C_ascend.npu_recurrent_gated_delta_rule
        lengths = module.seq_lengths[t]
    output = operation(
        query=query[0].contiguous(), key=key[0].contiguous(), value=value[0].contiguous(),
        state=state, beta=beta[0].contiguous(), g=g[0].contiguous(), scale=k**-.5,
        actual_seq_lengths=lengths, ssm_state_indices=module.state_indices[:t],
        num_accepted_tokens=module.accepted_one,
    )
    return output[None], state[t-1].transpose(-1, -2)[None] if output_final_state else None


def convolution(module, hidden_states, conv_state, weight, bias=None, activation=None):
    module.accepted_conv_history = torch.cat((conv_state, hidden_states), -1)
    return _QWEN.torch_causal_conv1d_update(hidden_states, conv_state, weight, bias, activation)


def install():
    global _QWEN, _ORIGINAL_EAGER, _ORIGINAL_LAZY, _GDN_FIXED8_SOURCE
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    try:
        from transformers.cache_utils import LinearAttentionLayer
    except ImportError:
        LinearAttentionLayer = None
    if _QWEN is not None:
        return
    source = textwrap.dedent(inspect.getsource(qwen.Qwen3_5GatedDeltaNet.forward))
    legacy = LinearAttentionLayer is None
    if legacy and not hasattr(qwen, 'Qwen3_5DynamicCache'):
        raise RuntimeError('Unsupported cache layout')
    guard = 'and seq_len == 1' if legacy else 'cache_params.has_previous_state(self.layer_idx) and seq_len == 1'
    if source.count(guard) != 1:
        raise RuntimeError('Unsupported Transformers GDN source; validate a new adapter explicitly')
    namespace = {}
    replacement = '' if legacy else 'cache_params.has_previous_state(self.layer_idx)'
    _GDN_FIXED8_SOURCE = source.replace(guard, replacement)
    exec(compile(_GDN_FIXED8_SOURCE, '<engram-fixed8-gdn>', 'exec'),
         vars(qwen), namespace)
    qwen.Qwen3_5GatedDeltaNet.forward = namespace['forward']
    _ORIGINAL_EAGER = qwen.eager_attention_forward
    qwen.eager_attention_forward = padded_attention
    if qwen.ALL_ATTENTION_FUNCTIONS.get_interface('eager', padded_attention) is not padded_attention:
        raise RuntimeError('Installed attention dispatch did not accept fixed8 adapter')
    if not legacy:
        _ORIGINAL_LAZY = LinearAttentionLayer.lazy_initialization
        LinearAttentionLayer.lazy_initialization = fp32_lazy
    _QWEN = qwen


def snapshot(cache):
    result = copy.copy(cache)
    if not hasattr(cache, 'layers'):
        for name in ('conv_states', 'recurrent_states', 'key_cache', 'value_cache'):
            setattr(result, name, [None if t is None else t.clone() for t in getattr(cache, name)])
        return result
    result.layers = []
    for layer in cache.layers:
        copied = copy.copy(layer)
        if hasattr(layer, 'conv_states'):
            copied.conv_states = layer.conv_states.clone()
            copied.recurrent_states = layer.recurrent_states.clone()
        result.layers.append(copied)
    return result


class PackedRecurrentCommit:
    """Keep the accepted GDN states in the native kernel's physical layout."""

    def __init__(self, modules):
        slots = [module.accepted_state_slots for module in modules]
        if any(x.shape != slots[0].shape or x.dtype != torch.float32 for x in slots):
            raise ValueError('Expected aligned FP32 GDN state slots')
        self.trial = torch.stack(slots)
        self.committed = torch.empty_like(self.trial[:, 0], memory_format=torch.contiguous_format)
        for module, rows in zip(modules, self.trial, strict=True):
            module.accepted_state_slots = rows

    def commit(self, count):
        self.committed.copy_(self.trial[:, count-1])
        # The Transformers cache reads [batch, heads, key, value]. Its next GDN
        # load transposes back to a contiguous [heads, value, key] view.
        return self.committed[:, None].transpose(-1, -2)


class Qwen35Verifier:
    protocol = PROTOCOL

    def __init__(self, folder, proposer, device, recurrent_backend='vllm_custom'):
        if recurrent_backend not in ('vllm_custom', 'npu_native'):
            raise ValueError('Unknown recurrent backend')
        self.protocol = PROTOCOL + ';recurrent=' + recurrent_backend
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
        install()
        self.device, self.proposer = torch.device(device), proposer
        self.grouped_attention = False
        self.packed_recurrent_commit = False
        self._recurrent_commit = None
        self.tap_layers = tuple(getattr(proposer, 'target_layers', TAPS))
        if not self.tap_layers or len(set(self.tap_layers)) != len(self.tap_layers):
            raise ValueError('Expected distinct target feature layers')
        if self.device.type != 'npu':
            raise ValueError('This fixed8 verifier adapter currently requires the Ascend custom recurrent op')
        folder = Path(folder)
        config = Qwen3_5TextConfig(**json.loads((folder/'config.json').read_text())['text_config'])
        config._attn_implementation = 'eager'
        with torch.device('meta'):
            model = Qwen3_5TextModel(config).to(torch.bfloat16)
        index = json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
        keys = {name: 'model.language_model.'+name for name in model.state_dict()}
        if not all(name in index for name in keys.values()) or not 0 <= min(self.tap_layers) <= max(self.tap_layers) < len(model.layers):
            raise ValueError('Target checkpoint differs from the supported Qwen3.8-27B backbone')
        with torch.device('cpu'):
            for module in model.modules():
                if hasattr(module, 'inv_freq') and module.inv_freq.is_meta:
                    replacement = type(module)(config=config)
                    for key, value in replacement.named_buffers():
                        setattr(module, key, value)
        state = {}
        for file in sorted({index[key] for key in keys.values()}):
            with safe_open(folder/file, framework='pt') as tensors:
                for key, original in keys.items():
                    if index[original] == file:
                        state[key] = tensors.get_tensor(original).to(self.device)
        model.load_state_dict(state, assign=True)
        self.model = model.to(self.device).eval()
        self.taps = {}
        for layer in self.tap_layers:
            def capture(module, inputs, out, i=layer):
                self.taps[i] = out[0] if isinstance(out, tuple) else out
            self.model.layers[layer].register_forward_hook(capture)
        self.linear_modules = [m for m in self.model.modules() if isinstance(m, _QWEN.Qwen3_5GatedDeltaNet)]
        for module in self.linear_modules:
            module.engram_recurrent_backend = recurrent_backend
            module.recurrent_gated_delta_rule = functools.partial(recurrent, module)
            module.causal_conv1d_update = functools.partial(convolution, module)
        eos = json.loads((folder/'generation_config.json').read_text())['eos_token_id']
        self.stop = set(eos if isinstance(eos, list) else [eos])

    @torch.inference_mode()
    def prepare_packed_projections(self, *, mlp=True, gdn=False):
        from .packed_projections import PackedMLP, pack_gdn, packed_gdn_forward

        if hasattr(self, '_projection_groups'):
            raise ValueError('Verifier projections are already prepared')
        mlp_groups, gdn_groups = [], []
        if mlp:
            for layer in self.model.layers:
                layer.mlp = PackedMLP(layer.mlp).eval()
                mlp_groups.append(layer.mlp.input_projections)
        if gdn:
            packed_forward = packed_gdn_forward(_GDN_FIXED8_SOURCE, vars(_QWEN))
            for module in self.linear_modules:
                gdn_groups.append(pack_gdn(module, packed_forward))
        self._projection_groups = {'mlp': mlp_groups, 'gdn': gdn_groups}
        self.use_packed_projections(mlp=mlp, gdn=gdn)

    def use_packed_projections(self, *, mlp, gdn):
        for name, enabled in (('mlp', mlp), ('gdn', gdn)):
            for group in self._projection_groups[name]:
                group.packed = enabled

    @torch.inference_mode()
    def _forward(self, tokens, cache=None, last_only=False, probe_ids=None):
        global _SPAN, _GROUPED_ATTENTION
        items = list(map(int, tokens))
        actual, previous, grouped_previous = len(items), _SPAN, _GROUPED_ATTENTION
        incremental = cache is not None and not last_only
        try:
            if incremental:
                if not 1 <= actual <= 8 or cache.get_seq_length()+8 > 8192:
                    raise ValueError('Verifier context exceeded the fixed8/span8192 contract')
                items += [min(self.stop)]*(8-actual)
                _SPAN = 8192
            else:
                _SPAN = 0
            _GROUPED_ATTENTION = self.grouped_attention
            with torch.npu.device(self.device):
                out = self.model(input_ids=torch.tensor([items], device=self.device), past_key_values=cache, use_cache=True)
            hidden = torch.cat([self.taps[i] for i in self.tap_layers], -1)[0].to(self.proposer.device)
            final = out.last_hidden_state[0, -1:] if last_only else out.last_hidden_state[0]
            logits=F.linear(final.to(self.proposer.device), self.proposer.head).float()
            from . import eval_target_sampling as sampling
            assert last_only, "Online benchmark expects graph verification"
            self.last_verdict_device=sampling.sample(logits,0)
            greedy=self.last_verdict_device.cpu().tolist()
            cached = out.past_key_values
            states = ([layer.recurrent_states for layer in cached.layers if hasattr(layer, 'recurrent_states')]
                      if hasattr(cached, 'layers') else cached.recurrent_states)
            for state in states:
                if state is not None and state.dtype != torch.float32:
                    raise RuntimeError('Verifier silently rounded persistent GDN state')
            result=(greedy[:actual] if incremental else greedy,
                    hidden[:actual] if incremental else hidden, out.past_key_values)
            if probe_ids is not None:
                if not incremental or probe_ids.shape!=(16,) or probe_ids.device!=logits.device:
                    raise ValueError('Temperature probe requires one device Top16 row at a real verification anchor')
                return (*result, logits[0].gather(0,probe_ids.long()))
            return result
        finally:
            _SPAN = previous
            _GROUPED_ATTENTION = grouped_previous

    def prefill(self, tokens):
        return self._forward(tokens, last_only=True)

    def verify(self, tokens, cache):
        return self._forward(tokens, cache)

    def verify_temperature(self, tokens, cache, probe_ids):
        return self._forward(tokens, cache, probe_ids=probe_ids)

    def commit(self, cache, anchor, count):
        if not 1 <= count <= 8:
            raise ValueError('Invalid accepted-prefix count')
        legacy = not hasattr(cache, 'layers')
        if legacy:
            for index in cache.transformer_layers:
                cache.key_cache[index] = cache.key_cache[index][:, :, :anchor+count]
                cache.value_cache[index] = cache.value_cache[index][:, :, :anchor+count]
        else:
            cache.crop(anchor+count)
        packed = None
        if self.packed_recurrent_commit:
            if self._recurrent_commit is None:
                self._recurrent_commit = PackedRecurrentCommit(self.linear_modules)
            packed = self._recurrent_commit.commit(count)
        for index, module in enumerate(self.linear_modules):
            if legacy:
                recurrent_state = cache.recurrent_states[module.layer_idx]
                conv_state = cache.conv_states[module.layer_idx]
            else:
                layer = cache.layers[module.layer_idx]
                recurrent_state, conv_state = layer.recurrent_states, layer.conv_states
            if packed is None:
                recurrent_state.copy_(module.accepted_state_slots[count-1].transpose(-1, -2)[None])
            elif legacy:
                cache.recurrent_states[module.layer_idx] = packed[index]
            else:
                cache.layers[module.layer_idx].recurrent_states = packed[index]
            width = conv_state.shape[-1]
            conv_state.copy_(module.accepted_conv_history[:, :, count:count+width])
        if cache.get_seq_length() != anchor+count:
            raise RuntimeError('Accepted prefix cache length differs')
        return cache
