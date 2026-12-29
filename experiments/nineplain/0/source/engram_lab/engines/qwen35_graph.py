"""Experimental graph replay of the legacy Qwen fixed8 verifier backbone."""

from functools import partial

import torch
from torch.nn import functional as F


def pad_device_proposal(anchor,selected,stop,pad):
    """Keep the first EOS and pad all following positions in fixed8 input."""
    eos=(selected[:,None]==stop).any(-1)
    keep=F.pad(eos[:-1],(1,0),value=False).cumsum(0)==0
    visible=torch.where(keep,selected,pad)
    return torch.cat((selected.new_full((1,),anchor),F.pad(visible,(0,7-len(visible)),value=pad)))


def functional_trial_conv1d(module,hidden,conv_state,weight,bias=None,activation=None):
    """Match Qwen's history convolution while leaving the committed state intact."""
    history=torch.cat((conv_state,hidden),dim=-1)
    module.accepted_conv_history=history
    output=F.conv1d(history.to(weight.dtype),weight.unsqueeze(1),bias,groups=hidden.shape[1])
    return F.silu(output[:,:,-hidden.shape[-1]:]).to(hidden.dtype)


class _CommittedStates(list):
    def __setitem__(self, index, value):
        # Qwen publishes the last trial state through the cache. Online commit
        # instead copies the accepted slot to the stable graph input buffer.
        if self[index].shape != value.shape or self[index].dtype != value.dtype:
            raise RuntimeError('Unexpected shape or dtype for trial recurrent state')


class Fixed8Cache:
    has_previous_state = True

    def __init__(self, example, capacity=8192, groups=None, native_state_layout=False):
        if hasattr(example, 'layers') or not example.transformer_layers:
            raise ValueError('Graph verifier requires the legacy hybrid cache layout')
        self.transformer_layers = tuple(example.transformer_layers)
        import os
        capacity = int(os.environ.get("ENGRAM_EVAL_CONTEXT",capacity))
        self.capacity = capacity
        self.length = 0
        self.groups = {} if groups is None else groups
        self.keys = [None] * len(example.key_cache)
        self.values = [None] * len(example.value_cache)
        for i in self.transformer_layers:
            key, value = example.key_cache[i], example.value_cache[i]
            group = self.groups.get(i,1)
            self.keys[i] = key.new_zeros((key.shape[0],key.shape[1]*group,capacity,key.shape[-1]))
            self.values[i] = value.new_zeros((value.shape[0],value.shape[1]*group,capacity,value.shape[-1]))
        self.conv_states = [None if x is None else torch.zeros_like(x) for x in example.conv_states]
        self.conv_bank = None
        if native_state_layout:
            # Expose Qwen's logical layout while keeping the native GDN layout contiguous.
            self.recurrent_states = _CommittedStates(
                None if state is None else state.new_zeros(state.transpose(-1,-2).shape).transpose(-1,-2)
                for state in example.recurrent_states)
            conv_layers = [i for i, state in enumerate(self.conv_states) if state is not None]
            if conv_layers:
                sample = self.conv_states[conv_layers[0]]
                if all(self.conv_states[i].shape == sample.shape and self.conv_states[i].dtype == sample.dtype
                       and self.conv_states[i].device == sample.device for i in conv_layers):
                    self.conv_bank = sample.new_zeros((len(conv_layers), *sample.shape))
                    for row, i in enumerate(conv_layers):
                        self.conv_states[i] = self.conv_bank[row]
        else:
            self.recurrent_states = _CommittedStates(None if x is None else torch.zeros_like(x)
                                                     for x in example.recurrent_states)
        device = self.keys[self.transformer_layers[0]].device
        self.positions = torch.arange(8, dtype=torch.long, device=device)

    def reset(self, cache):
        self.length = cache.get_seq_length()
        if not 1 <= self.length <= self.capacity:
            raise ValueError('Prefill exceeds the static cache capacity')
        for i in self.transformer_layers:
            key, value = self.keys[i], self.values[i]
            key[..., :self.length, :].copy_(self._expand_heads(cache.key_cache[i],i))
            value[..., :self.length, :].copy_(self._expand_heads(cache.value_cache[i],i))
            key[..., self.length:, :].zero_()
            value[..., self.length:, :].zero_()
        for d, s in zip(self.conv_states, cache.conv_states, strict=True):
            if d is not None:
                d.copy_(s)
        for d, s in zip(self.recurrent_states, cache.recurrent_states, strict=True):
            if d is not None:
                d.copy_(s)

    def get_seq_length(self):
        return self.length

    def _expand_heads(self, tensor, index):
        group = self.groups.get(index,1)
        return tensor if group==1 else tensor.repeat_interleave(group,dim=1)

    def update(self, key, value, layer_idx, cache_kwargs=None):
        self.keys[layer_idx].index_copy_(2,self.positions,self._expand_heads(key,layer_idx))
        self.values[layer_idx].index_copy_(2,self.positions,self._expand_heads(value,layer_idx))
        return self.keys[layer_idx], self.values[layer_idx]


class Fixed8GraphVerifier:
    """Keep the reference prefill, output head, and accepted-prefix semantics."""

    trial_width = 8

    def __init__(self, reference, *, capture_commit=False, expand_kv=False, native_state_layout=False,
                 functional_conv=False):
        if reference.device.type != 'npu':
            raise ValueError('Fixed8 target graph requires an NPU verifier')
        self.reference = reference
        self.stop = reference.stop
        self.proposer = reference.proposer
        self.device = reference.device
        self.tap_layers = reference.tap_layers
        self.protocol = reference.protocol + ';fixed8_target_graph_v1'
        self.capture_commit = capture_commit
        self.expand_kv = expand_kv
        self.native_state_layout = native_state_layout
        self.preserves_conv_state = functional_conv
        if capture_commit:
            self.protocol += ';gdn_commit_graph_v1'
        if expand_kv:
            self.protocol += ';preexpanded_kv_heads_v1'
        if native_state_layout:
            self.protocol += ';native_gdn_state_layout_v1'
        if functional_conv:
            self.protocol += ';functional_trial_convolution_v1'
        self.graph = None
        self.commit_graph = None
        self.commit_hook = None
        self.cache = None

    def close(self):
        with torch.npu.device(self.device):
            torch.npu.synchronize(self.device)
            if self.commit_graph is not None:
                self.commit_graph.reset()
                self.commit_graph = None
            if self.graph is not None:
                self.graph.reset()
                self.graph = None

    def _backbone(self):
        positions = self.trial_positions
        causal = self.key_positions[None, :] <= positions[:, None]
        return self._run_backbone(positions,causal)

    def _run_backbone(self,rope_positions,causal):
        model = self.reference.model
        hidden = model.embed_tokens(self.tokens)
        rope_ids = rope_positions.view(1, 1, self.trial_width).expand(3, 1, -1)
        position_embeddings = model.rotary_emb(hidden, rope_ids)
        mask = torch.full((1, 1, len(causal), self.cache.capacity), torch.finfo(hidden.dtype).min,
                          device=hidden.device, dtype=hidden.dtype).masked_fill(causal[None, None], 0)
        for layer in model.layers:
            hidden = layer(hidden, position_embeddings=position_embeddings,
                           attention_mask=None if layer.layer_type=='linear_attention' else mask,
                           position_ids=rope_ids, past_key_values=self.cache, use_cache=True,
                           cache_position=self.trial_positions)
        return model.norm(hidden)[0], torch.cat([self.reference.taps[i] for i in self.reference.tap_layers], dim=-1)[0]

    def _capture(self, example, existing_cache=None):
        groups = ({i:self.reference.model.layers[i].self_attn.num_key_value_groups
                   for i in example.transformer_layers} if self.expand_kv else None)
        self.cache = (Fixed8Cache(example,groups=groups,native_state_layout=self.native_state_layout)
                      if existing_cache is None else existing_cache)
        self.tokens = torch.zeros((1, self.trial_width), dtype=torch.long, device=self.device)
        self.key_positions = torch.arange(self.cache.capacity, device=self.device)
        self.offsets = torch.arange(self.trial_width, device=self.device)
        self.trial_positions = self.offsets.clone()
        positions = self.cache.positions
        self.cache.positions = self.trial_positions
        convolutions=[]
        try:
            if self.preserves_conv_state:
                for module in self.reference.linear_modules:
                    convolutions.append((module,module.causal_conv1d_update))
                    module.causal_conv1d_update=partial(functional_trial_conv1d,module)
            self._capture_trial()
        finally:
            for module,convolution in convolutions:
                module.causal_conv1d_update=convolution
            self.cache.positions = positions

    def _capture_trial(self):
        self._prepare_trial()
        stream = torch.npu.Stream(device=self.device)
        stream.wait_stream(torch.npu.current_stream(self.device))
        with torch.npu.stream(stream):
            for _ in range(2):
                self._backbone()
        stream.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph,stream=stream):
            self.output = self._backbone()
        self._remember_trial()
        torch.npu.current_stream(self.device).wait_stream(stream)
        if self.capture_commit:
            self.commit_slot = torch.zeros(1, dtype=torch.long, device=self.device)
            self.conv_offsets = {state.shape[-1]: torch.arange(1, state.shape[-1]+1, device=self.device)
                                 for state in self.cache.conv_states if state is not None}
            stream = torch.npu.Stream(device=self.device)
            stream.wait_stream(torch.npu.current_stream(self.device))
            with torch.npu.stream(stream):
                self._write_trial_commit()
            stream.synchronize()
            self.commit_graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.commit_graph, stream=stream):
                self._write_trial_commit()
            torch.npu.current_stream(self.device).wait_stream(stream)

    def _prepare_trial(self):
        pass

    def _remember_trial(self):
        self.gdn_trials = [(m.layer_idx, m.accepted_state_slots, m.accepted_conv_history)
                           for m in self.reference.linear_modules]

    def _write_trial_commit(self):
        self._write_committed_states()
        if self.commit_hook is not None:
            self.commit_hook(self.trial_positions[:8])

    def _write_committed_states(self):
        for layer, state, history in self.gdn_trials:
            recurrent = self.cache.recurrent_states[layer]
            convolution = self.cache.conv_states[layer]
            accepted = state.index_select(0, self.commit_slot)[0]
            recurrent.copy_(accepted.transpose(-1, -2)[None])
            window = self.conv_offsets[convolution.shape[-1]] + self.commit_slot
            convolution.copy_(history.index_select(-1, window))

    @torch.inference_mode()
    def prefill(self, tokens):
        verdict, hidden, cache = self.reference.prefill(tokens)
        with torch.npu.device(self.device):
            if self.graph is None:
                self._capture(cache)
            self.cache.reset(cache)
        return verdict, hidden, self.cache

    @torch.inference_mode()
    def verify(self, tokens, cache):
        actual = len(tokens)
        if cache is not self.cache or not 1 <= actual <= 8 or cache.length+8 > cache.capacity:
            raise ValueError('Expected the active fixed8 graph cache and a valid proposal')
        padded = [*tokens, *([min(self.stop)]*(8-actual))]
        hidden=self._replay_with_proposal(torch.tensor([padded],dtype=torch.long),cache)
        return self.last_verdict_device.cpu().tolist()[:actual], hidden[:actual], cache

    def _replay_with_proposal(self,tokens,cache):
        self._launch_proposal(tokens,cache)
        return self._finish_proposal()

    def _launch_proposal(self,tokens,cache):
        self._sampling_anchor=cache.length
        with torch.npu.device(self.device):
            if tokens is not self.tokens:
                self.tokens.copy_(tokens,non_blocking=tokens.device.type=='npu')
            self.trial_positions.copy_(self.offsets+cache.length)
            self.graph.replay()

    def _finish_proposal(self):
        final, hidden = self.output
        local_hidden = hidden.to(self.proposer.device)
        logits = F.linear(final.to(self.proposer.device), self.proposer.head).float()
        from . import eval_target_sampling as sampling
        depths=getattr(self,'depths',None)
        if depths is None:
            depths=torch.arange(logits.shape[0],device=logits.device)
        else:
            depths=depths.to(logits.device)
        indices=(depths+self._sampling_anchor+1-sampling.prompt_length).clamp_min(0)
        self.last_verdict_device = sampling.sample(logits,indices)
        return local_hidden

    @torch.inference_mode()
    def verify_device_proposal(self,anchor,selected,cache):
        if (cache is not self.cache or selected.ndim!=1 or not 1<=len(selected)<=7
                or selected.device!=torch.device(self.proposer.device) or cache.length+8>cache.capacity):
            raise ValueError('Expected a device draft path of length 1 through 7')
        if not hasattr(self,'proposal_stop'):
            self.proposal_stop=torch.tensor(sorted(self.stop),device=selected.device,dtype=torch.long)
        selected=selected.to(torch.long)
        padded=pad_device_proposal(anchor,selected,self.proposal_stop,min(self.stop))
        hidden=self._replay_with_proposal(padded[None],cache)
        # Both short results are on the draft device, so decode needs one host read.
        packed=torch.cat((selected,self.last_verdict_device)).cpu().tolist()
        path=packed[:len(selected)]
        length=next((i+1 for i,token in enumerate(path) if token in self.stop),len(path))
        actual=length+1
        return path,packed[len(selected):len(selected)+actual],hidden[:actual],cache

    @torch.inference_mode()
    def commit(self, cache, anchor, count):
        if cache is not self.cache or anchor != cache.length or not 1 <= count <= 8:
            raise ValueError('Fixed8 graph commit must match the current anchor and accepted prefix')
        if self.capture_commit:
            with torch.npu.device(self.device):
                self.commit_slot.fill_(count-1)
                self.commit_graph.replay()
            cache.length += count
            return cache
        for layer, state, history in self.gdn_trials:
            recurrent = cache.recurrent_states[layer]
            convolution = cache.conv_states[layer]
            recurrent.copy_(state[count-1].transpose(-1, -2)[None])
            convolution.copy_(history[:, :, count:count+convolution.shape[-1]])
        cache.length += count
        return cache
