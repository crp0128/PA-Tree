"""One fixed8 model forward for an anchor and its speculative tree."""

from copy import copy
from functools import partial

import torch
from torch.nn import functional as F

from . import qwen35
from .qwen35_graph import Fixed8GraphVerifier
from ..tree_candidates import fixed8_tree, ragged_recurrent_fields, verified_tree_choice, verify_fixed8_leaves


def compact_tree_kv(bank,positions,route,valid):
    source=positions.index_select(0,route)
    positions=positions[:len(route)]
    chosen=bank.index_select(2,source)
    current=bank.index_select(2,positions)
    bank.index_copy_(2,positions,torch.where(valid[None,None,:,None].bool(),chosen,current))


class Fixed8TreeVerifier(Fixed8GraphVerifier):
    max_leaves=7
    ragged_gdn=False

    def __init__(self,reference,*,expand_kv=False,linear_fast_path=True,native_state_layout=False,
                 strided_windows=False,functional_chain_conv=False,ragged_gdn=False):
        super().__init__(reference,capture_commit=True,expand_kv=expand_kv,native_state_layout=native_state_layout)
        self.protocol+=';fixed8_tree_graph_v1'
        self.strided_windows=strided_windows
        if strided_windows:self.protocol+=';strided_tree_convolution_v1'
        self.ragged_gdn=ragged_gdn
        if ragged_gdn:
            self.protocol+=';ragged_tree_gdn_v1'
        self.pending=None
        self.chain=(Fixed8GraphVerifier(reference,capture_commit=True,expand_kv=expand_kv,native_state_layout=native_state_layout,
                                        functional_conv=functional_chain_conv)
                    if linear_fast_path else None)

    @torch.inference_mode()
    def prefill(self,tokens):
        self.pending=None
        verdict,hidden,example=self.reference.prefill(tokens)
        with torch.npu.device(self.device):
            if self.graph is None:
                self._capture(example)
                if self.chain is not None:self.chain._capture(example,existing_cache=self.cache)
            self.cache.reset(example)
        return verdict,hidden,self.cache

    def close(self):
        if self.chain is not None:self.chain.close()
        super().close()

    def _capture(self,example,existing_cache=None):
        originals=[]
        try:
            for module in self.reference.linear_modules:
                originals.append((module,module.causal_conv1d_update,module.recurrent_gated_delta_rule))
                module.causal_conv1d_update=partial(self._convolution,module)
                module.recurrent_gated_delta_rule=partial(self._recurrent,module)
            super()._capture(example,existing_cache=existing_cache)
        finally:
            for module,conv,recurrent in originals:
                module.causal_conv1d_update=conv
                module.recurrent_gated_delta_rule=recurrent

    def _prepare_trial(self):
        def longs(size):return torch.zeros(size,dtype=torch.long,device=self.device)
        width=self.trial_width
        self.conv_shapes={}
        for m in self.reference.linear_modules:
            cache_width=self.cache.conv_states[m.layer_idx].shape[-1]
            self.conv_shapes[m.layer_idx]=(cache_width,m.conv1d.weight.shape[-1])
        shapes=sorted(set(self.conv_shapes.values()))
        widths=sorted({width for width,_ in shapes})
        sizes=(width,width,width,width**2,8*self.max_leaves,width,*(width*k for _,k in shapes),*(width*w for w in widths))
        if self.ragged_gdn:
            slots=8*self.max_leaves
            sizes+=(slots,width,slots,self.max_leaves,1)
        self.layout_payload=longs(sum(sizes))
        tokens,self.depths,self.parents,ancestry,self.leaves,self.output_slots,*windows=self.layout_payload.split(sizes)
        if self.ragged_gdn:
            self.gdn_nodes,self.gdn_output,self.gdn_state_ids,self.gdn_lengths,self.gdn_terminal=windows[-5:]
            windows=windows[:-5]
            self.gdn_state_ids.copy_(torch.arange(8*self.max_leaves,device=self.device))
            self.gdn_lengths.fill_(8)
            self.gdn_terminal.fill_(8*self.max_leaves-1)
        self.tokens=tokens.view(1,width)
        self.ancestry=ancestry.view(width,width)
        self.ancestry.copy_(torch.eye(width,dtype=torch.long,device=self.device))
        self.conv_indices={shape:entry.view(width,shape[1]) for shape,entry in zip(shapes,windows[:len(shapes)],strict=True)}
        self.conv_commit_indices={w:entry.view(width,w) for w,entry in zip(widths,windows[len(shapes):],strict=True)}
        self.commit_payload=longs(18)
        self.route,self.valid,self.winner,self.bonus=self.commit_payload.split((8,8,1,1))
        self.packed_lengths=torch.full((self.max_leaves,),8,dtype=torch.int32,device=self.device)
        self.packed_indices=torch.arange(8*self.max_leaves,dtype=torch.int32,device=self.device)
        self.packed_initial=torch.ones_like(self.packed_lengths)

    def _convolution(self,module,hidden,conv_state,weight,bias=None,activation=None):
        if activation not in (None,'silu','swish'):
            raise ValueError('Unsupported tree convolution activation')
        history=torch.cat((conv_state,hidden),-1)
        module.tree_conv_history=history
        indices=self.conv_indices[self.conv_shapes[module.layer_idx]]
        windows=history.index_select(-1,indices.flatten())
        if self.strided_windows:
            values=F.conv1d(windows.to(weight.dtype),weight.unsqueeze(1),bias,
                            stride=indices.shape[1],groups=hidden.shape[1])
            return F.silu(values) if activation is not None else values
        windows=windows.reshape(hidden.shape[1],self.trial_width,-1)
        values=F.conv1d(windows.transpose(0,1).contiguous().to(weight.dtype),weight.unsqueeze(1),
                        bias,groups=hidden.shape[1])
        if activation is not None:values=F.silu(values)
        return values.squeeze(-1).transpose(0,1)[None].contiguous()

    def _recurrent(self,module,query,key,value,g,beta,initial_state,output_final_state,
                   use_qk_l2norm_in_kernel=False):
        import torch_npu
        if not hasattr(self, "_reported_gdn_shapes"):
            print("GDN_SHAPES", [(tuple(t.shape), str(t.dtype), tuple(t.stride())) for t in (query,key,value,g,beta)], flush=True)
            self._reported_gdn_shapes=True
        _,_,heads,dim=query.shape
        width=value.shape[-1]
        if use_qk_l2norm_in_kernel:query,key=qwen35._QWEN.l2norm(query),qwen35._QWEN.l2norm(key)
        if not hasattr(module,'state_pool'):module.state_pool={}
        state=module.state_pool.get(self.max_leaves)
        shape=(self.max_leaves*8,heads,width,dim)
        if state is None or state.shape!=shape:
            state=torch.empty(shape,dtype=torch.float32,device=query.device)
            module.state_pool[self.max_leaves]=state
        module.tree_state_slots=state
        state.reshape(self.max_leaves,8,heads,width,dim)[:,0].copy_(initial_state.transpose(-1,-2))
        input_slots=self.gdn_nodes if self.ragged_gdn else self.leaves
        from engram_lab.backends.ascend_gdn_gather import fused_gdn_gather
        q,k,v,decay,rate=fused_gdn_gather(query,key,value,g,beta,input_slots)
        out=torch_npu.npu_recurrent_gated_delta_rule(q,k,v,state,beta=rate,g=decay,scale=dim**-.5,
                actual_seq_lengths=self.packed_lengths,ssm_state_indices=self.packed_indices,
                num_accepted_tokens=self.packed_initial)
        terminal=None
        if output_final_state:
            last=state.index_select(0,self.gdn_terminal)[0] if self.ragged_gdn else state[-1]
            terminal=last.transpose(-1,-2)[None]
        output_slots=self.gdn_output if self.ragged_gdn else self.output_slots
        return out.index_select(0,output_slots)[None],terminal

    def _run_backbone(self,rope_positions,causal):
        if self.ragged_gdn:
            self.packed_lengths=self.gdn_lengths.int()
            self.packed_indices=self.gdn_state_ids.int()
        return super()._run_backbone(rope_positions,causal)

    def _backbone(self):
        anchor=self.trial_positions[0]
        causal=(self.key_positions[None,:]<anchor).expand(self.trial_width,-1).clone()
        causal.index_copy_(1,self.trial_positions,self.ancestry.bool())
        return self._run_backbone(anchor+self.depths,causal)

    def _remember_trial(self):
        self.gdn_trials=[(m.layer_idx,m.tree_state_slots,m.tree_conv_history) for m in self.reference.linear_modules]

    def _write_committed_states(self):
        terminal=self.output_slots.index_select(0,self.winner)
        for i,state,history in self.gdn_trials:
            recurrent=self.cache.recurrent_states[i]
            convolution=self.cache.conv_states[i]
            recurrent.copy_(state.index_select(0,terminal).transpose(-1,-2))
            window=self.conv_commit_indices[convolution.shape[-1]].index_select(0,self.winner).flatten()
            convolution.copy_(history.index_select(-1,window))
        for i in self.cache.transformer_layers:
            for bank in (self.cache.keys[i],self.cache.values[i]):
                compact_tree_kv(bank,self.trial_positions,self.route,self.valid)

    @torch.inference_mode()
    def verify_tree(self,anchor,paths,cache):
        if cache is not self.cache or cache.length+self.trial_width>cache.capacity:
            raise ValueError('Expected the active tree cache and enough trial slots')
        if self.chain is not None and len(paths)==1:
            path=paths[0]
            verdict,hidden,_=self.chain.verify([anchor,*path],cache)
            _,accepted,bonus=verified_tree_choice(paths,[verdict])
            self.pending=(cache.length,tuple(range(accepted+1)),True)
            return tuple(path[:accepted]),bonus,hidden[:accepted+1]
        layout=fixed8_tree(anchor,paths,min(self.stop),self.trial_width)
        leaves,output=layout.recurrent_leaves()
        padded_leaves=leaves+(leaves[0],)*(self.max_leaves-len(leaves))
        fields=[*layout.tokens,*layout.depths,*layout.parents,*(v for row in layout.ancestors() for v in row),
                *(i for row in padded_leaves for i in row),*(max(i,0) for i in output)]
        for width,kernel in self.conv_indices:
            fields.extend(i for row in layout.convolution_windows(width,kernel) for i in row)
        for width in self.conv_commit_indices:
            fields.extend(i for row in layout.convolution_windows(width,width) for i in row)
        if self.ragged_gdn:
            nodes,slots,state_ids,lengths,terminal=ragged_recurrent_fields(leaves,output,self.max_leaves)
            fields.extend((*nodes,*slots,*state_ids,*lengths,terminal))
        with torch.npu.device(self.device):
            self.layout_payload.copy_(torch.tensor(fields,dtype=torch.long))
        hidden=self._replay_with_proposal(self.tokens,cache)
        if getattr(Fixed8TreeVerifier,'device_follow_mode',False):
            from engram_lab.backends.ascend_tree_follow import tree_follow
            draft_layout=torch.tensor((*layout.tokens,*layout.parents),device=hidden.device,dtype=torch.long)
            draft_commit=torch.empty(18,device=hidden.device,dtype=torch.long)
            width=len(layout.tokens)
            tree_follow(draft_layout[:width],draft_layout[width:],self.last_verdict_device,draft_commit)
            self.commit_payload.copy_(draft_commit)
            payload=draft_commit.cpu().tolist()
            length=sum(payload[8:16])
            slots=payload[:length]
            bonus=payload[17]
        else:
            verdicts=self.last_verdict_device.cpu().tolist()
            slots,bonus=layout.follow(verdicts)
        self.pending=(cache.length,tuple(slots),False)
        active=hidden.index_select(0,torch.tensor(slots,device=hidden.device))
        return tuple(layout.tokens[i] for i in slots[1:]),bonus,active

    @torch.inference_mode()
    def commit_tree(self,cache):
        if cache is not self.cache or self.pending is None or self.pending[0]!=cache.length:
            raise ValueError('A tree commit requires a current verified route')
        anchor,slots,linear=self.pending
        if linear:
            self.chain.commit(cache,anchor,len(slots))
            self.pending=None
            return cache
        with torch.npu.device(self.device):
            if not getattr(Fixed8TreeVerifier,'device_follow_mode',False):
                padding=8-len(slots)
                payload=(*slots,*(0,)*padding,*(1,)*len(slots),*(0,)*padding,slots[-1])
                self.commit_payload[:17].copy_(torch.tensor(payload,dtype=torch.long))
            self.commit_graph.replay()
        cache.length+=len(slots)
        self.pending=None
        return cache


class AlignedAttentionTreeVerifier(Fixed8TreeVerifier):
    """Share the backbone and give each attention leaf the stock KV order."""

    max_leaves=3
    replica_bank=None

    def __init__(self,reference,*,native_state_layout=False,trial_width=8,replica_commit_graph=False,
                 strided_windows=False,parallel_leaves=3,functional_chain_conv=False,banked_replica_kv=False,
                 ragged_gdn=False,compact_attention=False):
        super().__init__(reference,expand_kv=True,native_state_layout=native_state_layout,
                         strided_windows=strided_windows,functional_chain_conv=functional_chain_conv,
                         ragged_gdn=ragged_gdn)
        if trial_width not in (8,16) or parallel_leaves not in (2,3,4):
            raise ValueError('Expected eight or sixteen physical slots and two to four parallel leaves')
        self.trial_width=trial_width
        self.max_leaves=parallel_leaves
        self.protocol+=f';leaf_aligned_attention_v1;physical_slots={trial_width};parallel_leaves={parallel_leaves}'
        if functional_chain_conv:self.protocol+=';functional_chain_convolution_v1'
        self.replica_commit_graph=replica_commit_graph
        if compact_attention and replica_commit_graph:
            raise ValueError('Compact attention needs lazy replica-prefix synchronization')
        self.banked_replica_kv=banked_replica_kv or compact_attention
        if self.banked_replica_kv:
            self.protocol+=';banked_replica_kv_v1'
        self._active_compact=None
        self._compact_verifiers={}
        if compact_attention:
            self.protocol+=';compact_attention_kv_512_2048'
            self._compact_verifiers={
                span:_CompactAttentionTreeVerifier(self,span)
                for span in (512,2048)
            }
        if replica_commit_graph:
            self.commit_hook=self._sync_replica_slots
            self.chain.commit_hook=self._sync_replica_slots
            self.protocol+=';resident_replica_commit_v1'

    def prefill(self,tokens):
        verdict,hidden,cache=super().prefill(tokens)
        self.replica_length=0
        self._active_compact=None
        for child in self._compact_verifiers.values():
            child.replica_length=0
            child.pending=None
        if self.replica_commit_graph:
            self._sync_replica_prefix(cache.length)
            self.replica_length=cache.length
        return verdict,hidden,cache

    def close(self):
        for child in self._compact_verifiers.values():
            Fixed8GraphVerifier.close(child)
        self._active_compact=None
        super().close()

    def _capture(self,example,existing_cache=None):
        original=qwen35._QWEN.eager_attention_forward
        qwen35._QWEN.eager_attention_forward=self._aligned_attention
        try:
            super()._capture(example,existing_cache=existing_cache)
        finally:
            qwen35._QWEN.eager_attention_forward=original
        for child in self._compact_verifiers.values():
            child._capture(example,existing_cache=self.cache)

    def _prepare_trial(self):
        super()._prepare_trial()
        self.replicas={}
        self.attention_modules={}
        layers=self.cache.transformer_layers
        if self.banked_replica_kv:
            self._prepare_banked_kv(layers)
        for offset,index in enumerate(layers):
            if self.replica_bank is None:
                banks=(self.cache.keys[index],self.cache.values[index])
                self.replicas[index]=tuple(bank.expand(self.max_leaves,*bank.shape[1:]).contiguous() for bank in banks)
            else:
                self.replicas[index]=(self.replica_bank[offset,0],self.replica_bank[offset,1])
            module=copy(self.reference.model.layers[index].self_attn)
            module.num_key_value_groups=1
            self.attention_modules[index]=module

    def _prepare_banked_kv(self,layers):
        sample=self.cache.keys[layers[0]]
        for index in layers:
            for bank in (self.cache.keys[index],self.cache.values[index]):
                if bank.shape!=sample.shape or bank.dtype!=sample.dtype or bank.device!=sample.device:
                    raise ValueError('Banked replicas require matching target KV shapes, dtypes and devices')
        self.prefix_bank=sample.new_zeros((len(layers),2,*sample.shape))
        for offset,index in enumerate(layers):
            self.cache.keys[index]=self.prefix_bank[offset,0]
            self.cache.values[index]=self.prefix_bank[offset,1]
        self.replica_bank=sample.new_zeros((len(layers),2,self.max_leaves,*sample.shape[1:]))

    def _pack_attention_rows(self,tensor,indices):
        _,heads,_,width=tensor.shape
        return tensor.index_select(2,indices).reshape(heads,self.max_leaves,8,width).transpose(0,1).contiguous()

    def _aligned_attention(self,module,query,key,value,mask,*args,**kwargs):
        indices=self.attention_indices
        keys,values=self.replicas[module.layer_idx]
        logical=self.trial_positions[:8]
        keys.index_copy_(2,logical,self._pack_attention_rows(key,indices))
        values.index_copy_(2,logical,self._pack_attention_rows(value,indices))
        query=self._pack_attention_rows(query,self.leaves)
        output,_=qwen35._ORIGINAL_EAGER(self.attention_modules[module.layer_idx],query,keys,values,mask,*args,**kwargs)
        return output.flatten(0,1).index_select(0,self.output_slots)[None],None

    def _backbone(self):
        anchor=self.trial_positions[0]
        causal=self.key_positions[None,:]<=self.trial_positions[:8,None]
        self.attention_indices=self.trial_positions.index_select(0,self.leaves)
        return self._run_backbone(anchor+self.depths,causal)

    def _sync_replica_prefix(self,end):
        start=self.replica_length
        if self.replica_bank is not None:
            if start<end:
                self.replica_bank[...,start:end,:].copy_(self.prefix_bank[...,start:end,:])
            return
        for index,(keys,values) in self.replicas.items():
            keys[:,:,start:end].copy_(self.cache.keys[index][:,:,start:end])
            values[:,:,start:end].copy_(self.cache.values[index][:,:,start:end])

    def _sync_replica_slots(self,positions):
        if self.replica_bank is not None:
            patch=self.prefix_bank.index_select(-2,positions)
            self.replica_bank.index_copy_(-2,positions,patch.expand(-1,-1,self.max_leaves,-1,-1,-1))
            return
        for index,(keys,values) in self.replicas.items():
            patch_key=self.cache.keys[index].index_select(2,positions)
            patch_value=self.cache.values[index].index_select(2,positions)
            keys.index_copy_(2,positions,patch_key.expand(self.max_leaves,-1,-1,-1))
            values.index_copy_(2,positions,patch_value.expand(self.max_leaves,-1,-1,-1))

    @torch.inference_mode()
    def verify_tree(self,anchor,paths,cache,*,parallel=True):
        if cache is not self.cache or cache.length+8>cache.capacity:
            raise ValueError('Expected the active tree cache and enough slots for one leaf')
        self._active_compact=None
        if cache.length+self.trial_width>cache.capacity or (not parallel and len(paths)>1):
            return self._verify_serial(anchor,paths,cache)
        if parallel and len(paths)>1:
            if len(paths)==2 and getattr(self,'pair',False):
                for span in (512,1024,2048):
                    if cache.length+8<=span:
                        child=self._compact_verifiers[10000+span]
                        result=child.verify_tree(anchor,paths,cache)
                        self.pending=child.pending
                        self._active_compact=child
                        self.pair_calls+=1
                        return result
            for span,child in self._compact_verifiers.items():
                if span>10000 or (span==4096 and not getattr(self,'span4',False)):continue
                if span==4096 and cache.length+8<=span:self.span_calls+=1
                if cache.length+8<=span:
                    result=child.verify_tree(anchor,paths,cache)
                    self.pending=child.pending
                    self._active_compact=child
                    return result
        if len(paths)>1 and not self.replica_commit_graph:
            self._sync_replica_prefix(cache.length)
            self.replica_length=cache.length
        trial=super().verify_tree(anchor,paths[:self.max_leaves],cache)
        prefix=trial[0]+(trial[1],)
        remaining=[path for path in paths[self.max_leaves:] if tuple(path[:len(prefix)])==prefix]
        if not remaining:
            return trial
        continuation=self._verify_serial(anchor,remaining,cache)
        if continuation[0][:len(prefix)]!=prefix:
            raise RuntimeError('The overflow branch disagreed with the already verified prefix')
        return continuation

    def commit_tree(self,cache):
        child=self._active_compact
        if child is None:
            return super().commit_tree(cache)
        result=child.commit_tree(cache)
        self.pending=None
        self._active_compact=None
        return result

    def _verify_serial(self,anchor,paths,cache):
        path,accepted,bonus,hidden,_=verify_fixed8_leaves(self.chain,anchor,paths,cache,adaptive=True)
        self.pending=(cache.length,tuple(range(accepted+1)),True)
        return tuple(path[:accepted]),bonus,hidden[:accepted+1]


class _CompactAttentionTreeVerifier(AlignedAttentionTreeVerifier):
    def __init__(self,owner,span):
        super().__init__(owner.reference,native_state_layout=owner.native_state_layout,
                         trial_width=owner.trial_width,strided_windows=owner.strided_windows,
                         parallel_leaves=owner.max_leaves,ragged_gdn=owner.ragged_gdn)
        self.chain=owner.chain
        self.owner=owner
        self.span=span

    def _prepare_trial(self):
        Fixed8TreeVerifier._prepare_trial(self)
        self.prefix_bank=self.owner.prefix_bank
        full=self.owner.replica_bank
        self.replica_bank=full.new_zeros((*full.shape[:2],self.max_leaves,*full.shape[3:-2],self.span,full.shape[-1]))
        self.attention_modules=self.owner.attention_modules
        self.replicas={layer:(self.replica_bank[i,0],self.replica_bank[i,1])
                       for i,layer in enumerate(self.cache.transformer_layers)}
        self.padded_scores=None

    def _aligned_attention(self,module,query,key,value,mask,*args,**kwargs):
        indices=self.attention_indices
        keys,values=self.replicas[module.layer_idx]
        logical=self.trial_positions[:8]
        keys.index_copy_(2,logical,self._pack_attention_rows(key,indices))
        values.index_copy_(2,logical,self._pack_attention_rows(value,indices))
        query=self._pack_attention_rows(query,self.leaves)
        scores=(query @ keys.transpose(-2,-1))*module.scaling+mask[...,:self.span]
        if self.padded_scores is None:
            self.padded_scores=scores.new_full((*scores.shape[:-1],self.cache.capacity),
                                               torch.finfo(scores.dtype).min)
        # Keep the stock softmax shape and reduction order, including masked columns.
        self.padded_scores[...,:self.span].copy_(scores)
        weights=self.padded_scores.softmax(-1,dtype=torch.float32)[...,:self.span].to(query.dtype).contiguous()
        output=(weights @ values).transpose(1,2)
        return output.flatten(0,1).index_select(0,self.output_slots)[None],None
