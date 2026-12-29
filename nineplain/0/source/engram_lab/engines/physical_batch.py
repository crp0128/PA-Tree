"""Experimental physical fixed8 requests; never substituted for validated B1.

GDN slots use per-sequence lengths (not cumulative offsets), as confirmed on
950DT for B2/B8 versus separate B1 calls with every FP32 rollback slot exact.
Full-model engineering and isolation gates are still required by the caller.
"""
import functools
import hashlib
import time
import torch
from torch.nn import functional as F
from . import qwen35


class BatchCache:
    is_compileable=False

    def __init__(self,caches,span=8192):
        first=caches[0]
        if hasattr(first,'layers'):raise ValueError('Physical adapter requires audited legacy Qwen cache')
        self.lengths=[c.get_seq_length() for c in caches]
        self.shared_prefix=all(cache is first for cache in caches)
        if not self.lengths or min(self.lengths)<1 or max(self.lengths)+8>span:
            raise ValueError('Invalid fixed8 physical context lengths')
        self.span=span;self.transformer_layers=first.transformer_layers
        self.last_linear_layer=first.last_linear_layer
        self.key_cache=[];self.value_cache=[];self.conv_states=[];self.recurrent_states=[]
        for i in range(len(first)):
            for name in ('key_cache','value_cache'):
                value=getattr(first,name)[i]
                if value is None:result=None
                else:
                    result=value.new_zeros((len(caches),value.shape[1],span,value.shape[-1]))
                    for row,cache in enumerate(caches):result[row,:,:self.lengths[row]].copy_(getattr(cache,name)[i][0])
                getattr(self,name).append(result)
            for name in ('conv_states','recurrent_states'):
                values=[getattr(c,name)[i] for c in caches]
                getattr(self,name).append(None if values[0] is None else torch.cat(values,0))
        self.positions=None

    def get_seq_length(self,layer_idx=0):return max(self.lengths)

    def get_mask_sizes(self,cache_position,layer_idx=0):return self.span,0

    @property
    def has_previous_state(self):return self.conv_states[self.last_linear_layer] is not None

    def update(self,key_states,value_states,layer_idx,cache_kwargs=None):
        if self.positions is None or key_states.shape[0]!=len(self.lengths) or key_states.shape[2]!=8:
            raise ValueError('Physical KV update requires one fixed8 row per request')
        for bank,value in ((self.key_cache,key_states),(self.value_cache,value_states)):
            index=self.positions[:,None,:,None].expand(-1,value.shape[1],-1,value.shape[-1])
            bank[layer_idx].scatter_(2,index,value)
        return self.key_cache[layer_idx],self.value_cache[layer_idx]


def recurrent(module,query,key,value,g,beta,initial_state,output_final_state,use_qk_l2norm_in_kernel=False):
    if not getattr(module,'engram_physical_batch',False):
        return qwen35.recurrent(module,query,key,value,g,beta,initial_state,output_final_state,use_qk_l2norm_in_kernel)
    import torch_npu
    batch,t,heads,dim=query.shape;v=value.shape[-1]
    if t!=8 or initial_state is None or initial_state.dtype!=torch.float32:
        raise ValueError('Physical recurrent requires fixed8 and FP32 initial states')
    if use_qk_l2norm_in_kernel:query,key=qwen35._QWEN.l2norm(query),qwen35._QWEN.l2norm(key)
    shape=(batch*8,heads,v,dim)
    if not hasattr(module,'batch_slots') or module.batch_slots.shape!=shape:
        module.batch_slots=torch.empty(shape,device=query.device,dtype=torch.float32)
        module.batch_indices=torch.arange(batch*8,device=query.device,dtype=torch.int32)
        module.batch_lengths=torch.full((batch,),8,device=query.device,dtype=torch.int32)
        module.batch_one=torch.ones(batch,device=query.device,dtype=torch.int32)
    module.batch_initial_state=initial_state
    module.batch_slots.reshape(batch,8,heads,v,dim)[:,0].copy_(initial_state.transpose(-1,-2))
    output=torch_npu.npu_recurrent_gated_delta_rule(
        query.reshape(-1,heads,dim).contiguous(),key.reshape(-1,heads,dim).contiguous(),
        value.reshape(-1,heads,v).contiguous(),module.batch_slots,
        beta=beta.reshape(-1,heads).contiguous(),g=g.reshape(-1,heads).contiguous(),scale=dim**-.5,
        actual_seq_lengths=module.batch_lengths,ssm_state_indices=module.batch_indices,
        num_accepted_tokens=module.batch_one)
    terminal=module.batch_slots.reshape(batch,8,heads,v,dim)[:,-1].transpose(-1,-2).contiguous()
    return output.reshape(batch,8,heads,v),terminal if output_final_state else None


class PhysicalVerifier:
    def __init__(self,verifier,audit_logits=False,rotary_batch_chunk=0):
        if rotary_batch_chunk not in (0,1):raise ValueError('Unvalidated rotary batch chunk')
        self.single=verifier;self.device=verifier.device;self.proposer=verifier.proposer
        self.rotary_batch_chunk=rotary_batch_chunk
        self.audit_logits=audit_logits;self.last_logits=None
        self.stop=verifier.stop
        if verifier.protocol!=qwen35.PROTOCOL+';recurrent=npu_native':
            raise ValueError('Physical adapter requires audited native GDN B1 verifier')
        for module in verifier.linear_modules:
            module.recurrent_gated_delta_rule=functools.partial(recurrent,module)
        rotary=verifier.model.rotary_emb
        if not hasattr(rotary,'_engram_original_forward'):
            rotary._engram_original_forward=rotary.forward
            def forward(hidden,positions):
                chunk=getattr(rotary,'_engram_batch_chunk',0)
                if not chunk or hidden.shape[0]<=chunk:return rotary._engram_original_forward(hidden,positions)
                outputs=[]
                for start in range(0,hidden.shape[0],chunk):
                    ids=positions[:,start:start+chunk] if positions.ndim==3 else positions[start:start+chunk]
                    outputs.append(rotary._engram_original_forward(hidden[start:start+chunk],ids))
                return tuple(torch.cat([value[i] for value in outputs],0) for i in (0,1))
            rotary.forward=forward
        self.protocol='experimental-physical-fixed8-kv8192-fp32-gdn-v1'
        if rotary_batch_chunk:self.protocol+=';rotary_batch_chunk=1'

    def pack(self,caches):return BatchCache(caches)

    @torch.inference_mode()
    def verify(self,tokens,cache):
        batch=len(cache.lengths)
        if batch>8 and self.rotary_batch_chunk!=1:
            raise ValueError('Physical batch above8 requires rotary_batch_chunk=1 for audited B1 alignment')
        if len(tokens)!=batch or any(not 1<=len(t)<=8 for t in tokens):
            raise ValueError('Expected independent fixed8 physical requests')
        if max(cache.lengths)+8>cache.span:raise ValueError('Physical context capacity exhausted')
        positions=torch.tensor(cache.lengths,device=self.device)[:,None]+torch.arange(8,device=self.device)[None]
        cache.positions=positions
        allowed=torch.arange(cache.span,device=self.device)[None,None,:]<=positions[:,:,None]
        mask=torch.full((batch,1,8,cache.span),torch.finfo(torch.bfloat16).min,device=self.device,dtype=torch.bfloat16)
        mask.masked_fill_(allowed[:,None],0)
        items=[list(t)+[min(self.stop)]*(8-len(t)) for t in tokens]
        try:
            for module in self.single.linear_modules:module.engram_physical_batch=True
            self.single.model.rotary_emb._engram_batch_chunk=self.rotary_batch_chunk
            with torch.npu.device(self.device):
                out=self.single.model(input_ids=torch.tensor(items,device=self.device),attention_mask=mask,
                    position_ids=positions,cache_position=positions[0],past_key_values=cache,use_cache=True)
            if out.last_hidden_state.shape[:2]!=(batch,8):raise RuntimeError('Teacher did not execute a physical batch')
            for module in self.single.linear_modules:
                module.batch_conv_history=module.accepted_conv_history
            hidden=torch.cat([self.single.taps[i] for i in self.single.tap_layers],-1).to(self.proposer.device)
            logits=F.linear(out.last_hidden_state.to(self.proposer.device),self.proposer.head).float()
            self.last_logits=logits if self.audit_logits else None
            verdict=logits.argmax(-1).cpu().tolist()
            return [v[:len(t)] for v,t in zip(verdict,tokens)],hidden,cache
        finally:
            for module in self.single.linear_modules:module.engram_physical_batch=False
            self.single.model.rotary_emb._engram_batch_chunk=0

    @torch.inference_mode()
    def commit(self,cache,counts):
        batch=len(cache.lengths)
        if len(counts)!=batch or any(not 0<=n<=8 for n in counts):raise ValueError('Invalid per-row commit')
        count=torch.tensor(counts,device=self.device,dtype=torch.long)
        rows=torch.arange(batch,device=self.device)
        for module in self.single.linear_modules:
            slots=module.batch_slots.reshape(batch,8,*module.batch_slots.shape[1:])
            selected=slots[rows,(count-1).clamp_min(0)].transpose(-1,-2)
            state=torch.where((count>0)[:,None,None,None],selected,module.batch_initial_state)
            if state.dtype!=torch.float32:raise RuntimeError('Physical GDN persistent state was rounded')
            cache.recurrent_states[module.layer_idx]=state
            history=module.batch_conv_history;width=cache.conv_states[module.layer_idx].shape[-1]
            indices=count[:,None]+torch.arange(width,device=self.device)[None]
            cache.conv_states[module.layer_idx]=history.gather(-1,indices[:,None].expand(-1,history.shape[1],-1))
        cache.lengths=[a+n for a,n in zip(cache.lengths,counts)]
        cache.shared_prefix=False
        return cache

    @torch.inference_mode()
    def commit_branch(self,cache,branch,count):
        """Broadcast only the newly verified prefix of a single winning branch."""
        batch=len(cache.lengths)
        anchor=cache.lengths[0]
        if (not cache.shared_prefix or cache.positions is None or len(set(cache.lengths))!=1
                or not 0<=branch<batch or not 1<=count<=8 or anchor+count>cache.span):
            raise ValueError('Shared-prefix commit requires a current batch and an accepted branch')
        positions=cache.positions[branch,:count]
        for layer in cache.transformer_layers:
            for bank in (cache.key_cache[layer],cache.value_cache[layer]):
                accepted=bank[branch:branch+1].index_select(2,positions)
                bank.index_copy_(2,positions,accepted.expand(batch,-1,-1,-1).contiguous())
        for module in self.single.linear_modules:
            i=module.layer_idx
            slots=module.batch_slots.reshape(batch,8,*module.batch_slots.shape[1:])
            state=slots[branch,count-1].transpose(-1,-2)
            cache.recurrent_states[i].copy_(state[None].expand_as(cache.recurrent_states[i]))
            width=cache.conv_states[i].shape[-1]
            history=module.batch_conv_history[branch:branch+1,:,count:count+width]
            cache.conv_states[i].copy_(history.expand_as(cache.conv_states[i]))
        cache.lengths=[anchor+count]*batch
        cache.positions=None
        return cache


def draft_block(proposer,sequences,anchors,kv,native=False):
    """Original draft math, with independent per-row sequences and KV banks."""
    # Bind the existing implementation to a sequence facade: all it reads from
    # seq is seq[anchors]. KV is already physical B and expand therefore keeps B.
    class AnchorTokens:
        def __getitem__(self,index):
            return sequences.gather(1,index[:,None]).squeeze(1)
    if sequences.shape[0]!=len(anchors) or any(k.shape[0]!=len(anchors) for k,v in kv):
        raise ValueError('Draft request rows and independent KV banks differ')
    result=proposer.block(AnchorTokens(),anchors,kv,use_native_serial_correction=native)
    actual=result.shape[0] if native else result[0].shape[0]
    if actual!=len(anchors):
        raise RuntimeError('Draft did not execute a physical batch')
    return result


class PhysicalLoop:
    def __init__(self,proposer,verifier,selector=None):
        self.proposer=proposer;self.verifier=verifier;self.selector=selector

    def sync(self):
        torch.npu.synchronize(self.proposer.device);torch.npu.synchronize(self.verifier.device)

    @torch.inference_mode()
    def generate(self,rows,method,cap):
        if method not in ('native','engram','unary') or not rows or cap<1:
            raise ValueError('Invalid physical batch generation')
        if any(not r['prompt'] or len(r['prompt'])+cap+8>8192 for r in rows):
            raise ValueError('Physical request exceeds fixed8 context capacity')
        p=self.proposer;v=self.verifier;batch=len(rows);stop=set(v.stop)
        self.sync();began=time.perf_counter();caches=[];contexts=[];responses=[];finished=[]
        for row in rows:
            first,hidden,cache=v.single.prefill(row['prompt']);caches.append(cache)
            contexts.append(p.context(hidden));responses.append([int(first[0])])
            finished.append(time.perf_counter()-began if first[0] in stop or cap==1 else None)
        cache=v.pack(caches)
        kv=[]
        for layer in range(5):
            bank=[]
            for item in range(2):
                sample=contexts[0][layer][item]
                value=sample.new_zeros((batch,sample.shape[1],8192,sample.shape[-1]))
                for i,ctx in enumerate(contexts):value[i,:,:cache.lengths[i]].copy_(ctx[layer][item][0])
                bank.append(value)
            kv.append(tuple(bank))
        del contexts,caches
        self.sync();prefill_s=time.perf_counter()-began
        lengths=[[] for _ in rows];proposed=[[] for _ in rows]
        hashes=[hashlib.sha256() for _ in rows];selector_hashes=[hashlib.sha256() for _ in rows]
        round_s=[];selection_s=[];physical_sizes=[];active_counts=[]
        while any(t is None for t in finished):
            self.sync();start=time.perf_counter();active=[t is None for t in finished]
            seqs=[list(row['prompt'])+response for row,response in zip(rows,responses)]
            seq=torch.zeros((batch,max(map(len,seqs))),device=p.device,dtype=torch.long)
            for i,s in enumerate(seqs):seq[i,:len(s)]=torch.tensor(s,device=p.device)
            anchors=torch.tensor(cache.lengths,device=p.device,dtype=torch.long)
            span=max(cache.lengths);view=[(a[:,:,:span],b[:,:,:span]) for a,b in kv]
            result=draft_block(p,seq,anchors,view,native=method=='native')
            self.sync();selected_at=time.perf_counter()
            if method=='native':paths=result.cpu().tolist()
            else:
                c,u=result
                if method=='unary':paths=c[:,:,0].cpu().tolist()
                elif hasattr(self.selector,'choose_batch'):paths=self.selector.choose_batch(c,u,seqs).cpu().tolist()
                else:
                    paths=[]
                    for i,s in enumerate(seqs):
                        horizon=min(7,cap-len(responses[i])) if active[i] else 7
                        path,_=self.selector.choose(c[i,:horizon],u[i,:horizon],s);paths.append(path.cpu().tolist())
            self.sync();selection_s.append(time.perf_counter()-selected_at)
            inputs=[];actual=[]
            for i,path in enumerate(paths):
                if not active[i]:actual.append([]);inputs.append([min(stop)]*8);continue
                path=path[:min(7,cap-len(responses[i]))]
                selector_hashes[i].update((','.join(map(str,path))+';').encode())
                for j,token in enumerate(path):
                    if token in stop:path=path[:j+1];break
                hashes[i].update((','.join(map(str,path))+';').encode())
                actual.append(path);inputs.append([seqs[i][-1]]+path)
            verdict,hidden,cache=v.verify(inputs,cache);counts=[0]*batch
            for i,path in enumerate(actual):
                if not active[i]:continue
                accepted=next((j for j,(a,b) in enumerate(zip(path,verdict[i])) if a!=b),len(path))
                responses[i].extend(path[:accepted])
                if len(responses[i])<cap and responses[i][-1] not in stop:responses[i].append(int(verdict[i][accepted]))
                lengths[i].append(accepted);proposed[i].append(len(path))
                if len(responses[i])>=cap or responses[i][-1] in stop:
                    self.sync();finished[i]=time.perf_counter()-began
                else:counts[i]=accepted+1
            old_lengths=list(cache.lengths);v.commit(cache,counts)
            for i,count in enumerate(counts):
                if count:
                    new=p.context(hidden[i,:count],start=old_lengths[i])
                    for layer in range(5):
                        for item in range(2):kv[layer][item][i,:,old_lengths[i]:old_lengths[i]+count].copy_(new[layer][item][0])
            self.sync();round_s.append(time.perf_counter()-start);physical_sizes.append(batch);active_counts.append(sum(active))
        self.sync();elapsed=time.perf_counter()-began;records=[]
        for i,row in enumerate(rows):
            y=responses[i];a=lengths[i];n=len(a)
            records.append(dict(cid=row['cid'],y=y,generated_tokens=len(y),accepted=sum(a),rounds=n,
                method=method,cap=cap,topk=p.topk,profile_stages=False,timing_s=None,
                elapsed_s=finished[i],tokens_per_second=len(y)/finished[i],
                depth=dict(proposed=[sum(x>j for x in proposed[i]) for j in range(7)],
                    reached=[sum(x>j and v>=j for x,v in zip(proposed[i],a)) for j in range(7)],
                    accepted=[sum(v>j for v in a) for j in range(7)]),
                mean_acceptance=sum(a)/max(n,1),lengths=a,proposed=proposed[i],ended_eos=y[-1] in stop,
                output_sha256=hashlib.sha256(','.join(map(str,y)).encode()).hexdigest(),
                selector_paths_sha256=selector_hashes[i].hexdigest(),proposal_paths_sha256=hashes[i].hexdigest(),
                finish_latency_s=finished[i]))
        return dict(complete=True,physical_batch=batch,method=method,cap=cap,records=records,
            elapsed_s=elapsed,prefill_s=prefill_s,total_tokens_per_second=sum(map(len,responses))/elapsed,
            decode_tokens_per_second=sum(len(y)-1 for y in responses)/max(elapsed-prefill_s,1e-9),
            round_s=round_s,selection_s=selection_s,teacher_batch_sizes=physical_sizes,draft_batch_sizes=physical_sizes,
            active_counts=active_counts,active_slot_utilization=sum(active_counts)/max(batch*len(round_s),1),
            schedule='Static physical request rows; finished rows freeze, no slot refill; sequential B1 prefill included')
