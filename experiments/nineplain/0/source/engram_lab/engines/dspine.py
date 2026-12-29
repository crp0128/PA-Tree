"""Frozen DSpine parallel backbone and pinned FP32 serial scorer.
Scoring follows vLLM commit8070069e849111f3238bb70f88b28d66838f252b, Apache-2.0.
Ported from the archived experiment; package-specific hardware validation pending.
"""
import json,math
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors import safe_open
from .stable_candidates import stable_topk
bf=torch.bfloat16
CANDIDATE_PROTOCOL='bf16-logits-fp32-stable-sort-lowest-token-id-v2'
NATIVE_PROTOCOL='dspine-fp32-last-write-v1;candidate='+CANDIDATE_PROTOCOL


def draft_candidates(logits,topk,chunk_size=None):
    if topk not in (8,16) or logits.shape[-1]<16:
        raise ValueError('DSpine candidates require at least sixteen logits and width8/16')
    # Captured A5 failures had correct packed int32 keys but incorrect TopK indices.
    # Stable float sorting preserves BF16 ordering and lowest-token-ID ties.
    cand=stable_topk(logits.float(),16,chunk_size)
    scores=logits.gather(-1,cand).float()
    assert scores.min().item()>0.001 and scores.max().item()<100000
    return cand[...,:topk].int(),scores[...,:topk]

def native_path(candidates, conditional):
    """Serial last-write choice, preserving lowest-token-ID ties for any K."""
    batch, horizon, width = candidates.shape
    if conditional.shape != (batch, horizon, width, width) or not 1 <= horizon <= 7:
        raise ValueError('Expected aligned [B,H,K] candidates and [B,H,K,K] scores')
    if not torch.isfinite(conditional).all():
        raise ValueError('Nonfinite native scores')
    best = conditional == conditional.amax(-1, keepdim=True)
    choices = candidates[:, :, None, :].expand_as(conditional).masked_fill(~best, torch.iinfo(torch.int32).max).amin(-1)
    predecessor = torch.zeros(batch, dtype=torch.long, device=candidates.device)
    rows = torch.arange(batch, device=candidates.device)
    path = []
    for step in range(horizon):
        token = choices[rows, step, predecessor]
        path.append(token)
        predecessor = (candidates[:, step] == token[:, None]).int().argmax(-1)
    return torch.stack(path, dim=1).int()

def linear(x,w):return F.linear(x,w)
def norm(x,w):
    f=x.float();y=(f*torch.rsqrt(f.square().mean(-1,keepdim=True)+1e-6)).to(bf)
    return y*w
def native_fp32_scores(draft,states,anchors,candidates):
    b=draft.bridge
    assert states.dtype==torch.bfloat16
    topk=candidates.shape[-1]
    predecessor=torch.cat((anchors[:,None,None].expand(-1,1,topk),candidates[:,:-1]),dim=1)
    rms=states.float().square().mean(-1,keepdim=True).clamp_min(torch.finfo(torch.float32).tiny).sqrt()
    projected=F.linear((states.float()/(rms+1e-6)).to(states.dtype),b['read_weight']).float()
    features=(math.sqrt(b['codebook'].shape[-1])*projected/(projected.norm(dim=-1,keepdim=True)+1e-6)).to(states.dtype)
    exact=b['codebook'][predecessor.long()].float()*math.sqrt(b['codebook'].shape[-1])
    gate=torch.sigmoid(F.linear(features[:,:,None,:],b['gate.weight']).float()
        +F.linear(exact,b['predecessor_gate.weight'].float())+b['gate.bias'].float())
    message=F.linear(exact,b['prev.weight'].float())
    update=F.linear(gate*message,b['feature_write_weights'][-1].float())
    refined=states[:,:,None,:].float()+rms[:,:,None,:]*update
    normalized=refined/(refined.square().mean(-1,keepdim=True)+1e-6).sqrt()*draft.w['norm.weight'].float()
    return torch.einsum('bnkh,bnjh->bnkj',normalized,draft.head[candidates.long()].float())

class ResidentDraftKV:
    """Store replicated GQA heads once, with room for the next eight draft positions."""

    def __init__(self,context,capacity):
        self.length=0
        self.banks=[tuple(x.new_empty((x.shape[0],x.shape[1]*4,capacity,x.shape[-1])) for x in layer)
                    for layer in context]
        self.append(context,0)

    def append(self,context,start):
        if start!=self.length:
            raise ValueError('Draft context must extend the committed prefix')
        end=start+context[0][0].shape[2]
        if end+8>self.banks[0][0].shape[2]:
            raise ValueError('Draft prefix exceeded its resident capacity')
        for bank,layer in zip(self.banks,context,strict=True):
            for out,tensor in zip(bank,layer,strict=True):
                out[:,:,start:end].copy_(tensor.repeat_interleave(4,dim=1))
        self.length=end

    def trial(self,layer,keys,values,start=0):
        end=self.length+keys.shape[2]
        bank=self.banks[layer]
        for out,tensor in zip(bank,(keys,values),strict=True):
            out[:,:,self.length:end].copy_(tensor.repeat_interleave(4,dim=1))
        return tuple(out[:,:,start:end] for out in bank)


class DSpineProposer:
    candidate_sort_chunk=None
    resident_draft_kv=False

    def propose(self, seq, kv, native=False):
        ids=torch.tensor(seq,device=self.device)
        anchors=torch.tensor([len(seq)-1],device=self.device)
        result=self.block(ids,anchors,kv,use_native_serial_correction=native)
        return result[0] if native else (result[0][0],result[1][0])

    def cache_length(self,kv):
        if isinstance(kv,ResidentDraftKV):return kv.length
        return kv[0][0].shape[2]

    def append_context(self,kv,hidden,start):
        if isinstance(kv,ResidentDraftKV):
            kv.append(self._project_context(hidden,start),start)
            return kv
        newkv=self.context(hidden,start=start)
        return [tuple(torch.cat([old,new],dim=2) for old,new in zip(a,b)) for a,b in zip(kv,newkv)]

    def __init__(self,weights,target_folder,device,max_positions=8192,topk=8):
        if topk not in (8,16):
            raise ValueError('DSpine candidate width must be 8 or 16')
        self.topk=topk
        self.device=torch.device(device)
        with safe_open(weights,framework='pt') as f:
            self.w={k.removeprefix('model.'):f.get_tensor(k).to(device) for k in f.keys()}
        folder=Path(target_folder)
        index=json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
        def get(k):
            with safe_open(folder/index[k],framework='pt') as f:return f.get_tensor(k).to(device)
        self.head=get('lm_head.weight');self.embed=get('model.language_model.embed_tokens.weight')
        self.bridge={k.removeprefix('selected_prefix_bridge.'):v for k,v in self.w.items() if k.startswith('selected_prefix_bridge.')}
        b=self.bridge
        assert self.w['draft_block_causal_version'].item()==self.w['last_write_refine_version'].item()==b['independent_write_version'].item()==b['terminal_disabled_version'].item()==1
        assert not torch.any(b['out.weight']).item()
        self.packed=torch.cat([b[k+'.weight'] for k in ('gate','predecessor_gate','prev')])
        inv=1e7**(-torch.arange(0,128,2,dtype=torch.float32)/128)
        f=torch.outer(torch.arange(max_positions).float(),inv);self.cos=torch.cat([f.cos()]*2,dim=-1).to(device);self.sin=torch.cat([f.sin()]*2,dim=-1).to(device)
    def rope(self,x,pos):
        a,b=x.float().chunk(2,-1);return (x.float()*self.cos[pos][:,:,None,:]+torch.cat([-b,a],-1)*self.sin[pos][:,:,None,:]).to(bf)
    def context(self,h,start=0):
        kv=self._project_context(h,start)
        if self.resident_draft_kv and start==0:
            return ResidentDraftKV(kv,len(self.cos)+8)
        return kv

    def _project_context(self,h,start):
        device=self.device
        ctx=norm(linear(h,self.w['fc.weight']),self.w['hidden_norm.weight']); kv=[]
        for i in range(5):
            p=f'layers.{i}.self_attn.'
            key=norm(linear(ctx,self.w[p+'k_proj.weight']).reshape(1,-1,8,128),self.w[p+'k_norm.weight'])
            pos=torch.arange(start,start+len(h),device=device)[None,:]
            key=self.rope(key,pos).transpose(1,2)
            val=linear(ctx,self.w[p+'v_proj.weight']).reshape(1,-1,8,128).transpose(1,2)
            kv.append((key,val))
        return kv
    def block(self,seq,anchors,kv,*,use_native_serial_correction=False,return_conditional=False):
        device=self.device
        w=self.w;b=self.bridge;size=len(anchors)
        pos=anchors[:,None]+torch.arange(8,device=device)[None,:]
        ids=seq[anchors]; bid=ids[:,None].expand(-1,8).clone();bid[:,1:]=248070
        x=self.embed[bid]; z=norm(x,w['layers.0.input_layernorm.weight'])
        resident=isinstance(kv,ResidentDraftKV)
        seq_len=self.cache_length(kv);ctxmask=torch.arange(seq_len,device=device)[None,None,:]<anchors[:,None,None]
        causal=torch.ones((8,8),device=device,dtype=torch.bool).tril()
        mask=torch.cat([ctxmask.expand(-1,8,-1),causal[None].expand(size,-1,-1)],dim=-1)
        assert int(anchors.max())+7 < self.cos.shape[0]
        for i,(ck,cv) in enumerate(kv.banks if resident else kv):
            p=f'layers.{i}.';at=p+'self_attn.'
            def projection(name,heads):
                val=linear(z,w[at+name+'_proj.weight']).reshape(size,8,heads,128)
                if name in ('q','k'):val=self.rope(norm(val,w[at+name+'_norm.weight']),pos)
                return val.transpose(1,2)
            q=projection('q',32);k=projection('k',8);v=projection('v',8)
            if resident:
                if size!=1:raise ValueError('A resident draft cache belongs to one request')
                keys,vals=kv.trial(i,k,v)
            else:
                keys=torch.cat([ck.expand(size,-1,-1,-1),k],dim=2).repeat_interleave(4,dim=1)
                vals=torch.cat([cv.expand(size,-1,-1,-1),v],dim=2).repeat_interleave(4,dim=1)
            dots=q@keys.transpose(-1,-2); prob=(dots.float()*128**-.5).masked_fill(~mask[:,None],-torch.inf).softmax(-1).to(bf)
            att=(prob@vals).transpose(1,2).reshape(size,8,-1)
            x=x+linear(att,w[at+'o_proj.weight'])
            u=norm(x,w[p+'post_attention_layernorm.weight'])
            x=x+linear(F.silu(linear(u,w[p+'mlp.gate_proj.weight']))*linear(u,w[p+'mlp.up_proj.weight']),w[p+'mlp.down_proj.weight'])
            raw=x.float();rms=raw.square().mean(-1,keepdim=True).clamp_min(1.1755e-38).sqrt()
            read=b['early_read_weights'][i] if i<4 else b['read_weight']
            proj=linear((raw/(rms+1e-6)).to(bf),read).float()
            code=(32*proj/(proj.square().sum(-1,keepdim=True).sqrt()+1e-6)).to(bf)
            code[:,0]=(32*b['codebook'][ids].float()).to(bf)
            g,s,v=linear(code,self.packed).float().chunk(3,-1)
            msg=torch.zeros_like(g);msg[:,1:]=torch.sigmoid(g[:,1:]+s[:,:-1]+b['gate.bias'].float())*v[:,:-1]
            x=(raw+rms*linear(msg.to(bf),b['feature_write_weights'][i]).float()).to(bf)
            z=norm(x,w[f'layers.{i+1}.input_layernorm.weight'] if i<4 else w['norm.weight'])
        logits=linear(z[:,1:],self.head).contiguous()
        cand,scores=draft_candidates(logits,self.topk,self.candidate_sort_chunk)
        if not use_native_serial_correction and not return_conditional:
            return cand,scores
        cond=native_fp32_scores(self,raw[:,1:].to(bf),ids,cand)
        if return_conditional:
            return cand,scores,cond
        return native_path(cand,cond)
