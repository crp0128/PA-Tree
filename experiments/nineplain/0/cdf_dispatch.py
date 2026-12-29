"""Same-seed, fixed-node CDF tree variants for live A5 paired evaluation."""

from collections import Counter
import math
import random

import numpy as np
import torch

from engram_lab.tree_candidates import ranked_prefix_tree
from engram_lab.universal_teacher import normalized_base
import j5_branch_anchor_audit as branch_audit
import j5_tree_exact_budget as exact


def feature_rows(seq, parents, lattice, ranks, logp, residues, stop):
    full=tuple(seq[-96:])
    count=Counter(full)
    old={k:Counter(full[i:i+k] for i in range(len(full)-k+1)) for k in range(2,5)}
    p=np.exp(logp)
    depth=np.array([len(x) for x in parents],dtype=np.int32)
    pp=p[depth]
    row_log=logp[depth]
    tokens=np.asarray([lattice[d] for d in depth],dtype=np.int64)
    mean_rank=np.array([sum(ranks[i][v] for i,v in enumerate(b))/(16*len(b)) if b else 0. for b in parents])
    view=np.zeros((len(parents),17,29),dtype=np.float32)
    token_col=view[:,:16]
    index=np.arange(16)
    token_col[...,0]=1
    token_col[...,1]=depth[:,None]/6
    token_col[...,2]=index/15
    token_col[...,3]=1/(index+1)
    token_col[...,4]=row_log/8
    token_col[...,5]=pp
    token_col[...,6]=pp[:,:1]
    token_col[...,7]=(row_log[:,:1]-row_log)/8
    token_col[...,8]=mean_rank[:,None]
    token_col[...,9]=mean_rank[:,None]*pp
    token_col[...,10]=pp*depth[:,None]/6
    token_col[...,11]=depth[:,None]*index[None,:]/90
    token_col[...,12]=[[math.log1p(count[t]) for t in r] for r in tokens.tolist()]
    for i,parent in enumerate(parents):
        h=full+parent
        ids=lattice[depth[i]]
        token_col[i,:,13]=[v==h[-1] for v in ids]
        token_col[i,:,14]=[v in parent for v in ids]
        for n in range(2,5):
            k=h[-n+1:]
            token_col[i,:,13+n]=[math.log1p(old[n].get(k+(v,),0)) for v in ids]
    token_col[...,23]=np.isin(tokens,list(stop))
    token_col[...,24]=len(full)/96
    token_col[...,26:]=residues.transpose(1,2,0).clip(-8,8)/4
    view[:,16,0]=1
    view[:,16,1]=depth/6
    view[:,16,6]=pp[:,0]
    view[:,16,8]=mean_rank
    view[:,16,24]=len(full)/96
    view[:,16,25]=1
    return view


def redirect(logits,lattice,depth,draws,amount):
    x=logits.astype(np.float64)-logits.max(axis=1,keepdims=True)
    p=np.exp(x)
    p/=p.sum(axis=1,keepdims=True)
    tokens=np.array([lattice[d] for d in depth])
    order=np.argsort(tokens,axis=1)
    ordered=np.take_along_axis(p[:,:16],order,axis=1)
    right=ordered.cumsum(axis=1)
    left=right-ordered
    missing=np.maximum(1-right[:,-1:],1.e-8)
    u=draws[depth][:,None]
    overlap=((np.minimum(u-left,missing)-np.maximum(u-right,0.))/missing).clip(0.,1.)
    mass=np.empty_like(ordered)
    np.put_along_axis(mass,order,overlap,axis=1)
    alpha=np.where(depth[:,None]<4,amount,0.)
    return p[:,:16]*(1-alpha)+mass*alpha


class CdfRouter:
    def __init__(self,checkpoint,temperature,selector):
        weights=torch.load(str(checkpoint),map_location="cpu",weights_only=True)["ce_visible_cdf"]
        self.params={k:v.float().numpy() for k,v in weights.items()}
        self.selector=selector
        self.temperature=temperature
        self.amount=.25

    def begin(self,seed,length):
        self.prompt_length=length
        gen=random.Random(seed)
        self.draws=np.array([(gen.getrandbits(23)+.5)/2**23 for _ in range(2064)],dtype=np.float64)

    @torch.inference_mode()
    def choose(self,seq,c,u,planned,leaf_cap,stop,use_engram):
        selector=self.selector
        base=normalized_base(u,self.temperature)
        draft=base.softmax(-1)
        nodes,mass=ranked_prefix_tree([p[None,:] for p in draft],c,selector.stop,16,with_mass=True)
        lattice=tuple(map(tuple,c.tolist()))
        raw=exact.prefix_paths(nodes.tolist(),mass.tolist(),lattice)
        parents=sorted({()}|{p for p in raw if len(p)<len(lattice) and p[-1] not in stop},key=lambda p:(len(p),p))
        depth=np.array([len(p) for p in parents],dtype=np.int32)
        d=torch.from_numpy(depth).to(c.device,dtype=torch.long)
        step_base=base.index_select(0,d)
        if use_engram:
            pre=selector.prefix_values(seq)
            context=torch.tensor([pre],device=c.device,dtype=torch.long)
            query=selector.head.prepare_queries(context)[0].index_select(0,d)
            histories=torch.tensor([(list(pre)+list(p))[-4:] for p in parents],device=c.device,dtype=torch.long)
            choices=c.index_select(0,d)
            weights=selector.head.mixture_weights()
            components=torch.stack([weights[i]*m(histories,choices,query,selector.memory_norm)
                                    for i,m in enumerate(selector.head.branches.values())])
            scored=components.sum(0)
        else:
            components=None
            scored=torch.zeros_like(step_base)
        tail=selector._other(step_base,d,scored).reshape(-1,1)
        z=torch.cat((step_base+selector.lambdas[d,None]*scored,tail),dim=1)
        if use_engram:
            ranks=[{token:i for i,token in enumerate(row)} for row in lattice]
            feats=feature_rows(seq,parents,lattice,ranks,base.cpu().numpy(),components.float().cpu().numpy(),stop)
            w=self.params
            h=feats@w["0.weight"].T+w["0.bias"]
            h=h/(1+np.exp(-h.clip(-24,24)))
            adjust=(h@w["2.weight"].T+w["2.bias"]).squeeze(-1)
            logits=z.float().cpu().numpy()+2*np.tanh(adjust)
        else:
            logits=z.float().cpu().numpy()
        offset=len(seq)-self.prompt_length
        assert 1<=offset<len(self.draws)-7
        probs=redirect(logits,lattice,depth,self.draws[offset:offset+7],self.amount)
        values={():1.}
        for i,parent in enumerate(parents):
            joint=values[parent]
            for token,p in zip(lattice[depth[i]],probs[i],strict=True):
                values[parent+(token,)]=joint*float(p)
        del values[()]
        main=exact.draft_main_path(lattice,stop)
        changed=branch_audit.soft_main_values(raw,values,main,.5)
        chosen=exact.choose_exact_paths(changed,planned,leaf_cap)
        if len(exact.prefix_set(chosen))==planned:
            return chosen,False
        return exact.fixed_paths(nodes.tolist(),mass.tolist(),lattice,planned,leaf_cap,stop,())


from importlib.util import module_from_spec, spec_from_file_location
_feature_spec=spec_from_file_location("cdf_cached_features",'/mnt/sfsturbo/pa-tree-user/engram-a5-training/jobs/ma-job-sample07/resume-engram-20261211/next-plan-20261212/cdf-native-features/cdf_native_features.py')
_cached_features=module_from_spec(_feature_spec)
_feature_spec.loader.exec_module(_cached_features)
feature_rows=_cached_features.load_feature_builder('/mnt/sfsturbo/pa-tree-user/engram-a5-training/jobs/ma-job-sample07/resume-engram-20261211/next-plan-20261212/cdf-native-features/cdf-history-features.so')
