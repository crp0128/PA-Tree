"""Candidate queries of the exact previous 2048 tokens via batched matrix products."""
from x_shared import *
import torch,numpy as np
from torch.nn import functional as F
def weights(k,b,mass,logb):
    
    v=b[1:].reshape(6,16,16)
    p=mass.reshape(-1)[:96].float().view(6,16,1)
    p=p/p.sum(1,keepdim=True).clamp_min(1.e-20)
    v0=logb[1:].float().reshape(6,16,16)
    if ratio_mode(k):
        return F.pad(ownership(v,p,k).reshape(96,16),(0,0,1,0))
    base=v0.softmax(-1)
    new=(v0+v).softmax(-1)
    bias=((base*p).sum(1,keepdim=True)+1.e-8).log()-((new*p).sum(1,keepdim=True)+1.e-8).log()
    return F.pad((v+bias).reshape(96,16),(0,0,1,0))
def blobs():return third/'map.npy',bank/'signed.npy',fifth/'assoc.npy',fifth/'prefix.npy',fifth/'col.npy',fifth/'tri.npy'
def padded(a):return np.where(a<16384,a,0)
def tables(q,ids,mapping,bigram,skip,prefix,col,tri):
    p=mapping[q[:,0].clip(min=0)][:,None]
    prev=mapping[q[:,1].clip(min=0)][:,None]
    c=mapping[ids]
    r=prefix[padded(prev),padded(p)]
    u=col[padded(p),c]
    return np.stack([bigram[p,c],tri[r,u],skip[prev,c]],-1).astype('f4')
def reference(q,ids,h,d):
    # Index actual token occurrences and compare backwards. No special padding ID may match.
    h=np.asarray(h[-2048:])
    y=np.zeros((*ids.shape,2),dtype='f4')
    for token in np.unique(ids):
        ix=np.flatnonzero(h==token)
        if not len(ix):continue
        i,j=np.where(ids==token)
        valid=np.ones((len(i),len(ix)),bool)
        for offset in range(1,7):
            valid &= (ix>=offset)&(q[i,offset-1,None]==h[(ix-offset).clip(min=0)])
            near=ix[None,:]>=len(h)-96+d[i,None]
            y[i,j,0]+=(valid&~near).any(1)
            y[i,j,1]+=(valid&near).any(1)
    return y
def memory(q,ids,h,d):
    before=F.pad(h,(6,0),value=-2)
    panel=[]
    for k in range(6):
        hit=(q[1:,k:k+1]==before[5-k:2053-k])&(q[1:,k:k+1]>=0)
        panel.append(hit if k==0 else panel[-1]&hit)
    left=torch.stack(panel,1).view(6,96,2048).half()
    right=(ids[1::16,:,None]==h[None,None,:]).half()
    zone=torch.arange(2048,device=h.device)[None,None,:]>=(1952+d[1::16,None,None])
    split=torch.cat([right*(~zone).half(),right*zone.half()],1)
    support=torch.bmm(left,split.transpose(1,2)).reshape(96,6,2,16)
    return F.pad((support>0).float().sum(1).transpose(1,2),(0,0,0,0,1,0))
from torch import nn
def ratio_mode(k):
    return k!='V0'
def ownership(score,parent,k):
    # A word bias shared by every parent cancels identically. Never use the draft as an encoder input.
    center=score-score.amax(1,keepdim=True)
    norm=(parent*center.exp()).sum(1,keepdim=True).clamp_min(1.e-20)
    return (center-norm.log()).clamp(-16.,16.)
def ratio_delta(score,parent):
    # Estimated P(c|path) divided by its expected value over possible paths.
    # Floor is only for numerical safety; shifts shared across candidates cancel.
    lp=score.log_softmax(-1)
    average=(lp.exp()*parent).sum(1,keepdim=True)
    return (lp-average.clamp_min(1.e-12).log()).clamp(-16.,16.)

class Head(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.q=nn.Sequential(nn.Linear(385,192),nn.SiLU(),nn.Linear(192,64))
        self.cand=nn.Linear(192,64,bias=False)
        self.local=nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
        self.setup()
        if mode[0]in ('G','J'):
            self.bits=int(mode[1])
            # All heads share the exact same context encoder. Static token features only.
            self.past=nn.Sequential(nn.Linear(64,16,bias=False))
            self.ctx=nn.Sequential(nn.Linear(256,192),nn.SiLU(),nn.Linear(192,192))
            self.hintp=nn.Linear(192,4)
            self.hintc=nn.Linear(192,4)
            self.pick=nn.Linear(192,128)
            self.readout=nn.Linear(192,128)
            self.project=nn.Linear(192,128)
            self.word=nn.Embedding(32768,128,padding_idx=0)
            self.pair=nn.Embedding(65536,128,padding_idx=0)
            for m in (self.word,self.pair):
                nn.init.zeros_(m.weight)
                if self.bits<5:m.requires_grad_(False)
        if mode[0]in ('F','R'):
            from x_addr import Addr
            self.encoder=Addr(mode)
            if mode[0]=='F':self.encoder.requires_grad_(False)
    def token(self,c,v,k):
        vv=v.index_select(0,(c+1).long().flatten()).reshape(-1,16,64)
        kk=k.index_select(0,(c+1).long().flatten()).reshape(-1,16,128)
        return self.cand(torch.cat([vv,kk],-1)*6)
    def query(self,q,d,v):
        parents=v.index_select(0,(q+1).long().flatten()).reshape(-1,384)
        return self.q(torch.cat([parents*6,d[:,None].float()/6],-1))
    def combine(self,x,sim,d):
        b,t,s,far,near=x.float().unbind(-1)
        if self.mode=='N0':far=near=torch.zeros_like(b)
        z=torch.stack([b,t,s,far,near,sim,d[:,None].float().expand_as(b)/6],-1)
        y=b+.5*t+.25*s+torch.maximum(far,near)+sim+self.local(z).squeeze(-1)
        return 10*torch.tanh(y/10)
    def setup(self):
        if self.mode in ('Z0','V0'):return
        # Same-sized trunk in all memory ablations. A no-memory arm receives zero book channels.
        self.parent=nn.Sequential(nn.Linear(3*320+1,160),nn.SiLU(),nn.Linear(160,192))
        self.proposal=nn.Sequential(nn.Linear(320,192),nn.SiLU(),nn.Linear(192,192))
        self.relation=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1))
        self.history=nn.Linear(320,128)
        nn.init.zeros_(self.relation[-1].weight);nn.init.zeros_(self.relation[-1].bias)
        # Matched K7 trunk for every arm. Additional banks are initialized only after the trunk.
        arm=int(self.mode[1])
        self.routed=False
        self.sibling=True
        self.use_table=False
        self.encode=nn.Sequential(nn.Linear(192,192),nn.SiLU(),nn.Linear(192,128))
        self.readL=nn.Linear(128,128,bias=False)
        self.readR=nn.Linear(128,128,bias=False)
        self.route=nn.Sequential(nn.Linear(384,64),nn.SiLU(),nn.Linear(64,4))
        self.hint=nn.Linear(128,4,bias=False)
        nn.init.zeros_(self.route[-1].weight)
        nn.init.zeros_(self.route[-1].bias)
        nn.init.zeros_(self.hint.weight)
        if self.use_table:
            idx=torch.from_numpy(np.load(third/'map.npy').astype('i8'))
            assert idx.max()==32767 and (idx>0).sum()==32767
            self.register_buffer('address',F.pad(idx,(1,0)))
            self.lex=nn.Embedding(32768,128,padding_idx=0)
            nn.init.zeros_(self.lex.weight)
        if self.sibling:
            # Fresh memory each round. Keys and values depend only on token information.
            self.pk=nn.Linear(192,64)
            self.ck=nn.Linear(192,64)
            self.pv=nn.Linear(192,64)
            self.cv=nn.Linear(192,64)
            self.rescore=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,1))
            nn.init.zeros_(self.rescore[-1].weight)
            nn.init.zeros_(self.rescore[-1].bias)
        if arm>=0:
            self.adjust=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,1))
            nn.init.zeros_(self.adjust[-1].weight)
            nn.init.zeros_(self.adjust[-1].bias)
        if arm>=0:
            self.empirical=nn.Sequential(nn.Linear(27,64),nn.SiLU(),nn.Linear(64,1))
            nn.init.zeros_(self.empirical[-1].weight)
            nn.init.zeros_(self.empirical[-1].bias)
    def compete(self,a,b,s,policy):
        n,p,c=s.shape
        key=self.pk(a)
        ask=self.ck(b)
        affinity=(key@ask.transpose(1,2))*.125
        # Subtract the per-path log partition before comparing paths. The reader does not
        # receive parent weights, true teacher probabilities, candidate rank, or draft logits.
        local=(s*.65+affinity).log_softmax(2)
        address=local.softmax(1)
        support=local.exp()
        values=self.pv(a)
        elected=address.transpose(1,2)@(values.roll(1,1)if policy=='misbind'else values)
        pool=support@self.cv(b)
        similarity=key@elected.transpose(1,2)*.125
        match=pool@ask.transpose(1,2)*.125
        bridge=pool@elected.transpose(1,2)*.125
        rival=(support*address).sum(1,keepdim=True).expand_as(s)
        concentration=(address.square().sum(1,keepdim=True)*p).expand_as(s)
        sharp=(support.square().sum(2,keepdim=True)*c).expand_as(s)
        peak=local.amax(1,keepdim=True)
        inputs=torch.stack([s,affinity,local,local-peak,support,address*p,similarity,match,bridge,rival,concentration,sharp],-1)
        return 3*torch.tanh(self.rescore(inputs).squeeze(-1)/3.)
    def entry(self,ids,features,policy):
        loc=(ids.long()+1).flatten()
        v=features.index_select(0,loc)
        key=self.encode(v[:,:192])
        if self.use_table and policy not in ('off','notable'):
            ix=self.address.index_select(0,loc)
            k=self.lex(ix)
            k=(v[:,192:]+3*k)*(ix>0).float()[:,None]
            if policy=='frozen':k=v[:,192:]*(ix>0).float()[:,None]
            key=key+k
        return v[:,:192].reshape(*ids.shape,192),key.reshape(*ids.shape,128)
    def memory_score(self,q,c,d,h,features,policy):
        n,p,_=q.shape
        dense,x=self.entry(q[:,:,:3],features,policy)
        token,y=self.entry(c,features,policy)
        # The shuffled address never changes any local token, its frequency features or its target.
        if policy=='shuffle' and self.use_table:
            other=self.entry(q[:,:,:3],features,'off')[1]
            x=other+(x-other).roll(1,1)
        left=torch.cat((dense,x),-1)
        right=torch.cat((token,y),-1)
        a=self.parent(torch.cat((left.reshape(n,p,-1),d.float().reshape(n,p,1)/6),2))
        b=self.proposal(right)
        u=torch.bmm(a[:,:,:128],b[:,:,:128].transpose(1,2))*(128**-.5)
        v=torch.bmm(a[:,:,128:],b[:,:,128:].transpose(1,2))*.125
        # Four 32-dimensional multiplicative relations share one address. Only
        # the subspace weights vary with the previous tokens and current candidate.
        L=self.readL(x[:,:,0]).reshape(n,p,4,32).transpose(1,2)
        R=self.readR(y).reshape(n,-1,4,32).transpose(1,2)
        slots=(L@R.transpose(-1,-2)).permute(0,2,3,1)*(32**-.5)
        if self.routed and policy!='uniform':
            route=self.route(torch.cat((dense[:,:,1],dense[:,:,2]),2))
            weight=(route[:,:,None,:]+self.hint(y)[:,None,:,:]).softmax(-1)
            read=2.*(weight*slots).sum(-1)
        else:read=.5*slots.sum(-1)
        scale=(slots.square().mean(-1)+.01).sqrt()
        return self.relation(torch.stack([u,v,read,scale],-1)).squeeze(-1)+.25*read,a,b
    def install(self,seed):
        rank=(seed-14000)*8+int(self.mode[1])
        desc=read(H/'preserved.json')
        k=f'pre01/labels/{rank:02}.npz'
        assert sha(H/k)==desc['weights'][k]
        with np.load(H/k)as z:self.encoder.load_state_dict({u:torch.from_numpy(z[u])for u in z.files})
    def evidence(self,t,policy,ordered,c,features):
        # Discard all old episodic readouts. Only the first entry is a shared support count.
        count=t[...,:1]
        if not hasattr(self,'encoder'):return F.pad(count,(0,18))
        n,p,_=ordered.shape
        if policy=='shift':
            ordered=torch.cat((ordered[:,:,:16],ordered[:,:,16:].roll(1,1)),2)
            policy='active'
        feat=features[:,:192]
        q=self.encoder.query(ordered.reshape(-1,18),feat,policy).view(n,p,96)
        keys=self.encoder.candidates(c,feat)
        dot=q@keys.transpose(1,2)
        rel=dot.log_softmax(2)
        parent=rel.log_softmax(1)
        # Remove the path-independent candidate component explicitly. Every row is permutation equivariant.
        evidence=torch.stack([dot,rel,rel.exp(),parent,parent.exp(),dot-dot.mean(1,keepdim=True),rel-rel.mean(1,keepdim=True)],3)
        return F.pad(torch.cat((count,evidence),-1),(0,11))
    def recall(self,a,b,ordered,features,policy):
        n,p=ordered.shape[:2]
        raw=features.index_select(0,(ordered[:,:,:16].long()+1).flatten())[:,:64].view(n,p,16,64)
        ctx=self.ctx(self.past(raw).reshape(n,p,256))
        key=self.readout(b)
        direct=self.project(ctx)@key.transpose(1,2)*(128**-.5)
        if self.bits<5 or policy=='mute':return direct
        addr=ordered[:,:,16:].long()
        if policy=='shift':addr=addr.roll(1,1)
        v=self.word(addr[:,:,0])+self.pair(addr[:,:,1])
        cue=self.pick(b)
        # Identical storage in 5, 6, 7. A single 128-D dot becomes four contextual 32-D scores.
        if self.bits==5:
            return direct+(v@cue.transpose(1,2))*(128**-.5)
        partial=v.view(n,p,4,32).transpose(1,2)@cue.view(n,16,4,32).transpose(1,2).transpose(2,3)
        gate=self.hintp(ctx+a)[:,:,None,:]
        if self.bits==7:gate=gate+self.hintc(b)[:,None,:,:]
        alpha=gate.softmax(-1)
        if policy=='uniform':alpha=alpha*0.+.25
        return direct+(alpha*partial.permute(0,2,3,1)).sum(-1)*(8**-.5)
    def score(self,q,c,d,x,h,features,policy='active'):
        extra=x[...,5:]
        x=x[...,:5].contiguous()
        if hasattr(self,'bits'):
            if self.bits in (0,2):
                x=torch.cat([torch.zeros_like(x[...,:3]),x[...,3:]],-1)
                extra=torch.zeros_like(extra)
            if self.bits in (0,1):
                x=torch.cat([x[...,:3],torch.zeros_like(x[...,3:])],-1)
            if policy=='allshift':
                x=x.roll(1,1);extra=extra.roll(1,1);policy='shift'
        if self.mode=='V0':
            x=torch.cat((x[...,:1].clamp_max(0.),x[...,1:]),-1)
        n,p,_=q.shape
        Q=q.reshape(-1,6);D=d.reshape(-1)
        bank=features.index_select(0,(Q.long()+1).flatten())[:,:64].reshape(n*p,384)
        a=self.q(torch.cat((bank,D[:,None].float()/6),1)).reshape(n,p,64)
        v=features.index_select(0,(c.long()+1).flatten())[:,:192]
        b=self.cand(v).reshape(n,-1,64)
        sim=torch.bmm(a,b.transpose(1,2))/8.
        y=self.combine(x.reshape(n*p,-1,5),sim.reshape(n*p,-1),D).reshape(n,p,-1)
        if self.mode in ('Z0','V0'):return y
        delta,a,b=self.memory_score(q,c,d,h,features,policy)
        if hasattr(self,'bits'):delta=delta+self.recall(a,b,h,features,policy)
        s=y+6.*torch.tanh(delta/6.)
        s=s+self.compete(a,b,s,'active')
        if hasattr(self,'adjust'):
            t=F.pad(extra[...,:2],(0,4))
            o=self.adjust(torch.cat([s[...,None],x,t],-1)).squeeze(-1)
            s=s+4.*torch.tanh(o/4.)
        if hasattr(self,'empirical'):
            signal=self.evidence(extra[...,2:],policy,h,c,features)
            change=self.empirical(torch.cat([s[...,None],x,extra[...,:2],signal],-1)).squeeze(-1)
            s=s+4.*torch.tanh(change/4.)
        return s
def make(mode):
    net=Head(mode)
    with np.load((contrast if mode=='V0'else root)/(mode+'.npz'))as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return net.requires_grad_(False).eval()
def features():
    a,b,m=[torch.from_numpy(np.load(f,mmap_mode='c'))for f in (prior/'vocab.npy',second/'keys.npy',bank/'book.npy')]
    assert len(m)>=len(a)==len(b)
    return torch.cat([a*6,b*6,m[:len(a)]*4],dim=1)
