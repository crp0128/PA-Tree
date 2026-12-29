"""M0O1-fast with teacher-only conditional logit update before the original CDF."""
import torch,numpy as np
from torch.nn import functional as F
plans={}
class DeviceBins:
    def __init__(self,router,kind,device):
        self.kind=kind
        if kind not in ('M0O1','O0','G','MID'):
            self.steps=torch.arange(7,dtype=torch.long,device=device)
            self.cuts=torch.tensor(router.group['cuts']+[[0.,0.]]*3,device=device)
            self.taus=torch.tensor(router.group['tau']+[[router.scale]*3]*3,device=device)
        if kind in ('G','MID','VH','VF'):
            from vlut import Lookup as Event
            self.event=Event(device,.5 if kind in ('MID','VH') else 1.)
        self.use=False
        self.is_slot=False

        self.selector=router.selector
        self.mix=router.mix
        self.scale=router.scale
        self.w={k:{q:torch.tensor(v.copy(),device=device)for q,v in obj.items()}
                for k,obj in router.weights[kind if kind in ('B','D')else 'M0O1'].items()}
        self.index=torch.tensor([[1,16,256,4096,65536,1048576]],device=device,dtype=torch.long)
        self.payload=torch.zeros(103,device=device,dtype=torch.int32)
    def copy(self,seq,draw):
        fields=np.empty(103,np.int32)
        fields[:96]=([-1]*96+seq[-96:])[-96:]
        fields[96:]=np.asarray(draw,np.float32).view(np.int32)
        self.payload.copy_(torch.from_numpy(fields))
    def logits(self,k,x):
        w=self.w[k]
        h=F.linear(x,w['0.weight'],w['0.bias'])
        return F.linear(h*torch.sigmoid(h),w['2.weight'],w['2.bias']).squeeze(-1)
    def score(self,c,base,nodes,mass,router):
        recent=self.payload[:96].long()
        u=self.payload[96:].view(torch.float32)
        sparse=nodes is None
        if sparse:
            d=self.steps
            code=self.alt if hasattr(self,'alt') else torch.zeros_like(d)
        else:
            d=F.pad(nodes[:96,0],(1,0))
            code=F.pad(nodes[:96,1],(1,0))
        device=base.device
        row=d[:,None]-1-torch.arange(6,device=device)[None,:]
        rank=(code[:,None]//self.index)%16
        ix=(row.clamp_min(0)*16+rank).flatten()
        pa=c.flatten().index_select(0,ix).view(-1,6).long()
        latest=recent.index_select(0,(row.clamp_max(-1)+96).flatten()).view(-1,6)
        history=torch.where(row>=0,pa,latest)
        parents=torch.where(row>=0,pa,-1)
        past=history[:,:4].flip(1)
        choice=c.index_select(0,d).long()
        tick=base.index_select(0,d)
        p=tick.exp()
        m=choice[:,:,None]==recent[None,None,:]
        count=m.float().sum(-1).log1p()
        freq=[]
        match=torch.ones_like(m)
        for i in range(3):
            left=F.pad(recent[:95-i],(i+1,0),value=-2)
            match=match & (left[None,None,:]==history[:,i,None,None])
            freq.append((match&m).float().sum(-1).log1p())
        pos=torch.arange(16,device=device,dtype=torch.float32)[None,:]
        depth=d.float()[:,None]
        avg=(rank*(row>=0).long()).sum(-1,keepdim=True).float()/(16*depth.clamp_min(1.))
        blank=torch.zeros_like(p)
        panel=torch.stack([v.expand_as(p)for v in [
           torch.ones_like(p),depth/6,pos/15,1./(pos+1.),tick/8,p,p[:,:1],(tick[:,:1]-tick)/8,avg,
           avg*p,p*depth/6,depth*pos/90,count,(choice==history[:,:1]).float(),
           (choice[:,:,None]==parents[:,None,:]).any(-1).float(),*freq,blank,blank,blank,blank,blank,
           (choice[:,:,None]==self.selector.stop).any(-1).float(),(recent>=0).float().sum()/96,blank]],dim=2)
        parts=torch.zeros_like(panel[:,:,:3])
        kind=self.kind
        if getattr(self,'share',False):
            prior=torch.cat((tick[:7],self.selector._other(tick[:7],d[:7],None)[:,None]),1)
            ids,order=choice[:7].sort(1)
            w=prior.softmax(1)
            v=w[:,:16].gather(1,order)
            t=w[:,16:]
            lo=F.pad(ids,(1,0))
            hi=F.pad(ids,(0,1),value=250000)
            mask=hi>lo+1
            mask=torch.cat((hi[:,:1]>0,mask[:,1:-1],torch.ones_like(mask[:,:1])),1)
            gap=torch.stack([a.expand_as(lo)for a in [
                lo.float().log1p()/13,hi.float().log1p()/13,(hi-lo-1).clamp_min(0).float().log1p()/13,
                lo.float()/250000.,hi.float()/250000.,torch.arange(17,device=device,dtype=torch.float32)[None,:]/16.,
                t,depth[:7]/6.,F.pad(v,(1,0)),F.pad(v,(0,1))]],2)
            if sparse:mask[:,-1]=ids[:,-1]<248319
            order=order.repeat(3,1)
            v=v.repeat(3,1)
            t=t.repeat(3,1)
            gap=gap.repeat(3,1,1)
            mask=mask.repeat(3,1)
        else:
            prior=torch.cat((tick,self.selector._other(tick,d,None)[:,None]),1)
            ids,order=choice.sort(1)
            w=prior.softmax(1)
            v=w[:,:16].gather(1,order)
            t=w[:,16:]
            lo=F.pad(ids,(1,0))
            hi=F.pad(ids,(0,1),value=250000)
            mask=hi>lo+1
            mask=torch.cat((hi[:,:1]>0,mask[:,1:-1],torch.ones_like(mask[:,:1])),1)
            gap=torch.stack([a.expand_as(lo)for a in [
                lo.float().log1p()/13,hi.float().log1p()/13,(hi-lo-1).clamp_min(0).float().log1p()/13,
                lo.float()/250000.,hi.float()/250000.,torch.arange(17,device=device,dtype=torch.float32)[None,:]/16.,
                t,depth/6.,F.pad(v,(1,0)),F.pad(v,(0,1))]],2)
            if sparse:mask[:,-1]=ids[:,-1]<248319
        b=parts.gather(1,order[:,:,None].expand(-1,-1,3))
        g=torch.cat((gap,F.pad(b,(0,0,1,0)),F.pad(b,(0,0,0,1))),2)
        tk=v.clamp_min(1.e-8).log()+4.*self.logits('token_net',torch.cat((panel,parts),-1)).tanh().gather(1,order)
        gp=t.clamp_min(1.e-8).log()-mask.float().sum(1,keepdim=True).log()+self.logits('gap_net',g)
        gp=gp.masked_fill(~mask,-torch.inf)
        joint=torch.stack((gp,F.pad(tk,(0,1))),2).flatten(1)[:,:33].softmax(1)
        self.joint=joint
        cdf=joint.cumsum(1)
        center=u.index_select(0,d)[:,None]
        scale=.08
        mix=torch.where(d[:,None]>0,.65,.85)
        compat=((cdf[:,1::2]-center)/scale).sigmoid()-((cdf[:,0:-1:2]-center)/scale).sigmoid()
        p=joint[:,1::2]
        p=p+(depth<4).float()*mix*(compat-p)
        # Scores below are DP edge utilities, not the sampling or verifier probabilities.
        if kind in ('G','MID','VH','VF'):
            p=self.event.compute(p,d,cdf[:,0:-1:2],joint[:,1::2],center)
        if not sparse:p=p*torch.where(d[:,None]>0,1.30,1.)
        return torch.zeros_like(p).scatter_(1,order,p)
