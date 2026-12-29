"""Fit a small keyed memory on teacher-only anchors unused by its generating head."""
from x_shared import *
from x_slots import Head,features,ownership
from x_keys import keys,index,sizes,K
import torch,numpy as np
from torch.nn import functional as F
torch.set_num_threads(3)
class Stats:
    def __init__(self):
        self.n=np.zeros(K*K*48,'f8')
        self.events=np.zeros((len(self.n),K+1),'f8')
    def update(self,idx,low,high,w):
        # Integral over every random-number bin, represented by differences, with partial bins.
        key=idx.numpy().reshape(-1)
        w=w.numpy().reshape(-1)
        np.add.at(self.n,key,w)
        for sign,x in ((1,low),(-1,high)):
            a=(x.clamp(0.,1.)*K).numpy().astype('f8').reshape(-1)
            j=a.astype('i4')
            np.add.at(self.events,(key,j),sign*w*(1.-(a-j)))
            np.add.at(self.events,(key,np.minimum(j+1,K)),sign*w*(a-j))
    def finish(self):
        y=self.events[:,:K].cumsum(1)
        assert np.min(y)>-1.e-4 and np.max(y-self.n[:,None])<.0001
        y=np.maximum(0,y).reshape(K*K,4,12,K)
        n=self.n.reshape(K*K,4,12,1)
        total=n.sum((1,2))
        p=y.sum((1,2))/total.clip(min=1.e-12)
        # Keep a probability-only fallback for unobserved cells.
        fallback=np.square((np.arange(K*K)//K+.5)/K)[:,None]
        p=np.where(total>0,p,fallback)
        r=(y.sum(2)+64*p[:,None])/(n.sum(2)+64)
        t=(y.sum(1)+64*p[:,None])/(n.sum(1)+64)
        joint=(y+36*r[:,:,None,:]+36*t[:,None,:,:])/(n+72)
        return {k:torch.tensor(x.reshape(-1,K),dtype=torch.float32)for k,x in dict(plain=p,lexical=t,change=r,joint=joint).items()}
def arrays():
    a=read(prior16/'dataset.json')
    assert not a['overlap']and sha(root/'x_slots.py')==read(prior16/'models.json')['reader']
    path=scratch.parent/prior16.name/'features'
    def field(k):
        f=path/(k+'.npy')
        assert sha(f)==a['files'][k]
        return torch.from_numpy(np.load(f,mmap_mode='c'))
    fs={k:field(k) for k in ('fold','ordered','ids','teacher','end','prior','signal','depth')}
    perm=read(scale/'fit01/assignment.json')['order']
    assert sorted(perm)==list(range(64))
    other=torch.tensor(np.isin(np.arange(73728)//1152,perm[32:]))
    fold=fs['fold']
    fit=(other & (fold<3)).nonzero().flatten()
    held=(fold==3).nonzero().flatten()
    assert len(fit)==35328 and len(held)==3072
    return fs,fit,held
def net(kind,is_train):
    if is_train:
        rank=7 if kind=='G3'else 6
        note=read(scale/'fit01'/f'check-{rank}.json')
        assert note['arm']==kind and note['limit']==32 and note['repeat']==1 and note['seed']==14000
        ck=scale/'fit01/labels'/f'{rank:02d}.npz'
    else:
        note=read(prior16/'models.json')['arms'][kind]
        ck=prior16/(kind+'.npz')
    assert sha(ck)==note['sha']
    m=Head(kind)
    with np.load(ck)as data:m.load_state_dict({k:torch.from_numpy(v)for k,v in data.items()})
    return m.eval(),note['sha']
def batch(j,pool,model,feat,fs,noise):
    words=fs['ordered'][j]
    c=fs['ids'][j,pool];d=fs['depth'][j,None].expand(-1,16)
    a=fs['signal'][j,:,pool].float()
    proposal=model.score(words[:,:,:6],c,d,F.pad(a,(0,18)),words,feat)
    y=fs['teacher'][j,:,pool].float().exp()
    hi=fs['end'][j,:,pool].float()
    left=(hi-y).clamp_min(0)
    gap=(left-F.pad(hi[:,:,:-1],(1,0))).clamp_min(0)
    raw=fs['prior'][j].float()
    importance=(raw*.55).softmax(1)[:,:,None]
    z=noise[j]
    for mode in range(2):
        if mode==0:prior=raw.softmax(1)[:,:,None]
        else:prior=(raw*.72+z[:,:16]*.85).softmax(1)[:,:,None]
        mix=(prior*y).sum(1,keepdim=True)
        gaps=(prior*gap).sum(1,keepdim=True)
        b=mix.clamp_min(1.e-15).log()
        if mode:b=b*(1+z[:,32,None,None]*.15).clamp(.6,1.5)+z[:,None,16:32]*.7
        delta=ownership(proposal,prior,'G')
        estimate=(b+delta).softmax(2)*mix.sum(2,keepdim=True)
        lo=(estimate+gaps).cumsum(2)-estimate
        # Use the actual post-normalization log change, in ID order.
        change=(b+delta).log_softmax(2)-b.log_softmax(2)
        cell=keys(lo,estimate,change,a[...,0],a[...,3:5].amax(-1))
        yield mode,cell,lo,estimate,left,hi,importance,d
def check(stats):
    g=torch.Generator().manual_seed(23)
    p=torch.rand(128,generator=g);l=torch.rand(128,generator=g)*(1-p)
    w=torch.rand(128,generator=g)
    ix=torch.randint(0,5,(128,),generator=g)
    stats.update(ix,l,l+p,w)
    ref=torch.arange(K)[None,:]/K
    expected=(torch.minimum(ref+1/K,(l+p)[:,None])-torch.maximum(ref,l[:,None])).clamp_min(0)*K
    err=0.
    for i in range(5):
        a=(expected*w[:,None])[ix==i].sum(0).numpy()
        b=stats.events[i,:K].cumsum()
        err=max(err,float(np.abs(a-b).max()))
    assert err<1.e-5
    return err
def evaluate(b,stat,book):
    mode,cell,lo,p,l,h,w,d=b
    u=(torch.arange(K)+.5)/K
    target=((torch.minimum(h[...,None],u+.5/K)-torch.maximum(l[...,None],u-.5/K))*K).clamp_min(0.)
    z=p[...,None]
    raw=z+.65*((((lo+p)[...,None]-u)/.08).sigmoid()-((lo[...,None]-u)/.08).sigmoid()-z)
    old=torch.where((d<4)[:,:,None,None],raw,z)
    def value(k,v):
        # Integrate teacher probability caught by the predicted first and first two candidates.
        best=v.topk(2,2).indices
        hit=target.gather(2,best)
        sq=(v.square()-2*v*target).sum(2)
        row=torch.stack([hit[:,:,0].mean(-1),hit.sum(2).mean(-1),sq.mean(-1)],2)
        stat.setdefault(str(mode)+'_'+k,[]).append((w*row).sum(1))
    value('old',old)
    for key in sizes:
        observed=book[key][index(key,*cell)]
        value(key,observed)
        value(key+'_half',(observed+old)*.5)
        if key=='joint':
            scrambled=book[key][index(key,cell[0],cell[1].roll(1,1),cell[2].roll(1,1))]
            value('shift',scrambled)
@torch.no_grad()
def run(kind):
    assert kind in ('G0','G3')
    err=check(Stats())
    fs,train,held=arrays()
    feat=features()
    bank=Stats()
    first,source=net(kind,True)
    noise=torch.from_numpy(np.random.default_rng(150216).standard_normal((73728,34),dtype='f4'))
    print(now(),kind,'TRAIN',flush=True)
    for pool in range(3):
        for j in train.split(192):
            for mode,cell,lo,p,l,h,w,d in batch(j,pool,first,feat,fs,noise):
                bank.update(index('joint',*cell),l,h,w.expand_as(p)*16)
        print(now(),kind,'pool',pool,flush=True)
    book=bank.finish()
    for k,t in book.items():assert torch.isfinite(t).all()and t.min()>=0 and t.max()<=1.0001
    stat={}
    final,weights=net(kind,False)
    noise=torch.from_numpy(np.random.default_rng(16122026).standard_normal((73728,34),dtype='f4'))
    for pool in range(3):
        for j in held.split(128):
            for b in batch(j,pool,final,feat,fs,noise):evaluate(b,stat,book)
    def avg(items):return torch.cat(items).mean(0).tolist()
    report={k:avg(v)for k,v in stat.items()}
    choices={k:[.5*(a+b)for a,b in zip(report['0_'+k],report['1_'+k])] for k in ('old','plain','lexical','change','joint','shift','plain_half','joint_half')}
    dst=root/(kind+'-table.npz')
    with dst.open('xb')as out:np.savez(out,**{k:t.numpy() for k,t in book.items()})
    put(root/(kind+'-recall.json'),dict(data=sha(prior16/'dataset.json'),src=sha(root/'x_distill.py'),keys=sha(root/'x_keys.py'),generator=source,weights=weights,
          table=sha(dst),train=len(train),validation=len(held),err=err,counts=int((bank.n>0).sum()),scores=report,means=choices))
    print(now(),choices,flush=True)
if __name__=='__main__':run(sys.argv[1])
