from x_shared import root,sha,read
import torch,numpy as np
from itertools import product
setting=6
buffer={}
class Event:
    def __init__(self,device,blend=1.):
        self.blend=blend
        model='G3'
        key=(model,str(device))
        if key not in buffer:
            path=root/(model+'-table.npz')
            assert sha(path)==read(root/(model+'-recall.json'))['table']
            with np.load(path)as z:table=z['plain']
            assert table.shape==(1024,32)and np.isfinite(table).all()
            # Empty rows have constant fallback. Do not interpolate toward a synthetic neighbor.
            valid=np.ptp(table,axis=1)>1.e-7
            a=np.stack([table*valid[:,None],np.broadcast_to(valid[:,None],table.shape)],axis=-1)
            buffer[key]=(torch.tensor(table,device=device),torch.tensor(a.reshape(-1,2),device=device),torch.tensor(list(product([0,1],repeat=3)),device=device).long())
        self.table,self.memory,self.corner=buffer[key]
    def compute(self,p,d,lo,prob,u):
        if self.blend==0.:
            self.snapshot=p,d,lo,prob,u,p
            return p
        q=prob.clamp(0,1).sqrt()*32
        c=(lo+.5*prob)*32
        r=u*32
        nearest=q.long().clamp(0,31)*1024+c.long().clamp(0,31)*32+r.long().clamp(0,31)
        base=self.table.flatten().index_select(0,nearest.flatten()).reshape(p.shape[0],16)
        if setting!=1:
            xyz=torch.stack((q,c,r.expand_as(c)),2)
            center=(xyz-.5).clamp(0.,31.)
            low=center.long()
            f=center-low.float()
            address=(low[:,:,None,:]+self.corner[None,None,:,:]).clamp_max(31)
            idx=address[...,0]*1024+address[...,1]*32+address[...,2]
            weights=torch.where(self.corner[None,None,:,:]>0,f[:,:,None,:],1.-f[:,:,None,:])
            w=weights[...,0]*weights[...,1]*weights[...,2]
            pair=self.memory.index_select(0,idx.flatten()).reshape(p.shape[0],16,8,2)
            values=(w[:,:,:,None]*pair).sum(2)
            value=torch.where(values[...,1]>.01,values[...,0]/values[...,1].clamp_min(.01),base)
        else:value=base
        y=torch.where(d[:,None]>0,p+self.blend*(value-p),p)
        self.snapshot=p,d,lo,prob,u,y
        return y

class Lookup:
    def __init__(self,device,blend):
        self.blend=blend
        key=('lut',str(device))
        if key not in buffer:
            from pathlib import Path
            path=Path(__file__).with_name('lookup192.npy')
            assert sha(path)=='2fb032cd0236e4a15ec884c9af674635401662b6722af6544d4e052a91efd0af'
            a=np.load(path)
            assert a.shape==(192,192,192)and np.isfinite(a).all()
            buffer[key]=torch.tensor(a.reshape(-1),device=device)
        self.lookup=buffer[key]
    def compute(self,p,d,lo,prob,u):
        q=(prob.clamp(0,1).sqrt()*192).long().clamp(0,191)
        c=((lo+.5*prob)*192).long().clamp(0,191)
        r=(u*192).long().clamp(0,191)
        idx=(q*192+c)*192+r
        v=self.lookup.index_select(0,idx.flatten()).reshape(p.shape[0],16)
        return torch.where((d[:,None]>0)&(v>=0),p+self.blend*(v-p),p)
