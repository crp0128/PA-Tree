from x_distill import *
import ctypes
from x_slots import blobs,reference,tables,padded
class Grid:
 def __init__(self,k,g,frac):
    self.k=k;self.g=g;self.frac=frac
    self.n=np.zeros(k*k*g);self.events=np.zeros((len(self.n),k+1))
 def key(self,p,lo,d):
    k=self.k
    w=(p.clamp(0,1).sqrt()*k).long().clamp(0,k-1)
    c=((lo+.5*p)*k).long().clamp(0,k-1)
    group=((d[:,0].long()-1)//2).clamp(0,self.g-1)
    return w*k+c+group[:,None,None]*k*k
 def add(self,b,j):
    mode,cell,lo,p,l,h,w,d=b
    mask=j%self.frac==0
    key=self.key(p,lo,d)[mask].numpy().ravel()
    ww=w.expand_as(p)[mask].numpy().ravel().astype('f8')
    self.n+=np.bincount(key,ww,minlength=len(self.n))
    for sign,z in [(1,l),(-1,h)]:
        a=(z[mask].clamp(0,1)*self.k).numpy().ravel().astype('f8')
        ix=a.astype('i4')
        for q,v in [(ix,1-(a-ix)),(np.minimum(ix+1,self.k),a-ix)]:
            self.events+=np.bincount(key*(self.k+1)+q,sign*ww*v,minlength=self.events.size).reshape(self.events.shape)
 def finish(self):
    k=self.k
    n=self.n
    prob=self.events[:,:k].cumsum(1).clip(0)/n[:,None].clip(1.e-12)
    assert prob.max()<1.0001
    self.table=torch.from_numpy(prob.astype('f4'))
    self.n=torch.from_numpy(n.astype('f4'))
    self.stat=[]
    return dict(ncells=len(n),seen=int((n>0).sum()),gt64=int((n>=64).sum()),bytes=4*k*len(n))
 def lookup(self,p,lo,d,u,old):
    k=self.k
    key=self.key(p,lo,d)
    n=self.n[key]
    self.stat.append(torch.stack([(n==0).float().mean(),(n<64).float().mean(),((n<64)*p).sum()/p.sum()]))
    group=key//(k*k)
    a=(p.clamp(0,1).sqrt()*k-.5).clamp(0,k-1)
    c=((lo+.5*p)*k-.5).clamp(0,k-1)
    r=(u*k-.5).clamp(0,k-1)
    def pair(x):
        low=x.long();f=x-low
        return [(low,1-f),((low+1).clamp_max(k-1),f)]
    x=s=z=t=0
    for i,wi in pair(a):
        for j,wj in pair(c):
            idx=group*k*k+i*k+j
            cnt=self.n[idx]
            w=(wi*wj*(cnt>0))[...,None]
            rows=self.table[idx]
            val=sum(wr*rows[...,m] for m,wr in pair(r))
            x=x+w*val;s=s+w
            wf=w*(cnt/(cnt+64))[...,None]
            z=z+wf*val;t=t+wf
    return torch.where(s>.01,x/s.clamp_min(.01),old),z+(1-t)*old
torch.set_num_threads(3)
out=prior16/'features'
worker=ctypes.CDLL(str(out/'match.so')).links
worker.restype=None;worker.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5
maps=[np.load(f,mmap_mode='r')for f in blobs()]
m,bigram,skip,prefix,col,tri=maps
address=np.load(H/'inputs/index.npy')
V=sourcejob/'episodes-online-20261215'
count=np.load(V/'counts.npy',mmap_mode='r')
glob=np.load(previous/'global.npy',mmap_mode='r')

feat=features()
first,_=net('G3',True)
def prepare(z):
        h,c,y,end,dep,q,p=[np.ascontiguousarray(z[k])for k in ('h','ids','labels','end','depth','path','prior')]
        n=len(q);fold=np.ones(n,dtype='i4')
        q=q[:,:,::-1].copy().astype('i4');dep=dep.astype('i4');c=c.astype('i4');h=h.astype('i4')
        assert q.shape==(n,16,6)and c.shape==(n,3,16)and y.shape==end.shape==(n,16,3,16)
        assert np.isfinite(y).all()and np.isfinite(p).all()and np.isfinite(end).all()
        assert (np.diff(c,axis=2)>0).all()
        ordered=np.empty((n,16,18),'i4')
        for j in range(1,7):
            idx=dep==j
            ordered[idx,:,:j]=q[idx,:,:j]
            ordered[idx,:,j:16]=h[idx,None,j-16:][:,:,::-1]
        assert np.array_equal(ordered[:,:,:6],q) and ordered[:,:,:16].min()>=0
        v=m[q[:,:,:2]];u=padded(v).astype('i8')
        ordered[:,:,16]=v[:,:,0];ordered[:,:,17]=address[prefix[u[:,:,1],u[:,:,0]]]
        seen=np.zeros((n,16,48,2),'f4')
        worker(n,*[x.ctypes.data for x in (h,q,c,dep,seen)])
        for ix in (0,n-1):
            te=reference(q[ix],np.tile(c[ix].flatten(),(16,1)),h[ix][h[ix]>=0],np.repeat(dep[ix],16))
            assert np.array_equal(te,seen[ix])
        cs=c.reshape(n,48)
        base=tables(q.reshape(-1,6),np.repeat(cs,16,axis=0),*maps).reshape(n,16,48,3)
        left=u[:,:,:1];r=col[left,m[cs][:,None,:]].astype('i8')
        signal=np.concatenate((base,seen,glob[left,r],count[left*512+r][...,None]),axis=3)
        assert signal.shape==(n,16,48,8)and np.isfinite(signal).all()

        return {k:torch.from_numpy(np.ascontiguousarray(o)) for k,o in dict(ordered=ordered,ids=c,teacher=y,end=end,prior=p,signal=signal.astype('f2').reshape(n,16,3,16,8),depth=dep,fold=fold).items()}
@torch.no_grad()
def run():
 test=len(sys.argv)>1
 grid={k:Grid(64,1,1) for k in ('on','off','mix')}
 for i in range(1 if test else 32):
    noise=torch.from_numpy(np.random.default_rng(150216+i).standard_normal((1104,34),dtype='f4'))
    for mode in ('off','on'):
        if test:z=dict(np.load(prior16/'labels01/labels/00.npz'))
        else:
            z=dict(np.load(Path(mode)/f'input{i}.npz'));z.update(np.load(Path(mode)/f'labels{i}.npz'))
        fs=prepare(z)
        for pool in range(3):
            for j in torch.arange(48 if test else 1104).split(96):
                for b in batch(j,pool,first,feat,fs,noise):
                    grid[mode].add(b,j)
                    mask=j%2==int(mode=='on')
                    grid['mix'].add((b[0],None,*[t[mask]for t in b[2:]]),j[mask])
    print('done',i,flush=True)
 for tag,w in grid.items():
    print(tag,w.finish(),flush=True)
    if test:continue
    dst=Path(tag);dst.mkdir(exist_ok=True)
    np.savez(dst/'grid-options.npz',**{'64g1f1':w.table.numpy(),'64g1f1n':w.n.numpy()})
    interpolate(dst)
def interpolate(dst):
    with np.load(dst/'grid-options.npz')as z:
     v=z['64g1f1'].reshape(64,64,64)
     valid=(z['64g1f1n']>0).reshape(64,64,1)
    k=192
    x=np.clip((np.arange(k,dtype='f4')+.5)*64/k-.5,0,63)
    lo=x.astype('i');hi=np.minimum(lo+1,63);f=x-lo.astype('f4')
    def interp(v,axis):
     a=np.moveaxis(v,axis,-1)
     return np.moveaxis(a[...,lo]*(1-f)+a[...,hi]*f,-1,axis)
    w=interp(interp(valid.astype('f4'),0),1)
    q=interp(interp(interp(v,0),1),2)
    a=np.where(w>.01,q/np.maximum(.01,w),-1)
    assert np.isfinite(a).all()and a.max()<1.00001
    assert np.max(abs(a[1::3,1::3,1::3][valid[:,:,0]]-v[valid[:,:,0]]))<1.e-6
    np.save(dst/'lookup192.npy',a)
    print('OK',a.shape,a.nbytes)
run()
