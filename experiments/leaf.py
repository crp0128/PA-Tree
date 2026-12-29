from pathlib import Path
import os,ctypes as c
exec(Path('fit.py').read_text().split("a,g,t,d,index,side=features(tr)")[0])
tree=c.CDLL('./collect/0/path.so').path_tree
tree.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_double,c.c_double,c.c_double,c.c_void_p]
tree.restype=c.c_int
stop=np.asarray(json.loads(Path('/mnt/sfsturbo/pa-tree-user/inputs/Qwen3.8-27B/generation_config.json').read_text())['eos_token_id'],dtype='i').reshape(-1)
out=np.zeros(24,dtype='i')
def choose(x,r,detail=False):
 k=tree(x.ctypes.data,stop.ctypes.data,len(stop),7,3,1.30,.5,0,out.ctypes.data)
 assert 1<=k<=3
 tokens=x[:112].reshape(7,16)
 gold=tuple(int(t[i]) if i<16 else -1 for t,i in zip(tokens,r))
 leaves=[tuple(out[j*8+1:j*8+1+out[j*8]]) for j in range(k)]
 prefix={p[:d] for p in leaves for d in range(1,len(p)+1)}
 assert len(prefix)==7
 n=sum(gold[:d] in prefix for d in range(1,8))
 if not detail:return n
 if n>=7:return (n,0,0,0,0)
 if r[n]==16:return (n,1,0,0,0)
 for remove in leaves:
  if remove==gold[:n]:continue
  new=prefix-{remove}|{gold[:n+1]}
  if len(new)==7 and sum(p not in {t[:-1]for t in new}for p in new)<=3:
   s=x[119:].reshape(3,7,16)[min(2,r[n-1]) if n else 0,n]
   return (n,0,1,int(r[n]==0),int((s>s[r[n]]).sum()<2))
 return (n,0,0,0,0)
q,p,r,st,ret,v,side=extract(tr)
d=np.broadcast_to(np.arange(7),r.shape)
key=lambda z,s,h:np.minimum(11,(z*12).astype(int))+12*((h>=3)*3+np.minimum(2,np.arange(16)))+72*s
n=np.array([choose(x,r0) for x,_,r0 in tr])
actual=(d<=n[:,None])&v
print('eligible, reached',v.sum(),actual.sum(),flush=True)
x,ss,rr=map(np.stack,zip(*va))
def report(tab,label):
 y=x.copy()
 z=y[:,119:].reshape(-1,3,7,16)
 z[:,:,1:]*=tab[key(z[:,:,1:],np.arange(3)[None,:,None,None],np.arange(1,7)[None,None,:,None])]
 res=np.array([choose(w,r0,True)for w,r0 in zip(y,rr)])
 for j in range(2):
  g=res[ss==j];print(label,j,len(g),g[:,0].mean(),g.sum(0).tolist(),flush=True)
report(np.ones(288),'base')
for m in (v,actual):
 ix=key(q[m],st[m,None],d[m,None])
 count=lambda w:np.bincount(ix.ravel(),weights=w.ravel(),minlength=288)
 tab=np.clip((count(r[m,None]==np.arange(16))+30)/(count(q[m])+30),.55,1.65)
 report(tab,'reachable' if m is v else 'actual')
 if m is actual:np.save('actual.npy',tab)

