import numpy as np,glob,json,sys
from pathlib import Path
# calibration rows conditional on the preceding target sequence being reachable
tr=[];va=[]
for f in sorted(glob.glob('collect/*/*.npz')):
 i=int(Path(f).stem.split('-')[-1]);side=int('dflash' in f)
 with np.load(f) as z:
  x=z['panel'];y=z['answer'];o=z['offset']
 for a,j in zip(x,o):
  if len(y)-j<7:continue
  ids=a[:112].reshape(7,16);s=a[119:].reshape(3,7,16)
  gold=ids==y[j:j+7,None];r=np.where(gold.any(1),gold.argmax(1),16)
  (tr if i<120 else va).append((a,side,r))
print('blocks',len(tr),len(va))
def extract(rows):
 x,side,r=map(np.stack,zip(*rows))
 scores=x[:,119:].reshape(-1,3,7,16)
 prior=x[:,112:119]
 # greedy continuation conditional on the actual predecessor
 st=np.minimum(2,np.pad(r[:,:-1],((0,0),(1,0))))
 q=scores[np.arange(len(x))[:,None],st,np.arange(7)]
 success=q.argmax(-1)==r
 ret=np.zeros_like(r,dtype=float)
 for j in range(5,-1,-1):ret[:,j]=success[:,j+1]*(1+ret[:,j+1])
 valid=np.cumprod(np.pad(r[:,:-1]<16,((0,0),(1,0)),constant_values=True),1).astype(bool)
 return q,prior,r,st,ret,valid,side
def features(rows):
 q,p,r,st,ret,v,side=extract(rows)
 d=np.broadcast_to(np.arange(7),p.shape)[v]
 b=np.minimum(11,(q[v]*12).astype(int))
 rank=np.minimum(2,np.arange(16))
 gold=(r[v,None]==np.arange(16))
 group=(d[:,None]>=3)*3+rank
 base=group*12+b
 conf=np.minimum(3,(p[v]*4).astype(int))
 return q[v],gold,ret[v],d,[base+72*st[v,None],base+72*conf[:,None],base+72*st[v,None]],side[:,None].repeat(7,1)[v]
a,g,t,d,index,side=features(tr)
v,h,u,e,k,sv=features(va)
out=np.ones((3,288),dtype='f')
for m in range(3):
 idx=index[m].ravel()
 count=lambda w:np.bincount(idx,weights=w.ravel(),minlength=288)
 sup=count(g);expected=count(a)
 if m<2:
  scale=(sup+30)/(expected+30)
 else:
  # extra hits after this edge, centered against the mean at its depth band
  payoff=count(g*(1+t[:,None]))
  mean=np.array([payoff.reshape(4,2,36)[:,j].sum()/sup.reshape(4,2,36)[:,j].sum() for j in range(2)])
  scale=(payoff+50)/(sup*mean[np.arange(288)//36%2]+50)
 out[m]=np.clip(scale,.55,1.65)
 print(m,'multiplier',out[m].min(),out[m].max())
def stats(q):
 j=q.argmax(1);z=h[np.arange(len(h)),j]
 print('top1,greedy return',*[np.round([z[sv==b].mean(),(z*(1+u))[sv==b].mean()],5).tolist() for b in (0,1)])
stats(v)
for m in range(3):stats(v*np.where(e[:,None]>0,out[m][k[m]],1))
if len(sys.argv)>1:
 assert len(glob.glob('collect/*/*.npz'))==320
 out.tofile('coef.bin')
 np.save('coef.npy',out)

