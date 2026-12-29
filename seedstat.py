from pathlib import Path
import numpy as np,json,gzip,time,sys
path=Path(__file__).resolve().parent/'seeds'
bank=json.load(gzip.open(path/'0/inputs.json.gz'))
def run():
 total=0;out={};rng=np.random.default_rng(20261217)
 for side in ['dspine','dflash2']:
  rec={}
  for f in path.glob('*/results/'+side+'/*.json'):
   v=json.load(open(f));j=v['index'];assert j not in rec and v['matched_output'] and v['seed']==bank[j]['seed'] and v['id']==bank[j]['id'] and len(v['arms'])==5 and v['performance_cap']==2048
   rec[j]={k.split('-')[1]:[a['generated_tokens'],a['rounds'],a['proposed_nodes'],a['elapsed_s']]for k,a in v['arms'].items()}
  out[side]={};total+=len(rec)
  for g in [0,1,2,3]:
   ix=sorted(i for i in rec if g==3 or i//256==g)
   if not ix:continue
   data={k:np.array([rec[i][k]for i in ix],float) for k in ['Q','R','NoTable','A6','Parent']}
   res={}
   def stats(a):
    t,r,n,s=a.sum(axis=0);assert n<=7*r
    return [(t-len(a))/r,t/s,n/r]
   for k,a in data.items():res[k]=stats(a)
   print(side,g,len(ix),*(round(res[k][0],4) for k in data),flush=True)
   if len(ix)==768:
    idx=rng.integers(0,256,(3000,256))
    def boot(a):
     t,r,n,s=a.reshape(3,256,4).sum(0)[idx].sum(1).T
     return (t-768)/r,t/s
    for k,b in [('Parent','NoTable'),('Parent','A6'),('A6','NoTable'),('R','Q')]:
     v,w=boot(data[k]);p,q=boot(data[b])
     res[k+'-'+b]=[np.quantile(z,[.025,.975]).tolist() for z in (v-p,100*(w/q-1))]
   out[side][g]=dict(n=len(ix),metrics=res)
 (path/'summary.json').write_text(json.dumps(out,indent=2))
 return total
while True:
 count=run()
 bad=[f for f in path.glob('*/adapter-node*.exit')if f.stat().st_size and json.load(open(f))]
 if bad:print('failed',bad);break
 if count==1536 or len(sys.argv)==1:break
 time.sleep(480)
