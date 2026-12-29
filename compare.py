from pathlib import Path
import json,time,numpy as np,gzip
root=Path('nineplain')
orig=Path('../v2-opt-20261216/nineA6')
bank=json.load(gzip.open(root/'0/inputs.json.gz'))
test={tuple(q['tokens'])for q in json.load(gzip.open('online/0/inputs.json.gz'))}
assert len(bank)==3030 and len(test)==256
out={'time':time.strftime('%Y-%m-%d %H:%M'),'methods':['native','NoTable','Parent','A6']}
for side in ('dspine','dflash2'):
 files={int(f.stem):f for f in orig.glob('?/results/'+side+'/*.json')}
 cur=list(root.glob('?/results/'+side+'/*.json'))
 rows={};diff=[]
 for f in cur:
  if not f.stat().st_size:continue
  i=int(f.stem);x=json.loads(f.read_bytes());y=json.loads(files[i].read_bytes())
  assert i not in rows and x['matched_output'] and y['matched_output']
  assert x['performance_cap']==y['performance_cap']==2048
  assert all(x[k]==y[k]==bank[i][k]for k in ('id','seed','dataset'))
  arms=[y['arms']['native-draftgraph'],x['arms']['interval-NoTable-fast-onepass'],x['arms']['interval-Parent-fast-onepass'],y['arms']['interval-A6-fast-onepass']]
  if len({v['output_sha256']for v in arms})!=1:diff.append(i)
  rows[i]=[[v[k]for k in ('generated_tokens','rounds','proposed_nodes','elapsed_s')]for v in arms]
 def stats(a):
  t,r,n,s=a.sum(axis=0).T
  assert (n<=7*r).all()
  return np.stack([(t-len(a))/r,n/r,t/s],axis=-1)
 res={'mismatch':diff}
 for group in ['all','other']+sorted(set(q['dataset']for q in bank)):
  idx=sorted(i for i in rows if group=='all' or (group=='other' and tuple(bank[i]['tokens']) not in test) or bank[i]['dataset']==group)
  if not idx:continue
  a=np.array([rows[i] for i in idx],dtype=float)
  val=stats(a)
  res[group]={'n':len(a),'stats':val.tolist()}
  if group=='all':print(side,len(a),len(diff),val.round(5).tolist(),flush=True)
  if len(rows)==3030 and group in ('all','other'):
   rng=np.random.default_rng(1217)
   sim=np.array([stats(a[rng.integers(len(a),size=len(a))]) for _ in range(2000)])
   res[group]['ci']=[np.quantile(sim[:,2,0]-sim[:,b,0],[.025,.975]).tolist()for b in [0,1,3]]
 out[side]=res
(root/'compare.json').write_text(json.dumps(out,ensure_ascii=False))

