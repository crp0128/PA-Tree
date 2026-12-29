from pathlib import Path
import json,gzip,numpy as np,hashlib,sys
here=Path(__file__).resolve().parent
folder=here/sys.argv[1]
base=here.parent/'v2-opt-20261216/nineA6'
bank=json.load(gzip.open(base/'0/inputs.json.gz'))
test=set(tuple(x['tokens']) for x in json.load(gzip.open(here/'online/0/inputs.json.gz')))
seen={i for i,x in enumerate(bank)if tuple(x['tokens']) in test}
assert len(seen)==256 and len(bank)==3030
out={}
for d in sorted(folder.glob('?')):
 if not d.is_dir():continue
 for f,k in json.load(open(d/'lock.json')).items():assert hashlib.sha256((d/f).read_bytes()).hexdigest()==k,f
plan=json.load(open(folder/'0/assignment.json'))
for side in ['dspine','dflash2']:
 hist={int(f.stem):json.load(open(f)) for f in base.glob('*/results/'+side+'/*.json')}
 assert len(hist)==3030
 cur={}
 for p in folder.glob('*/results/'+side+'/*.json'):
  v=json.load(open(p));j=int(p.stem)
  assert j not in cur and j==v['index'] and v['matched_output'] and v['performance_cap']==2048
  assert j in plan[side][str(v['node'])][str(v['lane'])]
  assert all(v[k]==bank[j][k]==hist[j][k]for k in ['seed','dataset','id'])
  a=v['arms'];assert set(a)=={'interval-'+t+'-fast-onepass'for t in ['Parent','NoTable']}
  b=hist[j]['arms']['native-draftgraph']
  for x in a.values():
   assert x['rounds']>0 and 0<x['generated_tokens']<=2048 and x['elapsed_s']>0
   assert x['proposed_nodes']<=7*x['rounds'] and x['serial_proposals']==0 and x['frontier_graph_rounds']==x['rounds']
   assert sum(x['budget_histogram'].values())==x['rounds']
  cur[j]=[b,a['interval-NoTable-fast-onepass'],a['interval-Parent-fast-onepass']]
 print(side,len(cur),flush=True)
 if len(cur)!=3030:continue
 dif=[i for i,(b,x,y)in cur.items() if b['output_sha256']!=y['output_sha256']]
 print('historic mismatches',len(dif),dif[:8])
 res={'mismatch':dif}
 for group in ['all','other',*sorted(set(x['dataset']for x in bank))]:
  idx=sorted(j for j in cur if group=='all' or (group=='other' and j not in seen) or group==bank[j]['dataset'])
  a=np.array([[[v[k] for k in ('generated_tokens','rounds','proposed_nodes','elapsed_s')]for v in cur[j]]for j in idx],dtype='f8')
  def stat(a):
   t,r,n,s=a.sum(0).T
   return np.stack(((t-len(a))/r,n/r,t/s),axis=-1)
  data=stat(a);res[group]=dict(count=len(a),stats=data.tolist())
  if group in ('all','other'):
   print(group,data.tolist())
   rand=np.random.default_rng(1217)
   sims=np.array([stat(a[rand.integers(0,len(a),len(a))])for i in range(2000)])
   res[group]['CI']=np.quantile(sims[:,2]-sims[:,1],[.025,.975],axis=0).tolist()
 out[side]=res
if len(out)==2:(folder/'summary.json').write_text(json.dumps(out,indent=2))
