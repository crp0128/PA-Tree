from pathlib import Path
import sys,gzip,json,hashlib,numpy as np
root=Path('off256')
load=lambda p:json.load(gzip.open(p))
on=load('online/0/inputs.json.gz')
rows=load(root/'0/inputs.json.gz')
assert len(on)==len(rows)==256
for i in range(4):
 d=root/str(i)
 assert load(d/'inputs.json.gz')==rows
 for f,k in json.load(open(d/'lock.json')).items():assert hashlib.sha256((d/f).read_bytes()).hexdigest()==k
for a,b in zip(on,rows):
 assert a['tokens'][-2:]==[248068,198] and b['tokens']==a['tokens'][:-2]+[248068,271,248069,271]
 assert all(b[k]==a[k] for k in ['id','dataset','seed','source_index'])
print('paired 256 prompts')
if 'check' in sys.argv:sys.exit()
summary={}
for side in ['dspine','dflash2']:
 data={}
 for f in root.glob('?/results/'+side+'/*.json'):
  x=json.load(open(f));i=x['index']
  assert i not in data and x['matched_output'] and x['performance_cap']==2048
  assert x['prompt_tokens']==len(rows[i]['tokens']) and x['id']==rows[i]['id'] and x['seed']==rows[i]['seed']
  arms=[x['arms'][k] for k in ['native-draftgraph','interval-NoTable-fast-onepass','interval-Parent-fast-onepass']]
  assert len(set(a['output_sha256']for a in arms))==1
  for a in arms:assert 0<a['generated_tokens']<=2048 and a['elapsed_s']>0 and 0<a['proposed_nodes']<=7*a['rounds']
  for a in arms[1:]:assert a['serial_proposals']==0 and a['frontier_graph_rounds']==a['rounds']
  data[i]=[[a[k]for k in ('generated_tokens','rounds','proposed_nodes','elapsed_s')]for a in arms]
 assert sorted(data)==list(range(256))
 z=np.array([data[i]for i in range(256)])
 def stats(z):
  t,r,n,s=z.sum(0).T
  return np.stack(((t-len(z))/r,n/r,t/s,t/len(z)),axis=-1)
 rng=np.random.default_rng(1701)
 sim=np.array([stats(z[rng.integers(256,size=256)])for _ in range(3000)])
 summary[side]=dict(stats=stats(z).tolist(),ci=np.quantile(sim[:,2,0]-sim[:,1,0],[.025,.975]).tolist())
 print(side,summary[side])
(root/'summary.json').write_text(json.dumps(summary,indent=2))
