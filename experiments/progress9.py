import time,json
from pathlib import Path
root=Path('nineplain')
out={}
for side in ['dspine','dflash2']:
 rows={}
 for f in root.glob('?/results/'+side+'/*.json'):
  if not f.stat().st_size:continue
  x=json.loads(f.read_bytes())
  assert x['matched_output'] and x['index'] not in rows and x['performance_cap']==2048
  rows[x['index']]=x['arms']
 def m(k):
  a=[v['interval-'+k+'-fast-onepass'] for v in rows.values()]
  t,r,n,s=[sum(v[j] for v in a) for j in ('generated_tokens','rounds','proposed_nodes','elapsed_s')]
  return [(t-len(a))/r,n/r,t/s]
 out[side]=[len(rows),m('NoTable'),m('Parent')]
out['time']=time.strftime('%Y-%m-%d %H:%M')
print(json.dumps(out),flush=True)
(root/'progress.json').write_text(json.dumps(out))
