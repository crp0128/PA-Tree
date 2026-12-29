from pathlib import Path
import json
res={}
for side in ['dspine','dflash2']:
 rows=[json.loads(f.read_bytes()) for f in Path('profile').glob('?/results/'+side+'/*.json')]
 if not rows: continue
 arms=[[r['arms']['interval-'+k+'-fast-onepass'] for k in ('A6','Shared')]for r in rows]
 diff={k:sum(a[k]!=b[k] for a,b in arms) for k in ['output_sha256','route_sha256','tree_sha256','rounds','proposed_nodes']}
 print(side,len(rows),diff)
 result={}
 for name,arr in zip(['A6','Shared'],zip(*arms)):
  n=sum(x['rounds'] for x in arr)
  def ms(f):return sum(f(x) for x in arr)*1000/n
  p=[ms(lambda x:x['router_phases_s'][j]) for j in range(6)]
  m=dict(rounds=n,draft_submit=p[3],wait=p[0],score_transfer=p[4]-p[5],cpu_dp=p[5],score_all=p[4],select=ms(lambda x:x['timing']['select_s']),total=ms(lambda x:x['elapsed_s']))
  result[name]=m
  print(name,{k:round(v,5)for k,v in m.items()})
 res[side]=dict(count=len(rows),diff=diff,metrics=result)
if len(res)==2 and all(x['count']==8 for x in res.values()):Path('profile/metrics.json').write_text(json.dumps(res,indent=2))
