from pathlib import Path
import json,sys,time,numpy as np
root=Path(__file__).resolve().parent/'online'
def report():
 summary={}
 for side in ('dspine','dflash2'):
  rows=[json.loads(f.read_bytes())for f in sorted(root.glob('*/results/'+side+'/*.json'))]
  if not rows:continue
  assert len(set(r['index']for r in rows))==len(rows)
  assert all(r['matched_output'] and len(r['arms'])==4 and r['performance_cap']==2048 for r in rows)
  a={}
  for name in sorted(rows[0]['arms']):
   rec=[r['arms'][name]for r in rows]
   assert all(z['proposed_nodes']<=7*z['rounds'] and not z['serial_proposals'] for z in rec)
   t,q,n,s=np.array([[z[k] for k in ('generated_tokens','rounds','proposed_nodes','elapsed_s')]for z in rec]).T
   a[name.split('-')[1]]=dict(length=(t.sum()-len(rows))/q.sum(),nodes=n.sum()/q.sum(),tps=t.sum()/s.sum())
   if 'A6-'in name:bq=q
   elif len(rows)==256:
    ix=np.random.default_rng(42).integers(0,len(rows),(5000,len(rows)))
    dif=(t[ix]-1).sum(1)*(1/q[ix].sum(1)-1/bq[ix].sum(1))
    a[name.split('-')[1]]['ci']=np.quantile(dif,[.025,.975]).tolist()
  summary[side]=dict(n=len(rows),stats=a)
  print(side,len(rows),[(k,round(v['length'],4),round(v['tps'],2)) for k,v in a.items()],flush=True)
 (root/'metrics.json').write_text(json.dumps(summary,indent=2))
for _ in range(100):
 done=list(root.glob('*/adapter-node*.exit'))
 failed=[f for f in done if json.loads(f.read_bytes())]
 if failed:print('ERROR',failed)
 report()
 if len(done)==4 or failed or len(sys.argv)==1:break
 time.sleep(240)
