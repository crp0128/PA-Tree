import json,glob
for mode in ('on','off'):
 for side in ('dspine','dflash2'):
  records=[json.load(open(p)) for p in glob.glob(f'cdtest/{mode}/?/results/{side}/*.json')]
  if not records:continue
  x=[]
  for r in records:
   y=json.load(open(f"thinking/{mode}/{r['node']}/results/{side}/{r['index']:04}.json"))
   assert r['seed']==y['seed'] and r['id']==y['id']
   x.append([a['interval-'+k+'-fast-onepass'] for a,k in [(y['arms'],'Parent'),(y['arms'],'Think'),(r['arms'],'NewOn'),(r['arms'],'NewMix'),(r['arms'],'NewOff')]])
  assert all(len({v['output_sha256']for v in row})==1 for row in x)
  print(mode,side,len(x),[round(sum(t['generated_tokens']-1 for t in q)/sum(t['rounds'] for t in q),5)for q in zip(*x)])

