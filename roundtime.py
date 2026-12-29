from pathlib import Path
import numpy as np,json
for side in ('dspine','dflash2'):
 rows=[]
 for f in Path('nineplain').glob('?/results/'+side+'/*.json'):
  if not f.stat().st_size:continue
  x=json.load(open(f));a=x['arms']
  assert x['matched_output']
  rows.append([[m['generated_tokens'],m['rounds'],m['elapsed_s'],m['timing']['select_s'],m['timing']['verify_s'],m['router_phases_s'][5],m['router_phases_s'][4]]for m in [a['interval-NoTable-fast-onepass'],a['interval-Parent-fast-onepass']]])
 z=np.array(rows);t,r,s,sel,v,dp,sc=z.sum(0).T
 print(side,len(z),'rounds',r,'tokens',t,'length',(t-len(z))/r,'tps',t/s,'ms',s/r*1000,'select',sel/r*1000,'verify',v/r*1000,'dp',dp/r*1000,'sc',sc/r*1000)
 print('tps gain, token gain, time cost %',100*(s[0]/s[1]-1),100*(r[0]/r[1]-1),100*(s[1]*r[0]/(s[0]*r[1])-1))

