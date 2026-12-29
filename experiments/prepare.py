import json,gzip,shutil,os,sys,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
job=here.parent
base=job/'v2-opt-20261216/nineA6/0'
old=next(job.parent.glob('ma-job-sample03*/v2-opt-20261216'))
test=json.load(gzip.open(old/'formal01/0/inputs.json.gz'))
assert len(test)==256
if sys.argv[1]=='collect':
 from safetensors import safe_open
 orig=next(job.parent.glob('ma-job-sample07*/resume*/next*/moe-engram-teacher*/teacher/000.safetensors'))
 seen={tuple(x['tokens']) for x in json.load(gzip.open(base/'inputs.json.gz'))+test}
 with safe_open(str(orig),framework='numpy') as f:
  x=f.get_tensor('x');m=f.get_tensor('meta')
 start=np.cumsum(m[:,2]+m[:,3])-m[:,2]-m[:,3]
 rows=[]
 for i in np.random.default_rng(2017).permutation(len(m)):
  n=m[i,2]
  if not 32<=n<=1800 or m[i,5]!=0 or m[i,3]<128:continue
  toks=x[start[i]:start[i]+n].tolist()
  if tuple(toks) in seen:continue
  seen.add(tuple(toks))
  rows.append(dict(tokens=toks,id='fit'+str(i),dataset='teacher',seed=int(90300+i)))
  if len(rows)==160:break
 assert len(rows)==160,len(rows)
else:rows=test
name=sys.argv[1]
dest=here/name;dest.mkdir(exist_ok=True)
plan={}
for k,side in enumerate(['dspine','dflash2']):
 plan[side]={}
 for i in range(4):
  plan[side][str(i)]={str(k+2*l):list(range(2*i+l,len(rows),8)) for l in range(2)}
for i in range(4):
 d=dest/str(i);d.mkdir(exist_ok=True)
 for f in base.iterdir():
  if f.suffix in ('.py','.so','.pt','.txt','.npy','.cpp') or f.name in ['fits.json','source']:
   if f.suffix=='.py':shutil.copyfile(f,d/f.name)
   elif not (d/f.name).exists():(d/f.name).symlink_to(f)
 (d/'assignment.json').write_text(json.dumps(plan))
 with gzip.open(d/'inputs.json.gz','wt')as g:json.dump(rows,g)
 def edit(file,*pairs):
  p=d/file;s=p.read_text()
  for a,b in pairs:
   assert a in s,a
   s=s.replace(a,b)
  compile(s,file,'exec');p.write_text(s)
 edit('worker.py',('node in (0,1)','node in (0,1,2,3)'))
 edit('coverage.py',("result['arms']['native-draftgraph']['output_sha256']","next(iter(result['arms'].values()))['output_sha256']"))
 if name=='collect':
  edit('coverage.py',("['native-draftgraph', 'interval-A6-fast-onepass']","['interval-A6-fast-onepass']"),('else: cap=48 if mode=="pilot" else 2048','else: cap=384'),('counts=[]','samples=[];counts=[]'),('solver_fallbacks+=filled',"""solver_fallbacks+=filled
            samples.append(interval_router.pinned['p3'].view.copy())"""),('return dict(generated_tokens=len(response)',"""if not warm and samples:
            np.savez(folder/f'{kind}-{index}.npz',panel=np.stack(samples),answer=np.array(response),offset=np.array([a['offset'] for a in traces]))
        return dict(generated_tokens=len(response)"""))
  edit('coverage.py',('import gzip,hashlib','import numpy as np\nimport gzip,hashlib'))
print(name,len(rows),max(len(r['tokens'])for r in rows))
