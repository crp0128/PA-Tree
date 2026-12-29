from pathlib import Path
import json,sys,gzip,shutil,hashlib,random
here=Path(__file__).resolve().parent
old=here.parent/'v2-opt-20261216/nineA6'
bank=old/'0/inputs.json.gz'
rows=json.load(gzip.open(bank))
assert len(rows)==3030 and len(set(r['dataset']for r in rows))==9
assert [i for i,x in enumerate(rows)if len(x['tokens'])+2064>8192]==[2682]
plan={}
for k,s in enumerate(['dspine','dflash2']):
 load=[0.]*8;split=[[] for _ in load]
 timing={}
 for p in old.glob('*/results/'+s+'/*.json'):
  x=json.loads(p.read_bytes())
  assert x['matched_output'] and rows[x['index']]['id']==x['id']
  timing[x['index']]=sum(m['elapsed_s'] for m in x['arms'].values())+x['arms']['interval-A6-fast-onepass']['elapsed_s']
 assert len(timing)==len(rows)
 for j in sorted(timing,key=lambda j:(-timing[j],j)):
  lane=min(range(8),key=lambda l:load[l])
  split[lane].append(j)
  load[lane]+=timing[j]
 for l,ids in enumerate(split):random.Random(261217+l).shuffle(ids)
 plan[s]={str(i):{str(k+2*l):split[2*i+l]for l in range(2)} for i in range(4)}
 print(s,[len(q)for q in split],max(load)/3600)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for variant in ('shared','plain'):
 root=here/('nine'+variant)
 root.mkdir(exist_ok=True)
 for i in range(4):
  d=root/str(i)
  assert not (d/'worker.log').exists()
  d.mkdir(exist_ok=True)
  src=here/'seeds'/str(i)
  for f in src.iterdir():
   if f.name in ['coverage.py','worker.py','vgraph.py','vbins.py']:shutil.copyfile(f,d/f.name)
   elif f.suffix in ['.so','.pt','.npy','.txt','.py'] or f.name in ['fits.json','source']:
    if not (d/f.name).exists():(d/f.name).symlink_to(f.resolve())
  if not (d/'inputs.json.gz').exists():(d/'inputs.json.gz').symlink_to(bank)
  (d/'assignment.json').write_text(json.dumps(plan))
  def patch(file,a,b):
   p=d/file;s=p.read_text();assert a in s,a
   s=s.replace(a,b);compile(s,file,'exec');p.write_text(s)
  methods=['interval-NoTable-fast-onepass','interval-Parent-fast-onepass']
  p=d/'coverage.py'
  start=next(t for t in p.read_text().splitlines()if t.strip().startswith('methods=['))
  patch('coverage.py',start,'        methods=[(a,7,0.,False) for a in '+repr(methods)+']')
  patch('coverage.py','offset=(index//256+index%8+index%256//8)%len(methods)','offset=index%len(methods)')
  patch('coverage.py','from accelerated_graph import fast as qr_select','qr_select=pa_select')
  if variant=='shared':
   shutil.copyfile(here/'profile'/str(i)/'vbins.py',d/'vbins.py')
   patch('vgraph.py',"share=kind=='share'","share=kind in ('p3','noTable')")
  patch('worker.py','active.append((lane,proc,keepers))','active.append((lane,proc,keepers))')
  # Limit number of retained bucket graphs by running consecutive slices in fresh processes.
  patch('worker.py',"str(root/'x_horizon.py')","str(folder/'chunks.py')")
  (d/'chunks.py').write_text("""import sys,os,subprocess,json
from pathlib import Path
script,root,side,lane,manifest,mode=sys.argv[1:]
d=Path(script).parent;node=os.environ['VC_TASK_INDEX']
ids=json.loads(Path(manifest).read_bytes())[side][node][lane]
def run(batch,long=False):
 dest=d/f'slice-{lane}.json'
 for size in [len(batch),20,5]:
  left=[j for j in batch if not (d/'results'/side/f'{j:04}.json').exists()]
  if not left: return
  for a in range(0,len(left),size):
   subset=left[a:a+size]
   dest.write_text(json.dumps({side:{node:{lane:subset}}}))
   env=dict(os.environ,NINE_LENGTH_MODE='long' if long else 'short',ENGRAM_EVAL_CONTEXT='11264' if long else '8192')
   p=subprocess.run([sys.executable,'-u',script,root,side,lane,str(dest),mode],env=env)
   if p.returncode:break
 assert all((d/'results'/side/f'{j:04}.json').exists()for j in batch)
if 2682 in ids:run([2682],True)
ids=[j for j in ids if j!=2682]
for t in range(0,len(ids),128):run(ids[t:t+128])
""")
  compile((d/'chunks.py').read_text(),'chunks.py','exec')
  (d/'lock.json').write_text(json.dumps({f.name:sha(f)for f in d.iterdir()if f.is_file()and f.name!='lock.json'},indent=2))

