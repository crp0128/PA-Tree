import sys,os,subprocess,json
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
