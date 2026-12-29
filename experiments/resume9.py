from pathlib import Path
import hashlib,json,os,time,subprocess,fcntl
here=Path.cwd();assert here.name=='pa3'
guard=open('resume9.lock','a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
base=Path('nineplain')
plan=json.load(open(base/'0/assignment.json'))
n=0
old={}
for i in range(4):
 d=base/str(i)
 assert json.load(open(d/'assignment.json'))==plan
 assert not list(d.glob('*.exit'))
 for f,k in json.load(open(d/'lock.json')).items():assert sha(d/f)==k,f
 assert sha(d/'cal.so')==sha(Path('seeds')/str(i)/'cal.so')
 assert sha(d/'lookup192.npy')=='2fb032cd0236e4a15ec884c9af674635401662b6722af6544d4e052a91efd0af'
 left=json.load(open(f'remaining-{i}.json'))
 for side in plan:
  for lane,ids in plan[side][str(i)].items():
   todo=[]
   for j in ids:
    f=d/'results'/side/f'{j:04}.json'
    if f.exists():
     v=json.loads(f.read_bytes())
     assert v['index']==j and v['matched_output'] and v['performance_cap']==2048 and set(v['arms'])=={'interval-Parent-fast-onepass','interval-NoTable-fast-onepass'}
     old[str(f)]=sha(f)
    else:todo.append(j)
   assert todo==left[side][lane]
   n+=len(todo)
print('saved',len(old),'missing',n,flush=True)
assert n==2601 and len(old)==3459
Path('before-resume.json').write_text(json.dumps(old))
while not Path('cdflow.log').read_text().strip().endswith('FINISHED'):
 if not Path('/proc/514466').exists():raise RuntimeError('check cdflow')
 time.sleep(35)
for i in range(4):
 d=base/str(i)
 logs=d/'before-pause';logs.mkdir(exist_ok=True)
 for f in [*d.glob('*.log'),*d.glob('slice-*.json')]:
  assert not (logs/f.name).exists()
  f.rename(logs/f.name)
with open('fourstats.log','w')as out:subprocess.Popen(['python','-Bu','fourstats.py'],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
s=Path('nineflow.py').read_text().replace("subprocess.run(['python','auditseed.py'],check=True)",'')
exec(s,{})
assert all(sha(Path(f))==k for f,k in old.items())
subprocess.run(['python','-Bu','compare.py'],check=True)
print('VERIFIED RESUMPTION')
