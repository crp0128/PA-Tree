from pathlib import Path
import json,subprocess,time,fcntl,sys,hashlib
lock=open('nineflow.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
root=Path('nineplain')
def checkexit(d):
 f=d/f'adapter-node-{int(d.name):02}.exit'
 if not f.exists() or not f.stat().st_size:return False
 assert json.load(open(f))=={},str(f)
 return True
def one(i,action):
 cmd='__file__="manage.py";exec(open("manage.py").read().split("if len(sys.argv)")[0]);sys.argv=["manage.py","'+action+'","nineplain"];command('+str(i)+')'
 subprocess.run(['python','-u','-c',cmd],check=True)
for d in root.glob('?'):
 assert not (d/'worker.log').exists()
 for f,k in json.load(open(d/'lock.json')).items():assert hashlib.sha256((d/f).read_bytes()).hexdigest()==k,f
 assert 'native-draftgraph' not in next(t for t in (d/'coverage.py').read_text().splitlines()if t.strip().startswith('methods=['))
print('prepared',flush=True)
while not Path('endrun2.log').read_text().strip().endswith('DONE'):
 if 'Traceback' in Path('endrun2.log').read_text():raise RuntimeError('endrun failure')
 time.sleep(45)
subprocess.run(['python','auditseed.py'],check=True)
subprocess.run(['python','manage.py','start',root.name],check=True)
pending=set(range(4))
plan=json.load(open(root/'0/assignment.json'))
while pending:
 for i in sorted(pending):
  d=root/str(i)
  if not (d/'worker.log').exists():print('check launch',i,flush=True);continue
  if not checkexit(d):continue
  for side in plan:
   assert {int(f.stem)for f in (d/'results'/side).glob('*.json')}=={j for ids in plan[side][str(i)].values()for j in ids}
  time.sleep(8)
  one(i,'restore')
  pending.remove(i)
 if pending:time.sleep(90)
subprocess.run(['python','verify9.py',root.name],check=True)
assert (root/'summary.json').is_file()
subprocess.run(['python','manage.py','status',root.name],check=True)
print('DONE')
