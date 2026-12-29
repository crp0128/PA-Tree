from pathlib import Path
import time,json,subprocess,fcntl
lock=open('final.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def launch(i,mode):
 cmd='__file__="manage.py";exec(open("manage.py").read().split("if len(sys.argv)")[0]);sys.argv=["manage.py","'+mode+'","profile"];command('+str(i)+')'
 subprocess.run(['python','-u','-c',cmd],check=True)
def finished(d,n):
 f=d/f'adapter-node-{int(d.name):02}.exit'
 if not f.is_file() or not f.stat().st_size:return False
 if json.loads(f.read_bytes()) or len(list(d.glob('results/*/*.json')))!=n:raise ValueError(str(d))
 return True
chosen=None
pending=set(range(4))
while pending:
 for i in sorted(pending):
  d=Path('seeds')/str(i)
  if not finished(d,384):continue
  if chosen is None:
   chosen=i
   if not (Path('profile')/str(i)/'worker.log').exists():
    print('PROFILE',i,flush=True);time.sleep(10);launch(i,'start')
  if chosen==i and not finished(Path('profile')/str(i),16):continue
  time.sleep(6)
  print('RESTORE',i,flush=True);launch(i,'restore')
  pending.remove(i)
 if pending:time.sleep(60)
print('DONE',flush=True)
