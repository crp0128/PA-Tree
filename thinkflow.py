from pathlib import Path
import sys,subprocess,time,json,fcntl
f=open('think.lock','a')
fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
def wait(stage,n):
 while True:
  ready=0
  for i in range(4):
   d=Path('thinking')/stage/str(i)
   p=d/f'adapter-node-{i:02}.exit'
   if p.exists() and p.stat().st_size:
    assert json.loads(p.read_bytes())=={},str(p)
    assert len(list(d.glob('results/*/*.json')))==n
    ready+=1
  if ready==4:return
  time.sleep(25)
def run(*args,wd='.'):
 subprocess.run(['python','-Bu',*args],check=True,cwd=wd)
wait('collect',80)
run('fit.py','save',wd='thinking')
run('thinkeval.py')
for mode in ['on','off']:
 time.sleep(8)
 run('manage.py','start','thinking/'+mode)
 wait(mode,128)
 print('done',mode,flush=True)
time.sleep(10)
run('manage.py','restore','thinking/off')
run('manage.py','status','thinking/off')
print('FINISHED')
