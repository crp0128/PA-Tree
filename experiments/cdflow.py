from pathlib import Path
import json,time,subprocess,os,sys,fcntl
lock=open('cdflow.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def run(*args,cwd='.'):
 subprocess.run(['python','-Bu',*args],cwd=cwd,check=True,env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OPENBLAS_NUM_THREADS='1'))
def wait(stage):
 while True:
  done=0
  for i in range(4):
   d=Path(stage)/str(i)
   if not (d/'worker.log').exists():raise RuntimeError(str(d))
   f=d/f'adapter-node-{i:02}.exit'
   if not f.exists() or not f.stat().st_size:continue
   assert not json.loads(f.read_bytes()),f
   if stage!='remake':assert len(list(d.glob('results/*/*.json')))==128
   done+=1
  if done==4:break
  time.sleep(50)
def launch(stage):
 print('start',stage,flush=True);run('manage.py','start',stage);wait(stage)
 print('done',stage,flush=True);time.sleep(10)
 run('manage.py','restore',stage)
if len(sys.argv)==1:
 while not Path('thinkflow.log').read_text().strip().endswith('FINISHED'):
  if not Path('/proc/418811').exists():raise RuntimeError('check thinkflow')
  time.sleep(45)
 launch('remake')
if len(sys.argv)==1 or sys.argv[1]=='build':
 for mode in ['on','off']:assert len(list(Path('remake',mode).glob('labels*.npz')))==32
 run('build.py',cwd='remake')
run('stagecd.py')
for mode in ['on','off']:launch('cdtest/'+mode)
run('manage.py','status','cdtest/off')
print('FINISHED')
