import sys,os,subprocess,shlex,concurrent.futures as cf
from pathlib import Path
here=Path(__file__).resolve().parent
def command(i):
 args=['python3','-B',str(here/'manage.py'),sys.argv[1],sys.argv[2],str(i)]
 if i:args=['ssh']+(['-o','UserKnownHostsFile='+str(here.parent/'v2-opt-20261216'/'known')] if i==1 else [])+['-p',str(30056+i),'-o','BatchMode=yes','-o','ConnectTimeout=6',os.environ['VC_WORKER_HOSTS'].split(',')[i],shlex.join(args)]
 p=subprocess.run(args,capture_output=True,text=True)
 print(i,p.stdout.strip(),p.stderr[-380:],flush=True)
if len(sys.argv)==3:
 with cf.ThreadPoolExecutor(4)as pool:list(pool.map(command,range(4)))
 sys.exit()
import time,signal,re
i=int(sys.argv[3]);assert int(os.environ['VC_TASK_INDEX'])==i and os.environ['MA_JOB_NAME']==here.parent.name
d=here/sys.argv[2]/str(i)
keeper=str(here.parent/'keeper-20261217.py')
def keepers():
 found={}
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:a=p.read_bytes().decode().strip(chr(0)).split(chr(0))
  except:continue
  if len(a)==4 and a[1:3]==['-u',keeper] and a[3].isdigit():found[int(a[3])]=int(p.parent.name)
 return found
def free():
 return set(map(int,re.findall('No running processes found in NPU ([0-9]+)',subprocess.check_output(['npu-smi','info'],text=True))))
k=keepers()
print('keepers',len(k),'rows',len(list(d.glob('results/*/*.json'))),'exit',[p.read_text()[:180]for p in d.glob('*.exit')])
if sys.argv[1]=='start':
 assert (d/'worker.py').exists() and not (d/'worker.log').exists()
 assert len(k)==8 or not k
 for n,pid in k.items():
  assert keepers()[n]==pid
  os.kill(pid,signal.SIGTERM)
 for _ in range(16):
  time.sleep(2)
  if len(free())==8:break
 else:raise RuntimeError('busy')
 with (d/'worker.log').open('x') as f:
  print('started',subprocess.Popen(['python3','-Bu',str(d/'worker.py'),'assignment.json','adapter'],cwd=d,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True).pid)
if sys.argv[1]=='restore':
 for n in sorted(free()-set(k)):
  with (here/f'keeper-{i}-{n}.log').open('a')as f:
   subprocess.Popen([sys.executable,'-u',keeper,str(n)],stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
 time.sleep(10);print(len(keepers()))
