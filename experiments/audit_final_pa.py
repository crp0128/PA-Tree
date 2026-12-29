from pathlib import Path
import os,sys,re,subprocess,shlex,concurrent.futures as cf
here=Path(__file__).resolve().parent
def check(i):
 args=['python3','-B',str(Path(__file__).resolve()),str(i)]
 if i:args=['ssh']+(['-o','UserKnownHostsFile='+str(here.parent/'v2-opt-20261216'/'known')] if i==1 else [])+['-p',str(30056+i),'-o','BatchMode=yes','-o','ConnectTimeout=6',os.environ['VC_WORKER_HOSTS'].split(',')[i],shlex.join(args)]
 return subprocess.check_output(args,text=True).strip()
if len(sys.argv)==1:
 with cf.ThreadPoolExecutor(4)as pool:
  for s in pool.map(check,range(4)):print(s)
 sys.exit()
i=int(sys.argv[1]);assert int(os.environ['VC_TASK_INDEX'])==i and os.environ['MA_JOB_NAME']==here.parent.name
k={}
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:a=p.read_bytes().decode().strip(chr(0)).split(chr(0))
 except:continue
 if len(a)==4 and a[1:3]==['-u',str(here.parent/'keeper-20261217.py')] and a[3].isdigit():
  n=int(a[3]);assert n not in k;k[n]=int(p.parent.name)
info=subprocess.check_output(['npu-smi','info'],text=True)
for n,pid in sorted(k.items()):
 assert re.search(r'\|\s*'+str(n)+r'\s*\|\s*'+str(pid)+r'\s*\|',info),(n,pid)
 assert 'READY '+str(pid)+' '+str(n) in (here/f'keeper-{i}-{n}.log').read_text()
print(i,sorted(k.items()),flush=True)
assert set(k)==set(range(8))
