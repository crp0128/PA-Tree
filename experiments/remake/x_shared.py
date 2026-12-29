from pathlib import Path
import os,sys,subprocess,shlex,time,json,shutil,hashlib
sys.dont_write_bytecode=True
sfs=Path('/mnt/sfsturbo/pa-tree-user')
jobs=sfs/'engram-a5-training/jobs'
prev=jobs/'ma-job-sample07/resume-engram-20261211/next-plan-20261212/moe-engram-teacher-v2-20261214'
job=jobs/'ma-job-sample03'
sourcejob=jobs/'ma-job-sample02'
assert os.environ['MA_JOB_NAME']==Path(__file__).resolve().parents[2].name
previous=sourcejob/'routed-lexicon-20261215'
startpoint=sourcejob/'slot-shrinkage-20261215'
L=job/'learned-episodes-20261215'
H=sourcejob/'teacher-address-20261215'
A=job/'address-fork-20261215'
M=job/'pool-ownership-20261215'
B=job/'backward-link-20261215'
F0=job/'frontier-memory-20261215'
prior16=job/'teacher-sixteen-20261215'
bind=job/'semantic-bind-20261215'
scale=job/'sixteen-scale-20261215'
trial=job/'copy-coverage-20261215'
checkpoint=job/'path-cache-20261215'
root=job/'interval-recall-20261215'
session=sourcejob/'session-multislot-20261214'
oldroot=sourcejob/'longtail-exact-engram-20261214'

import concurrent.futures as cf,datetime,fcntl
def read(f):return json.loads(Path(f).read_bytes())
def put(f,x):
    f=Path(f);tmp=f.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(f)
def sha(f):
    with Path(f).open('rb')as g:return hashlib.file_digest(g,'sha256').hexdigest()
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def event(k,**info):
    with (root/'state.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        path=root/'STATE.json'
        r=read(path)if path.exists()else dict(job=job.name,root=str(root),log=[])
        x=dict(step=k,time=now(),**info)
        r['log'].append(x);r['latest']=k
        put(path,r)
        with (root/'PROGRESS.md').open('a')as g:g.write('- '+now()+' '+k+' '+json.dumps(info,ensure_ascii=False)[:480]+'\n')
runtime=(prev/'online/13-dev/runtime.txt').read_text().strip()
scratch=Path('/cache/pa-tree-user')/job.name/oldroot.name
def par(fn,vals=range(8),n=8):
    with cf.ThreadPoolExecutor(max_workers=n)as pool:return list(pool.map(fn,vals))
def remote(i,code,timeout=65):
    ip=os.environ['VC_WORKER_HOSTS'].split(',')[i]
    slot=read(L/'admission.json')[i]
    assert slot['index']==i and slot['info']['keeper_count']==8
    code='import os,sys,subprocess,time,json,shlex,shutil\nfrom pathlib import Path\nassert os.environ["MA_JOB_NAME"]=='+repr(job.name)+' and int(os.environ["VC_TASK_INDEX"])=='+str(i)+'\nroot=Path('+repr(str(root))+')\nos.chdir(root)\n\n'+code
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=7','-p',str(slot['port']),ip,'python3 -Buc '+shlex.quote(code)],capture_output=True,text=True,timeout=timeout)
    if p.returncode:raise RuntimeError((i,p.returncode,p.stderr[-540:],p.stdout[-380:]))
    return p.stdout.strip()
def keeper(i):
    return json.loads(remote(i,"""
observed={}
end=time.monotonic()+16
while True:
 ready=[];ages=[]
 for k in range(8):
  p=Path(f'/tmp/engram_memory_diag_20261205/keeper-device-{k}.json')
  if not p.exists():continue
  v=json.loads(p.read_text())
  stat=Path(f"/proc/{v['pid']}/stat")
  if stat.exists():
   s=stat.read_text().rsplit(')',1)[1].split()
   age=time.time()-v['heartbeat']
   if s[19]==v['start_ticks']and s[0]in('S','R') and v['device']==k and v['job']==os.environ['MA_JOB_NAME'] and 0<=age<30:
    ident=(k,v['pid'],v['start_ticks'])
    if observed.setdefault(ident,v['heartbeat'])<v['heartbeat']:
     ready.append(k);ages.append(age)
 if len(ready)==8 or time.monotonic()>end:break
 time.sleep(.15)
print(json.dumps(dict(ready=ready,max_age=max(ages,default=None))))
""").splitlines()[-1])
def guard(timeout=360):
    end=time.time()+timeout
    while True:
        rows=par(keeper)
        n=sum(len(v['ready'])for v in rows)
        if n==64:return dict(restored=True,cards=n,nodes=rows,at=now())
        if time.time()>end:raise RuntimeError(rows)
        time.sleep(3)
def start(tag,script,extra='',executable='python3'):
    def go(i):
        return remote(i,f"""
with open('{tag}-{i}.log','xb') as log:
 p=subprocess.Popen([{executable!r},'-Bu','{script}',str({i}),*{shlex.split(extra)!r}],cwd=root,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print('started',p.pid)""")
    return par(go)
diag=sourcejob/'context-delta-20261214'
prior=sourcejob/'context-distill-20261214'
first=sourcejob/'candidate-retrieval-20261214'
second=sourcejob/'candidate-dual-20261214'
third=sourcejob/'candidate-parent-20261214'
fourth=sourcejob/'candidate-counterfactual-20261214'
fifth=sourcejob/'candidate-higher-order-20261214'

sixth=sourcejob/'candidate-surprise-20261214'

seventh=sourcejob/'candidate-balance-20261214'

eighth=sourcejob/'candidate-conditional-20261214'

prevN=sourcejob/'candidate-joint-20261214'
prevO=sourcejob/'candidate-tree-probe-20261214'
contrast=sourcejob/'contrast-keys-20261215'
episode=sourcejob/'episode-reader-20261215'
verified=sourcejob/'verified-distributions-20261215'
fork=sourcejob/'fork-union-20261215'
competition=sourcejob/'fork-competition-20261215'
shared_lift=sourcejob/'shared-lift-20261215'
pref=sourcejob/'preference-memory-20261215'
curve=sourcejob/'preference-scale-20261215'
priorstudy=sourcejob/'cross-prior-20261215'
bank=sourcejob/'associative-episodes-20261215'
kernels=sourcejob/'episode-kernel-20261215'
arms=[k+str(i) for k in 'GJ' for i in range(8)]
