import gzip,json,os,signal,subprocess,sys,time
from pathlib import Path

folder=Path(__file__).parent
root=Path('/mnt/sfsturbo/pa-tree-user/engram-a5-training/jobs/ma-job-sample06/v2-fourleaf-20261216')
node=int(os.environ['VC_TASK_INDEX'])
assert os.environ['MA_JOB_NAME']==root.parent.name
runtime=(folder/'runtime.txt').read_text()
assert Path(runtime).is_file()
manifest=Path(sys.argv[1])
mode=sys.argv[2]
plans=json.loads(manifest.read_text())
records=json.loads(gzip.decompress((folder/'inputs.json.gz').read_bytes()))
cache=Path('/cache/pa-tree-user/ma-job-sample06/longtail-exact-engram-20261214/Qwen3.8-27B')
index=cache/'model.safetensors.index.json'
deadline=time.monotonic()+900
while True:
    if index.is_file():
        names=set(json.loads(index.read_text())['weight_map'].values())
        if all((cache/name).is_file() for name in names): break
    if time.monotonic()>deadline: raise RuntimeError('Target cache is incomplete')
    time.sleep(5)
active=[]
import fcntl,re
assert node in (0,1,2,3) and node==int(folder.name)
guard=(folder.parent.parent/f'node{node}.lock').open('a')
fcntl.flock(guard,fcntl.LOCK_NB|fcntl.LOCK_EX)
def check(cards):
    smi=subprocess.check_output(['npu-smi','info'],text=True,timeout=15)
    free=set(map(int,re.findall('No running processes found in NPU ([0-9]+)',smi)))
    assert free.issuperset(cards), (free,cards)
    for card in cards:assert not Path(f'/tmp/engram_memory_diag_20261205/keeper-device-{card}.json').exists()
check(range(8))
try:
    specs=sorted((int(lane),kind,ids) for kind,by_node in plans.items() for lane,ids in by_node.get(str(node),{}).items())
    for lane,kind,ids in specs:
        cards=(2*lane,2*lane+1)
        keepers=[]
        check(cards)
        needed=max(len(records[i]['tokens']) for i in ids)+2048+16
        context=8192 if needed<=8192 else ((needed+1023)//1024)*1024
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(folder/'source')+':'+str(root.parent)+':'+'/mnt/sfsturbo/pa-tree-user/engram-a5-training/jobs/ma-job-sample07/resume-engram-20261211/next-plan-20261212/engram-capability-t-20261212',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',ENGRAM_EVAL_CONTEXT=str(context))
        with (folder/f'{mode}-{kind}-n{node:02}-p{lane}.log').open('x') as log:
            proc=subprocess.Popen([runtime,'-u',str(root/'x_horizon.py'),str(folder/'coverage.py'),str(root),kind,str(lane),str(manifest),mode],env=env,stdout=log,stderr=subprocess.STDOUT)
        active.append((lane,proc,keepers))
        print('PAIR_STARTED',node,lane,kind,proc.pid,len(ids),context,flush=True)
        if mode!='pilot':
            time.sleep(2)
finally:
    failed={'worker':repr(sys.exc_info()[1])} if sys.exc_info()[1] is not None else {}
    while active:
        for job in active[:]:
            lane,proc,keepers=job
            status=proc.poll()
            if status is None: continue
            active.remove(job)
            if status: failed[f'lane-{lane}']=status
            print('PAIR_EXIT',node,lane,status,flush=True)
        if active: time.sleep(2)
    (folder/f'{mode}-node-{node:02}.exit').write_text(json.dumps(failed))

