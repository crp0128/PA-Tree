from pathlib import Path
import os,sys,subprocess,shlex,time,json,shutil,hashlib
sys.dont_write_bytecode=True
sfs=Path('/mnt/sfsturbo/pa-tree-user')
jobs=sfs/'engram-a5-training/jobs'
prev=jobs/'ma-job-sample07/resume-engram-20261211/next-plan-20261212/moe-engram-teacher-v2-20261214'
job=jobs/'ma-job-sample06'
sourcejob=jobs/'ma-job-sample02'
assert os.environ['MA_JOB_NAME']==job.name
previous=sourcejob/'routed-lexicon-20261215'
startpoint=sourcejob/'slot-shrinkage-20261215'
L=job/'learned-episodes-20261215'
H=sourcejob/'teacher-address-20261215'
A=job/'address-fork-20261215'
M=job/'pool-ownership-20261215'
B=job/'backward-link-20261215'
F0=job/'frontier-memory-20261215'
prior16=job/'teacher-sixteen-20261215'
interval=job/'interval-recall-20261215'
smooth=job/'interval-smooth-20261215'
cohort=job/'parent-read-20261215'
im=job/'interval-disagreement-20261215'
oldsp=job/'sparse-cdf-tree-20261215'
root=job/'v2-fourleaf-20261216'
session=sourcejob/'session-multislot-20261214'
oldroot=sourcejob/'longtail-exact-engram-20261214'
sys.path.insert(0,str(root))
import concurrent.futures as cf,datetime,fcntl
def read(f):return json.loads(Path(f).read_bytes())
def put(f,x):
    f=Path(f);tmp=f.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(f)
def sha(f):
    with Path(f).open('rb')as g:return hashlib.file_digest(g,'sha256').hexdigest()
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
