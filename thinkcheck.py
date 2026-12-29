import numpy as np,json,gzip,collections
from pathlib import Path
jobs=Path.cwd().parents[1]
prior16=next(jobs.glob('ma-job-sample03*/teacher-sixteen-20261215'))
prev=next(jobs.glob('ma-job-sample07*/resume*/next*/moe-engram-teacher-v2-20261214'))
def state(x):
 return 'off' if list(x[-4:])==[248068,271,248069,271] else 'on' if list(x[-2:])==[248068,198] else 'unknown'
count=collections.Counter()
nine={tuple(x['tokens'][:-2])for x in json.load(gzip.open('nineplain/0/inputs.json.gz'))}
for rank in range(64):
 f=prior16/'labels01/labels'/f'{rank:02d}.npz'
 with np.load(f)as z:
    docs=z['doc'];k=int(z['shard']);fold=z['fold']
 path=prev/'teacher'/f'{k:03}.safetensors'
 with path.open('rb')as handle:
    n=int.from_bytes(handle.read(8),'little')
    header=json.loads(handle.read(n))
 def field(key,dtype):
    spec=header[key]
    return np.memmap(path,dtype=dtype,mode='r',offset=8+n+spec['data_offsets'][0],shape=tuple(spec['shape']))
 x=field('x','<i4');m=field('meta','<i8')
 start=(m[:,2]+m[:,3]).cumsum()-m[:,2]-m[:,3]
 for i,num in zip(*np.unique(docs[fold<3],return_counts=True)):
    j=start[i];p=x[j:j+m[i,2]]
    count[state(p)]+=int(num)
    if tuple(p[:-4])in nine:count['overlap']+=1
 if rank%16==15:print(rank,count,flush=True)
for d in ['collect','online','nineplain','off256']:
 print(d,collections.Counter(state(r['tokens']) for r in json.load(gzip.open(d+'/0/inputs.json.gz'))))
