import numpy as np,json,gzip
from pathlib import Path
allcoords=set()
for i in range(32):
 z,w=[np.load(f'remake/{tag}/input{i}.npz')for tag in ['on','off']]
 assert np.array_equal(z['ij'],w['ij']) and np.array_equal(z['depth'],w['depth'])
 assert z['ij'][:,0].max()<120 and len(z['ij'])==1104
 allcoords.update(map(tuple,z['ij']))
 for tag in ['on','off']:
  with np.load(f'remake/{tag}/labels{i}.npz')as a:
   assert a['labels'].shape==(1104,16,3,16) and np.isfinite(a['labels']).all() and np.isfinite(a['end']).all()
   assert (np.diff(a['ids'],axis=2)>0).all()
assert len(allcoords)==35328
print('verified',len(allcoords),len(set(i for i,j in allcoords)))
for stage in ['thinking/collect','collect']:
 prompts=json.load(gzip.open(stage+'/0/inputs.json.gz'))
 assert len(prompts)==160
 for d in Path(stage).glob('?'):
  for p in d.glob('*.npz'):
   meta=json.load(open(d/'results'/p.stem.split('-')[0]/('%04d.json'%int(p.stem.split('-')[1]))))
   a=np.load(p)['answer']
   import hashlib
   assert hashlib.sha256(','.join(map(str,a)).encode()).hexdigest()==next(iter(meta['arms'].values()))['output_sha256']
print('validated saved responses')
