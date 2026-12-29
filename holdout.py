from pathlib import Path
import json,numpy as np,gzip,runpy,sys
assert len(sys.argv)==1
load=lambda f:json.load(gzip.open(f))
src=load('collect/0/inputs.json.gz')
train,valid=[set(tuple(x['tokens']) for x in rows) for rows in (src[:120],src[120:])]
nine=set(tuple(x['tokens'])for x in load('nineplain/0/inputs.json.gz'))
test=load('online/0/inputs.json.gz')
assert len(test)==256 and all(tuple(x['tokens']) in nine for x in test)
print('unique',len(train),len(valid),'overlap',len(train&valid),len((train|valid)&nine))
assert not train&valid and not (train|valid)&nine and len(src)==160
for side in ('dspine','dflash2'):
 assert sorted(int(p.stem.split('-')[-1]) for p in Path('collect').glob('?/{}-*.npz'.format(side)))==list(range(160))
 fs=list(Path('online').glob('?/results/'+side+'/*.json'))
 assert sorted(int(f.stem) for f in fs)==list(range(256))
 for f in fs:
  x=json.loads(f.read_bytes());sample=test[x['index']]
  assert x['id']==sample['id'] and x['seed']==sample['seed'] and x['performance_cap']==2048
  assert set(x['arms'])=={'interval-'+k+'-fast-onepass' for k in ['A6','Parent','Conf','Return']}
  assert len(set(a['output_sha256']for a in x['arms'].values()))==1
data=runpy.run_path('fit.py')
assert np.array_equal(data['out'],np.load('coef.npy'))
for f in Path('online').glob('?/cal.cpp'):
 raw=f.read_text().split('coef[]={')[1].split('};')[0]
 assert np.array_equal(np.fromstring(raw,sep=',',dtype='f'),data['out'].ravel())
print('verified')
