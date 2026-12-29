from pathlib import Path
import subprocess,json,gzip,shutil,hashlib,numpy as np
old=np.load('coef.npy')
new=np.load('thinking/coef.npy')
assert old.shape==new.shape==(3,288) and not np.array_equal(old,new)
for mode in ['on','off']:
 for i in range(4):
  src=Path('off256')/str(i)
  d=Path('thinking')/mode/str(i);d.mkdir(exist_ok=True,parents=True)
  assert not (d/'worker.log').exists()
  for f in src.iterdir():
   if f.name in ['cal.so','lock.json','coverage.py','vgraph.py','inputs.json.gz']:continue
   if not (d/f.name).exists():(d/f.name).symlink_to(f.resolve())
  bank=src if mode=='off' else Path('online')/str(i)
  shutil.copyfile(bank/'inputs.json.gz',d/'inputs.json.gz')
  s=Path('online/0/cal.cpp').read_text()
  vals=np.stack([old[0],old[1],new[0]]).ravel()
  s=s[:s.index('coef[]={')+8]+','.join(str(float(x))for x in vals)+s[s.index('};'):]
  (d/'cal.cpp').write_text(s)
  subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-include','algorithm',str(d/'cal.cpp'),'-o',str(d/'cal.so')],check=True)
  s=(src/'vgraph.py').read_text().replace("POLICIES['Parent']=POLICIES['A6']","POLICIES['Think']=POLICIES['Parent']=POLICIES['A6']").replace("if kind=='Parent':cal(self.view.ctypes.data,0)","if kind in ('Parent','Think'):cal(self.view.ctypes.data,2 if kind=='Think' else 0)")
  assert s.count("'Think'")==3
  compile(s,'vgraph','exec');(d/'vgraph.py').write_text(s)
  s=(src/'coverage.py').read_text()
  methods=['interval-Parent-fast-onepass','interval-Think-fast-onepass']
  if mode=='off':methods=['native-draftgraph','interval-NoTable-fast-onepass']+methods
  line=next(t for t in s.splitlines() if t.strip().startswith('methods=['))
  s=s.replace(line,'        methods=[(a,7,0.,False) for a in '+repr(methods)+']')
  compile(s,'coverage','exec');(d/'coverage.py').write_text(s)
  (d/'lock.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in d.iterdir()if f.is_file()and f.name!='lock.json'}))
print('ready')
