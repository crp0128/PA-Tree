from pathlib import Path
import numpy as np,sys,shutil,hashlib,json,subprocess
base=Path.cwd()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def mix():
 s=Path('fit.py').read_text()
 s=s.replace("i=int(Path(f).stem","i=int(Path(f).stem").replace(" with np.load(f) as z:"," if i%2:f='thinking/'+f\n with np.load(f) as z:")
 s=s[:s.index('if len(sys.argv)>1:')]
 z={};exec(s,z);return z['out'][0]
pars=np.stack([np.load('coef.npy')[0],mix(),np.load('thinking/coef.npy')[0]])
np.save('remake/parents.npy',pars)
sha0=sha(Path('off256/0/lookup192.npy'))
hs={m:sha(base/'remake'/m/'lookup192.npy')for m in ['off','on','mix']}
assert len(set([sha0,*hs.values()]))==4
for mode in ['on','off']:
 for i in range(4):
  src=base/'thinking'/mode/str(i)
  d=base/'cdtest'/mode/str(i);d.mkdir(exist_ok=True,parents=True)
  assert not (d/'worker.log').exists()
  for f in src.iterdir():
   if f.name in ['vgraph.py','cal.so','cal.cpp','coverage.py','vlut.py','lock.json']:continue
   if f.suffix in ('.py','.pt','.npy','.txt','.so') or f.name in ['inputs.json.gz','assignment.json','fits.json','source']:
    if not (d/f.name).exists():(d/f.name).symlink_to(f.resolve())
  for k in hs:
   f=d/(k+'.npy')
   if not f.exists():f.symlink_to(base/'remake'/k/'lookup192.npy')
  s=(src/'cal.cpp').read_text()
  s=s[:s.index('coef[]={')+8]+','.join(str(float(x))for x in pars.ravel())+s[s.index('};'):]
  s=s.replace('mode==1?std::min(3,int(view[112+d]*4)):s','s')
  assert 'mode==1' not in s
  (d/'cal.cpp').write_text(s)
  subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-include','algorithm',str(d/'cal.cpp'),'-o',str(d/'cal.so')],check=True)
  def edit(f,pairs):
   s=(src/f).read_text()
   for a,b in pairs:
    assert s.count(a)==1,(f,a)
    s=s.replace(a,b)
   compile(s,f,'exec');(d/f).write_text(s)
  edit('vlut.py',[("class Lookup:","files="+repr(hs)+"\nclass Lookup:"),("self.lookup=buffer[key]","self.lookup=buffer[key]\n    def substitute(self,kind):\n        from pathlib import Path\n        path=Path(__file__).with_name(kind+'.npy')\n        assert sha(path)==files[kind]\n        self.lookup=torch.tensor(np.load(path).reshape(-1),device=self.lookup.device)")])
  edit('vgraph.py',[("POLICIES['Think']=POLICIES['Parent']=POLICIES['A6']","rebuild={'NewOn':'on','NewMix':'mix','NewOff':'off'}\nfor item in rebuild:POLICIES[item]=POLICIES['A6']"),("        self.parent=kind in ('p1','p3','share','noTable')","        table=rebuild.get(kind)\n        if table:kind='p3'\n        self.parent=kind in ('p1','p3','share','noTable')"),("        if self.parent:\n            self.bins.share=share","        if table:self.bins.event.substitute(table)\n        if self.parent:\n            self.bins.share=share"),("if kind in ('Parent','Think'):cal(self.view.ctypes.data,2 if kind=='Think' else 0)","if kind in rebuild:cal(self.view.ctypes.data,1 if kind=='NewMix' else 2)"),("if kind=='NoTable':key='noTable'","if kind in rebuild:key=kind")])
  methods=['interval-'+k+'-fast-onepass' for k in ['NewOn','NewMix','NewOff']]
  line=next(t for t in (src/'coverage.py').read_text().splitlines()if t.strip().startswith('methods=['))
  edit('coverage.py',[(line,'        methods=[(a,7,0.,False) for a in '+repr(methods)+']')])
  (d/'lock.json').write_text(json.dumps({f.name:sha(f)for f in d.iterdir()if f.is_file()and f.name!='lock.json'}))
print('ready',hs)
