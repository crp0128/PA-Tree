import numpy as np,subprocess,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
source=here/'collect/0/path.cpp'
names=['A6','Parent','Conf','Return']
for i in range(4):
 d=here/'online'/str(i)
 assert not (d/'worker.log').exists()
 def edit(filename,a,b):
  p=d/filename;s=p.read_text();assert a in s
  s=s.replace(a,b);compile(s,filename,'exec');p.write_text(s)
 co=np.load('coef.npy')
 assert np.isfinite(co).all()
 (d/'cal.cpp').write_text("""static const float coef[]={"""+','.join(str(float(x)) for x in co.ravel())+"""};
extern "C" void apply_scores(float* view,int mode){
 for(int s=0;s<3;s++)for(int d=1;d<7;d++){
  const int grp=mode==1?std::min(3,int(view[112+d]*4)):s;
  for(int r=0;r<16;r++){
   float& v=view[119+(s*7+d)*16+r];
   int idx=288*mode+grp*72+((d>=3)*3+std::min(2,r))*12+std::min(11,int(v*12));
   v*=coef[idx];
  }
 }
}
""")
 subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-include','algorithm',str(d/'cal.cpp'),'-o',str(d/'cal.so')],check=True)
 edit('vgraph.py','from pathsolver import solve,POLICIES',"""from pathsolver import solve,POLICIES
from pathlib import Path
import ctypes
cal=ctypes.CDLL(str(Path(__file__).with_name('cal.so'))).apply_scores
cal.argtypes=[ctypes.c_void_p,ctypes.c_int]
cal.restype=None
versions=['Parent','Conf','Return']
for name in versions:POLICIES[name]=POLICIES['A6']""")
 edit('vgraph.py','paths=solve(self,self.view','if kind in versions:cal(self.view.ctypes.data,versions.index(kind))\n            paths=solve(self,self.view')
 edit('coverage.py',"['native-draftgraph', 'interval-A6-fast-onepass']",repr(['interval-'+a+'-fast-onepass' for a in names]))
 # balance ordering within each lane
 edit('coverage.py','offset=index%len(methods)','offset=(index//8+index%8)%len(methods)')
 print(i,flush=True)

