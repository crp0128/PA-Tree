from pathlib import Path
import shutil
here=Path(__file__).resolve().parent
assert not list((here/'seeds').glob('*/worker.log'))
for i in range(4):
 d=here/'seeds'/str(i)
 shutil.copyfile(here/'online'/str(i)/'cal.so',d/'cal.so')
 f=d/'coverage.py';s=f.read_text()
 assert "'interval-NoTable-fast-onepass', 'interval-A6-fast-onepass'" in s
 s=s.replace("'interval-NoTable-fast-onepass', 'interval-A6-fast-onepass'","'interval-NoTable-fast-onepass', 'interval-A6-fast-onepass', 'interval-Parent-fast-onepass'")
 compile(s,str(f),'exec');f.write_text(s)
 f=d/'vgraph.py';s=f.read_text()
 assert 'paths=solve(self,self.view' in s
 s=s.replace("POLICIES['NoTable']=POLICIES['A6']","""POLICIES['NoTable']=POLICIES['A6']
POLICIES['Parent']=POLICIES['A6']
from pathlib import Path
cal=ctypes.CDLL(str(Path(__file__).with_name('cal.so'))).apply_scores
cal.argtypes=[ctypes.c_void_p,ctypes.c_int]
cal.restype=None""").replace('paths=solve(self,self.view',"if kind=='Parent':cal(self.view.ctypes.data,0)\n            paths=solve(self,self.view")
 compile(s,str(f),'exec');f.write_text(s)
 print(i,'ready')

