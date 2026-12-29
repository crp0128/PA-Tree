from pathlib import Path
import sys
for i in (2,3):
 d=Path(sys.argv[1])/str(i)
 p=d/'worker.py'
 s=p.read_text().replace("str(root/'x_horizon.py'),","")
 p.write_text(s)
 if sys.argv[1]=='collect':
  a=d/'attempt2';a.mkdir()
  for f in [*d.glob('*.log'),*d.glob('*.exit')]:f.rename(a/f.name)
