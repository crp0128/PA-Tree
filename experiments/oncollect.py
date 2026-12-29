from pathlib import Path
import gzip,json,shutil
here=Path.cwd()
dest=here/'thinking'
for i in range(4):
 src=here/'collect'/str(i);d=dest/'collect'/str(i);d.mkdir(parents=True,exist_ok=True)
 assert not (d/'worker.log').exists()
 rows=json.load(gzip.open(src/'inputs.json.gz'))
 assert len(rows)==160
 for r in rows:
  assert r['tokens'][-4:]==[248068,271,248069,271]
  r['tokens'][-4:]=[248068,198]
 with gzip.open(d/'inputs.json.gz','wt')as f:json.dump(rows,f)
 for f in src.iterdir():
  if f.suffix=='.py' or f.name=='assignment.json':shutil.copyfile(f,d/f.name)
  elif f.suffix in ('.so','.npy','.txt','.pt') or f.name in ['source','fits.json']:(d/f.name).symlink_to(f.resolve())
 for f in d.glob('*.py'): 
  if 'parent.parent.parent' in f.read_text(): print(f.name)
shutil.copyfile('fit.py',dest/'fit.py')
