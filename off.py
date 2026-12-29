from pathlib import Path
import json,gzip,hashlib,random
root=Path('off256')
rows=json.load(gzip.open('online/0/inputs.json.gz'))
assert len(rows)==256
digest=lambda x:hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
for r in rows:
 assert r['tokens'][-2:]==[248068,198] and digest(r['tokens'])==r['input_ids_sha256']
 r['tokens'][-2:]=[248068,271,248069,271]
 r['input_ids_sha256']=digest(r['tokens'])
for i in range(4):
 src=Path('seeds')/str(i);d=root/str(i)
 d.mkdir(parents=True,exist_ok=True)
 assert not (d/'worker.log').exists()
 for f in src.iterdir():
  if f.name=='coverage.py':
   s=f.read_text()
   old=next(t for t in s.splitlines()if t.strip().startswith('methods=['))
   s=s.replace(old,"        methods=[(a,7,0.,False) for a in ['native-draftgraph','interval-NoTable-fast-onepass','interval-Parent-fast-onepass']]")
   compile(s,f.name,'exec');(d/f.name).write_text(s)
  elif f.suffix in ('.py','.pt','.so','.txt','.npy') or f.name in ['source','fits.json']:
   if not (d/f.name).exists():(d/f.name).symlink_to(f.resolve())
 with gzip.open(d/'inputs.json.gz','wt')as z:json.dump(rows,z)
 plan=json.load(open(src/'assignment.json'))
 for side in plan:
  for node,slots in plan[side].items():
   for k in slots:slots[k]=[j for j in slots[k] if j<256]
  assert sorted(j for n in plan[side].values()for lane in n.values()for j in lane)==list(range(256))
 (d/'assignment.json').write_text(json.dumps(plan))
 (d/'lock.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in d.iterdir()if f.is_file()and f.name!='lock.json'}))
print('staged 256 per side')
