from pathlib import Path
import gzip,json,sys,hashlib,shutil
here=Path(__file__).resolve().parent
base=here.parent/'v2-opt-20261216/nineA6'
bank=json.load(gzip.open(here/'seeds/0/inputs.json.gz'))
orig=json.load(gzip.open(base/'0/inputs.json.gz'))
ids={(tuple(t['tokens']),t['seed']):i for i,t in enumerate(orig)}
for side in ('dspine','dflash2'):
 jmap={ids[tuple(t['tokens']),t['seed']]:i for i,t in enumerate(bank[:256])}
 assert len(jmap)==256
 have={}
 for f in base.glob('*/results/'+side+'/*.json'):
  j=int(f.stem)
  if j in jmap:have[jmap[j]]=json.loads(f.read_bytes())['arms']['native-draftgraph']
 other={int(f.stem):json.loads(f.read_bytes())['arms'] for f in (here/'seeds').glob('*/results/'+side+'/*.json')if int(f.stem)<256}
 assert all(have[j]['output_sha256']==next(iter(v.values()))['output_sha256'] for j,v in other.items())
 def report(group,label):
  t,r,n,s=[sum(a[k]for a in group)for k in ['generated_tokens','rounds','proposed_nodes','elapsed_s']]
  print(side,label,len(group),round((t-len(group))/r,4),round(t/s,2),round(n/r,4))
 report(list(have.values()),'fullnative')
 report([have[j]for j in other],'native')
 for k in next(iter(other.values())):report([v[k]for v in other.values()],k)
 (here/('historic-'+side+'.json')).write_text(json.dumps(have))
if 'stage' not in sys.argv:sys.exit()
for i in range(4):
 src=here/'online'/str(i)
 d=here/'native'/str(i);d.mkdir(exist_ok=True,parents=True)
 assert not (d/'worker.log').exists()
 for f in (base/'0').iterdir():
  if f.name=='coverage.py':
   s=f.read_text().replace("['native-draftgraph', 'interval-A6-fast-onepass']","['native-draftgraph']")
   assert "for a in ['native-draftgraph']" in s
   compile(s,'coverage.py','exec');(d/f.name).write_text(s)
  elif f.name=='worker.py':shutil.copyfile(src/'worker.py',d/f.name)
  elif f.suffix in ['.so','.pt','.py','.txt','.npy'] or f.name in ['source','fits.json']:
   if not (d/f.name).exists():(d/f.name).symlink_to(f.resolve())
 (d/'inputs.json.gz').symlink_to(here/'seeds/0/inputs.json.gz')
 (d/'assignment.json').write_bytes((here/'seeds/0/assignment.json').read_bytes())

