import json,gzip,glob
from pathlib import Path
base=Path('../v2-opt-20261216/nineA6')
def read(f):return [tuple(x['tokens'])for x in json.load(gzip.open(f))]
test=set(read('online/0/inputs.json.gz'))
full=read(base/'0/inputs.json.gz')
ix={i for i,r in enumerate(full)if r not in test}
print(len(ix),len({full[i]for i in ix}))
for side in ('dspine','dflash2'):
 rows=[json.load(open(f)) for f in base.glob('*/results/'+side+'/*.json') if int(f.stem) in ix]
 assert {r['index']for r in rows}==ix and len(rows)==len(ix)
 for m in rows[0]['arms']:
  tot=lambda k:sum(r['arms'][m][k]for r in rows)
  print(side,m,(tot('generated_tokens')-len(ix))/tot('rounds'),tot('generated_tokens')/tot('elapsed_s'))

