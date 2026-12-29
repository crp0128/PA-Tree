from pathlib import Path
import json,gzip,hashlib,subprocess,sys
root=Path('seeds')
bank=json.load(gzip.open(root/'0/inputs.json.gz'))
assert len(bank)==768
for i,b in enumerate(bank):
 assert b['tokens']==bank[i%256]['tokens'] and b['seed']==bank[i%256]['seed']+[0,1000003,2000003][i//256]
for i in range(4):
 d=root/str(i)
 assert json.load(gzip.open(d/'inputs.json.gz'))==bank
 assert json.load(open(d/f'adapter-node-{i:02}.exit'))=={}
 plan=json.load(open(d/'assignment.json'))
 for side in ['dspine','dflash2']:
  for l,ids in plan[side][str(i)].items():
   for j in ids:
    x=json.load(open(d/'results'/side/f'{j:04}.json'))
    assert int(x['lane'])==int(l) and x['index']==j and x['node']==i
    assert x['matched_output'] and x['performance_cap']==2048
    assert x['seed']==bank[j]['seed'] and x['id']==bank[j]['id']
    a=list(x['arms'].values())
    assert len(a)==5 and len(set(m['output_sha256'] for m in a))==1
    for m in a:
     assert 0<m['generated_tokens']<=2048 and m['elapsed_s']>0 and 0<m['proposed_nodes']<=7*m['rounds']
     assert m['serial_proposals']==0 and m['frontier_graph_rounds']==m['rounds']
     assert sum(m['budget_histogram'].values())==m['rounds']
assert len(list(root.glob('?/results/*/*.json')))==1536
subprocess.run([sys.executable,'seedstat.py'],check=True)
subprocess.run([sys.executable,'native.py'],check=True)
print('verified all seeds')
