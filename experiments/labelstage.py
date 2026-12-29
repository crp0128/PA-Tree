from pathlib import Path
root=Path.cwd()/'remake'
w=Path('collect/0/worker.py').read_text()
a=w[:w.index('manifest=')]+w[w.index('cache='):w.index('try:\n    specs=')]
a+="""
try:
 for card in range(8):
    rank=node*8+card
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(folder/'source')+':'+str(root.parent),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    with (folder/f'card-{card}.log').open('a')as log:
      p=subprocess.Popen([runtime,'-Bu','label.py',str(rank)],cwd=folder.parent,env=env,stdout=log,stderr=subprocess.STDOUT)
    active.append((card,p,[]));print('start',rank,p.pid,flush=True)
    time.sleep(1.5)
finally:
 failed={}
 for card,p,_ in active:
    if p.wait():failed[str(card)]=p.returncode
 (folder/f'adapter-node-{node:02}.exit').write_text(json.dumps(failed))
"""
compile(a,'worker','exec')
for i in range(4):
 d=root/str(i);d.mkdir(exist_ok=True)
 for k in ('source','runtime.txt'):
  if not (d/k).exists():(d/k).symlink_to((Path('collect')/str(i)/k).resolve())
 (d/'worker.py').write_text(a)
print('label workers ready')
