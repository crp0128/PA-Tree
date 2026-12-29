from pathlib import Path
import json,gzip,numpy as np
base=Path.cwd();root=base/'remake';root.mkdir(exist_ok=True)
old=next(base.parent.parent.glob('ma-job-sample03*'))
src=old/'teacher-sixteen-20261215'
rng=np.random.default_rng(171216)
pairs=[]
for p in [base/'collect',base/'thinking/collect']:
 rows=json.load(gzip.open(p/'0/inputs.json.gz'))
 pairs.append([(r['tokens'],np.load(next(p.glob('?/dspine-'+str(i)+'.npz')))['answer'])for i,r in enumerate(rows[:120])])
pool=[]
for i,((p,a),(q,b))in enumerate(zip(*pairs)):
 assert p[:-4]==q[:-2] and p[-4:]==[248068,271,248069,271] and q[-2:]==[248068,198]
 for j in range(max(7,103-len(q)),min(len(a),len(b))):
  if not np.isin([*a[j-6:j],*b[j-6:j]],[248044,248046]).any():pool.append((i,j))
print('eligible',len(pool))
n=35328
take=np.array(pool)[rng.choice(len(pool),size=n,replace=False)]
dep=rng.choice(np.arange(1,7,dtype='i4'),n,p=[.4,.25,.15,.1,.06,.04])
for tag,data in zip(['off','on'],pairs):
 out=root/tag;out.mkdir(exist_ok=True)
 h=np.full((n,2048),-1,dtype='i4');short=np.zeros((n,96),dtype='i4')
 for k,((i,j),d)in enumerate(zip(take,dep)):
  p,a=data[i];prefix=p+a[:j].tolist()
  short[k]=prefix[-96:];v=prefix[:-d][-2048:]
  h[k,-len(v):]=v
 for rank in range(32):
  sl=slice(rank*1104,(rank+1)*1104)
  np.savez(out/f'input{rank}.npz',short=short[sl],h=h[sl],depth=dep[sl],ij=take[sl])
s=(src/'x_label.py').read_text()
t=(src/'x_teacher.py').read_text()
s1="""import sys,os,json,time,torch,torch_npu,numpy as np
from pathlib import Path
from safetensors import safe_open
from engram_lab.engines import qwen35 as engine
from torch.nn import functional as F
scratch=Path('/cache/pa-tree-user')/os.environ['MA_JOB_NAME']/'longtail-exact-engram-20261214'
read=lambda p:json.loads(p.read_bytes())
now=time.time
"""
s1+=t[t.index('def broadcast_attn'):t.index('    def project(')]
s1+=s[s.index('def compute(lp'):s.index('@torch.inference_mode()')]
s1+="""
@torch.inference_mode()
def label(rank):
    card=rank%8
    torch.set_num_threads(1);torch.npu.set_device(card)
    t=Teacher(f'npu:{card}')
    for tag in ['off','on']:
        target=Path(tag)/f'labels{rank}.npz'
        if target.exists():continue
        q=np.load(Path(tag)/f'input{rank}.npz')
        z={'depth':q['depth']};q=q['short']
        rows=[];b=48
"""
s1+=s[s.index('        def base(a)'):s.index("        tmp=d/")]
s1+="""
        tmp=target.with_suffix('.tmp')
        with tmp.open('wb')as f:np.savez(f,path=path,prior=p,ids=ids,labels=labels,end=end)
        tmp.replace(target)
        print('DONE',tag,flush=True)
if __name__=='__main__':label(int(sys.argv[1]))
"""
compile(s1,'label.py','exec');(root/'label.py').write_text(s1)
print('prepared')
