from pathlib import Path
base=Path.cwd()
old=next(base.parent.parent.glob('ma-job-sample03*'))
u=old/'interval-recall-20261215';src=old/'teacher-sixteen-20261215';dst=base/'remake'
s=(u/'x_shared.py').read_text()
s=s.replace("assert os.environ['MA_JOB_NAME']==job.name","assert os.environ['MA_JOB_NAME']==Path(__file__).resolve().parents[2].name").replace('sys.path.insert(0,str(root))','')
(dst/'x_shared.py').write_text(s)
for f in ['x_slots.py','x_keys.py','x_distill.py']:(dst/f).write_bytes((u/f).read_bytes())
g=(old/'teacher-blend-20261216/grid_sweep.py').read_text()
g="from x_distill import *\nimport ctypes\nfrom x_slots import blobs,reference,tables,padded\n"+g[g.index('class Grid:'):g.index('@torch.no_grad()')]
b=(src/'x_build.py').read_text()
g+='''torch.set_num_threads(3)
out=prior16/'features'
'''+'\n'.join(l[4:] for l in b[b.index('    worker=ctypes'):b.index('    assert sha(V')].splitlines())+'\n'
g+="""
feat=features()
first,_=net('G3',True)
def prepare(z):
        h,c,y,end,dep,q,p=[np.ascontiguousarray(z[k])for k in ('h','ids','labels','end','depth','path','prior')]
        n=len(q);fold=np.ones(n,dtype='i4')
"""
g+=b[b.index('        q=q[:,:,::-1]'):b.index('        values=dict(')]+"""
        return {k:torch.from_numpy(np.ascontiguousarray(o)) for k,o in dict(ordered=ordered,ids=c,teacher=y,end=end,prior=p,signal=signal.astype('f2').reshape(n,16,3,16,8),depth=dep,fold=fold).items()}
@torch.no_grad()
def run():
 test=len(sys.argv)>1
 grid={k:Grid(64,1,1) for k in ('on','off','mix')}
 for i in range(1 if test else 32):
    noise=torch.from_numpy(np.random.default_rng(150216+i).standard_normal((1104,34),dtype='f4'))
    for mode in ('off','on'):
        if test:z=dict(np.load(prior16/'labels01/labels/00.npz'))
        else:
            z=dict(np.load(Path(mode)/f'input{i}.npz'));z.update(np.load(Path(mode)/f'labels{i}.npz'))
        fs=prepare(z)
        for pool in range(3):
            for j in torch.arange(48 if test else 1104).split(96):
                for b in batch(j,pool,first,feat,fs,noise):
                    grid[mode].add(b,j)
                    mask=j%2==int(mode=='on')
                    grid['mix'].add((b[0],None,*[t[mask]for t in b[2:]]),j[mask])
    print('done',i,flush=True)
 for tag,w in grid.items():
    print(tag,w.finish(),flush=True)
    if test:continue
    dst=Path(tag);dst.mkdir(exist_ok=True)
    np.savez(dst/'grid-options.npz',**{'64g1f1':w.table.numpy(),'64g1f1n':w.n.numpy()})
    interpolate(dst)
def interpolate(dst):
"""
g+='\n'.join('    '+l for l in (old/'teacher-blend-20261216/make_lut.py').read_text().splitlines()[3:])+'\nrun()\n'
compile(g,'build.py','exec');(dst/'build.py').write_text(g)
