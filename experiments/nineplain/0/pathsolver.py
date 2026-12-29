from pathlib import Path
import ctypes as c
tree=c.CDLL(str(Path(__file__).with_name('path.so'))).path_tree
tree.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_double,c.c_double,c.c_double,c.c_void_p]
tree.restype=c.c_int
POLICIES={
 'A1':(1,1.30,.5,.06), # main only
 'A2':(3,1.30,0.,.06), # parent only
 'A3':(3,1.30,.5,.06),
 'A4':(3,1.40,.5,.06),
 'A5':(3,1.40,.5,0.),
 'A6':(3,1.30,.5,0.),
 'A7':(3,1.40,.5,.025),
}
def solve(obj,view,stop,n,settings):
    if not hasattr(obj,'pmem'):
        obj.pmem=((c.c_int*len(stop))(*stop),(c.c_int*24)())
    st,out=obj.pmem
    k=tree(view.ctypes.data,st,len(st),n,*settings,out)
    assert 1<=k<=3,k
    return tuple(tuple(out[i+1:i+1+out[i]]) for i in range(0,k*8,8))
if __name__=='__main__':
    import numpy as np,math,time
    from types import SimpleNamespace
    rng=np.random.default_rng(613)
    obj=SimpleNamespace()
    for it in range(1500):
        cap=int(rng.integers(1,8))
        ids=np.array([rng.choice(32,16,replace=False)for _ in range(7)])
        scores=rng.dirichlet(np.ones(16),size=(3,7)).astype('f')
        raw=rng.uniform(.2,.9,size=7).astype('f')
        x=np.concatenate((ids.ravel(),raw,scores.ravel())).astype('f')
        settings=list(POLICIES.values())[it%7]
        paths=solve(obj,x,{0,1,2},cap,settings)
        index=[{t:i for i,t in enumerate(row)}for row in ids]
        nodes={tuple(index[d][t]for d,t in enumerate(p[:i+1]))for p in paths for i in range(len(p))}
        assert len(nodes)==cap and all(not set(p[:-1])&{0,1,2}for p in paths)
        if cap>3 or it>=240:continue
        states,gamma,floor,cost=settings
        def reward(p):
            a=b=1.
            for d,j in enumerate(p):
                a*=float(scores[min(p[d-1],states-1)if d else 0,d,j])*(gamma if d else 1.)
                b*=float(raw[d])
            return a+(floor*max(0.,b-a) if not any(p)else 0.)
        def val(s):
            return (1+sum(map(reward,s)))/(1+cost*(len(s-{p[:-1]for p in s})>1))
        sets={frozenset()}
        for _ in range(cap):
            sets={s|{p+(j,)}for s in sets for p in s|{()} if not p or ids[len(p)-1,p[-1]] not in {0,1,2}for j in range(16)if p+(j,) not in s}
        assert abs(val(nodes)-max(map(val,sets)))<1e-10
    t=time.perf_counter()
    for _ in range(10000):solve(obj,x,{0,1,2},7,(3,1.4,.5,.025))
    print('PASS 1500',100*(time.perf_counter()-t),'us')

