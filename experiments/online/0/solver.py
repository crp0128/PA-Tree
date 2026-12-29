import ctypes as c
from pathlib import Path
lib=c.CDLL(str(Path(__file__).with_name('tree.so')))
tree=lib.tree
tree.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_double,c.c_int,c.c_double,c.c_void_p]
tree.restype=c.c_int
def choose(obj,view,stop,budget,cap,gamma,clip,cost):
    if not hasattr(obj,'opt'):
        obj.opt=((c.c_int*len(stop))(*stop),(c.c_int*32)())
    stops,out=obj.opt
    n=tree(view.ctypes.data,stops,len(stops),budget,cap,gamma,clip,cost,out)
    assert 1<=n<=cap,n
    return tuple(tuple(out[i+1:i+1+out[i]])for i in range(0,n*8,8))

