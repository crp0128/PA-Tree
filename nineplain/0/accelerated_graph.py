from x_shared import root,prev
root=root.parent/"teacher-resume-20261216"
from accelerated_bins import DeviceBins
import ctypes,time,torch,numpy as np,math
from engram_lab.tree_candidates import ranked_prefix_tree
from engram_lab.universal_teacher import normalized_base
class Frontier:
    def __init__(self,c,u,prefix,router,kind):
        selector=router.selector
        self.c=c.clone()
        self.u=u.clone()
        device=c.device
        self.bins=DeviceBins(router,kind,device)
        self.bins.copy(*prefix)
        stream=torch.npu.Stream(device=device)
        stream.wait_stream(torch.npu.current_stream(device))
        self.idx=idx=torch.tensor([1,16,256,4096],device=device,dtype=torch.long)
        def run():
            c=self.c
            base=normalized_base(self.u,router.temperature)
            probs=base.softmax(-1)
            nodes,mass=ranked_prefix_tree([p[None,:] for p in probs],c,selector.stop,16,with_mass=True)
            words=[c.flatten().int(),nodes.flatten().int()]
            vals=[mass.flatten(),self.bins.score(c,base,nodes,mass,router).flatten()]
            out=torch.cat([torch.cat(words),torch.cat(vals).float().contiguous().view(torch.int32)])
            if self.bins.is_slot:out=torch.cat((out,self.bins.dynamic.flatten().int()))
            return out
        with torch.npu.stream(stream):run()
        stream.synchronize()
        self.graph=torch.npu.NPUGraph()
        with torch.npu.graph(self.graph,stream=stream):self.value=run()
        torch.npu.current_stream(device).wait_stream(stream)

p=ctypes.c_void_p
pick=ctypes.CDLL(str(prev.parent/'ctre-20261213/libcaproute3.so')).cap_choose_from_payload
pick.argtypes=[p,p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,p,ctypes.c_int]
pick.restype=ctypes.c_int
fast_pick=ctypes.CDLL(str(root/'teacher_dp.so')).cap_choose_from_payload
fast_pick.argtypes=pick.argtypes
fast_pick.restype=pick.restype
class Pinned(Frontier):
    def __init__(self,c,u,pre,router,kind,stop):
        super().__init__(c,u,pre,router,kind)
        self.choose_impl=fast_pick if kind in ('R','Q')else pick
        self.verified=False
        self.host=torch.empty(self.value.shape,dtype=torch.int32,device='cpu',pin_memory=True)
        self.view=self.host.numpy()
        self.answer=np.empty((3*8+1,),np.int32)
        self.stop=np.array(list(stop),np.int32)
        self.args=(self.host.data_ptr(),self.stop.ctypes.data,len(self.stop))
        self.out=self.answer.ctypes.data
    def choose(self,c,u,pre,planned,leaves,floor):
        self.c.copy_(c)
        if self.u is not None:self.u.copy_(u)
        self.bins.copy(*pre)
        self.graph.replay()
        self.host.copy_(self.value)
        m=self.choose_impl(*self.args,planned,leaves,floor,self.out,int(self.host.numel()>2000))
        assert 0<m<=leaves<=3 and 0<planned<=7,m
        a=self.answer.tolist()
        if m==1:return (tuple(a[1:1+a[0]]),),bool(a[24])
        if m==2:return (tuple(a[1:1+a[0]]),tuple(a[9:9+a[8]])),bool(a[24])
        return (tuple(a[1:1+a[0]]),tuple(a[9:9+a[8]]),tuple(a[17:17+a[16]])),bool(a[24])


from x_heap import best
POLICY={'B':(1.3,False),'C':(1.4,False),'D':(1.3,True),'E':(1.4,True),'F':(1.3,False)}
class Position:
    def __init__(self,c,u,router,kind,pre):
        self.c=c.clone()
        self.u=u.clone()
        device=c.device
        self.bins=DeviceBins(router,kind,device)
        self.bins.copy(*pre)
        stream=torch.npu.Stream(device=device)
        stream.wait_stream(torch.npu.current_stream(device=device))
        def run():
            lp=normalized_base(self.u,router.temperature)
            if kind=='plain':v=lp.exp()
            else:v=self.bins.score(self.c,lp,None,None,router)
            values,idx=v.sort(dim=1,descending=True)
            ids=self.c.gather(1,idx)
            return torch.cat((ids.float(),values),1)
        with torch.npu.stream(stream):run()
        stream.synchronize()
        self.graph=torch.npu.NPUGraph()
        with torch.npu.graph(self.graph,stream=stream):self.value=run()
        torch.npu.current_stream(device=device).wait_stream(stream)
        self.host=torch.empty((7,32),dtype=torch.float32,device='cpu',pin_memory=True)
        self.view=self.host.numpy()
        self.checked=False
    def run(self,c,u,router,pre,stop,planned,cap,horizon,kind):
        self.c.copy_(c);self.u.copy_(u)
        self.bins.copy(*pre)
        self.graph.replay()
        self.host.copy_(self.value)
        if not self.checked:
            assert np.isfinite(self.view).all() and np.min(self.view[:,16:])>=0 and self.view[:,16:].max()<=1.00001
            assert np.array_equal(np.sort(self.view[:,:16],1),np.sort(c.cpu().numpy(),1))
            assert (np.diff(self.view[:,16:],axis=1)<=0).all()
            if self.bins.kind!='plain':
                joint=self.bins.joint.cpu().numpy()
                assert abs(joint.sum(1)-1.).max()<1.e-5
                assert np.isfinite(joint).all()
            self.checked=True
            print('POSITION_OK',self.bins.kind,router.scale,router.mix,flush=True)
        a=time.perf_counter()
        ids=self.view[:,:16].astype('i').tolist()
        paths,n=best(ids,self.view[:,16:].tolist(),stop,planned,cap,horizon,*POLICY[kind])
        router.phase_stats[5]+=time.perf_counter()-a
        router.queued+=n
        return paths,False
def fast(router,seq,c,u,planned,leaves,stop,kind,floor,horizon):
    offset=len(seq)-router.prompt_length
    pre=(seq,router.draws[offset:offset+7])
    if not hasattr(router,'pinned'):router.pinned={}
    router.frontier_replays=getattr(router,'frontier_replays',0)+1
    if kind in ('M0O1','O0','G','H','I','J','K','L','M','R','Q'):
        if kind not in router.pinned:router.pinned[kind]=Pinned(c,u,pre,router,kind,stop)
        return router.pinned[kind].choose(c,u,pre,planned,leaves,floor)
    key='table' if kind=='F' else 'fixed'
    if key not in router.pinned:router.pinned[key]=Position(c,u,router,key,pre)
    return router.pinned[key].run(c,u,router,pre,stop,planned,leaves,horizon,kind)
