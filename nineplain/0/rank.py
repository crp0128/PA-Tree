"""NPU exact-rank kernels, qualified against stable sorting on the same card."""
import time,torch,triton,triton.language as tl
from runtime import capture
from top import exact
from engram_lab.engines import dflash2 as df,dspine as dm
from engram_lab.engines.stable_candidates import stable_topk

@triton.jit
def encode(X,Y,N:tl.constexpr,CHUNK:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    word=tl.load(X+i,i<N,other=0.).to(tl.int32,bitcast=True)
    rank=tl.where(word<0,(-2147483647-1)-word,word)
    key=(rank>>2)+1073741824+16383-i%CHUNK
    tl.store(Y+i,key.to(tl.float32,bitcast=True),i<N)
def pack(x,chunk):
    out=torch.empty_like(x)
    encode[(triton.cdiv(x.numel(),2048),)](x,out,x.numel(),chunk,2048)
    return out

class Rank:
    enabled=False
    def __init__(self,device):
        self.device=device
        self.graph=None
        self.replays=0
        self.variants={}
        self.chunk=-1
        self.verify=0
        self.errors=0
        self.calls=0
        self.buf=torch.zeros((1,7,248320),device=device,dtype=torch.float32)
        self.qualify()
        dm.stable_topk=df.stable_topk=self.run
    def qualify(self):
        rng=torch.Generator().manual_seed(601)
        tests=[]
        for i in range(5):
            x=torch.randn(self.buf.shape,generator=rng).bfloat16().float()
            if i==0:x.zero_()
            if i==1:x=-x.abs()
            if i==2:x=(x*2).round()
            if i==3:x[...,::8192]=1234.
            tests.append((x.to(self.device),x.argsort(dim=-1,descending=True,stable=True)[...,:16].to(self.device)))
        torch.npu.synchronize(self.device)
        for chunk in [0,4096,8192,16384]:
            def run():
                if not chunk:return stable_topk(self.buf,16,512)
                return exact(self.buf,16,chunk,pack)
            graph,out=capture(self.device,run)
            ok=True
            for x,want in tests:
                self.buf.copy_(x)
                graph.replay()
                if not torch.equal(out,want):ok=False;break
            if not ok:
                print('RANK_REJECT',chunk,flush=True)
                graph.reset()
                continue
            torch.npu.synchronize(self.device)
            t=time.perf_counter()
            for _ in range(40):graph.replay()
            torch.npu.synchronize(self.device)
            self.variants[chunk]=(time.perf_counter()-t)/40
            if self.chunk<0 or self.variants[chunk]<self.variants[self.chunk]:
                if self.graph is not None:self.graph.reset()
                self.graph,self.out,self.chunk=graph,out,chunk
            else:graph.reset()
        assert self.graph is not None
        print('RANK_CHOSEN',self.chunk,self.variants,flush=True)
    def run(self,logits,width,chunk_size=None):
        if not self.enabled:return stable_topk(logits,width,chunk_size)
        assert logits.dtype==self.buf.dtype and logits.shape==self.buf.shape and width==16
        self.buf.copy_(logits)
        self.graph.replay()
        self.replays+=1
        if self.verify:
            self.verify-=1
            assert torch.equal(self.out,stable_topk(logits,width,chunk_size))
        return self.out
    def close(self):
        torch.npu.synchronize(self.device)
        self.graph.reset()
        dm.stable_topk=df.stable_topk=stable_topk

