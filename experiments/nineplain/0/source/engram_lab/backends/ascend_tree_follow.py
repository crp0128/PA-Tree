"""Find accepted tree route and build commit payload on device."""
import triton
import triton.language as tl

@triton.jit
def follow(TOKEN,PARENT,VERDICT,OUT,W:tl.constexpr):
    i=tl.arange(0,16)
    tokens=tl.load(TOKEN+i,mask=i<W,other=-1)
    parents=tl.load(PARENT+i,mask=i<W,other=-1)
    cur=tl.full((),0,tl.int64)
    live=tl.full((),1,tl.int1)
    tl.store(OUT,cur);tl.store(OUT+8,1)
    for step in tl.static_range(1,8):
        value=tl.load(VERDICT+cur)
        match=(i<W)&(i>0)&(parents==cur)&(tokens==value)&live
        nxt=tl.min(tl.where(match,i,16),axis=0).to(tl.int64)
        live=live&(nxt<16)
        cur=tl.where(live,nxt,cur)
        tl.store(OUT+step,tl.where(live,cur,0))
        tl.store(OUT+8+step,live.to(tl.int64))
    tl.store(OUT+16,cur)
    tl.store(OUT+17,tl.load(VERDICT+cur))

def tree_follow(tokens,parents,verdict,output):
    follow[(1,)](tokens,parents,verdict,output,tokens.numel())
