"""Exact integer update of verified prefix24, after accepted tokens and bonus."""
import triton
import triton.language as tl


@triton.jit
def advance(PREFIX,PATH,VERDICT,NEXT,ACCEPTED:tl.constexpr):
    d=tl.arange(0,32);shift:tl.constexpr=ACCEPTED+1
    previous=tl.load(PREFIX+d+shift,d<24-shift,other=-1)
    rank=d-(24-shift)
    proposed=tl.load(PATH+rank,(d<24)&(rank>=0)&(rank<ACCEPTED),other=-1)
    bonus=tl.load(VERDICT+ACCEPTED)
    value=tl.where(d<24-shift,previous,tl.where(rank<ACCEPTED,proposed,bonus))
    tl.store(NEXT+d,value,d<24)


@triton.jit
def advance_verified(PREFIX,PATH,VERDICT,READY,LENGTH,NEXT,COUNT):
    i=tl.arange(0,8);length=tl.load(LENGTH);ready=tl.load(READY)!=0
    proposal=tl.load(PATH+i,(i<length)&(i<7),other=-1)
    verified=tl.load(VERDICT+i,i<length,other=-1)
    accepted=tl.min(tl.where((i<length)&(proposal!=verified),i,length),0)
    shift=tl.where(ready,accepted+1,0)
    d=tl.arange(0,32);rank=d-(24-shift)
    previous=tl.load(PREFIX+d+shift,d<24-shift,other=-1)
    proposed=tl.load(PATH+rank,(d<24)&(rank>=0)&(rank<accepted),other=-1)
    bonus=tl.load(VERDICT+accepted)
    value=tl.where(d<24-shift,previous,tl.where(rank<accepted,proposed,bonus))
    tl.store(NEXT+d,value,d<24)
    tl.store(COUNT,tl.where(ready,accepted,-1))
