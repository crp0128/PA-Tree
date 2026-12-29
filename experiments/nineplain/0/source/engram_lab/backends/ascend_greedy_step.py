"""One frozen feedback stage: ordered FP32 sum, first argmax and rolling history."""
import torch
import triton
import triton.language as tl


@triton.jit
def _step(B2,B3,B4,SEM,MIX,GATE,UNARY,LAMBDA,CAND,HISTORY,NEXT,PATH,J:tl.constexpr,K:tl.constexpr):
    i=tl.arange(0,K)
    v2=tl.load(B2+i)*tl.load(MIX)
    v3=tl.load(B3+i)*tl.load(MIX+1)
    v4=tl.load(B4+i)*tl.load(MIX+2)
    residual=((v2+0.)+v3)+v4
    residual=residual+tl.load(GATE)*tl.load(SEM+i)
    scores=tl.load(UNARY+i)+tl.load(LAMBDA)*residual
    best=tl.max(scores,0)
    rank=tl.min(tl.where(scores==best,i,2147483647),0)
    token=tl.load(CAND+rank)
    tl.store(PATH+J,token)
    d=tl.arange(0,4)
    previous=tl.load(HISTORY+d+1,d<3,other=0)
    tl.store(NEXT+d,tl.where(d==3,token,previous))


def step(branches,semantic,head,unary,scale,candidates,history,path,index):
    if candidates.numel() not in (8,16):raise ValueError('Expected width8/16 greedy feedback')
    next_history=torch.empty((1,4),dtype=torch.long,device=history.device)
    _step[(1,)](*branches,semantic,head.mixture_weights(),head.semantic_gate,unary,scale,
        candidates,history,next_history,path,index,candidates.numel(),enable_fp_fusion=False)
    return next_history
