"""Exact fused gather of GDN inputs into packed leaf order."""
import torch
import triton
import triton.language as tl

@triton.jit
def gather(Q,K,V,G,B,I,OQ,OK,OV,OG,OB,N:tl.constexpr,H:tl.constexpr,D:tl.constexpr,
           QS:tl.constexpr,QH:tl.constexpr,QD:tl.constexpr,
           KS:tl.constexpr,KH:tl.constexpr,KD:tl.constexpr,
           VS:tl.constexpr,VH:tl.constexpr,VD:tl.constexpr,
           GS:tl.constexpr,GH:tl.constexpr,BS:tl.constexpr,BH:tl.constexpr,
           BLOCK:tl.constexpr):
    x=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid=x<N*H*D
    slot=x//(H*D); head=(x//D)%H; d=x%D
    src=tl.load(I+slot,mask=slot<N,other=0)
    q=tl.load(Q+src*QS+head*QH+d*QD,valid,other=0)
    k=tl.load(K+src*KS+head*KH+d*KD,valid,other=0)
    v=tl.load(V+src*VS+head*VH+d*VD,valid,other=0)
    tl.store(OQ+x,q,valid);tl.store(OK+x,k,valid);tl.store(OV+x,v,valid)
    scalar=valid&(d==0)
    g=tl.load(G+src*GS+head*GH,scalar,other=0)
    b=tl.load(B+src*BS+head*BH,scalar,other=0)
    tl.store(OG+slot*H+head,g,scalar);tl.store(OB+slot*H+head,b,scalar)

def fused_gdn_gather(query,key,value,g,beta,indices):
    _,_,h,d=query.shape;n=indices.numel();dev=query.device
    q=torch.empty((n,h,d),dtype=query.dtype,device=dev)
    k=torch.empty((n,h,d),dtype=key.dtype,device=dev)
    v=torch.empty((n,h,d),dtype=value.dtype,device=dev)
    decay=torch.empty((n,h),dtype=g.dtype,device=dev)
    rate=torch.empty((n,h),dtype=beta.dtype,device=dev)
    gather[(triton.cdiv(n*h*d,512),)](query,key,value,g,beta,indices,q,k,v,decay,rate,n,h,d,
        *query.stride()[1:],*key.stride()[1:],*value.stride()[1:],*g.stride()[1:],*beta.stride()[1:],512)
    return q,k,v,decay,rate

@triton.jit
def gather_qk(Q,K,I,OQ,OK,N:tl.constexpr,H:tl.constexpr,D:tl.constexpr,
              QS:tl.constexpr,QH:tl.constexpr,QD:tl.constexpr,
              KS:tl.constexpr,KH:tl.constexpr,KD:tl.constexpr,BLOCK:tl.constexpr):
    x=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid=x<N*H*D
    slot=x//(H*D);head=(x//D)%H;d=x%D
    src=tl.load(I+slot,mask=slot<N,other=0)
    q=tl.load(Q+src*QS+head*QH+d*QD,valid,other=0)
    k=tl.load(K+src*KS+head*KH+d*KD,valid,other=0)
    tl.store(OQ+x,q,valid);tl.store(OK+x,k,valid)

def qk_gdn_gather(query,key,value,g,beta,indices):
    _,_,h,d=query.shape;n=indices.numel();dev=query.device
    q=torch.empty((n,h,d),dtype=query.dtype,device=dev)
    k=torch.empty((n,h,d),dtype=key.dtype,device=dev)
    gather_qk[(triton.cdiv(n*h*d,512),)](query,key,indices,q,k,n,h,d,*query.stride()[1:],*key.stride()[1:],512)
    return q,k,value[0].index_select(0,indices),g[0].index_select(0,indices),beta[0].index_select(0,indices)
