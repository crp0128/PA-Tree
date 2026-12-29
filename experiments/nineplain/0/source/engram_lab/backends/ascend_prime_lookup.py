"""Inference-only signed-int64 prime hash and exact BF16 row copies."""
import torch
import triton
import triton.language as tl


@triton.jit
def positive_remainder(value,prime):
    rem=value % prime
    return tl.where(rem<0,rem+prime,rem)


@triton.jit
def _lookup(HISTORY,CAND,COEFF,PRIMES,OFFSETS,TABLE,OUT,INDEX,
            K:tl.constexpr,N:tl.constexpr,HS:tl.constexpr,CS:tl.constexpr,
            BLOCK_C:tl.constexpr,DEBUG:tl.constexpr):
    tile=tl.program_id(0);head=tl.program_id(1)
    tiles:tl.constexpr=(K+BLOCK_C-1)//BLOCK_C
    batch=tile//tiles;columns=(tile%tiles)*BLOCK_C+tl.arange(0,BLOCK_C)
    valid=columns<K
    coefficient=tl.load(COEFF+head*N+N-1).to(tl.int64)
    token=tl.load(CAND+batch*CS+columns,valid,other=-1).to(tl.int64)+1
    value=token*coefficient
    for j in tl.static_range(0,N-1):
        previous=tl.load(HISTORY+batch*HS+4-(N-1)+j).to(tl.int64)+1
        coeff=tl.load(COEFF+head*N+j).to(tl.int64)
        value=value^(previous*coeff)
    prime=tl.load(PRIMES+head).to(tl.int64)
    offset=tl.load(OFFSETS+head).to(tl.int64)
    index=positive_remainder(value,prime)+offset
    rows=(batch*K+columns).to(tl.int64)
    if DEBUG:tl.store(INDEX+rows*8+head,index,valid)
    dims=tl.arange(0,32)
    memory=tl.load(TABLE+index[:,None]*32+dims[None,:],valid[:,None],other=0)
    tl.store(OUT+rows[:,None]*256+head*32+dims[None,:],memory,valid[:,None])


def lookup(branch,history,candidates,block_c=4,return_indices=False):
    if (history.device.type!='npu' or candidates.device!=history.device or branch.table.device!=history.device
            or branch.master.requires_grad or branch.table.dtype!=torch.bfloat16 or not branch.table.is_contiguous()
            or history.ndim!=2 or history.shape[1]!=4 or candidates.ndim!=2
            or len(history)!=len(candidates) or not len(history) or not candidates.shape[1]
            or history.stride(1)!=1 or candidates.stride(1)!=1
            or history.dtype not in (torch.int32,torch.int64) or candidates.dtype not in (torch.int32,torch.int64)
            or block_c not in (4,8,16)):
        raise ValueError('Exact prime lookup requires frozen contiguous BF16 tables and strided NPU integer rows')
    rows,k=candidates.shape
    output=torch.empty((rows,k,256),dtype=torch.bfloat16,device=history.device)
    indices=torch.empty((rows,k,8),dtype=torch.long,device=history.device) if return_indices else output
    _lookup[(rows*triton.cdiv(k,block_c),8)](history,candidates,branch.coefficients,branch.primes,
        branch.offsets,branch.table,output,indices,k,branch.order,history.stride(0),candidates.stride(0),block_c,return_indices)
    return (output,indices) if return_indices else output
