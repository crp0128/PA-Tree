"""Prime lookup and FP32 row RMS/scale, retaining the BF16 memory boundary."""
import torch
import triton
import triton.language as tl
from .ascend_prime_lookup import positive_remainder


@triton.jit
def _normalized(HISTORY,CAND,COEFF,PRIMES,OFFSETS,TABLE,SCALE,OUT,
                K:tl.constexpr,N:tl.constexpr,HS:tl.constexpr,CS:tl.constexpr,BC:tl.constexpr):
    tile=tl.program_id(0);tiles:tl.constexpr=(K+BC-1)//BC
    row=tile//tiles;c=(tile%tiles)*BC+tl.arange(0,BC);h=tl.arange(0,8)
    token=tl.load(CAND+row*CS+c,c<K,other=-1).to(tl.int64)+1
    coefficient=tl.load(COEFF+h*N+N-1).to(tl.int64)
    value=token[:,None]*coefficient[None,:]
    for j in tl.static_range(0,N-1):
        previous=tl.load(HISTORY+row*HS+4-(N-1)+j).to(tl.int64)+1
        coeff=tl.load(COEFF+h*N+j).to(tl.int64)
        value=value^(previous*coeff)[None,:]
    prime=tl.load(PRIMES+h).to(tl.int64);offset=tl.load(OFFSETS+h).to(tl.int64)
    index=positive_remainder(value,prime[None,:])+offset[None,:]
    d=tl.arange(0,32)
    memory=tl.load(TABLE+index[:,:,None]*32+d[None,None,:],(c<K)[:,None,None],other=0).to(tl.float32)
    memory=tl.reshape(memory,(BC,256));dim=tl.arange(0,256)
    inv=tl.rsqrt(tl.sum(memory*memory,1)*(1./256.)+1.e-6)
    normalized=(memory*inv[:,None])*tl.load(SCALE+dim)[None,:]
    outrow=(row*K+c).to(tl.int64)
    tl.store(OUT+outrow[:,None]*256+dim[None,:],normalized,(c<K)[:,None])


def lookup_normalized(branch,history,candidates):
    if (history.device.type!='npu' or branch.master.requires_grad or branch.table.dtype!=torch.bfloat16
            or not branch.table.is_contiguous() or branch.scale.dtype!=torch.float32
            or candidates.device!=history.device or branch.table.device!=history.device
            or branch.scale.device!=history.device or not len(history)
            or history.dtype not in (torch.int32,torch.int64) or candidates.dtype not in (torch.int32,torch.int64)
            or history.ndim!=2 or history.shape[1]!=4 or candidates.shape!=(len(history),16)
            or history.stride(1)!=1 or candidates.stride(1)!=1):
        raise ValueError('Normalized prime lookup requires frozen strided NPU history4/Top16 and FP32 scale')
    rows,k=candidates.shape;bc=1 if rows==1 else 16
    output=torch.empty((rows,k,256),device=history.device,dtype=torch.bfloat16)
    _normalized[(rows*triton.cdiv(k,bc),)](history,candidates,branch.coefficients,branch.primes,
        branch.offsets,branch.table,branch.scale,output,k,branch.order,history.stride(0),candidates.stride(0),bc,
        enable_fp_fusion=False)
    return output
