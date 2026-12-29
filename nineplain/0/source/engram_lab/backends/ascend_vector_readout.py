"""Frozen readout experiment; separate BF16 GEMMs retain their rounding boundary."""
import torch
import triton
import triton.language as tl


@triton.jit
def _readout(KEY,VALUE,QUERY,BIAS,OUT,K:tl.constexpr,QS:tl.constexpr):
    row=tl.program_id(0);d=tl.arange(0,128)
    key=tl.load(KEY+row*128+d).to(tl.float32)
    value=tl.load(VALUE+row*128+d).to(tl.float32)
    query=tl.load(QUERY+(row//K)*QS+d).to(tl.float32)
    normalized=key*tl.rsqrt(tl.sum(key*key,0)*(1./128.)+1.e-6)
    gate_input=tl.sum(query*normalized,0)*0.08838834764831845+tl.load(BIAS)
    gate=1./(1.+tl.exp(-gate_input))
    result=(gate*tl.sum(query*value,0))*0.08838834764831845
    tl.store(OUT+row,result)


@triton.jit
def _readout_tiled(KEY,VALUE,QUERY,BIAS,OUT,K:tl.constexpr,QS:tl.constexpr,TOTAL:tl.constexpr):
    row=tl.program_id(0)*16+tl.arange(0,16);d=tl.arange(0,128)
    valid=row<TOTAL
    key=tl.load(KEY+row[:,None]*128+d[None,:],valid[:,None],other=0).to(tl.float32)
    value=tl.load(VALUE+row[:,None]*128+d[None,:],valid[:,None],other=0).to(tl.float32)
    query=tl.load(QUERY+(row[:,None]//K)*QS+d[None,:],valid[:,None],other=0).to(tl.float32)
    normalized=key*tl.rsqrt(tl.sum(key*key,1)*(1./128.)+1.e-6)[:,None]
    gate_input=tl.sum(query*normalized,1)*0.08838834764831845+tl.load(BIAS)
    gate=1./(1.+tl.exp(-gate_input))
    result=(gate*tl.sum(query*value,1))*0.08838834764831845
    tl.store(OUT+row,result,valid)


def readout(key,value,query,bias):
    if (key.device.type!='npu' or key.dtype!=torch.bfloat16 or value.dtype!=key.dtype
            or not key.is_contiguous() or not value.is_contiguous() or key.shape!=value.shape
            or key.ndim!=3 or key.shape[-1]!=128 or query.shape!=(key.shape[0],128)
            or query.stride(-1)!=1 or query.dtype!=torch.float32 or bias.numel()!=1):
        raise ValueError('Expected contiguous BF16 key/value and strided FP32 query128 on NPU')
    rows,k,_=key.shape
    output=torch.empty((rows,k),device=key.device,dtype=torch.float32)
    if rows>16:
        _readout_tiled[(triton.cdiv(rows*k,16),)](key,value,query,bias,output,k,query.stride(0),rows*k,enable_fp_fusion=False)
    else:
        _readout[(rows*k,)](key,value,query,bias,output,k,query.stride(0),enable_fp_fusion=False)
    return output
