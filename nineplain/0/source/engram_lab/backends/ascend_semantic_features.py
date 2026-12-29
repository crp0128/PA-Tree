"""Exact BF16 semantic gathers and FP32 pair products; MLP precision unchanged."""
import torch
import triton
import triton.language as tl


@triton.jit
def _features(TABLE,HISTORY,CAND,DEPTH,OUT):
    col=tl.program_id(0);d=tl.arange(0,256)
    valid=d<128
    previous=tl.load(HISTORY+2+d//64,valid,other=-1).to(tl.int64)+1
    token=tl.load(CAND+col).to(tl.int64)+1
    a=tl.load(TABLE+previous*64+d%64,valid,other=0).to(tl.float32)
    b=tl.load(TABLE+token*64+d%64,valid,other=0).to(tl.float32)
    product=a*b
    onehot=(d-128==tl.load(DEPTH)).to(tl.float32)
    tl.store(OUT+col*135+d,tl.where(d<128,product,onehot),d<135)


def features(table,history,candidates,depth):
    if (history.shape!=(1,4) or candidates.shape not in ((1,8),(1,16)) or depth.shape!=(1,)
            or table.device.type!='npu' or table.dtype!=torch.bfloat16 or not table.is_contiguous()):
        raise ValueError('Expected frozen BF16 semantic table, history4 and Top16 NPU rows')
    width=candidates.shape[1]
    output=torch.empty((1,width,135),device=table.device,dtype=torch.float32)
    _features[(width,)](table,history,candidates,depth,output,enable_fp_fusion=False)
    return output
