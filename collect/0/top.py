"""Exact tie order for a finite BF16 vocabulary, represented as FP32 logits."""
import torch
import torch.nn.functional as F
def keys(logits,chunk):
    raw=logits.contiguous().view(torch.int32)
    # Signed zero maps to a single rank. BF16 converted to FP32 has 16 zero low bits.
    monotone=torch.where(raw<0,-2147483648-raw,raw)
    offsets=16383-torch.arange(chunk,dtype=torch.int32,device=logits.device)
    return ((monotone>>2)+1073741824+offsets).view(torch.float32)
def exact(logits,width,chunk=16384,pack=keys):
    assert logits.dtype==torch.float32 and width<=chunk<=16384
    n=logits.shape[-1]
    chunks=(n+chunk-1)//chunk
    x=F.pad(logits,(0,chunks*chunk-n),value=-float('inf')).reshape(-1,chunks,chunk)
    local=torch.topk(pack(x,chunk),width,dim=-1,sorted=True).values.contiguous()
    # Decode token IDs from the returned values, not the device TopK indices.
    ids=16383-(local.view(torch.int32)&16383)
    ids=ids+chunk*torch.arange(chunks,dtype=torch.int32,device=logits.device)[None,:,None]
    ids=ids.flatten(1).long()
    scores=(local.view(torch.int32)&(-16384)).view(torch.float32).flatten(1)
    order=scores.argsort(dim=-1,descending=True,stable=True)[:,:width]
    return ids.gather(1,order).reshape(*logits.shape[:-1],width)
def test(device,packer):
    torch.manual_seed(771)
    tested=0
    for chunk in (4096,8192,16384):
        x=torch.arange(-32768,32768,dtype=torch.int32).short().view(torch.bfloat16)
        x=x[x.isfinite()].float()
        stress=[x,torch.zeros(248320),torch.ones(248320),-torch.ones(248320),x.repeat(4)]
        for p in stress:
            for sign in (1,-1):
                y=(sign*p)[None,:].to(device)
                idx=exact(y,16,chunk,packer).cpu()
                assert torch.equal(idx,(sign*p)[None,:].argsort(dim=-1,descending=True,stable=True)[:,:16])
                tested+=1
        for i in range(8):
            y=torch.randn((1,7,248320)).to(torch.bfloat16).float()
            if i%2:y=(y*3).round()
            y[...,::8192]=y[...,0:1].clone()
            z=exact(y.to(device),16,chunk,packer).cpu()
            assert torch.equal(z,y.argsort(dim=-1,descending=True,stable=True)[...,:16])
            tested+=7
    return tested
if __name__=='__main__':
    torch.set_num_threads(3)
    print('CPU',test('cpu',keys))

