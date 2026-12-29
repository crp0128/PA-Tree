import inspect,textwrap,time
from types import MethodType
import torch
from . import dflash2 as draft_module

class BucketDraftGraph:
    def __init__(self,proposer,max_graphs=128):
        self.proposer=proposer
        self.original=proposer.backbone
        self.graphs={}
        self.max_graphs=max_graphs
        self.captures=0
        self.replays=0
        self.fallbacks=0
        src=textwrap.dedent(inspect.getsource(type(proposer).backbone))
        guard="    if anchors.numel() != 1 or len(seq) != anchor + 1 or anchor + 8 > len(self.cos):\n        raise ValueError('DFlash2 requires one anchor immediately after the verified cache')\n"
        assert src.count(guard)==1
        src=src.replace(guard,'')
        old="""    context_start = max(0, anchor - self.window_left)
    key_positions = torch.arange(context_start, anchor + 8, device=self.device)
    allowed = positions[:, :, None] - key_positions[None, None, :] <= self.window_left
"""
        new="""    context_start = 0
    window_start = torch.clamp(anchors[0]-self.window_left,min=0)
    local_anchor = anchors[0]-window_start
    local_positions = torch.arange(anchor+8,device=self.device)
    key_positions = window_start+local_positions
    valid = local_positions < local_anchor+8
    allowed = (positions[:, :, None] - key_positions[None, None, :] <= self.window_left) & valid[None,None,:]
"""
        assert src.count(old)==1
        src=src.replace(old,new)
        oldkv='            keys,values=torch.cat((ck[:,:,context_start:],k),2),torch.cat((cv[:,:,context_start:],v),2)'
        newkv="""            extra_k = torch.zeros_like(k)
            extra_v = torch.zeros_like(v)
            slots = anchors[0]-torch.clamp(anchors[0]-self.window_left,min=0)+torch.arange(8,device=self.device)
            keys = torch.cat((ck,extra_k),2).index_copy_(2,slots,k)
            values = torch.cat((cv,extra_v),2).index_copy_(2,slots,v)"""
        assert src.count(oldkv)==1
        src=src.replace(oldkv,newkv)
        namespace={}
        exec(compile(src,'<bucket-draft>','exec'),vars(draft_module),namespace)
        self.bucket=MethodType(namespace['backbone'],proposer)

    def __call__(self,seq,anchors,kv):
        if not isinstance(kv,(list,tuple)):
            self.fallbacks+=1
            return self.original(seq,anchors,kv)
        n=kv[0][0].shape[2]
        start=max(0,n-self.proposer.window_left)
        span=n-start
        width=((span+8+15)//16)*16-8
        if width not in self.graphs and len(self.graphs)>=self.max_graphs:
            self.fallbacks+=1
            return self.original(seq,anchors,kv)
        entry=self.graphs.get(width)
        if entry is None:
            seqbuf=torch.zeros(len(self.proposer.cos),device=seq.device,dtype=seq.dtype)
            anchor=torch.empty_like(anchors)
            banks=[tuple(torch.zeros((*t.shape[:2],width,t.shape[3]),device=t.device,dtype=t.dtype) for t in layer) for layer in kv]
            entry={'seq':seqbuf,'anchor':anchor,'banks':banks}
        entry['seq'][n].copy_(seq[n])
        entry['anchor'].copy_(anchors)
        for dst,src in zip(entry['banks'],kv,strict=True):
            for d,x in zip(dst,src,strict=True):d[:,:,:span,:].copy_(x[:,:,start:n,:])
        if width not in self.graphs:
            def run():return self.bucket(entry['seq'],entry['anchor'],entry['banks'])
            device=self.proposer.device
            stream=torch.npu.Stream(device=device)
            stream.wait_stream(torch.npu.current_stream(device))
            with torch.npu.stream(stream):run()
            stream.synchronize()
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):out=run()
            torch.npu.current_stream(device).wait_stream(stream)
            entry.update(graph=graph,out=out)
            self.graphs[width]=entry
            self.captures+=1
        entry['graph'].replay()
        self.replays+=1
        return entry['out']

    def close(self):
        torch.npu.synchronize(self.proposer.device)
        for entry in self.graphs.values():entry['graph'].reset()
        self.graphs.clear()
