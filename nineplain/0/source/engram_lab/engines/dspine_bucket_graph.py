import inspect,textwrap,time
from types import MethodType
import torch
from . import dspine as dm

class BucketDraftGraph:
    def __init__(self,proposer,max_graphs=64):
        self.proposer=proposer
        self.original=proposer.block
        self.graphs={}
        self.max_graphs=max_graphs
        self.captures=0
        self.replays=0
        self.fallbacks=0
        src=textwrap.dedent(inspect.getsource(type(proposer).block))
        assert src.count("    assert int(anchors.max())+7 < self.cos.shape[0]")==1
        src=src.replace("    assert int(anchors.max())+7 < self.cos.shape[0]","")
        end=src.index("    logits=linear(z[:,1:],self.head).contiguous()")
        src=src[:end]+"    return z[:,1:],raw[:,1:].to(bf)\n"
        plain={};exec(compile(src,'<dspine-hidden>','exec'),vars(dm),plain)
        plain_fn=MethodType(plain['block'],proposer)
        old='''    seq_len=self.cache_length(kv);ctxmask=torch.arange(seq_len,device=device)[None,None,:]<anchors[:,None,None]
    causal=torch.ones((8,8),device=device,dtype=torch.bool).tril()
    mask=torch.cat([ctxmask.expand(-1,8,-1),causal[None].expand(size,-1,-1)],dim=-1)
'''
        new='''    seq_len=self.cache_length(kv)
    positions=torch.arange(seq_len+8,device=device)[None,None,:]
    current=anchors[:,None,None]
    rows=torch.arange(8,device=device)[None,:,None]
    mask=(positions<current)|((positions>=current)&(positions<=current+rows))
'''
        assert src.count(old)==1;src=src.replace(old,new)
        old='''            keys=torch.cat([ck.expand(size,-1,-1,-1),k],dim=2).repeat_interleave(4,dim=1)
            vals=torch.cat([cv.expand(size,-1,-1,-1),v],dim=2).repeat_interleave(4,dim=1)
'''
        new='''            slots=anchors[0]+torch.arange(8,device=device)
            keys=torch.cat([ck,torch.zeros_like(k)],dim=2).index_copy_(2,slots,k).repeat_interleave(4,dim=1)
            vals=torch.cat([cv,torch.zeros_like(v)],dim=2).index_copy_(2,slots,v).repeat_interleave(4,dim=1)
'''
        assert src.count(old)==1;src=src.replace(old,new)
        compiled={};exec(compile(src,'<dspine-bucket>','exec'),vars(dm),compiled)
        bucket=MethodType(compiled['block'],proposer)
        self.bucket=bucket

    def __call__(self,seq,anchors,kv,*,use_native_serial_correction=False,return_conditional=False):
        if (use_native_serial_correction and not getattr(self,'native_graph',False)) or return_conditional:
            return self.original(seq,anchors,kv,use_native_serial_correction=use_native_serial_correction,return_conditional=return_conditional)
        if not isinstance(kv,(list,tuple)):
            self.fallbacks+=1
            return self.original(seq,anchors,kv,use_native_serial_correction=use_native_serial_correction)
        n=kv[0][0].shape[2]
        width=((n+8+15)//16)*16-8
        ext=getattr(self,'extended',False)
        if n>2047 and ext:
            width=((n+8+127)//128)*128-8
        if (n>2047 and not ext) or (width not in self.graphs and len(self.graphs)>=self.max_graphs+52):
            self.fallbacks+=1
            return self.original(seq,anchors,kv,use_native_serial_correction=use_native_serial_correction)
        entry=self.graphs.get(width)
        if entry is None:
            seqbuf=torch.zeros(len(self.proposer.cos),device=seq.device,dtype=seq.dtype)
            anchor=torch.empty_like(anchors)
            banks=[tuple(torch.zeros((*t.shape[:2],width,t.shape[3]),device=t.device,dtype=t.dtype) for t in layer) for layer in kv]
            entry={'seq':seqbuf,'anchor':anchor,'banks':banks}
        entry['seq'][n].copy_(seq[n])
        entry['anchor'].copy_(anchors)
        for dst,src in zip(entry['banks'],kv,strict=True):
            for d,x in zip(dst,src,strict=True):d[:,:,:n,:].copy_(x)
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
        z,raw=entry['out']
        candidates,scores=dm.draft_candidates(dm.linear(z,self.proposer.head).contiguous(),self.proposer.topk,self.proposer.candidate_sort_chunk)
        if use_native_serial_correction:
            conditional=dm.native_fp32_scores(self.proposer,raw,seq[anchors],candidates)
            return dm.native_path(candidates,conditional)
        return candidates,scores

    def close(self):
        torch.npu.synchronize(self.proposer.device)
        for entry in self.graphs.values():entry['graph'].reset()
        self.graphs.clear()
