"""NPU replay of exact-width draft KV updates and canonical verifier sampling."""
import torch,inspect,textwrap
from engram_lab.engines import dspine as dm,eval_target_sampling as sampling
from engram_lab.engines.qwen35_graph import Fixed8GraphVerifier
from engram_lab.engines.qwen35_tree_graph import Fixed8TreeVerifier
import numpy as np

def rewrite(fn,updates):
    src=textwrap.dedent(inspect.getsource(fn))
    for old,new in updates:
        assert src.count(old)==1,old
        src=src.replace(old,new)
    local={}
    exec(compile(src,'<cached-verification>','exec'),inspect.unwrap(fn).__globals__,local)
    return local[fn.__name__]

def revise_tree(fn):
    src=textwrap.dedent(inspect.getsource(fn))
    a=src.index('    leaves,output=layout.recurrent_leaves()')
    b=src.index('    hidden=self._replay_with_proposal(self.tokens,cache)',a)
    block=src[a:b].split('    with torch.npu.device(self.device):')[0]
    code="""    key=(layout.parents,layout.count)
    if not hasattr(self,'_layout_cache'):
        self._layout_cache={}
        self._layout_host=torch.empty_like(self.layout_payload,device='cpu',pin_memory=True)
        self._layout_np=self._layout_host.numpy()
    if key not in self._layout_cache:
"""+textwrap.indent(block,'    ')+"""        self._layout_cache[key]=tuple(fields[len(layout.tokens):])
        self._layout_cache[key]=__import__('numpy').asarray(self._layout_cache[key],dtype='int64')
    width=len(layout.tokens)
    self._layout_np[:width]=layout.tokens
    self._layout_np[width:]=self._layout_cache[key]
    with torch.npu.device(self.device):
        self.layout_payload.copy_(self._layout_host,non_blocking=True)
"""
    return rewrite(fn,[(src[a:b],code),("    active=hidden.index_select(0,torch.tensor(slots,device=hidden.device))","""    if not hasattr(self,'_slots_cache'):self._slots_cache={}
    k=tuple(slots)
    if k not in self._slots_cache:self._slots_cache[k]=torch.tensor(slots,device=hidden.device)
    active=hidden.index_select(0,self._slots_cache[k])""")])


def capture(device,fn):
    stream=torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(stream):fn()
    stream.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph,stream=stream):out=fn()
    torch.npu.current_stream(device).wait_stream(stream)
    return graph,out

class Accel:
    def __init__(self,proposer):
        self.on=self.head=False
        self.device=proposer.device
        self.p=proposer
        self.context0=proposer.context
        self.append0=proposer.append_context
        self.banks=None
        self.entries={}
        self.sample_graph=None
        self.short_graph=None
        self.short_mode=False
        self.probe_done=False
        self.sample_style='uninitialized'
        self.draws=None
        self.graph_calls=0
        self.sample_calls=0
        src=textwrap.dedent(inspect.getsource(dm.DSpineProposer._project_context))
        old='torch.arange(start,start+len(h),device=device)[None,:]'
        assert src.count(old)==1
        src=src.replace(old,'start[None,:]')
        local={}
        exec(compile(src,'<positions>','exec'),vars(dm),local)
        self.project=local['_project_context']
        proposer.context=self.context
        proposer.append_context=self.append
        self.pos_cache=torch.arange(len(self.p.cos)+8,device=self.device,dtype=torch.long)
        self.orig=[Fixed8GraphVerifier.verify,Fixed8GraphVerifier._launch_proposal,Fixed8TreeVerifier.verify_tree,Fixed8TreeVerifier.commit_tree]
        self.fast=[rewrite(self.orig[0],[("    hidden=self._replay_with_proposal(torch.tensor([padded],dtype=torch.long),cache)","""    if not hasattr(self,'_input_cache'):
        self._input_cache=torch.empty((1,8),device='cpu',pin_memory=True,dtype=torch.long)
        self._input_np=self._input_cache.numpy()[0]
    self._input_np[:]=padded
    hidden=self._replay_with_proposal(self._input_cache,cache)""")]),
        rewrite(self.orig[1],[("non_blocking=tokens.device.type=='npu'","non_blocking=tokens.device.type=='npu' or tokens.is_pinned()"),("self.trial_positions.copy_(self.offsets+cache.length)","self.trial_positions.copy_(self.key_positions[cache.length:cache.length+len(self.offsets)])")]),
        revise_tree(self.orig[2]),rewrite(self.orig[3],[("            self.commit_payload[:17].copy_(torch.tensor(payload,dtype=torch.long))","""            if not hasattr(self,'_commit_cache'):self._commit_cache={}
            if payload not in self._commit_cache:self._commit_cache[payload]=torch.tensor(payload,dtype=torch.long,device=self.device)
            self.commit_payload[:17].copy_(self._commit_cache[payload])""")])]
        self.finish0=Fixed8GraphVerifier._finish_proposal
        def finish(v):
            if not self.head:return self.finish0(v)
            return self.finish(v)
        Fixed8GraphVerifier._finish_proposal=finish
    def begin(self,variant):
        self.short_mode=variant=='sample'
        self.extra=variant in ('fast','sample')
        Fixed8GraphVerifier.verify,Fixed8GraphVerifier._launch_proposal,Fixed8TreeVerifier.verify_tree,Fixed8TreeVerifier.commit_tree=self.fast if self.extra else self.orig
        if self.extra:variant='both'
        self.on=variant in ('kv','both')
        self.head=variant in ('head','both')
        self.graph_calls=self.sample_calls=0
        if self.head:
            if self.draws is None:self.draws=sampling.uniforms.clone()
            else:self.draws.copy_(sampling.uniforms)
    def view(self,n):
        return [tuple(x[:,:,:n] for x in row) for row in self.banks]
    def context(self,h,start=0):
        old=self.context0(h,start)
        if not self.on:return old
        assert start==0 and isinstance(old,(list,tuple))
        if self.banks is None:
            self.banks=[tuple(z.new_empty((*z.shape[:2],len(self.p.cos),z.shape[-1])) for z in layer)for layer in old]
            for n in range(1,9):
                buf=h.new_zeros((n,h.shape[1]))
                pos=torch.arange(n,device=self.device)
                def run():
                    projected=self.project(self.p,buf,pos)
                    for layer,new in zip(self.banks,projected,strict=True):
                        for bank,x in zip(layer,new,strict=True):
                            bank.index_copy_(2,pos,x.contiguous())
                graph,_=capture(self.device,run)
                self.entries[n]=(buf,pos,graph)
        result=self.view(len(h))
        for layer,src in zip(result,old,strict=True):
            for x,y in zip(layer,src,strict=True):x.copy_(y)
        return result
    def append(self,kv,h,start):
        if not self.on:return self.append0(kv,h,start)
        n=len(h)
        assert kv[0][0].shape[2]==start and start+n<=len(self.p.cos)
        buf,pos,graph=self.entries[n]
        buf.copy_(h)
        pos.copy_(self.pos_cache[start:start+n] if self.extra else torch.arange(start,start+n,dtype=torch.long))
        graph.replay()
        self.graph_calls+=1
        return self.view(start+n)
    def finish(self,v):
        final,hidden=v.output
        assert len(final)==8
        local_hidden=hidden.to(self.device)
        if self.sample_graph is None:
            self.final=final.new_empty(final.shape,device=self.device)
            self.depth=torch.zeros(8,dtype=torch.long,device=self.device)
            self.seq=torch.arange(8,dtype=torch.long,device=self.device)
            self.offset=torch.zeros(1,dtype=torch.long,device=self.device)
            self.final.zero_()
            def run():
                logits=torch.nn.functional.linear(self.final,self.p.head).float()
                padded=torch.cat((logits,logits[:1].expand(8,-1)),0)
                cdf=padded.float().softmax(-1).cumsum(-1)[:8]
                idx=(self.offset+self.depth).clamp_min(0)
                threshold=self.draws[idx].reshape(-1,1)*cdf[:,-1:]
                return (cdf<=threshold).sum(-1).clamp_max(logits.shape[-1]-1)
            self.sample_graph,self.verdict=capture(self.device,run)
        self.final.copy_(final)
        self.depth.copy_(getattr(v,'depths',self.seq))
        self.offset.fill_(v._sampling_anchor+1-sampling.prompt_length)
        if self.short_mode:
            if self.short_graph is None:
                # Compare cumulative probabilities on the real warm-up logits first.
                # Keep the padded reduction shape whenever shortening changes even one CDF value.
                x=torch.nn.functional.linear(self.final,self.p.head).float()
                self.sample_style=choose_style(x)
                def short_run():
                    x=torch.nn.functional.linear(self.final,self.p.head).float()
                    return sample_short(x,self.draws,self.depth,self.offset,self.sample_style)
                self.short_graph,self.short_verdict=capture(self.device,short_run)
            self.short_graph.replay()
            if not self.probe_done:
                self.sample_graph.replay()
                a=self.verdict.cpu().tolist()
                b=self.short_verdict.cpu().tolist()
                assert a==b,(self.sample_style,a,b)
                self.probe_done=True
                print('SAMPLE_PROBE_OK',self.sample_style,len(a),flush=True)
            v.last_verdict_device=self.short_verdict
        else:
            self.sample_graph.replay()
            v.last_verdict_device=self.verdict
        self.sample_calls+=1
        return local_hidden
    def close(self):
        torch.npu.synchronize(self.device)
        for _,_,g in self.entries.values():g.reset()
        if self.short_graph is not None:self.short_graph.reset()
        if self.sample_graph is not None:self.sample_graph.reset()
        Fixed8GraphVerifier._finish_proposal=self.finish0
        Fixed8GraphVerifier.verify,Fixed8GraphVerifier._launch_proposal,Fixed8TreeVerifier.verify_tree,Fixed8TreeVerifier.commit_tree=self.orig


def cdf_rows(x,style):
    if style=='eight':
        return x.softmax(-1).cumsum(-1)
    logits=torch.cat((x,x[:1].expand(8,-1)),0)
    probs=logits.softmax(-1)
    if style=='eight_scan':
        return probs[:8].cumsum(-1)
    return probs.cumsum(-1)[:8]

def choose_style(x):
    baseline=cdf_rows(x,'padded')
    for style in ('eight','eight_scan'):
        if torch.equal(baseline,cdf_rows(x,style)):
            return style
    return 'padded'

def sample_short(x,draws,depth,offset,style):
    cdf=cdf_rows(x,style)
    idx=(offset+depth).clamp_min(0)
    threshold=draws[idx].reshape(-1,1)*cdf[:,-1:]
    # Counts never exceed the vocabulary size. Only eight final indices need int64.
    return (cdf<=threshold).sum(-1,dtype=torch.int32).clamp_max(x.shape[-1]-1).long()
