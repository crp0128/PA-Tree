"""Inference-only NPU graph replay of the unchanged Phase1 scoring and DP."""
import torch


class GraphSelector:
    def __init__(self,selector,input_transfer='device_temporary'):
        if input_transfer not in ('device_temporary','direct_host','pinned_host'):
            raise ValueError('Unknown graph prefix transfer')
        if selector.device.type!='npu':raise ValueError('NPU graph requires an NPU selector')
        if any(p.requires_grad for p in selector.model.parameters()):raise ValueError('Freeze inference weights before capturing graphs')
        self.selector=selector;self.device=selector.device;self.graphs={}
        self.input_transfer=input_transfer;self.host_prefix=None;self.prefix_event=None
        self.protocol=dict(selector.protocol,execution='npu_graph_replay_v1',prefix_transfer=input_transfer)

    def _choose_device(self,candidates,unary,prefix):
        return self.selector.choose_device(candidates,unary,prefix)

    def _capture(self,candidates,unary,prefix):
        horizon=len(candidates)
        c=torch.empty((horizon,self.selector.width),device=self.device,dtype=torch.long)
        u=torch.empty((horizon,self.selector.width),device=self.device,dtype=torch.float32)
        x=torch.empty((1,self.selector.prefix_width),device=self.device,dtype=torch.long)
        c.copy_(candidates);u.copy_(unary);x.copy_(prefix)
        stream=torch.npu.Stream(device=self.device)
        stream.wait_stream(torch.npu.current_stream(self.device))
        with torch.npu.stream(stream):
            for _ in range(3):self._choose_device(c,u,x)
        stream.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            output=self._choose_device(c,u,x)
        torch.npu.current_stream(self.device).wait_stream(stream)
        self.graphs[horizon]=(graph,c,u,x,output)

    @torch.inference_mode()
    def choose(self,candidates,unary,sequence):
        if (not sequence or not 1<=len(candidates)<=7 or candidates.shape!=(len(candidates),self.selector.width)
                or unary.shape!=candidates.shape or candidates.device!=self.device or unary.device!=self.device):
            raise ValueError('Expected verified sequence and device-resident Top16 rows')
        values=self.selector.prefix_values(sequence)
        if self.input_transfer=='device_temporary':
            prefix=torch.tensor(values,dtype=torch.long,device=self.device)[None]
        elif self.input_transfer=='direct_host':
            prefix=torch.tensor([values],dtype=torch.long)
        else:
            if self.prefix_event is not None and not self.prefix_event.query():self.prefix_event.synchronize()
            if self.host_prefix is None:self.host_prefix=torch.empty((1,self.selector.prefix_width),dtype=torch.long,pin_memory=True)
            self.host_prefix.numpy()[0]=values;prefix=self.host_prefix
        # First seven-row warmup captures every tail horizon before timed decoding.
        for horizon in range(1,len(candidates)+1):
            if horizon not in self.graphs:self._capture(candidates[:horizon],unary[:horizon],prefix)
        graph,c,u,x,output=self.graphs[len(candidates)]
        c.copy_(candidates);u.copy_(unary);x.copy_(prefix,non_blocking=self.input_transfer=='pinned_host')
        if self.input_transfer=='pinned_host':
            if self.prefix_event is None:self.prefix_event=torch.npu.Event()
            self.prefix_event.record(torch.npu.current_stream(self.device))
        graph.replay()
        return output

    @torch.inference_mode()
    def choose_device(self,candidates,unary,prefix):
        if (prefix.shape!=(1,self.selector.prefix_width) or prefix.device!=self.device or prefix.dtype!=torch.long
                or not 1<=len(candidates)<=7 or candidates.shape!=(len(candidates),self.selector.width)
                or unary.shape!=candidates.shape or candidates.device!=self.device or unary.device!=self.device):
            raise ValueError('Expected device prefix and one through seven Top16 rows')
        for horizon in range(1,len(candidates)+1):
            if horizon not in self.graphs:self._capture(candidates[:horizon],unary[:horizon],prefix)
        graph,c,u,x,output=self.graphs[len(candidates)]
        c.copy_(candidates);u.copy_(unary);x.copy_(prefix);graph.replay()
        return output


class TreeGraphSelector(GraphSelector):
    def __init__(self,selector,budget=7):
        super().__init__(selector)
        if (not 1<=budget<=min(32,selector.width) or selector.active!=selector.width or selector.base_temperature is None
                or selector.reachable_only):
            raise ValueError('Tree ranking expects full calibrated candidates')
        self.budget=budget
        self.protocol['tree_budget']=budget

    def _choose_device(self,candidates,unary,prefix):
        from .tree_candidates import ranked_prefix_tree
        from .universal_teacher import normalized_base

        selector=self.selector
        base=normalized_base(unary,selector.base_temperature)
        queries=selector.head.prepare_queries(prefix)
        probabilities,_=selector.probabilities(candidates,base,prefix,queries)
        nodes=ranked_prefix_tree(probabilities,candidates,selector.stop,self.budget)
        # Every field is an integer, including codes for deep Top16 prefixes.
        return torch.cat((nodes.flatten(),candidates.flatten()))


class FrontierTreeGraphSelector(TreeGraphSelector):
    """Score surviving prefixes with Top16+OTHER.

    The optional bigram batch can change floating-point rounding of prefix mass.
    """

    def __init__(self,selector,budget=7,*,return_mass=False,precompute_bigrams=False):
        super().__init__(selector,budget)
        self.return_mass=return_mass
        if precompute_bigrams and (tuple(selector.orders)!=(2,3,4) or selector.head.architecture!='token_context'):
            raise ValueError('Precomputed bigrams require a token-context 2+3+4 head')
        self.precompute_bigrams=precompute_bigrams
        if precompute_bigrams:self.protocol['precompute_bigrams']=True

    def _choose_device(self,candidates,unary,prefix):
        from .tree_candidates import rank_prefix_frontier
        from .universal_teacher import normalized_base

        selector=self.selector
        width=selector.width
        base=normalized_base(unary,selector.base_temperature)
        head=selector.head
        queries=head.prepare_queries(prefix)
        if self.precompute_bigrams:
            weights=head.mixture_weights()
            # Every later bigram depends only on the immediately preceding draft row.
            previous=torch.cat((prefix[:,-1],candidates[:-1].flatten())).unsqueeze(1)
            choices=torch.cat((candidates[:1],candidates[1:].repeat_interleave(width,dim=0)))
            batch_queries=torch.cat((queries[0,:1],queries[0,1:len(candidates)].repeat_interleave(width,dim=0)))
            bigrams=weights[head.orders.index(2)]*head.branches['2'](previous,choices,batch_queries,selector.memory_norm)

        def score(step,codes):
            rows=len(codes)
            depth=min(step,max(selector.orders)-1)
            history=prefix[:,-4:].expand(rows,-1)
            if depth:
                suffix=[candidates[step-depth+i].index_select(0,(codes//width**(depth-1-i))%width)
                        for i in range(depth)]
                history=torch.cat((history[:,depth:],torch.stack(suffix,dim=1)),dim=1)
            step_id=selector.depth[step:step+1]
            choices=candidates[step:step+1].expand(rows,-1)
            query=queries[:,step].expand(rows,-1)
            if self.precompute_bigrams:
                offset=1+(step-1)*width
                residual=bigrams[:1] if step==0 else bigrams[offset:offset+width].index_select(0,codes%width)
                for order in (3,4):
                    branch=head.branches[str(order)](history,choices,query,selector.memory_norm)
                    residual=residual+weights[head.orders.index(order)]*branch
                if head.semantic is not None:
                    residual=residual+head.semantic_gate*head.semantic_scores(history,choices,step_id.expand(rows),query)
                residual=residual.float()
            else:
                residual=head.score_rows(history,choices,query,step_id.expand(rows),selector.orders,selector.memory_norm)
            logits=selector._base_scores(base)[step:step+1]+selector.lambdas[step]*residual
            if selector.model.other is not None:
                other=selector._other(base[step:step+1],step_id,residual).reshape(-1,1).expand(rows,1)
                logits=torch.cat((logits,other),dim=-1)
            return logits.float().softmax(-1)[:,:width]

        result=rank_prefix_frontier(candidates,selector.stop,self.budget,score,with_mass=self.return_mass)
        if self.return_mass:
            nodes,masses=result
            return torch.cat((nodes.flatten(),candidates.flatten())),masses
        return torch.cat((result.flatten(),candidates.flatten()))


class OverlapQuerySelector(GraphSelector):
    """Run prefix-only queries on a separate stream before draft candidates arrive."""

    def __init__(self, selector):
        super().__init__(selector)
        if selector.head.architecture!='token_context':
            raise ValueError('Overlapped queries require a token-context head')
        self.query_stream=torch.npu.Stream(device=self.device)
        self.query_ready=torch.npu.Event()
        self.query_graph=None
        self.query_prefix=torch.empty((1,selector.prefix_width),device=self.device,dtype=torch.long)
        self.staging=torch.empty((1,selector.prefix_width),dtype=torch.long,pin_memory=True)
        self.prefix_values=None
        self.protocol['prefix_query_execution']='draft_overlap_graph_v1'

    @torch.inference_mode()
    def prepare_round(self, sequence):
        values=self.selector.prefix_values(sequence)
        if self.query_graph is not None and not self.query_ready.query():
            self.query_ready.synchronize()
        self.staging.numpy()[0]=values
        with torch.npu.stream(self.query_stream):
            self.query_prefix.copy_(self.staging,non_blocking=True)
            if self.query_graph is None:
                self.selector.head.prepare_queries(self.query_prefix)
                self.query_stream.synchronize()
                self.query_graph=torch.npu.NPUGraph()
                with torch.npu.graph(self.query_graph,stream=self.query_stream):
                    self.prepared_queries=self.selector.head.prepare_queries(self.query_prefix)
            self.query_graph.replay()
            self.query_ready.record(self.query_stream)
        self.prefix_values=values

    def _capture(self, candidates, unary, prefix):
        c=candidates.long().clone()
        u=unary.float().clone()
        stream=torch.npu.Stream(device=self.device)
        stream.wait_stream(torch.npu.current_stream(self.device))
        with torch.npu.stream(stream):
            for _ in range(3):
                self.selector.choose_device(c,u,prefix,prepared_queries=self.prepared_queries)
        stream.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            output=self.selector.choose_device(c,u,prefix,prepared_queries=self.prepared_queries)
        torch.npu.current_stream(self.device).wait_stream(stream)
        self.graphs[len(c)]=(graph,c,u,output)

    @torch.inference_mode()
    def choose(self, candidates, unary, sequence):
        if self.prefix_values!=self.selector.prefix_values(sequence):
            self.prepare_round(sequence)
        torch.npu.current_stream(self.device).wait_event(self.query_ready)
        for horizon in range(1,len(candidates)+1):
            if horizon not in self.graphs:
                self._capture(candidates[:horizon],unary[:horizon],self.query_prefix)
        graph,c,u,output=self.graphs[len(candidates)]
        c.copy_(candidates)
        u.copy_(unary)
        graph.replay()
        self.prefix_values=None
        return output
