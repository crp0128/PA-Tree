"""Compose predecessor-dependent draft logits with a frozen Engram residual.

The correction matrix contains COMPLETE logits, including U. Add E once.
OTHER retains the original U inputs used by its frozen training calibration.
"""
import torch
from .phase1_selection import Phase1Selector


class ConditionalRows:
    def __init__(self, unary, conditional):
        if conditional.shape != (*unary.shape, unary.shape[-1]):
            raise ValueError('Expected H,K unary and H,K,K complete corrected logits')
        self.unary, self.conditional = unary, conditional

    def __getitem__(self, selection):
        return self.unary[selection], self.conditional[selection]


class ConditionalSelector(Phase1Selector):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.zero_residual = not bool(self.lambdas.any().item())

    def probabilities(self, candidates, unary, prefix, queries):
        if self.active != self.width or self.batched:
            raise ValueError('Conditional composition requires full unpruned reference states')
        k = self.width
        order = max(self.orders)-1
        base = prefix[0, -4:]
        weights = self.head.mixture_weights()
        result = []
        for j in range(len(candidates)):
            count = k**min(j, order)
            residual = torch.zeros((count,k),device=self.device)
            for n in (() if self.zero_residual else self.orders):
                history = self._history(candidates,base,j,n-1)
                local = len(history)
                q = queries[:,j].expand(local,-1) if queries is not None else None
                score = self.head.branches[str(n)](history,candidates[j:j+1].expand(local,-1),q,self.memory_norm)
                residual += weights[self.head.orders.index(n)]*score[self._range(count)%local]
            if self.head.semantic is not None and not self.zero_residual:
                history = self._history(candidates,base,j,2)
                local = len(history)
                q = queries[:,j].expand(local,-1) if queries is not None else None
                score = self.head.semantic_scores(history,candidates[j:j+1].expand(local,-1),self.depth[j:j+1].expand(local),q)
                residual += self.head.semantic_gate*score[self._range(count)%local]
            predecessor = self._range(count)%k if j else torch.zeros(1,dtype=torch.long,device=self.device)
            value = self.conditional[j].index_select(0,predecessor)
            logits = value+self.lambdas[j]*residual
            if self.model.other is not None:
                other = self._other(unary[j:j+1],self.depth[j:j+1],residual).reshape(-1,1).expand(count,1)
                logits = torch.cat((logits,other),-1)
            result.append(logits.float().softmax(-1)[:,:k])
        return result,candidates

    @torch.no_grad()
    def choose_conditional(self,candidates,unary,conditional,prefix):
        if (conditional.shape != (len(candidates),self.width,self.width)
                or conditional.device != self.device):
            raise ValueError('Changed conditional score geometry/device')
        self.conditional = conditional
        if self.mode != 'dp':
            raise ValueError('This composition protocol uses full DP')
        return self.choose_device(candidates,unary,prefix)


class ConditionalGraphSelector:
    def __init__(self,selector):
        if selector.device.type != 'npu' or any(p.requires_grad for p in selector.model.parameters()):
            raise ValueError('Expected frozen NPU head')
        self.selector = selector
        self.device = selector.device
        self.graphs = {}
        self.protocol = dict(selector.protocol,execution='conditional_npu_graph_v1',
                             base='complete predecessor-dependent correction; U not added twice',
                             other_inputs='original parallel unary, frozen calibration')

    def _capture(self,candidates,unary,conditional,prefix):
        c,u,t,x = [torch.empty_like(v) for v in (candidates,unary,conditional,prefix)]
        for dst,src in zip((c,u,t,x),(candidates,unary,conditional,prefix)):dst.copy_(src)
        stream = torch.npu.Stream(device=self.device)
        stream.wait_stream(torch.npu.current_stream(self.device))
        with torch.npu.stream(stream):
            for _ in range(3):self.selector.choose_conditional(c,u,t,x)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):output=self.selector.choose_conditional(c,u,t,x)
        torch.npu.current_stream(self.device).wait_stream(stream)
        self.graphs[len(candidates)] = graph,c,u,t,x,output

    @torch.inference_mode()
    def choose(self,candidates,values,sequence):
        unary,conditional = values
        if (not sequence or not 1 <= len(candidates) <= 7
                or candidates.shape != (len(candidates),self.selector.width)
                or unary.shape != candidates.shape
                or conditional.shape != (*candidates.shape,self.selector.width)):
            raise ValueError('Expected complete aligned conditional candidate scores')
        prefix = torch.tensor([self.selector.prefix_values(sequence)],device=self.device,dtype=torch.long)
        for h in range(1,len(candidates)+1):
            if h not in self.graphs:self._capture(candidates[:h],unary[:h],conditional[:h],prefix)
        graph,c,u,t,x,output = self.graphs[len(candidates)]
        for dst,src in zip((c,u,t,x),(candidates,unary,conditional,prefix)):dst.copy_(src)
        graph.replay()
        return output
