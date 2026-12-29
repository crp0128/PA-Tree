"""Stateful B1 selector with exact verified-prefix feedback inside its NPU graph."""
import torch
from .phase1_graph import GraphSelector


class DeviceContextSelector(GraphSelector):
    def __init__(self,selector,audit_prefix=False):
        super().__init__(selector)
        self.audit_prefix=audit_prefix;self.initialized=False;self.pending=None;self.last_path=None
        self.prefix=torch.empty((1,24),device=self.device,dtype=torch.long)
        self.previous_path=torch.zeros(7,device=self.device,dtype=torch.long)
        self.verdict=torch.zeros(8,device=self.device,dtype=torch.long)
        self.ready=torch.zeros(1,device=self.device,dtype=torch.long)
        self.previous_length=torch.zeros_like(self.ready)
        self.accepted_count=torch.empty_like(self.ready)
        self.protocol.update(prefix_transfer='verified_prefix_feedback_inside_graph_v1',prefix_audit=audit_prefix)

    def begin_sequence(self):
        self.initialized=False;self.pending=None;self.last_path=None

    def _compute(self,c,u):
        from .backends.ascend_prefix_feedback import advance_verified
        updated=torch.empty_like(self.prefix)
        advance_verified[(1,)](self.prefix,self.previous_path,self.verdict,self.ready,self.previous_length,updated,self.accepted_count)
        output=self.selector.choose_device(c,u,updated)
        self.prefix.copy_(updated)
        self.previous_path[:len(c)].copy_(output[0].reshape(-1))
        self.previous_length.fill_(len(c));self.ready.fill_(1)
        return output

    def _capture_feedback(self,candidates,unary):
        c=candidates.long().clone();u=unary.float().clone()
        stream=torch.npu.Stream(device=self.device)
        stream.wait_stream(torch.npu.current_stream(self.device))
        with torch.npu.stream(stream):
            for _ in range(3):self._compute(c,u)
        stream.synchronize();graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):output=self._compute(c,u)
        torch.npu.current_stream(self.device).wait_stream(stream)
        self.graphs[len(c)]=(graph,c,u,output)

    def _reset_prefix(self,sequence):
        values=[-1]*max(0,24-len(sequence))+list(sequence[-24:])
        self.prefix.copy_(torch.tensor([values],dtype=torch.long))
        self.ready.zero_();self.previous_length.zero_()

    @torch.inference_mode()
    def choose(self,candidates,unary,sequence):
        if (not sequence or not 1<=len(candidates)<=7 or candidates.shape!=(len(candidates),self.selector.width)
                or unary.shape!=candidates.shape or candidates.device!=self.device or unary.device!=self.device):
            raise ValueError('Expected verified sequence and device-resident Top16 rows')
        if not self.initialized:self._reset_prefix(sequence);self.initialized=True
        pending=self.pending
        if pending is not None:self.verdict.copy_(pending[1].reshape(-1))
        captured=False
        for horizon in range(1,len(candidates)+1):
            if horizon not in self.graphs:
                self._capture_feedback(candidates[:horizon],unary[:horizon]);captured=True
        # Capture/warmup mutates the shared state. Restore the real origin once.
        if captured:self._reset_prefix(sequence)
        graph,c,u,output=self.graphs[len(candidates)]
        c.copy_(candidates);u.copy_(unary);graph.replay()
        if self.audit_prefix:
            expected=[-1]*max(0,24-len(sequence))+list(sequence[-24:])
            if self.prefix[0].tolist()!=expected:raise RuntimeError('NPU verified prefix differs from actual CPU prefix')
            if pending is not None and not captured and int(self.accepted_count.item())!=pending[0]:
                raise RuntimeError('NPU first mismatch differs from verified acceptance')
        self.pending=None;self.last_path=output[0]
        return output

    def accept_verified(self,accepted,verdict):
        if (type(accepted) is not int or not 0<=accepted<=7 or self.last_path is None
                or self.last_path.numel()<accepted or verdict.device!=self.device
                or verdict.dtype!=torch.long or verdict.numel()!=8 or self.pending is not None):
            raise ValueError('Expected one verified accepted prefix and its eight device verdicts')
        # No GPU work here: all feedback work stays inside NEXT selection timing.
        self.pending=(accepted,verdict)
