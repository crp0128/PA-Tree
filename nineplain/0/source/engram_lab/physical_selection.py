"""Independent request rows, sharing frozen weights and one seven-step graph."""
import torch


def greedy_rows(model,candidates,unary,prefix,lambdas,memory_norm='torch'):
    batch,horizon,width=candidates.shape
    if width!=16 or unary.shape!=candidates.shape or prefix.shape!=(batch,24) or not 1<=horizon<=7:
        raise ValueError('Expected independent request rows [B,H,16] and prefix24')
    head=model.head;queries=head.prepare_queries(prefix);history=prefix[:,-4:];path=[]
    for j in range(horizon):
        step=torch.full((batch,),j,device=prefix.device,dtype=torch.long)
        residual=head.score_rows(history,candidates[:,j],queries[:,j],step,memory_norm=memory_norm)
        scores=unary[:,j]+lambdas[j]*residual
        token=candidates[:,j].gather(1,scores.argmax(-1)[:,None]).squeeze(1)
        path.append(token);history=torch.cat((history[:,1:],token[:,None]),1)
    return torch.stack(path,1)


class PhysicalGreedyGraph:
    def __init__(self,model,lambdas=(.8,)*7,memory_norm='native_rms'):
        self.model=model;self.device=next(model.parameters()).device
        if self.device.type!='npu' or model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Physical greedy graph requires a frozen NPU model')
        self.lambdas=torch.tensor(lambdas,device=self.device,dtype=torch.float32)
        self.memory_norm=memory_norm;self.graphs={}

    @torch.inference_mode()
    def choose_batch(self,candidates,unary,sequences):
        batch=len(sequences)
        if candidates.shape!=(batch,7,16) or unary.shape!=candidates.shape:
            raise ValueError('Physical greedy requires seven Top16 rows per request')
        prefix=torch.tensor([([-1]*24+list(s))[-24:] for s in sequences],device=self.device,dtype=torch.long)
        if batch not in self.graphs:
            c=candidates.long().clone();u=unary.float().clone();x=prefix.clone()
            stream=torch.npu.Stream(device=self.device);stream.wait_stream(torch.npu.current_stream(self.device))
            with torch.npu.stream(stream):
                for _ in range(3):greedy_rows(self.model,c,u,x,self.lambdas,self.memory_norm)
            stream.synchronize();graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):out=greedy_rows(self.model,c,u,x,self.lambdas,self.memory_norm)
            torch.npu.current_stream(self.device).wait_stream(stream)
            self.graphs[batch]=(graph,c,u,x,out)
        graph,c,u,x,out=self.graphs[batch]
        c.copy_(candidates);u.copy_(unary);x.copy_(prefix);graph.replay()
        return out
