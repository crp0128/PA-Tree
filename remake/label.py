import sys,os,json,time,torch,torch_npu,numpy as np
from pathlib import Path
from safetensors import safe_open
from engram_lab.engines import qwen35 as engine
from torch.nn import functional as F
scratch=Path('/cache/pa-tree-user')/os.environ['MA_JOB_NAME']/'longtail-exact-engram-20261214'
read=lambda p:json.loads(p.read_bytes())
now=time.time
def broadcast_attn(module,query,key,value,attention_mask,*args,**kwargs):
    if query.shape[0]>1 and query.shape[-2]<=8 and key.shape[-2]>query.shape[-2]:
        assert attention_mask is not None
        return engine.grouped_eager_attention(query,key,value,attention_mask,kwargs['scaling'])
    return engine.padded_attention(module,query,key,value,attention_mask,*args,**kwargs)
def update(cache,k,v,i,*a,**kw):
    key=cache.key_cache[i];val=cache.value_cache[i]
    b=k.shape[0]
    return (torch.cat((key.expand(b,-1,-1,-1),k),2),torch.cat((val.expand(b,-1,-1,-1),v),2))
def conv(h,old,w,bias=None,activation=None):
    return engine._QWEN.torch_causal_conv1d_update(h,old.expand(h.shape[0],-1,-1).clone(),w,bias,activation)
def recurrent(q,k,v,g,beta,initial_state,output_final_state,use_qk_l2norm_in_kernel=False):
    b,t,h,dk=q.shape;dv=v.shape[-1]
    if use_qk_l2norm_in_kernel:q,k=engine._QWEN.l2norm(q),engine._QWEN.l2norm(k)
    assert initial_state.shape[0]==1 and initial_state.dtype==torch.float32
    bank=torch.empty((b*t,h,dv,dk),dtype=torch.float32,device=q.device)
    bank.view(b,t,h,dv,dk)[:,0].copy_(initial_state.transpose(-1,-2).expand(b,-1,-1,-1))
    lens=torch.full((b,),t,device=q.device,dtype=torch.int32)
    order=torch.arange(b*t,dtype=torch.int32,device=q.device)
    o=torch_npu.npu_recurrent_gated_delta_rule(q.flatten(0,1).contiguous(),k.flatten(0,1).contiguous(),
        v.flatten(0,1).contiguous(),bank,beta=beta.flatten(0,1).contiguous(),g=g.flatten(0,1).contiguous(),scale=dk**-.5,
        actual_seq_lengths=lens,ssm_state_indices=order,num_accepted_tokens=torch.ones_like(lens))
    # Cache is only the committed prefix. Each proposed continuation is discarded.
    return o.view(b,t,h,dv),initial_state

class Teacher:
    def __init__(self,device,group=48,short_group=48):
        self.device=device
        folder=scratch/'Qwen3.8-27B'
        file=read(folder/'model.safetensors.index.json')['weight_map']['lm_head.weight']
        with safe_open(folder/file,framework='pt') as f:self.head=f.get_tensor('lm_head.weight').to(device)
        class Shell:target_layers=(0,)
        shell=Shell();shell.device=device;shell.head=self.head
        self.v=engine.Qwen35Verifier(folder,shell,device,recurrent_backend='npu_native')
        self.model=self.v.model.eval().requires_grad_(False)
        self.model.layers[0]._forward_hooks.clear()
        self.group=group;self.short_group=short_group
        self.orig=[(l,l.causal_conv1d_update,l.recurrent_gated_delta_rule)for l in self.v.linear_modules]
        self.setmode(True)
    def setmode(self,batched):
        for layer,c,r in self.orig:
            layer.causal_conv1d_update=conv if batched else c
            layer.recurrent_gated_delta_rule=recurrent if batched else r
        engine._QWEN.eager_attention_forward=broadcast_attn if batched else engine.padded_attention
    def ids(self,a):
        return torch.as_tensor(np.ascontiguousarray(a,dtype='i8'),dtype=torch.long,device=self.device)
def compute(lp,weights):
    # lp = full-vocabulary teacher log probabilities for every conditional continuation.
    # The three pools, in order: posterior mixture, softer parent mixture, dominant parent.
    b=lp.size(0)
    prob=lp.exp()
    w=torch.stack([weights.softmax(1),(.35*weights).softmax(1)],1)
    cdf=prob.cumsum(dim=-1)
    total=cdf[:,:,-1:].clamp_min(1.e-8)
    mix=(w/total.transpose(1,2))@prob
    ids=torch.cat([mix.topk(16,dim=-1).indices,lp[:,:1].topk(16,dim=-1).indices],1).sort(-1).values
    take=ids.reshape(b,1,48).expand(b,16,48)
    y=lp.gather(2,take)-total.log()
    hi=cdf.gather(2,take)/total
    return ids.int().cpu().numpy(),y.reshape(b,16,3,16).cpu().numpy(),hi.reshape(b,16,3,16).cpu().numpy()
def check(ids,log,end):
    assert np.all(np.diff(ids,axis=2)>0)
    assert np.isfinite(log).all()and np.isfinite(end).all()
    v=np.exp(log)
    assert (v.sum(3)<=1.0003).all()
    assert end.min()>=-1.e-6 and end.max()<=1.00001
    assert (end[:,:,:,1:]-end[:,:,:,:-1]-v[:,:,:,1:]).min()>-3.e-5
    assert (end-v).min()>-3.e-5
    assert (v[:,0,2].sum(1)>=v[:,0,0].sum(1)-1.e-5).all()

@torch.inference_mode()
def label(rank):
    card=rank%8
    torch.set_num_threads(1);torch.npu.set_device(card)
    t=Teacher(f'npu:{card}')
    for tag in ['off','on']:
        target=Path(tag)/f'labels{rank}.npz'
        if target.exists():continue
        q=np.load(Path(tag)/f'input{rank}.npz')
        z={'depth':q['depth']};q=q['short']
        rows=[];b=48
        def base(a):
            return t.model(input_ids=t.ids(a),use_cache=False).last_hidden_state
        def logits(h):
            return F.linear(h.contiguous(),t.head).float().log_softmax(-1)
        def words(y,k):
            y[:,248044]=-torch.inf;y[:,248046]=-torch.inf
            lp,ix=y.topk(k,dim=-1)
            return lp.cpu().numpy(),ix.cpu().numpy().astype('i4')
        def batch(start):
            x=q[start:start+b];assert len(x)==b and b%16==0
            deep=z['depth'][start:start+b]>=2
            states=base(x)
            first,ids=words(logits(states[:,-2]),16)
            earlier,prev_ids=words(logits(states[:,-3]),4)
            paths=np.broadcast_to(x[:,None,:],(b,16,96)).copy()
            paths[:,:,-1]=ids
            scores=[];labels=[]
            for k in range(4):
                a=x.copy();a[:,-2]=prev_ids[:,k]
                s,i=words(logits(base(a)[:,-2]),16)
                scores.append(s+earlier[:,k,None]);labels.append(i)
            log=np.concatenate(scores,1)
            chosen=np.argsort(-log,axis=1)[:,:16]
            paths[deep,:,-2]=np.take_along_axis(prev_ids,chosen//16,axis=1)[deep]
            paths[deep,:,-1]=np.take_along_axis(np.concatenate(labels,1),chosen,axis=1)[deep]
            first[deep]=np.take_along_axis(log,chosen,axis=1)[deep]
            assert (np.diff(first,axis=1)<=.00001).all()
            assert not np.isin(paths[:,:,-2:],[248044,248046]).any()
            assert all(len(set(map(tuple,group)))==16 for group in paths[:,:,-2:])
            pieces=[]
            g=b//16
            for j in range(0,b,g):
                block=paths[j:j+g].reshape(b,96)
                lp=logits(base(block)[:,-1]).reshape(g,16,-1)
                weights=torch.as_tensor(first[j:j+g],device=t.device)
                pieces.append(compute(lp,weights))
                del lp
            c,y,e=[np.concatenate(v)for v in zip(*pieces)]
            check(c,y,e)
            return paths[:,:,-6:].copy(),first,c,y,e
        for j in range(0,len(q),b):
            rows.append(batch(j))
            print('LABEL',j+b,now(),flush=True)
        path,p,ids,labels,end=[np.concatenate(a)for a in zip(*rows)]

        tmp=target.with_suffix('.tmp')
        with tmp.open('wb')as f:np.savez(f,path=path,prior=p,ids=ids,labels=labels,end=end)
        tmp.replace(target)
        print('DONE',tag,flush=True)
if __name__=='__main__':label(int(sys.argv[1]))
