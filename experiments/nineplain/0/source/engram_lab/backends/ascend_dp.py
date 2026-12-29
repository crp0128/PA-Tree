"""Port of frozen state-parallel DP kernels; new package hardware validation is pending."""
import torch,triton
import triton.language as tl


class DeviceDP:
    def __init__(self, batch, horizon, order, device, stop, alpha, greedy):
        if not 1 <= order <= 4 or not 1 <= horizon <= 7 or not 0 <= alpha <= 1:
            raise ValueError('Invalid full-state DP contract')
        self.b, self.h, self.order = batch, horizon, order
        self.s = 8**min(horizon-1, order)
        self.rows = sum(8**min(j, order) for j in range(horizon))
        self.alpha, self.greedy = alpha, greedy
        self.stop = torch.tensor(tuple(stop), device=device, dtype=torch.int32)
        self.ns = len(stop)
        self.policy = torch.empty((batch, horizon, self.s), device=device, dtype=torch.int32)
        self.prob = torch.empty_like(self.policy, dtype=torch.float32)
        self.values = torch.empty_like(self.prob)
        self.path = torch.empty((batch, horizon), device=device, dtype=torch.int32)
        self.length = torch.empty(batch, device=device, dtype=torch.int32)
        self.reward = torch.empty(batch, device=device)

    def __call__(self, e, u, c):
        for j in range(self.h-1, -1, -1):
            count = 8**min(j, self.order)
            offset = sum(8**min(z, self.order) for z in range(j))
            step_kernel[(triton.cdiv(count, 32), self.b)](
                e, u, c, self.stop, self.policy, self.prob, self.values,
                self.h, j, self.s, self.rows, count, offset, self.ns,
                self.alpha, self.greedy, 32, enable_fp_fusion=False,
            )
        backtrack_kernel[(self.b,)](
            c, self.stop, self.policy, self.prob, self.path, self.length, self.reward,
            self.h, self.s, self.ns, enable_fp_fusion=False,
        )
        return self.path, self.length, self.reward

@triton.jit
def step_kernel(E,U,C,STOP,POLICY,PROB,VALUE,H:tl.constexpr,J:tl.constexpr,S:tl.constexpr,ROWS:tl.constexpr,
 COUNT:tl.constexpr,OFFSET:tl.constexpr,NS:tl.constexpr,ALPHA:tl.constexpr,GREEDY:tl.constexpr,BLOCK:tl.constexpr):
 b=tl.program_id(1);s=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);k=tl.arange(0,8)
 valid=s<COUNT
 e=tl.load(E+b*ROWS*8+(OFFSET+s[:,None])*8+k[None,:],valid[:,None],other=0)
 u=tl.load(U+b*H*8+J*8+k)
 score=e*ALPHA+u[None,:]*(1.-ALPHA);score-=tl.max(score,1)[:,None]
 p=tl.exp(score);p=p/tl.sum(p,1)[:,None]
 candidate=tl.load(C+b*H*8+J*8+k)
 stopped=tl.full((8,),False,tl.int1)
 for z in tl.static_range(NS):stopped=stopped|(candidate==tl.load(STOP+z))
 if J+1==H or GREEDY:q=p
 else:
  nxt=tl.load(VALUE+(b*H+J+1)*S+(s[:,None]*8+k[None,:])%S,valid[:,None],other=0)
  q=p*(1.+tl.where(stopped[None,:],0.,nxt))
 best=tl.max(q,1)
 token=tl.min(tl.where(q==best[:,None],candidate[None,:],2147483647),1)
 choice=tl.min(tl.where((q==best[:,None])&(candidate[None,:]==token[:,None]),k[None,:],8),1)
 selected=tl.sum(tl.where(k[None,:]==choice[:,None],p,0.),1)
 index=(b*H+J)*S+s
 tl.store(POLICY+index,choice,valid);tl.store(PROB+index,selected,valid);tl.store(VALUE+index,best,valid)

@triton.jit
def backtrack_kernel(C,STOP,POLICY,PROB,PATH,LENGTH,REWARD,H:tl.constexpr,S:tl.constexpr,NS:tl.constexpr):
 b=tl.program_id(0);state=tl.full((),0,tl.int32);active=tl.full((),True,tl.int1)
 length=tl.full((),0,tl.int32);weight=tl.full((),1.,tl.float32);reward=tl.full((),0.,tl.float32)
 for j in tl.static_range(H):
  choice=tl.load(POLICY+(b*H+j)*S+state)
  token=tl.load(C+b*H*8+j*8+choice)
  p=tl.load(PROB+(b*H+j)*S+state)
  weight=weight*p;reward+=tl.where(active,weight,0.)
  tl.store(PATH+b*H+j,tl.where(active,token,-1));length+=active.to(tl.int32)
  stopped=tl.full((),False,tl.int1)
  for z in tl.static_range(NS):stopped=stopped|(token==tl.load(STOP+z))
  active=active&~stopped;state=(state*8+choice)%S
 tl.store(LENGTH+b,length);tl.store(REWARD+b,reward)
