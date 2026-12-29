"""Top16 selectors for Phase1 heads, with query fixed at the verified block start."""
import torch


class Phase1Selector:
    def __init__(self,model,lambdas=1.,mode='greedy',orders=None,active=None,stop=(),batched=False,memory_norm=None,restriction='score',unary_scale=1,first_step_margin=None,locked_prefix_steps=0,base_temperature=None,dp_discount=1.,reachable_only=False,fused_bellman=False,first_residual=0.):
        self.model=model.eval();self.head=model.head
        self.prefix_width=getattr(self.head,'prefix_width',24)
        self.width=getattr(model,'candidate_topk',16)
        active=self.width if active is None else active
        if restriction not in ('score','draft_first') or type(unary_scale) not in (int,float) or unary_scale not in (0,1):
            raise ValueError('Invalid candidate restriction or unary scale')
        self.restriction,self.unary_scale=restriction,unary_scale
        self.device=next(model.parameters()).device
        self.memory_norm=getattr(self.head,'memory_norm','torch') if memory_norm is None else memory_norm
        if self.memory_norm not in ('torch','native_rms'):raise ValueError('Unknown memory normalization')
        if isinstance(lambdas,(int,float)):lambdas=[float(lambdas)]*7
        if len(lambdas)!=7 or any(not 0<=x<=4 for x in lambdas):raise ValueError('Expected seven finite residual scales in [0,4]')
        if first_step_margin is not None and (type(first_step_margin) not in (int,float) or not 0<=first_step_margin<=4
                or mode!='dp' or (active!=self.width and restriction!='draft_first') or unary_scale!=1 or lambdas[0]!=0):
            raise ValueError('First-step constraint requires unary-only first-step scores and preserves draft rank')
        if type(locked_prefix_steps) is not int or not 0<=locked_prefix_steps<=3:
            raise ValueError('Expected zero through three locked draft steps')
        if locked_prefix_steps and (first_step_margin is not None or mode!='dp'
                or active!=self.width or unary_scale!=1 or any(lambdas[:locked_prefix_steps])):
            raise ValueError('Locked prefix requires full DP with unary-only scores at every locked step')
        self.locked_prefix_steps=locked_prefix_steps
        self.first_step_margin=first_step_margin
        universal=getattr(model,'universal',None) is not None
        if universal != (base_temperature is not None) or (universal and
                (type(base_temperature) not in (int,float) or not 0<base_temperature<float('inf')
                 or unary_scale!=1 or lambdas[0]!=0 or mode=='dp' and first_step_margin is None)):
            raise ValueError('Universal inference requires a frozen draft temperature and explicit first-step constraint')
        self.base_temperature=base_temperature
        self.lambdas=torch.tensor(lambdas,dtype=torch.float32,device=self.device)
        self.alpha=None
        mix=getattr(model,'step_mix',None)
        if type(first_residual) not in (int,float) or not 0.<=first_residual<=1. or first_residual and (
                not universal or mode!='dp' or not first_step_margin or mix is not None or active!=self.width):
            raise ValueError('First residual requires universal full DP with soft unary eligibility')
        if first_residual:self.lambdas[0]=first_residual
        if type(dp_discount) not in (int,float) or not 0. <= dp_discount <= 1.:
            raise ValueError('Expected DP discount in [0, 1]')
        self.dp_discount=dp_discount
        if mix is not None:
            with torch.no_grad():
                self.alpha,self.lambdas=mix()
        self.orders=tuple(orders) if orders is not None else self.head.orders
        if self.orders not in ((2,3),(2,3,4)) or any(n not in self.head.orders for n in self.orders):raise ValueError('Expected available cumulative orders')
        if mode not in ('greedy','dp') or active not in (6,8,16) or active>self.width or mode=='greedy' and active!=self.width:raise ValueError('Invalid selector/pruning configuration')
        self.mode,self.active=mode,active
        self.batched=batched
        if reachable_only and (not batched or first_step_margin!=0):
            raise ValueError('Reachable-state scoring requires batched DP with a single locked first rank')
        self.reachable_only=reachable_only
        if fused_bellman and (not batched or first_step_margin is None or self.device.type!='npu'):
            raise ValueError('Fused Bellman requires first-step-constrained batched DP on NPU')
        self.fused_bellman=fused_bellman
        self.stop=torch.tensor(tuple(stop),device=self.device,dtype=torch.long)
        self.depth=torch.arange(7,device=self.device)
        self.cache={}
        self.protocol=dict(method=mode,orders=self.orders,trained_orders=self.head.orders,
            trained_candidate_width=getattr(model,'trained_candidate_topk',self.width),
            inference_candidate_width=self.width,unary_scale=unary_scale,
            disabled_components=getattr(model,'inference_disabled_components',()),
            execution='torch_eager_v1',
            mixture='original weights; no renormalization after dropping branches',active=active,
            normalizer=f'Top{self.width}+OTHER' if model.other is not None else f'Top{self.width}',tie='unary candidate rank',
            normalizer_execution='per_step_original_shape_v1',
            frozen_constants=hasattr(self.head,'_engram_mixture_constants'),
            prime_lookup='ascend_fused_i64_v1' if all(hasattr(b,'_engram_prime_lookup') for b in self.head.branches.values()) else 'torch_i64_v1',
            vector_readout='ascend_fused_fp32_v1' if all(hasattr(b,'_engram_vector_readout') for b in self.head.branches.values()) else 'torch_fp32_v1',
            greedy_feedback='ascend_fused_fp32_v1' if hasattr(self.head,'_engram_greedy_step') else 'torch_fp32_v1',
            semantic_features='ascend_fused_pair_products_v1' if hasattr(self.head,'_engram_semantic_features') else 'torch_pair_products_v1',
            memory_normalization=self.memory_norm,
            normalized_lookup='ascend_fused_i64_fp32_rms_v1' if self.memory_norm=='native_rms' and all(hasattr(b,'_engram_normalized_lookup') for b in self.head.branches.values()) else 'separate_v1',
            score_execution='batched_state_rows_v1' if batched else 'stepwise_state_rows_v1',
            pruning='none' if active==self.width else (f'Draft-rank first{active}; full Top{self.width} probability denominator' if restriction=='draft_first' else f'Top-K from rolling 2+3 greedy scores; full Top{self.width} probability denominator'),eos='zero continuation')
        if first_step_margin is not None:self.protocol['first_step_unary_margin']=first_step_margin
        if self.prefix_width!=24:self.protocol['prefix_width']=self.prefix_width
        if first_residual:self.protocol['first_residual']=first_residual
        if reachable_only:self.protocol['reachable_state_scoring']='locked_first_v1'
        if fused_bellman:self.protocol['normalizer_execution']='fused_fp32_bellman_v1'
        if locked_prefix_steps:self.protocol['locked_prefix_steps']=locked_prefix_steps
        if universal:self.protocol.update(base_temperature=base_temperature,base_normalization='log_softmax_top16')
        if getattr(model.other,'history',None) is not None:self.protocol['other_features']='conditional_residual_stats_v1'
        if self.alpha is not None:
            self.protocol.update(alpha=self.alpha.tolist(),lambdas=self.lambdas.tolist(),dp_discount=dp_discount)

    def _base_scores(self,unary):
        if self.unary_scale==0:return torch.zeros_like(unary)
        alpha=getattr(self,'alpha',None)
        return unary if alpha is None else alpha[:len(unary),None]*unary

    def _other(self, unary, step, residual):
        layer=self.model.other
        if getattr(layer,'history',None) is not None:
            return layer(unary,step,residual)
        return layer(unary,step)

    def _range(self,n):
        key=('range',n)
        if key not in self.cache:self.cache[key]=torch.arange(n,device=self.device)
        return self.cache[key]

    def _digits(self,k,d):
        key=('digits',k,d)
        if key not in self.cache:
            self.cache[key]=torch.stack([(self._range(k**d)//k**j)%k for j in range(d-1,-1,-1)],-1) if d else torch.empty((1,0),dtype=torch.long,device=self.device)
        return self.cache[key]

    def _history(self,candidates,base,j,order):
        d=min(j,order);digits=self._digits(candidates.shape[1],d)
        history=torch.full((len(digits),4),-1,device=self.device,dtype=torch.long)
        if j<order:history[:,4-order:4-j]=base[-order+j:]
        for col in range(d):history[:,4-d+col]=candidates[j-d+col,digits[:,col]]
        return history

    def _greedy(self,candidates,unary,prefix,queries,orders):
        bases=self._base_scores(unary)
        history=prefix[:,-4:];selected=[];all_scores=[]
        fused=getattr(self.head,'_engram_greedy_step',None)
        if fused is not None and self.active==self.width and tuple(orders)==(2,3,4):
            path=torch.empty(len(candidates),device=self.device,dtype=torch.long)
            for j in range(len(candidates)):
                q=queries[:,j];depth=self.depth[j:j+1];choices=candidates[j:j+1]
                branches=[self.head.branches[str(n)](history,choices,q,self.memory_norm) for n in orders]
                semantic=self.head.semantic_scores(history,choices,depth,q)
                value=bases[j]
                history=fused(branches,semantic,self.head,value,self.lambdas[j:j+1],candidates[j],history,path,j)
            return path,None
        for j in range(len(candidates)):
            depth=self.depth[j:j+1];q=queries[:,j] if queries is not None else None
            residual=self.head.score_rows(history,candidates[j:j+1],q,depth,orders,self.memory_norm)
            value=bases[j]
            scores=value+self.lambdas[j]*residual[0]
            token=candidates[j].gather(0,scores.argmax().reshape(1))
            selected.append(token);all_scores.append(scores);history=torch.cat((history[:,1:],token.reshape(1,1)),1)
        return torch.cat(selected),torch.stack(all_scores)

    def probabilities(self,candidates,unary,prefix,queries):
        """Deduplicate each n-gram's own state space; retain all 16 logits for normalization."""
        if self.active==self.width:
            keep=self._range(self.width).expand(len(candidates),-1);active_candidates=candidates
        elif self.restriction=='draft_first':
            keep=self._range(self.active).expand(len(candidates),-1)
            active_candidates=candidates.gather(1,keep)
        else:
            _,prune_scores=self._greedy(candidates,unary,prefix,queries,(2,3))
            keep=prune_scores.argsort(dim=-1,descending=True,stable=True)[:,:self.active].sort(-1).values
            active_candidates=candidates.gather(1,keep)
        if self.batched:return self._batched_probabilities(candidates,unary,prefix,queries,active_candidates,keep)
        bases=self._base_scores(unary)
        k=self.active;order=max(self.orders)-1;weights=self.head.mixture_weights()
        base=prefix[0,-4:];result=[]
        for j in range(len(candidates)):
            count=k**min(j,order);residual=torch.zeros((count,self.width),device=self.device)
            for n in self.orders:
                history=self._history(active_candidates,base,j,n-1);local=len(history)
                q=queries[:,j].expand(local,-1) if queries is not None else None
                score=self.head.branches[str(n)](history,candidates[j:j+1].expand(local,-1),q,self.memory_norm)
                residual+=weights[self.head.orders.index(n)]*score[self._range(count)%local]
            if self.head.semantic is not None:
                history=self._history(active_candidates,base,j,2);local=len(history)
                q=queries[:,j].expand(local,-1) if queries is not None else None
                score=self.head.semantic_scores(history,candidates[j:j+1].expand(local,-1),self.depth[j:j+1].expand(local),q)
                residual+=self.head.semantic_gate*score[self._range(count)%local]
            logits=bases[j:j+1]+self.lambdas[j]*residual
            if self.model.other is not None:
                other=self._other(unary[j:j+1],self.depth[j:j+1],residual).reshape(-1,1).expand(count,1)
                logits=torch.cat((logits,other),-1)
            p=logits.float().softmax(-1)[:,:self.width]
            result.append(p.index_select(1,keep[j]))
        return result,active_candidates

    def _batch_metadata(self,horizon,k,order):
        key=('batch_metadata',horizon,k,order)
        if key not in self.cache:
            codes=[];steps=[];offsets=[];counts=[];offset=0
            for j in range(horizon):
                depth=min(j,order)
                locked=self.reachable_only and 0<j<=order
                digits=self._digits(k,depth-int(locked));count=len(digits)
                # Bank: four real-prefix tokens, proposal IDs, then a separate -1 pad.
                index=torch.full((count,4),4+horizon*k,dtype=torch.long,device=self.device)
                if j<order:index[:,4-order:4-j]=self._range(order-j)+(4-order+j)
                if locked:index[:,4-depth]=5+horizon*k
                for col in range(int(locked),depth):index[:,4-depth+col]=4+(j-depth+col)*k+digits[:,col-int(locked)]
                codes.append(index);steps.append(torch.full((count,),j,device=self.device,dtype=torch.long))
                offsets.append(offset);counts.append(count);offset+=count
            self.cache[key]=(torch.cat(codes),torch.cat(steps),tuple(offsets),tuple(counts))
        return self.cache[key]

    def _batch_expansion(self,horizon,k,order,local):
        key=('batch_expansion',horizon,k,order,local)
        if key not in self.cache:
            _,_,offsets,counts=self._batch_metadata(horizon,k,local)
            full=self._batch_metadata(horizon,k,order)[3]
            self.cache[key]=torch.cat([offsets[j]+self._range(count)%counts[j] for j,count in enumerate(full)])
        return self.cache[key]

    def _batched_logits(self,candidates,unary,prefix,queries,active_candidates):
        horizon=len(candidates);k=self.active;order=max(self.orders)-1
        _,full_steps,_,counts=self._batch_metadata(horizon,k,order)
        bank=torch.cat((prefix[0,-4:],active_candidates.reshape(-1),prefix.new_full((1,),-1)))
        first_rank=None
        if self.reachable_only:
            first_rank=unary[0,:k].argmax().reshape(1)
            bank=torch.cat((bank,active_candidates[0].gather(0,first_rank)))
        weights=self.head.mixture_weights()
        residual=torch.zeros((len(full_steps),self.width),device=self.device)
        local_inputs={}
        for local in {n-1 for n in self.orders}|({2} if self.head.semantic is not None else set()):
            codes,steps,_,_=self._batch_metadata(horizon,k,local)
            history=bank.index_select(0,codes.reshape(-1)).reshape(-1,4)
            choices=candidates.index_select(0,steps)
            local_inputs[local]=(history,choices,steps)
        for n in self.orders:
            history,choices,steps=local_inputs[n-1]
            q=queries[0].index_select(0,steps) if queries is not None else None
            score=self.head.branches[str(n)](history,choices,q,self.memory_norm)
            residual+=weights[self.head.orders.index(n)]*score.index_select(0,self._batch_expansion(horizon,k,order,n-1))
        if self.head.semantic is not None:
            history,choices,steps=local_inputs[2]
            q=queries[0].index_select(0,steps) if queries is not None else None
            keys=(self.head.semantic_keys(candidates).index_select(0,steps)
                  if self.head.semantic_mode=='context_rank' else None)
            score=self.head.semantic_scores(history,choices,steps,q,keys=keys)
            residual+=self.head.semantic_gate*score.index_select(0,self._batch_expansion(horizon,k,order,2))
        value=self._base_scores(unary)
        logits=value.index_select(0,full_steps)+self.lambdas.index_select(0,full_steps)[:,None]*residual
        return logits.split(counts),first_rank,residual.split(counts)

    def _batched_probabilities(self,candidates,unary,prefix,queries,active_candidates,keep):
        logits,first_rank,residual=self._batched_logits(candidates,unary,prefix,queries,active_candidates)
        k=self.active;order=max(self.orders)-1
        result=[]
        # CANN softmax changes FP32 rounding with its outer row count. Keep the
        # original per-step shape while batching the expensive memory/readout work.
        for j,part in enumerate(logits):
            if self.model.other is not None:
                other=self._other(unary[j:j+1],self.depth[j:j+1],residual[j]).reshape(-1,1).expand(len(part),1)
                part=torch.cat((part,other),-1)
            if self.reachable_only and 0<j<=order:
                # Match the legacy CANN row shape and retain the physical rows of the locked rank.
                rows=first_rank*len(part)+self._range(len(part))
                normalized=part.repeat(k,1).float().softmax(-1).index_select(0,rows)
            else:
                normalized=part.float().softmax(-1)
            result.append(normalized[:,:self.width].index_select(1,keep[j]))
        return result,active_candidates

    def _solve(self,probabilities,candidates,first_step_mask=None,locked_ranks=()):
        k=candidates.shape[1];policy=[None]*len(candidates);value=None
        for j in range(len(candidates)-1,-1,-1):
            p=probabilities[j];q=p
            if value is not None:
                key=('next',len(p),len(value),k)
                if key not in self.cache:self.cache[key]=(self._range(len(p))[:,None]*k+self._range(k))%len(value)
                continuation=value[self.cache[key]]
                stopped=(candidates[j,:,None]==self.stop).any(-1)
                continuation=continuation.masked_fill(stopped[None],0)
                discount=getattr(self,'dp_discount',1.)
                q=p*(1+(continuation if discount==1. else discount*continuation))
            if j==0 and first_step_mask is not None:
                q=q.masked_fill(~first_step_mask[None],-torch.inf)
            choice=locked_ranks[j].expand(len(q)) if j<len(locked_ranks) else q.argmax(-1)
            policy[j]=choice;value=q.gather(1,choice[:,None]).squeeze(1)
        state=torch.zeros(1,dtype=torch.long,device=self.device);path=[]
        for j in range(len(candidates)):
            chosen=policy[j].gather(0,state);path.append(candidates[j].gather(0,chosen))
            if j+1<len(candidates):state=(state*k+chosen)%len(policy[j+1])
        return torch.cat(path),value[0]

    @torch.no_grad()
    def choose(self,candidates,unary,sequence):
        steps=len(candidates)
        if not 1<=steps<=7 or candidates.shape!=(steps,self.width) or unary.shape!=candidates.shape:
            raise ValueError(f'Expected one through seven real Top{self.width} candidate rows')
        if not sequence or candidates.device!=self.device or unary.device!=self.device:
            raise ValueError('Expected verified prefix and candidates on the head device')
        prefix=torch.tensor(self.prefix_values(sequence),dtype=torch.long,device=self.device)[None]
        return self.choose_device(candidates,unary,prefix)

    def prefix_values(self, sequence):
        width=self.prefix_width
        return [-1]*max(0,width-len(sequence))+list(sequence[-width:])

    @torch.no_grad()
    def choose_device(self,candidates,unary,prefix,*,prepared_queries=None):
        if (prefix.shape!=(1,self.prefix_width) or candidates.shape!=(len(candidates),self.width) or unary.shape!=candidates.shape
                or not 1<=len(candidates)<=7 or any(t.device!=self.device for t in (prefix,candidates,unary))):
            raise ValueError('Expected device-resident verified prefix and one through seven candidate rows')
        if getattr(self,'base_temperature',None) is not None:
            from .universal_teacher import normalized_base
            unary=normalized_base(unary,self.base_temperature)
        queries=prepared_queries
        if queries is None and self.head.architecture=='token_context':
            queries=self.head.prepare_queries(prefix)
        if self.mode=='greedy':return self._greedy(candidates,unary,prefix,queries,self.orders)[0],None
        first_step_mask=None
        if self.first_step_margin==0:
            first_step_mask=self._range(self.active)==unary[0,:self.active].argmax()
        elif self.first_step_margin is not None:
            active_unary=unary[0,:self.active]
            first_step_mask=active_unary.amax()-active_unary<=self.first_step_margin
        if getattr(self,'fused_bellman',False):
            from .backends.ascend_phase1_bellman import select
            logits,_,residual=self._batched_logits(candidates,unary,prefix,queries,candidates[:,:self.active])
            other=None if self.model.other is None else [self._other(unary[j:j+1],self.depth[j:j+1],residual[j])
                                                        for j in range(len(candidates))]
            return select(logits,other,candidates.contiguous(),self.stop,self.active,
                          first_step_mask,self.dp_discount)
        probabilities,active_candidates=self.probabilities(candidates,unary,prefix,queries)
        locked_steps=getattr(self,'locked_prefix_steps',0)
        locked_ranks=unary[:locked_steps].argmax(-1) if locked_steps else ()
        return self._solve(probabilities,active_candidates,first_step_mask,locked_ranks)
