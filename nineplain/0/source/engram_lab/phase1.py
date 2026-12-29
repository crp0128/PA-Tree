"""A5 candidate-key memories: prime hashes, BF16 lookup and FP32 masters.

Hash constants and vector readout follow the A2 experiment's mathematical
contract (engram_prime64_v1 and engram_candidate_vector_value_A_v1).
Token-context conditioning is a new experiment, not the old g-conditioned head.
"""
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F

PRIMES = ((786433,786449,786469,786491,786547,786551,786553,786587),
          (786589,786613,786629,786659,786661,786673,786691,786697),
          (786701,786703,786707,786719,786739,786763,786803,786823))
SCHEME = 'engram-independent-i64-prime-h8-v1'


def rms(x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-6)


def bf_linear(x, layer):
    from .phase1_inference import linear_constants
    cached=linear_constants(layer)
    if cached is not None:return F.linear(x.to(torch.bfloat16),*cached).float()
    return F.linear(x.to(torch.bfloat16), layer.weight.to(torch.bfloat16),
                    None if layer.bias is None else layer.bias.to(torch.bfloat16)).float()


class MasterLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, master, shadow, index):
        ctx.save_for_backward(index)
        ctx.shape = master.shape
        return F.embedding(index, shadow)

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        value = torch.zeros(ctx.shape, device=grad.device, dtype=torch.float32)
        value.index_add_(0, index.reshape(-1), grad.reshape(-1, ctx.shape[1]).float())
        return value, None, None


class PrimeBranch(nn.Module):
    def __init__(self, order, primes, generator, vector):
        super().__init__()
        self.order = order
        self.register_buffer('primes', torch.tensor(primes, dtype=torch.int64))
        self.register_buffer('offsets', torch.tensor([sum(primes[:i]) for i in range(8)], dtype=torch.int64))
        coefficients = []
        for h in range(8):
            row = []
            for j in range(order):
                x = int.from_bytes(hashlib.sha256(f'{SCHEME}/42/{order}/{h}/{j}'.encode()).digest()[:8], 'little') | 1
                row.append(x if x < 2**63 else x-2**64)
            coefficients.append(row)
        self.register_buffer('coefficients', torch.tensor(coefficients, dtype=torch.int64))
        self.master = nn.Parameter(torch.empty(sum(primes), 32).normal_(std=.02, generator=generator))
        self.register_buffer('table', self.master.detach().to(torch.bfloat16))
        self.scale = nn.Parameter(torch.ones(256))
        self.vector = vector
        if vector:
            self.key = nn.Linear(256, 128, bias=False)
            self.value = nn.Linear(256, 128, bias=False)
            self.gate_bias = nn.Parameter(torch.zeros(()))
            nn.init.zeros_(self.value.weight)
        else:
            self.project = nn.Sequential(nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.project[-1].weight)
            nn.init.zeros_(self.project[-1].bias)

    def indices(self, history, candidates):
        value = (candidates.long()[..., None]+1) * self.coefficients[:, -1]
        for j in range(self.order-1):
            value = value ^ ((history[:, -(self.order-1)+j, None, None].long()+1) * self.coefficients[None, :, j])
        return torch.remainder(value, self.primes)+self.offsets

    def forward(self, history, candidates, query=None, memory_norm='torch'):
        normalized_lookup=getattr(self,'_engram_normalized_lookup',None)
        lookup=getattr(self,'_engram_prime_lookup',None)
        if normalized_lookup is not None and memory_norm=='native_rms':
            memory=normalized_lookup(self,history,candidates)
        else:
            memory = (lookup(self,history,candidates) if lookup is not None else
                      MasterLookup.apply(self.master, self.table, self.indices(history, candidates)).flatten(-2))
            if memory_norm == 'native_rms':
                if memory.device.type != 'npu':raise ValueError('Native memory RMSNorm requires an NPU')
                import torch_npu
                memory = torch_npu.npu_rms_norm(memory, self.scale, epsilon=1e-6)[0].to(torch.bfloat16)
            elif memory_norm == 'torch':
                memory = (rms(memory)*self.scale).to(torch.bfloat16)
            else:raise ValueError('Unknown memory normalization')
        if not self.vector:
            return bf_linear(F.silu(bf_linear(memory, self.project[0])), self.project[2]).squeeze(-1)
        readout=getattr(self,'_engram_vector_readout',None)
        if readout is not None:
            from .phase1_inference import linear_constants
            key=F.linear(memory,*linear_constants(self.key))
            value=F.linear(memory,*linear_constants(self.value))
            return readout(key,value,query,self.gate_bias)
        key, value = rms(bf_linear(memory, self.key)), bf_linear(memory, self.value)
        gate = torch.sigmoid((query[:, None]*key).sum(-1)/math.sqrt(128)+self.gate_bias)
        return gate*(query[:, None]*value).sum(-1)/math.sqrt(128)


class Phase1Head(nn.Module):
    def __init__(self, orders=(2,3,4), architecture='static', primes=PRIMES, vocab=248320, semantic=None,
                 memory_norm='torch', semantic_mode='mlp', prefix_width=24, prefix_attention=False, query_limit=None,
                 prefix_delta=False):
        super().__init__()
        if memory_norm not in ('torch','native_rms'):raise ValueError('Unknown memory normalization')
        self.memory_norm = memory_norm
        if architecture not in ('static', 'token_context') or not orders or any(n not in (2,3,4) for n in orders):
            raise ValueError('Explicit cumulative 2/3/4 architecture required')
        if tuple(orders) not in ((2,3), (2,3,4)) or len(primes)!=3 or any(len(p)!=8 or min(p)<2 for p in primes):
            raise ValueError('Expected cumulative orders and eight row partitions per order')
        self.architecture, self.orders = architecture, tuple(orders)
        if (type(prefix_width) is not int or prefix_width not in (24, 64, 128)
                or type(prefix_attention) is not bool or type(prefix_delta) is not bool
                or prefix_delta and (prefix_width != 64 or prefix_attention)
                or (prefix_width != 24 or prefix_attention) and architecture != 'token_context'):
            raise ValueError('Expected 24 or 64 verified tokens for the token-context head')
        self.prefix_width = prefix_width
        if query_limit is not None and (type(query_limit) is not int or not 0 <= query_limit <= prefix_width):
            raise ValueError('Invalid query limit')
        self.query_limit = query_limit
        generator = torch.Generator().manual_seed(42)
        self.branches = nn.ModuleDict({str(n): PrimeBranch(n, primes[n-2], generator, architecture=='token_context') for n in orders})
        self.mix_logits = nn.Parameter(torch.zeros(len(orders)-1))
        if architecture == 'token_context':
            self.context_embedding = nn.Embedding(vocab+1, 32, padding_idx=0)
            self.position_logits = nn.Parameter(torch.zeros(24 if prefix_delta else prefix_width))
            if prefix_attention:
                self.prefix_key = nn.Linear(32, 16, bias=False)
                self.prefix_query = nn.Linear(32, 16, bias=False)
            self.query = nn.Linear(32, 128, bias=False)
            self.step_embedding = nn.Embedding(7, 128)
            nn.init.normal_(self.step_embedding.weight, std=.02)
            if prefix_delta:
                self.prefix_delta_projection = nn.Linear(32, 128, bias=False)
                nn.init.zeros_(self.prefix_delta_projection.weight)
        if semantic_mode not in ('mlp','diagonal','context_rank') or semantic_mode!='mlp' and semantic is None:
            raise ValueError('Semantic scoring requires the configured frozen teacher embedding')
        if semantic_mode=='context_rank' and architecture!='token_context':
            raise ValueError('Context-gated semantic scoring requires token-context queries')
        self.semantic_mode=semantic_mode
        if semantic is not None:
            if semantic.shape != (vocab, 64) or semantic.requires_grad:
                raise ValueError('Expected frozen vocab×64 semantic artifact')
            self.register_buffer('semantic', torch.cat((torch.zeros(1,64), semantic.detach().float())).to(torch.bfloat16))
            if semantic_mode=='diagonal':
                self.semantic_diagonal = nn.Parameter(torch.zeros(7,2,64))
                self.register_buffer('semantic_gate',torch.ones(()))
            elif semantic_mode=='context_rank':
                self.semantic_history = nn.Linear(192,32,bias=False)
                self.semantic_candidate = nn.Linear(64,32,bias=False)
                self.semantic_context = nn.Linear(128,32,bias=False)
                nn.init.zeros_(self.semantic_history.weight)
                nn.init.zeros_(self.semantic_context.weight)
                self.register_buffer('semantic_gate',torch.ones(()))
            else:
                self.semantic_project = nn.Sequential(nn.Linear(128+7, 64), nn.SiLU(), nn.Linear(64, 1))
                self.semantic_gate = nn.Parameter(torch.zeros(()))
        else:
            self.semantic = None

    @torch.no_grad()
    def refresh(self):
        for branch in self.branches.values():
            branch.table.copy_(branch.master)

    def prepare_queries(self, context):
        recent = context[:, -len(self.position_logits):]
        allowed = recent >= 0
        if self.query_limit is not None:
            allowed = allowed & (torch.arange(recent.shape[1], device=recent.device)[None, :] >= recent.shape[1] - self.query_limit)
        logits = self.position_logits[None].expand(len(context), -1)
        embedding = self.context_embedding(recent.long()+1)
        if hasattr(self, 'prefix_key'):
            # The query sees the last verified token and every key precedes the proposal.
            key = bf_linear(embedding, self.prefix_key)
            query = bf_linear(embedding[:, -1], self.prefix_query)
            logits = logits + (key * query[:, None]).sum(-1) * 0.25
        weight = logits.masked_fill(~allowed, -1e9).softmax(-1)*allowed
        weight = weight/weight.sum(-1, keepdim=True).clamp_min(1e-12)
        pooled = (embedding*weight[..., None]).sum(1)
        readout = bf_linear(pooled, self.query)[:, None]+self.step_embedding.weight[None]
        if hasattr(self, 'prefix_delta_projection'):
            older = context[:, :-24]
            count = (older>=0).sum(-1,keepdim=True).clamp_min(1)
            pool = self.context_embedding(older.long()+1).sum(1)/count
            readout = readout + bf_linear(pool,self.prefix_delta_projection)[:, None]
        return rms(readout)

    def mixture_weights(self):
        from .phase1_inference import mixture_weights
        return mixture_weights(self)

    def score_rows(self, history, candidates, query=None, step=None, orders=None, memory_norm=None):
        orders = self.orders if orders is None else tuple(orders)
        memory_norm = self.memory_norm if memory_norm is None else memory_norm
        if not orders or any(n not in self.orders for n in orders):
            raise ValueError('Requested an unavailable n-gram branch')
        weights = self.mixture_weights()
        # Dropping a high-order branch is an explicit ablation; retain its mixture denominator.
        result = sum(weights[self.orders.index(n)]*self.branches[str(n)](history, candidates, query, memory_norm) for n in orders)
        if self.semantic is not None:
            result = result+self.semantic_gate*self.semantic_scores(history,candidates,step,query)
        return result.float()

    def semantic_keys(self, candidates):
        embedding = F.embedding(candidates.long()+1,self.semantic)
        return bf_linear(embedding,self.semantic_candidate)

    def semantic_scores(self,history,candidates,step,query=None,*,keys=None):
        if self.semantic_mode=='diagonal':
            previous = F.embedding(history[:, -2:].long()+1,self.semantic).float()
            query = (previous*self.semantic_diagonal.index_select(0,step.long())).sum(1)
            candidate = F.embedding(candidates.long()+1,self.semantic).float()
            return torch.bmm(candidate,query.unsqueeze(-1)).squeeze(-1)
        if self.semantic_mode=='context_rank':
            if query is None:
                raise ValueError('Context-gated semantic scores require a block-start query')
            previous = F.embedding(history[:, -2:].long()+1,self.semantic).float()
            first, second = previous.unbind(dim=1)
            features = bf_linear(torch.cat((first,second,first*second),dim=-1),self.semantic_history)
            features = features*(1 + bf_linear(query,self.semantic_context).tanh())
            keys = self.semantic_keys(candidates) if keys is None else keys
            return torch.bmm(keys,features.unsqueeze(-1)).squeeze(-1)/math.sqrt(features.shape[-1])
        features=getattr(self,'_engram_semantic_features',None)
        if features is not None and len(history)==1:
            return self.semantic_project(features(self.semantic,history,candidates,step)).squeeze(-1)
        candidate = F.embedding(candidates.long()+1, self.semantic).float()
        previous = F.embedding(history[:, -2:].long()+1, self.semantic).float()
        pairs = (previous[:, :, None]*candidate[:, None]).permute(0,2,1,3).flatten(-2)
        depth = F.one_hot(step.long(), 7).float()[:, None].expand(-1, candidates.shape[1], -1)
        x = torch.cat((pairs, depth), -1)
        return self.semantic_project(x).squeeze(-1)

    def forward(self, sequence, candidates, context):
        b = len(sequence)
        if (sequence.shape != (b,11) or candidates.ndim!=3 or candidates.shape[:2]!=(b,7)
                or candidates.shape[2] not in (8,16) or context.shape != (b,self.prefix_width)):
            raise ValueError('Expected history4+target7, candidates7×8/16 and verified block prefix')
        history = torch.stack([sequence[:, j:j+4] for j in range(7)], 1).reshape(-1,4)
        query = self.prepare_queries(context).reshape(-1,128) if self.architecture=='token_context' else None
        step = torch.arange(7, device=sequence.device).expand(b,-1).reshape(-1)
        width=candidates.shape[2]
        return self.score_rows(history, candidates.reshape(-1,width), query, step).reshape(b,7,width)


class OtherLogit(nn.Module):
    """Unary/step-only OTHER score; calibration remains a learned hypothesis."""
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(10, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)
        with torch.no_grad():
            self.project.weight[0, 1] = 1.  # Neutral initial support mass 0.5 when E=0.

    def forward(self, unary, step):
        u = unary.detach().float()
        logp = u.log_softmax(-1)
        stats = torch.stack((u.amax(-1), u.logsumexp(-1), -(logp.exp()*logp).sum(-1)), -1)
        features = torch.cat((stats, F.one_hot(step.long(),7).float()), -1)
        return self.project(features).squeeze(-1)
