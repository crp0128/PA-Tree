"""Configurable Engram features, with portable hashing and original arithmetic."""
import numpy as np
import torch
from torch import nn

VIEWS = tuple((s, j) for s in range(7) for j in range(s, 7))


def mix32(value):
    value = value & 0xffffffff
    value = ((value ^ (value >> 16)) * 0x85ebca6b) & 0xffffffff
    value = ((value ^ (value >> 13)) * 0xc2b2ae35) & 0xffffffff
    return value ^ (value >> 16)


class Feature(nn.Module):
    def __init__(self, spec, backend):
        super().__init__()
        self.spec = dict(spec)
        self.backend = backend
        n, heads, dim = spec['ngram'], spec['hash_heads'], spec['embedding_dim']
        self.table = nn.Embedding(heads * spec['buckets_per_hash'], dim)
        nn.init.normal_(self.table.weight, std=.02)
        self.scale = nn.Parameter(torch.ones(heads * dim))
        self.project = nn.Sequential(nn.Linear(heads * dim, 64), nn.SiLU(), nn.Linear(64, 1))
        salts = np.random.default_rng(42 + n).integers(0, 2**32, heads, dtype=np.uint32)
        self.register_buffer('salts', torch.from_numpy(salts.astype(np.int64)), persistent=False)

    def indices(self, history, candidates, anchor=None):
        if history.ndim != 2 or candidates.ndim != 2 or len(history) != len(candidates):
            raise ValueError('Expected aligned [rows,history] and [rows,candidates]')
        n = self.spec['ngram']
        if self.spec['context'] == 'real_anchor2_local2':
            if anchor is None or anchor.shape != (len(history), 2):
                raise ValueError('Anchored feature requires real-start anchor2 per row')
            context = torch.cat((anchor, history[:, -2:]), -1)
        else:
            if history.shape[1] < n - 1:
                raise ValueError('Insufficient history for rolling feature')
            context = history[:, -(n - 1):]
        if self.backend == 'ascend_npu':
            from .backends.ascend_hash import indices
            return indices(context, candidates, self.salts, self.spec)
        x, last = context.long() + 1, candidates.long() + 1
        if n == 5:
            fingerprint = self.salts.expand(len(x), -1)
            for col in range(4):
                fingerprint = mix32(fingerprint ^ x[:, col, None])
            key = mix32(fingerprint[:, None, :] ^ last[:, :, None])
        else:
            fingerprint = mix32(x[:, 0] ^ (40 + n))
            for col in range(1, n - 1):
                fingerprint = mix32(fingerprint ^ x[:, col])
            fingerprint = mix32(fingerprint[:, None] ^ last)
            key = mix32(fingerprint[:, :, None] ^ self.salts)
        bucket = self.spec['buckets_per_hash']
        offset = torch.arange(self.spec['hash_heads'], device=x.device) * bucket
        return ((key & (bucket - 1)) + offset).int()

    def forward(self, history, candidates, anchor=None):
        x = self.table(self.indices(history, candidates, anchor)).to(torch.bfloat16).flatten(-2)
        xf = x.float()
        x = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * self.scale).to(torch.bfloat16)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            return self.project(x).squeeze(-1).float()


class EngramHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        features = config['model']['features']
        self.branches = nn.ModuleDict({f['name']: Feature(f, config['runtime']['backend']) for f in features})
        self.mix_logits = nn.Parameter(torch.zeros(len(features) - 1))
        self.contextual = any(f['ngram'] == 5 for f in features)
        self.anchor_policy = config['objective']['anchor_policy']

    def weights(self):
        return torch.cat((self.mix_logits, self.mix_logits.new_zeros(1))).softmax(0)

    def combine(self, scores):
        w = self.weights()
        if not self.contextual:
            return (torch.stack(scores) * w.reshape(-1, *([1] * scores[0].ndim))).sum(0)
        # ContextHead historically adds branch terms left-to-right, not a reduction.
        result = sum(w[i] * score for i, score in enumerate(scores[:-1]))
        return result + w[-1] * scores[-1]

    def forward(self, seq, candidates):
        if seq.shape != (len(seq), 11) or candidates.shape != (len(seq), 7, 8):
            raise ValueError('Expected true history4+target7 and seven Top8 candidate rows')
        b = len(seq)
        history = torch.stack([seq[:, j:j+4] for j in range(7)], 1).reshape(-1, 4)
        cand = candidates.reshape(-1, 8)
        if not self.contextual:
            return self.combine([f(history, cand) for f in self.branches.values()]).reshape(b, 7, 8)
        pos = torch.tensor([j for _, j in VIEWS], device=seq.device)
        start = torch.tensor([s for s, _ in VIEWS], device=seq.device)
        positions = (torch.arange(b, device=seq.device)[:, None] * 7 + pos).reshape(-1)
        branches = list(self.branches.values())
        if len(branches) > 1 and branches[-1].spec['ngram'] == 5 and all(f.spec['ngram'] < 5 for f in branches[:-1]):
            # Preserve legacy base-before-gather arithmetic and its gradient reduction.
            w = self.weights()
            base = sum(w[i] * f(history, cand) for i, f in enumerate(branches[:-1]))
            extra = branches[-1]
            if extra.spec['context'] == 'real_anchor2_local2' and self.anchor_policy == 'suffix_start':
                anchor = torch.stack((seq[:, start + 2], seq[:, start + 3]), -1).reshape(-1, 2)
                value = extra(history[positions], cand[positions], anchor)
            else:
                anchor = seq[:, 2:4][:, None, :].expand(-1, 7, -1).reshape(-1, 2)
                value = extra(history, cand, anchor if extra.spec['context'] == 'real_anchor2_local2' else None)[positions]
            return (base[positions] + w[-1] * value).reshape(b, 28, 8)
        scores = []
        for feature in self.branches.values():
            if feature.spec['context'] == 'real_anchor2_local2' and self.anchor_policy == 'suffix_start':
                anchor = torch.stack((seq[:, start + 2], seq[:, start + 3]), -1).reshape(-1, 2)
                scores.append(feature(history[positions], cand[positions], anchor))
            else:
                anchor = seq[:, 2:4][:, None, :].expand(-1, 7, -1).reshape(-1, 2)
                score = feature(history, cand, anchor if feature.spec['context'] == 'real_anchor2_local2' else None)
                scores.append(score[positions])
        return self.combine(scores).reshape(b, 28, 8)

    def score_rows(self, history, candidates, anchor=None):
        return self.combine([f(history, candidates, anchor) for f in self.branches.values()])


def load_legacy_common(model, checkpoint):
    """Initialize 2/3 from the common UNTRAINED head, refining buckets by repetition."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    with torch.no_grad():
        for branch in model.branches.values():
            n = branch.spec['ngram']
            if n not in (2, 3):
                continue
            prefix = 'two.' if n == 2 else 'three.'
            part = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            original = part.pop('table.weight')
            heads, dim = branch.spec['hash_heads'], branch.spec['embedding_dim']
            if heads != 4 or dim != 32 or original.shape[0] % heads:
                raise ValueError('Legacy initialization requires four 32d hash heads')
            old, new = original.shape[0] // heads, branch.spec['buckets_per_hash']
            if new < old or new % old:
                raise ValueError('Legacy common memory must be preserved or refined by repetition')
            status = branch.load_state_dict(part, strict=False)
            if status.missing_keys != ['table.weight'] or status.unexpected_keys:
                raise ValueError('Unexpected legacy common checkpoint fields')
            branch.table.weight.copy_(original.reshape(heads, old, dim).repeat(1, new // old, 1).reshape(heads * new, dim))
        model.mix_logits.zero_()


def load_legacy_weights(model, state):
    """Map legacy numeric branch names without changing trained tensor values."""
    mapped = {'mix_logits': state['mix_logits']}
    for name, branch in model.branches.items():
        prefix = f"branches.{branch.spec['ngram']}."
        for key, tensor in state.items():
            if key.startswith(prefix):
                mapped[f'branches.{name}.' + key[len(prefix):]] = tensor
    model.load_state_dict(mapped, strict=True)
