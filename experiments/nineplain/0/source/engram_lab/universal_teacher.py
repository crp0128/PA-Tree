"""Teacher-only candidate synthesis, causal marginal scoring and calibration."""

import torch
from torch import nn
from torch.nn import functional as F

from .phase1 import Phase1Head


DROP_TOP1 = (0.0, 0.05, 0.08, 0.12, 0.15, 0.18, 0.22)


def align_teacher(candidates, teacher_ids, teacher_logprobs):
    """Keep the saved log probability for every exact current-position match."""
    matches = candidates[..., :, None] == teacher_ids[..., None, :]
    return torch.where(
        matches, teacher_logprobs.float()[..., None, :], -torch.inf
    ).amax(-1)


def _first_occurrence_slots(pool, vocab, forbidden):
    width = pool.shape[-1]
    slots = torch.arange(width, device=pool.device)
    valid = (pool >= 0) & (pool < vocab) & (pool != forbidden)
    # Include the original slot to give duplicate order an integer tie-break.
    order = (pool.long() * width + slots).argsort(dim=-1)
    sorted_ids = pool.gather(-1, order)
    first = F.pad(sorted_ids[..., 1:] != sorted_ids[..., :-1], (1, 0), value=True)
    unique = torch.zeros_like(valid).scatter(-1, order, first) & valid
    return slots.expand_as(pool).masked_fill(~unique, width)


def synthetic_candidates(sequence, prefix24, teacher_ids, lengths, positive_width=8,
                         drop_top1=None, marginal=None, vocab=248320):
    """Return ordered unique Top16 rows using only inputs from the teacher cache."""
    if positive_width not in (6, 8) or vocab < 32:
        raise ValueError("Expected six or eight positive slots and vocabulary >=32")
    batch = len(sequence)
    if (sequence.shape != (batch, 11) or prefix24.shape != (batch, 24)
            or teacher_ids.shape != (batch, 7, 16) or lengths.shape != (batch,)):
        raise ValueError("Misaligned teacher block tensors")
    if drop_top1 is None:
        drop_top1 = torch.zeros((batch, 7), dtype=torch.bool, device=teacher_ids.device)
    if drop_top1.shape != (batch, 7) or drop_top1.dtype != torch.bool:
        raise ValueError("Expected an aligned boolean Top1 dropout mask")
    output = [teacher_ids[:, 0]]
    fallback = torch.arange(17, dtype=teacher_ids.dtype, device=teacher_ids.device).expand(batch, -1)
    for step in range(1, 7):
        current = teacher_ids[:, step]
        drop = drop_top1[:, step, None] & (lengths[:, None] > step)
        forbidden = torch.where(drop, current[:, :1], -1)
        positive = current[:, :positive_width].masked_fill(
            current[:, :positive_width] == forbidden, -1
        )
        if marginal is None:
            neighbours = [
                teacher_ids[:, offset, :4].masked_fill(lengths[:, None] <= offset, -1)
                for offset in (step - 1, step + 1, step - 2, step + 2) if 0 <= offset < 7
            ]
            confusion = torch.cat(
                [sequence[:, step + 2:step + 4].flip(-1), *neighbours,
                 teacher_ids[:, 0, :8], prefix24.flip(-1)], dim=-1
            )
        else:
            active = torch.arange(7, device=lengths.device) < lengths[:, None]
            union = torch.cat([teacher_ids.masked_fill(~active[..., None], -1).flatten(1),
                               prefix24.flip(-1)], dim=-1)
            with torch.no_grad():
                scores = marginal.score(prefix24, union[:, None], (step,)).squeeze(1)
                order = scores.argsort(dim=-1, descending=True, stable=True)
            confusion = union.gather(-1, order)
        # Restore current teacher candidates only if the confusion pool is exhausted.
        # Vocabulary fallback also covers highly repetitive short-context blocks.
        pool = torch.cat([positive, confusion, current, fallback], dim=-1)
        slots = _first_occurrence_slots(pool, vocab, forbidden).topk(16, largest=False).values
        synth = pool.gather(-1, slots)
        output.append(torch.where(lengths[:, None] > step, synth, current))
    return torch.stack(output, 1)


class MarginalHead(nn.Module):
    """Score candidates from verified pre-block context and an absolute step."""

    def __init__(self, head_config):
        super().__init__()
        self.vocab = head_config.get("vocab", 248320)
        self.memory = Phase1Head(**dict(head_config, orders=(2, 3)))
        self.unigram = nn.Embedding(self.vocab, 1)
        nn.init.zeros_(self.unigram.weight)

    def score(self, prefix24, candidates, steps=tuple(range(7))):
        batch, depth, width = candidates.shape
        if prefix24.shape != (batch, 24) or len(steps) != depth:
            raise ValueError("Marginal score requires aligned block prefix and step IDs")
        step = torch.as_tensor(steps, device=candidates.device, dtype=torch.long)
        query = self.memory.prepare_queries(prefix24).index_select(1, step).reshape(-1, 128)
        anchors = prefix24[:, None, -2:].expand(-1, depth, -1).reshape(-1, 2)
        ids = candidates.long().clamp_min(0)
        # Disjoint step namespaces make the fixed anchor keys step specific.
        hash_ids = ids + step[None, :, None] * self.vocab
        anchored = self.memory.score_rows(anchors, hash_ids.reshape(-1, width), query)
        return anchored.reshape(batch, depth, width) + self.unigram(ids).squeeze(-1)

    def forward(self, prefix24, candidates):
        return self.score(prefix24, candidates)

    def refresh(self):
        self.memory.refresh()


class InvariantOther(nn.Module):
    """Calibrated outside-support logit on normalized, detached base scores."""

    def __init__(self, history=False):
        super().__init__()
        self.project = nn.Linear(9, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)
        self.history = nn.Linear(3, 1, bias=False) if history else None
        if self.history is not None:
            nn.init.zeros_(self.history.weight)

    def forward(self, base_logprob, step, residual=None):
        logp = base_logprob.detach().float()
        top = logp.topk(2, dim=-1).values
        entropy = -(logp.exp() * logp).sum(-1)
        gap = top[..., 0] - top[..., 1]
        features = torch.cat((F.one_hot(step.long(), 7).float(),
                              entropy[..., None], gap[..., None]), -1)
        logit = self.project(features).squeeze(-1)
        if self.history is None:
            return logit
        if residual is None:
            raise ValueError('History-dependent OTHER requires conditional candidate scores')
        values = residual.detach().float()
        features = torch.stack((values.mean(-1), values.amax(-1), values.amin(-1)), -1)
        return logit + self.history(features).squeeze(-1)


def normalized_base(logits, temperature=1.0):
    values = logits.float()
    return ((values - values.amax(-1, keepdim=True)) / temperature).log_softmax(-1)


def pmi_base(marginal_logits, precision):
    # Precision jitter must retain the same Top16 logsumexp zero as inference.
    values = marginal_logits.detach().float()
    return ((values - values.amax(-1, keepdim=True)) * precision).log_softmax(-1)


class MonotoneStepMix(nn.Module):
    def __init__(self):
        super().__init__()
        lam = torch.tensor([0., .55, .75, .90, 1., 1.10, 1.20])
        alpha = torch.tensor([1., 1., .95, .90, .85, .80, .75])
        self.lambda_delta = nn.Parameter(torch.expm1(lam.diff()).log())
        # Softplus approaches zero only in the limit, so start the plateau within FP32 tolerance.
        self.alpha_delta = nn.Parameter(torch.expm1((alpha.reciprocal() - 1).diff().clamp_min(1e-7)).log())

    def forward(self):
        def distances(delta):
            return F.pad(F.softplus(delta.float()).cumsum(0), (1, 0))

        return (1 + distances(self.alpha_delta)).reciprocal(), distances(self.lambda_delta)


def teacher_objective(residual, candidates, teacher_lp, saved, lengths,
                      marginal=None, base=None, other=None, pure_soft=False, step_mix=None,
                      rank_includes_other=False, teacher_tail=False, calibration_tv=0.):
    """Return unreduced sums and exact support counts for global DDP reduction."""
    active = torch.arange(7, device=lengths.device) < lengths[:, None]
    labels = teacher_lp.detach().float()
    probability = labels.exp()
    mass = probability.sum(-1)
    supported_row = labels.isfinite().any(-1)
    support = active & supported_row
    conditional = labels.masked_fill(~supported_row[..., None], 0).softmax(-1)
    conditional = conditional.masked_fill(~supported_row[..., None], 0)
    residual_logits = residual.float()
    if step_mix is not None:
        alpha, lambdas = step_mix
        base_logits = alpha[:, None] * base.detach() + lambdas[:, None] * residual_logits
    else:
        base_logits = residual_logits if base is None else base.detach() + residual_logits
    conditional_logq = base_logits.log_softmax(-1)
    if other is None:
        target, logq, soft_mask = conditional, conditional_logq, support
    else:
        target = torch.cat((probability, (1 - mass).clamp(0, 1)[..., None]), -1)
        logq = torch.cat((base_logits, other[..., None]), -1).log_softmax(-1)
        soft_mask = active
    soft = -(target * logq).sum(-1).masked_fill(~soft_mask, 0).sum()
    if calibration_tv:
        if other is None or not 0.<calibration_tv<=1.:
            raise ValueError('Calibration TV requires a calibrated 17-way objective')
        q = logq.exp()
        p = target / target.sum(-1,keepdim=True).clamp_min(1e-12)
        tv = .5 * (p-q).abs().sum(-1)
        soft = soft + calibration_tv * tv.masked_fill(~active,0).sum()
    match = candidates == saved[..., None]
    hard_mask = active & match.any(-1)
    hard_logq = logq if rank_includes_other else conditional_logq
    hard = -hard_logq.gather(-1, match.long().argmax(-1, keepdim=True)).squeeze(-1)
    hard = hard.masked_fill(~hard_mask, 0).sum()
    marginal_loss = residual.new_zeros(())
    if marginal is not None:
        marginal_loss = -(conditional * marginal.float().log_softmax(-1)).sum(-1)
        marginal_loss = marginal_loss.masked_fill(~support, 0).sum()
    regularizer = residual.float().square().mean(-1).masked_fill(~active, 0).sum()
    if pure_soft:
        hard = hard.detach() * 0
    terms=dict(soft=soft, hard=hard, marginal=marginal_loss, residual_l2=regularizer,
               soft_count=soft_mask.sum(), hard_count=hard_mask.sum(),
               marginal_count=support.sum(), active_count=active.sum())
    if teacher_tail:
        # Temperature two loosens the relative ranking without changing Top16+OTHER mass.
        top=labels.argmax(-1,keepdim=True)
        tail=labels.isfinite().scatter(-1,top,False)
        meaningful=(tail.sum(-1)>1)&active
        target=(labels/2).masked_fill(~tail,-1e9).softmax(-1)
        logq=(base_logits/2).masked_fill(~tail,-1e9).log_softmax(-1)
        terms['tail']=4*(-(target*logq).sum(-1)).masked_fill(~meaningful,0).sum()
    return terms
