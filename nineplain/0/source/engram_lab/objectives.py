"""Seven-token objectives, preserving legacy masks and normalization."""
import torch
from torch.nn import functional as F


def prefix_reward(scores, candidates, gold, lengths, start=0):
    active = torch.arange(start, 7, device=scores.device)[None, :] < lengths[:, None]
    matches = candidates[:, start:] == gold[:, start:, None]
    reachable = (active & matches.any(-1)).long().cumprod(-1).bool()
    logp = F.log_softmax(scores.float(), -1).gather(-1, matches.long().argmax(-1)[..., None]).squeeze(-1)
    reward = logp.masked_fill(~reachable, 0).cumsum(-1).exp().masked_fill(~reachable, 0).sum()
    return reward, reachable.sum()


def dpace_weights(hard, mask, smoothing):
    # Adapted from engram_dpace_weights.py, Copyright2026 Bytedance Ltd.
    # Apache-2.0; attribution and license are retained in THIRD_PARTY_NOTICES.md.
    with torch.no_grad():
        smooth = (1 - smoothing) * hard.detach().float().neg().exp() + smoothing
        smooth = torch.where(mask, smooth, torch.ones_like(smooth))
        prefix = smooth.cumprod(-1)
        return (prefix * mask).flip([-1]).cumsum(-1).flip([-1]) * mask


def terms(views, candidates, teacher_lp, gold, lengths, objective):
    b = len(views)
    if views.shape not in ((b, 7, 8), (b, 28, 8)) or candidates.shape != (b, 7, 8) or teacher_lp.shape != candidates.shape:
        raise ValueError('Expected seven Top8 positions or28 triangular score views')
    if gold.shape != (b, 7) or lengths.shape != (b,):
        raise ValueError('Gold/lengths shape mismatch')
    score = views[:, :7]
    active = torch.arange(7, device=score.device)[None, :] < lengths[:, None]
    matches = candidates == gold[..., None]
    supported = active & matches.any(-1)
    logq = F.log_softmax(score.float(), -1)
    teacher = teacher_lp.detach().float().softmax(-1)
    soft = (-(teacher * logq).sum(-1) * active).sum()
    hard = -logq.gather(-1, matches.long().argmax(-1)[..., None]).squeeze(-1)
    name = objective['name']
    if name == 'soft_hard_dpace':
        weights = dpace_weights(hard, supported, objective.get('smoothing', .5)) if objective.get('weighting', 'dpace') == 'dpace' else supported.float()
    else:
        weights = supported.float()
    zero = score.sum() * 0.
    reward, suffix = zero, zero
    if name == 'prefix7_suffix':
        if views.shape[1] == 28:
            offset = 0
            for start in range(7):
                width = 7 - start
                value, _ = prefix_reward(views[:, offset:offset+width], candidates, gold, lengths, start)
                if start == 0:
                    reward = value
                else:
                    suffix = suffix + value
                offset += width
        else:
            reward, _ = prefix_reward(score, candidates, gold, lengths)
            # Preserve the legacy shared log-softmax graph for all suffix starts.
            gold_logp = logq.gather(-1, matches.long().argmax(-1)[..., None]).squeeze(-1)
            for start in range(1, 7):
                reachable = supported[:, start:].long().cumprod(-1).bool()
                p = gold_logp[:, start:].masked_fill(~reachable, 0).cumsum(-1).exp()
                suffix = suffix + p.masked_fill(~reachable, 0).sum()
    return {
        'soft': soft, 'hard': (hard * weights).sum(), 'reward': reward, 'suffix': suffix,
        'positions': active.sum(), 'blocks': (lengths > 0).sum(),
        'starts': (lengths - 1).clamp_min(0).sum(), 'hard_weight': weights.sum().detach(),
    }


def normalized_loss(values, denominators, objective, world=1):
    name = objective['name']
    if name == 'soft_hard_dpace':
        return (objective.get('soft_ce_weight', .8) * values['soft'] * world / denominators[0].clamp_min(1)
                + objective.get('hard_ce_weight', .2) * values['hard'] * world / denominators[3].clamp_min(1e-12))
    result = objective.get('soft_ce_weight', 1. if name == 'position_ce' else .2) * values['soft'] * world / denominators[0].clamp_min(1)
    if name == 'prefix7_suffix':
        result = (result - objective.get('prefix_weight', 1.) * values['reward'] * world / (7 * denominators[1].clamp_min(1))
                  - objective.get('suffix_weight', 1.) * values['suffix'] * world / (7 * denominators[2].clamp_min(1)))
    return result
