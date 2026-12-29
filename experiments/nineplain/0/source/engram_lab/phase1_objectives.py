"""Real-draft F0, 16+OTHER calibration and saved-token seven-step rewards."""
import torch
from torch.nn import functional as F


def candidate_topk(config):
    width=config.get('candidate_topk',16)
    if type(width) is not int or width not in (8,16):
        raise ValueError('candidate_topk must be 8 or 16')
    return width


def candidate_view(data,width):
    """Restrict the same saved draft ranking; move removed teacher mass to OTHER."""
    if width==16:return data
    if width!=8 or data['c'].shape[-1]!=16 or any(data[k].shape!=data['c'].shape for k in ('u','lp')):
        raise ValueError('Expected aligned saved Top16 rows and width8/16')
    mass=teacher17(data['lp'],data['mass'])[...,:8].sum(-1)
    return dict(data,c=data['c'][...,:8],u=data['u'][...,:8],lp=data['lp'][...,:8],mass=mass)


def teacher17(logprobs, mass):
    conditional = logprobs.detach().float().softmax(-1)
    mass = mass.detach().float().clamp(0,1)
    return torch.cat((conditional*mass[..., None], (1-mass)[..., None]), -1)


def f0_terms(logits, candidates, teacher_lp, mass, saved, lengths, other=None, soft_valid=None):
    active = torch.arange(7, device=lengths.device)[None] < lengths[:, None]
    soft_mask = active if other is not None else active & (mass > 1e-6)
    if soft_valid is not None:
        if other is not None or soft_valid.dtype!=torch.bool or soft_valid.shape!=active.shape:
            raise ValueError('Conditional soft support must be an aligned boolean mask')
        soft_mask=active & soft_valid
    match = candidates == saved[..., None]
    hard_mask = active & match.any(-1)
    logq = logits.float().log_softmax(-1)
    if other is None:
        target = teacher_lp.detach().float().softmax(-1)
        soft = -(target*logq).sum(-1)
    else:
        calibrated = torch.cat((logits.float(), other.float()[..., None]), -1).log_softmax(-1)
        soft = -(teacher17(teacher_lp,mass)*calibrated).sum(-1)
    hard = -logq.gather(-1,match.long().argmax(-1)[..., None]).squeeze(-1)
    return dict(soft=(soft*soft_mask).sum(), hard=(hard*hard_mask).sum(),
                soft_count=soft_mask.sum(), hard_count=hard_mask.sum())


def f0_loss(terms, global_counts, world=1):
    return world*(.8*terms['soft']/global_counts[0].clamp_min(1)+.2*terms['hard']/global_counts[1].clamp_min(1))


def prefix7_terms(logits, candidates, teacher_lp, saved, lengths):
    active=torch.arange(7,device=lengths.device)[None]<lengths[:,None]
    logq=logits.float().log_softmax(-1)
    soft=-(teacher_lp.detach().float().softmax(-1)*logq).sum(-1)
    matches=candidates==saved[...,None]
    supported=active & matches.any(-1)
    gold_logp=logq.gather(-1,matches.long().argmax(-1)[...,None]).squeeze(-1)
    suffix=logits.sum()*0.
    # Shared original block query/history; each suffix restarts its own support mask.
    for start in range(7):
        reachable=supported[:,start:].long().cumprod(-1).bool()
        p=gold_logp[:,start:].masked_fill(~reachable,0).cumsum(-1).exp()
        value=p.masked_fill(~reachable,0).sum()
        if start==0:reward=value
        else:suffix=suffix+value
    return dict(soft=(soft*active).sum(),reward=reward,suffix=suffix,
                positions=active.sum(),blocks=(lengths>0).sum(),starts=(lengths-1).clamp_min(0).sum())


def prefix7_loss(terms, global_counts, world=1):
    return world*(.2*terms['soft']/global_counts[0].clamp_min(1)
                  -terms['reward']/(7*global_counts[1].clamp_min(1))
                  -terms['suffix']/(7*global_counts[2].clamp_min(1)))
