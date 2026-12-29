"""Collect candidate ranking effects under matched per-position λ profiles."""

from collections import Counter
from copy import copy


PROFILES = {
    "engram-tree9-fixed": (0., 1., .9, .8, .7, .7, .7),
    "engram-uniform-tree9-fixed": (0., .8, .8, .8, .8, .8, .8),
    "engram-front-tree9-fixed": (0., 1.1, 1., .85, .7, .6, .55),
    "engram-back-tree9-fixed": (0., .55, .6, .7, .85, 1., 1.1),
}


def get_selectors(reference):
    from engram_lab.phase1_graph import FrontierTreeGraphSelector

    variants = {}
    for name, profile in PROFILES.items():
        if name == "engram-tree9-fixed":
            continue
        selector = copy(reference)
        selector.lambdas = reference.lambdas.new_tensor(profile)
        variants[name] = FrontierTreeGraphSelector(selector, budget=16, return_mass=True, precompute_bigrams=True)
    return variants


def calibration_selectors(reference, config):
    from engram_lab.phase1_graph import FrontierTreeGraphSelector

    scale = reference.lambdas.new_tensor(config["calibrated_lambda"])
    offsets = reference.lambdas.new_tensor(config["other_logit_bias"])
    output = {}
    for name, with_offsets in (("engram-fit-lambda-tree7-native-count", False),
                               ("engram-fit-both-tree7-native-count", True)):
        changed = copy(reference)
        changed.lambdas = scale
        if with_offsets:
            changed._other = lambda base,step,residual: reference._other(base,step,residual)+offsets[step]
        output[name] = FrontierTreeGraphSelector(changed, budget=16,return_mass=True,precompute_bigrams=True)
    return output


def audit_positions(records, prompt, response, selector, temperature):
    """Rank the same recorded candidate row using the actual verified history."""
    import numpy as np
    import torch
    from engram_lab.universal_teacher import normalized_base

    if not records:
        return {}
    device = selector.device
    offsets = [entry[0] for entry in records]
    raw_c = torch.as_tensor([
        lattice + [lattice[-1]]*(7-len(lattice)) for _,lattice,_ in records
    ], dtype=torch.long, device=device)
    raw_u = torch.as_tensor([
        unary + [unary[-1]]*(7-len(unary)) for _,_,unary in records
    ], dtype=torch.float32, device=device)
    prefixes = torch.as_tensor([
        selector.prefix_values(prompt + response[:offset]) for offset in offsets
    ], dtype=torch.long, device=device)
    reference = torch.as_tensor([
        [response[offset + j] if offset + j < len(response) else -1 for j in range(7)] for offset in offsets
    ], dtype=torch.long, device=device)
    valid = np.asarray([[j < len(lattice) and offset+j < len(response) for j in range(7)]
                        for offset,lattice,_ in records], dtype=bool)
    query = selector.head.prepare_queries(prefixes)
    history = prefixes[:, -4:]
    residual = []
    for j in range(7):
        position = selector.depth[j:j+1].expand(len(records))
        residual.append(selector.head.score_rows(
            history, raw_c[:,j], query[:,j], position, selector.orders, selector.memory_norm))
        history = torch.cat((history[:,1:], reference[:,j:j+1]), dim=1)
    r = torch.stack(residual, dim=1).float()
    unary = normalized_base(raw_u, temperature)
    match = raw_c == reference.unsqueeze(-1)
    target_rank = match.long().argmax(-1)
    in_pool = match.any(-1).cpu().numpy()
    base_rank = unary.argmax(-1)
    correct_base = (base_rank == target_rank).cpu().numpy() & in_pool
    target_score = unary.gather(-1, target_rank.unsqueeze(-1)).squeeze(-1)
    top = unary.topk(2, dim=-1).values
    margin = torch.where(base_rank == target_rank, top[...,0]-top[...,1], top[...,0]-target_score).cpu().numpy()
    total = Counter()
    for name, profile in PROFILES.items():
        scores = unary + r * unary.new_tensor(profile).view(1,-1,1)
        correct = (scores.argmax(-1) == target_rank).cpu().numpy() & in_pool
        for j in range(7):
            eligible = valid[:,j]
            target_in = eligible & in_pool[:,j]
            good = correct_base[:,j]
            adjusted = correct[:,j]
            if name == "engram-tree9-fixed":
                total[f"{j+1}:total"] += int(eligible.sum())
                total[f"{j+1}:in_pool"] += int(target_in.sum())
                total[f"{j+1}:base_correct"] += int((target_in & good).sum())
            for bucket, hi, lo in (("0-.25", .25, 0.), (".25-.75", .75, .25),
                                   (".75-1.5", 1.5, .75), ("1.5+", np.inf, 1.5)):
                mask = target_in & (margin[:,j] >= lo) & (margin[:,j] < hi)
                prefix = f"{j+1}:{name}:{bucket}"
                total[f"{prefix}:base_good"] += int((mask & good).sum())
                total[f"{prefix}:base_bad"] += int((mask & ~good).sum())
                total[f"{prefix}:fix"] += int((mask & ~good & adjusted).sum())
                total[f"{prefix}:break"] += int((mask & good & ~adjusted).sum())
    return dict(total)
