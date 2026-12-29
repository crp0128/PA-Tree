"""Diagnose tree coverage at fixed verified anchors, without changing the rollout."""

from collections import Counter


PROFILES = {
    "back": (0., .55, .60, .70, .85, 1., 1.10),
    "stronger": (0., .425, .50, .65, .875, 1.10, 1.25),
    "late": (0., .05, .15, .45, .85, 1.40, 1.90),
}
SOFT_MAIN_WEIGHTS = {"stronger-main-25": .25, "stronger-main-50": .50}


def prepare(reference):
    from copy import copy
    from engram_lab.phase1_graph import FrontierTreeGraphSelector

    selectors = {}
    for name, values in PROFILES.items():
        changed = copy(reference)
        changed.lambdas = reference.lambdas.new_tensor(values)
        selectors[name] = FrontierTreeGraphSelector(changed, budget=16, return_mass=True, precompute_bigrams=True)
    return selectors


def soft_main_values(base, adjusted, main, weight):
    """Mix in draft mass only on prefixes that follow all draft top-1 tokens."""
    values = adjusted.copy()
    for depth in range(1, len(main) + 1):
        path = main[:depth]
        draft = base.get(path, 0.)
        engram = adjusted.get(path, 0.)
        if draft > engram:
            values[path] = engram + weight * (draft - engram)
    return values


def build_record(sequence, stop, lattice, unary, candidates, paths, pool, selectors, leaf_limit, soft_main=False):
    import j5_tree_exact_budget as exact

    counts = {7: len(exact.prefix_set(paths)), 15: min(15, leaf_limit * len(lattice))}
    trees = {7: {"base": paths}, 15: {"base": exact.fixed_paths(*pool, lattice, counts[15], leaf_limit, stop)[0]}}
    for label, selector in selectors.items():
        packed, mass = selector.choose(candidates, unary, sequence)
        nodes = packed[:-candidates.numel()].reshape(-1, 2).cpu().tolist()
        masses = mass.cpu().tolist()
        for budget, count in counts.items():
            trees[budget][label] = exact.fixed_paths(nodes, masses, lattice, count, leaf_limit, stop)[0]
        if soft_main and label == "stronger":
            base = exact.prefix_paths(*pool, lattice)
            adjusted = exact.prefix_paths(nodes, masses, lattice)
            main = exact.draft_main_path(lattice, stop)
            for name, weight in SOFT_MAIN_WEIGHTS.items():
                values = soft_main_values(base, adjusted, main, weight)
                for budget, count in counts.items():
                    selected = exact.choose_exact_paths(values, count, leaf_limit)
                    trees[budget][name] = selected if len(exact.prefix_set(selected)) == count else trees[budget][label]
    for budget, variants in trees.items():
        if any(len(exact.prefix_set(path)) != counts[budget] for path in variants.values()):
            raise ValueError("Expected identical verified node budgets at each anchor")
    return dict(prefix=selectors["back"].selector.prefix_values(sequence), candidates=lattice,
                unary=unary.float().cpu().tolist(), trees=trees)


def _tree_counts(anchors, response, totals):
    from j5_tree_exact_budget import prefix_set
    from j5_tree_anchor_audit import coverage

    for record in anchors:
        candidates = record["candidates"]
        reference = tuple(response[record["offset"]:record["offset"] + len(candidates)])
        trees = {budget: {label: prefix_set(leaves) for label, leaves in variants.items()}
                 for budget, variants in record["trees"].items()}
        if coverage(trees[7]["base"], reference) != record["accepted"]:
            raise ValueError("Baseline tree disagrees with verified accepted prefix")
        for budget, variants in trees.items():
            before = coverage(variants["base"], reference)
            totals[f"nodes:{budget}"] += len(variants["base"])
            for label, selected in variants.items():
                gain = coverage(selected, reference) - before
                totals[f"delta:{budget}:{label}:{gain}"] += 1
        path = ()
        in_pool = True
        on_main = True
        for depth, (row, token) in enumerate(zip(candidates, reference), 1):
            context = "main" if on_main else "fork" if in_pool else "unreachable"
            right = f"context:{depth}:{context}"
            totals[f"{right}:anchors"] += 1
            in_pool = in_pool and token in row
            on_main = on_main and token == row[0]
            totals[f"{right}:pool"] += int(token in row)
            totals[f"{right}:prefix_pool"] += int(in_pool)
            totals[f"{right}:top1"] += int(token == row[0])
            path += (token,)
            edge = "main" if on_main else "departure" if context == "main" and in_pool else "fork" if in_pool else "unreachable"
            for budget, variants in trees.items():
                base = path in variants["base"]
                for label, selected in variants.items():
                    covered = path in selected
                    outcome = "both" if base and covered else "fix" if covered else "break" if base else "neither"
                    totals[f"tree:{budget}:{label}:{depth}:{context}:{outcome}"] += 1
                    totals[f"edge:{budget}:{label}:{depth}:{edge}:{outcome}"] += 1


def _ranking_counts(anchors, response, selector, temperature, totals):
    import torch
    from engram_lab.universal_teacher import normalized_base

    def pad(value):
        return value + [value[-1]] * (7 - len(value))

    for offset in range(0, len(anchors), 128):
        records = anchors[offset:offset + 128]
        device = selector.device
        prefix = torch.tensor([r["prefix"] for r in records], dtype=torch.long, device=device)
        candidates = torch.tensor([pad(r["candidates"]) for r in records], dtype=torch.long, device=device)
        base = normalized_base(torch.tensor([pad(r["unary"]) for r in records], device=device), temperature)
        refs = [response[r["offset"]:r["offset"]+len(r["candidates"])] for r in records]
        reference = torch.tensor([r + [0]*(7-len(r)) for r in refs], dtype=torch.long, device=device)
        query = selector.head.prepare_queries(prefix)
        history = prefix[:, -4:]
        contexts = ["main"] * len(records)
        for step in range(7):
            choices = candidates[:, step]
            logits = base[:, step]
            depth = selector.depth[step:step+1]
            residual = selector.head.score_rows(history, choices, query[:, step], depth.expand(len(records)),
                                                selector.orders, selector.memory_norm).float()
            target = reference[:, step:step+1]
            base_correct = choices.gather(1, logits.argmax(-1, keepdim=True)).eq(target)
            present = choices.eq(target).any(-1, keepdims=True)
            comparisons = [base_correct, present]
            for profile in PROFILES.values():
                adjusted = logits + profile[step] * residual
                comparisons.append(choices.gather(1, adjusted.argmax(-1, keepdim=True)).eq(target))
            status = torch.cat(comparisons, dim=1).cpu().tolist()
            for i, (base_good, in_row, *variants) in enumerate(status):
                context = contexts[i]
                if step >= len(refs[i]) or context == "unreachable":
                    continue
                if in_row:
                    for label, good in zip(PROFILES, variants):
                        outcome = "both" if base_good and good else "fix" if good else "break" if base_good else "neither"
                        totals[f"rank:{label}:{step+1}:{context}:{outcome}"] += 1
                if not in_row:
                    contexts[i] = "unreachable"
                elif records[i]["candidates"][step][0] != refs[i][step]:
                    contexts[i] = "fork"
            history = torch.cat((history[:, 1:], target), dim=1)


def summarize(anchors, response, selector, temperature):
    totals = Counter(anchors=len(anchors))
    _tree_counts(anchors, response, totals)
    _ranking_counts(anchors, response, selector, temperature, totals)
    return dict(totals)
