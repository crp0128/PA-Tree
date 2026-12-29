"""Measure the coverage of alternative trees at the same verified draft anchors."""

from collections import Counter
from copy import copy


def selected_paths(nodes, lattice, masses, leaf_cap, raw_leaf_cap):
    from engram_lab.tree_candidates import packed_tree_leaves, select_covering_leaves

    paths = packed_tree_leaves(nodes, lattice, raw_leaf_cap)
    if len(paths) > 1:
        paths = select_covering_leaves(paths, nodes, masses, lattice, leaf_cap)
    wanted = prefixes(paths)
    order = []
    width = len(lattice[0])
    for depth, code in nodes:
        path = [0] * depth
        for step in range(depth - 1, -1, -1):
            code, rank = divmod(code, width)
            path[step] = lattice[step][rank]
        key = tuple(path)
        if key in wanted:
            order.append(key)
    if len(order) != len(wanted):
        raise ValueError("Ranked tree did not contain all accepted prefixes")
    return paths, order


def prefixes(paths):
    return {path[:depth] for path in paths for depth in range(1, len(path) + 1)}


def coverage(prefix_set, reference):
    return next((i for i in range(len(reference)) if reference[:i + 1] not in prefix_set), len(reference))


def make_selectors(selector, model, budget):
    from engram_lab.phase1_graph import FrontierTreeGraphSelector

    other_only = copy(selector)
    other_only.lambdas = selector.lambdas * 0
    other_only._other = lambda base, step, residual: selector._other(base, step, residual * 0)
    residual_only = copy(selector)
    residual_only.model = copy(model)
    residual_only.model._modules = model._modules.copy()
    residual_only.model.other = None
    return {
        name: FrontierTreeGraphSelector(layer, budget=budget, return_mass=True, precompute_bigrams=True)
        for name, layer in (("other", other_only), ("residual", residual_only))
    }


def evaluate_anchor_records(records, response):
    totals = Counter()
    for offset, accepted, candidate_rows, arms in records:
        reference = tuple(response[offset:offset + len(candidate_rows)])
        if not reference:
            continue
        totals["anchors"] += 1
        totals["oracle"] += next(
            (i for i, (row, token) in enumerate(zip(candidate_rows, reference)) if token not in row),
            len(reference),
        )
        minimum = min(map(len, arms.values()))
        if not minimum:
            raise ValueError("Encountered empty tree")
        baseline = arms["base"]
        for equal in (True, False):
            key = "equal" if equal else "natural"
            baseline_set = set(baseline[:minimum] if equal else baseline)
            expected = coverage(baseline_set, reference)
            if not equal and expected != min(accepted, len(reference)):
                raise ValueError(f"Verifier accepted {accepted}; reconstructed base tree covers {expected}")
            for name, ordered in arms.items():
                measured = set(ordered[:minimum] if equal else ordered)
                if any(len(path) > 1 and path[:-1] not in measured for path in measured):
                    raise ValueError("Budget-matched tree lost its parent node")
                got = coverage(measured, reference)
                totals[f"{key}:{name}:covered"] += got
                totals[f"{key}:{name}:nodes"] += len(measured)
                totals[f"{key}:{name}:same_tree"] += measured == baseline_set
                totals[f"{key}:{name}:common_nodes"] += len(measured & baseline_set)
                for i in range(1, len(reference) + 1):
                    outcome = ("both" if expected >= i and got >= i else "improve" if got >= i else
                               "lose" if expected >= i else "neither")
                    totals[f"{key}:{name}:depth{i}:{outcome}"] += 1
    return dict(totals)
