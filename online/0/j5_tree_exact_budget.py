"""Rank 0%-tree prefixes and allocate a fixed number of validation nodes."""


def all_frontier_prefixes(candidates, stop, budget, score, *, with_mass=False):
    import torch

    horizon, width = candidates.shape
    device = candidates.device
    codes = torch.zeros(1, dtype=torch.long, device=device)
    logprob = torch.zeros(1, dtype=torch.float32, device=device)
    ranks = torch.arange(width, device=device)
    terminal = torch.zeros(1, dtype=torch.bool, device=device)
    ends = (candidates[..., None] == stop).any(-1)
    nodes, masses = [], []
    for depth in range(1, horizon + 1):
        probability = logprob[:, None] + score(depth - 1, codes).float().log()
        probability = probability.masked_fill(terminal[:, None], -torch.inf).flatten()
        addresses = (codes[:, None] * width + ranks).flatten()
        if width ** (depth - 1) <= 2 ** 24:
            parent_order = codes.float().argsort(stable=True)
            code_order = (parent_order[:, None] * width + ranks).flatten()
        else:
            code_order = addresses.argsort(stable=True)
        order = code_order[probability[code_order].argsort(descending=True, stable=True)[:budget]]
        codes, logprob = addresses[order], probability[order]
        finite = logprob.isfinite()
        terminal = ends[depth - 1].index_select(0, codes % width) | ~finite
        nodes.append(torch.stack((torch.full_like(codes, depth).masked_fill(~finite, 0), codes), -1))
        masses.append(logprob.exp())
    packed = torch.cat(nodes)
    return (packed, torch.cat(masses)) if with_mass else packed


def prefix_paths(nodes, masses, lattice):
    width = len(lattice[0])
    values = {}
    for (depth, code), mass in zip(nodes, masses, strict=True):
        if depth <= 0:
            continue
        tokens = [0] * depth
        for i in range(depth - 1, -1, -1):
            code, rank = divmod(code, width)
            tokens[i] = lattice[i][rank]
        values[tuple(tokens)] = mass
    return values


def choose_exact_paths(values, target, leaf_limit, required=()):
    """Maximize summed prefix mass for a fixed size and bounded leaf count."""
    children = {path: [] for path in values}
    children[()] = []
    for path in values:
        children[path[:-1]].append(path)
    for branches in children.values():
        branches.sort()
    required = prefix_set(required)
    if not required <= values.keys() or len(required) > target:
        raise ValueError("Required prefixes do not fit the fixed tree")

    def choices(path):
        states = {(0, 0): (0.0, ())}
        for child in children[path]:
            partial = choices(child)
            if child not in required:
                partial[(0, 0)] = (0.0, ())
            merged = {}
            for counts, first in states.items():
                for other, second in partial.items():
                    nodes, leaves = counts[0] + other[0], counts[1] + other[1]
                    if nodes + bool(path) > target or leaves > leaf_limit:
                        continue
                    count = nodes, leaves
                    score = first[0] + second[0]
                    current = merged.get(count)
                    if current is None or score > current[0]:
                        merged[count] = score, first[1] + second[1]
            states = merged
        if not path:
            return states
        return {(n + 1, l or 1): (score + values[path], paths or (path,))
                for (n, l), (score, paths) in states.items()}

    states = choices(())
    exact = [value for (count, _), value in states.items() if count == target]
    if exact:
        return max(exact)[1]
    largest = max(count for count, _ in states)
    return max(value for (count, _), value in states.items() if count == largest)[1]


def prefix_set(paths):
    return {path[:step] for path in paths for step in range(1, len(path) + 1)}


def fixed_paths(nodes, masses, lattice, target, leaves, stop, protected=()):
    values = prefix_paths(nodes, masses, lattice)
    for prefix in prefix_set(protected):
        values.setdefault(prefix, 0.0)
    paths = choose_exact_paths(values, target, leaves, protected)
    if len(prefix_set(paths)) == target:
        return paths, False
    live_first = [token for token in lattice[0] if token not in stop]
    if len(live_first) < leaves:
        raise ValueError("Cannot create enough independent nonterminal branches")
    tail = [next(token for token in row if token not in stop) for row in lattice[1:]]
    for token in live_first[:leaves]:
        path = (token, *tail)
        for step in range(1, len(path) + 1):
            values.setdefault(path[:step], 0.0)
    paths = choose_exact_paths(values, target, leaves, protected)
    if len(prefix_set(paths)) != target:
        raise ValueError("Fixed-size verification tree is infeasible")
    return paths, True


def draft_main_path(lattice, stop):
    """Preserve the backbone's first-ranked chain through its first stop token."""
    tokens = []
    for row in lattice:
        tokens.append(row[0])
        if row[0] in stop:
            break
    return tuple(tokens)
