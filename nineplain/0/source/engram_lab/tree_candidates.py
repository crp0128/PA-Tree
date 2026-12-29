from functools import lru_cache
"""Budgeted prefix trees from per-step candidate probabilities."""

from dataclasses import dataclass
from itertools import combinations

import torch


def ranked_prefix_tree(probabilities, candidates, stop, budget, *, with_mass=False):
    """Return prefix depths and base-width rank codes, ordered by joint mass.

    Keeping the best `budget` paths at each depth is sufficient. Every child
    has no more mass than its parent, and parents win ties across depths.
    """
    if len(probabilities) != len(candidates):
        raise ValueError('Expected one probability matrix per candidate row')

    def score(step,codes):
        conditional=probabilities[step]
        return conditional.index_select(0,codes%len(conditional))

    return rank_prefix_frontier(candidates,stop,budget,score,with_mass=with_mass)


def rank_prefix_frontier(candidates,stop,budget,score,*,with_mass=False):
    """Score the parents still eligible for the ranked tree at each depth."""
    horizon,width=candidates.shape
    if not 1 <= horizon <= 7 or not 1 <= budget <= 32:
        raise ValueError('Expected one through seven candidate rows and a fixed tree budget')
    device = candidates.device
    codes = torch.zeros(1, dtype=torch.long, device=device)
    logprob = torch.zeros(1, dtype=torch.float32, device=device)
    ranks = torch.arange(width, device=device)
    terminal = torch.zeros(1, dtype=torch.bool, device=device)
    ends = (candidates[..., None]==stop).any(-1)
    all_codes, all_logprobs, all_depths = [], [], []
    for depth in range(1,horizon+1):
        next_logprob = logprob[:, None] + score(depth-1,codes).float().log()
        next_logprob = next_logprob.masked_fill(terminal[:, None], -torch.inf).flatten()
        next_codes = (codes[:, None]*width+ranks).flatten()
        if width**(depth-1)<=2**24:
            # Parent codes are exact in FP32, including at the last Top16 step.
            parent_order=codes.float().argsort(stable=True)
            code_order=(parent_order[:,None]*width+ranks).flatten()
        else:
            code_order=next_codes.argsort(stable=True)
        order = code_order[next_logprob[code_order].argsort(descending=True,stable=True)[:budget]]
        codes,logprob = next_codes[order],next_logprob[order]
        terminal = ends[depth-1].index_select(0,codes % width) | ~logprob.isfinite()
        all_codes.append(codes)
        all_logprobs.append(logprob)
        all_depths.append(torch.full_like(codes,depth))
    mass = torch.cat(all_logprobs)
    ranked = mass.argsort(descending=True,stable=True)[:budget]
    depths = torch.cat(all_depths)[ranked]
    depths = depths.masked_fill(~mass[ranked].isfinite(),0)
    nodes=torch.stack((depths,torch.cat(all_codes)[ranked]),dim=-1)
    return (nodes,mass[ranked].exp()) if with_mass else nodes


def covered_prefix(tree, candidates, continuation):
    selected = {tuple(node) for node in tree}
    code = 0
    for depth,(row,token) in enumerate(zip(candidates,continuation),1):
        if token not in row:
            return depth-1
        code = code*len(row)+row.index(token)
        if (depth,code) not in selected:
            return depth-1
    return min(len(candidates),len(continuation))


def packed_tree_leaves(tree, candidates, limit, *, masses=None):
    """Decode a ranked prefix-closed lattice while bounding its leaf batch."""
    if not candidates or not 1<=limit<=8:
        raise ValueError('Expected candidate rows and one through eight physical leaves')
    width=len(candidates[0])
    if width<1 or any(len(row)!=width for row in candidates):
        raise ValueError('Candidate rows must share a nonempty rank axis')
    prefixes={(0,0):()}
    expectation={(0,0):0.}
    if masses is not None and len(masses)!=len(tree):
        raise ValueError('Expected joint prefix mass per ranked node')
    leaves={}
    for index,(depth,code) in enumerate(tree):
        if depth==0:continue
        if not 1<=depth<=len(candidates) or not 0<=code<width**depth:
            raise ValueError('Tree contains an invalid lattice address')
        parent=(depth-1,code//width)
        if parent not in prefixes or (parent not in leaves and len(leaves)==limit):
            continue
        key=(depth,code)
        if key in prefixes:raise ValueError('Duplicate tree node')
        tokens=prefixes[parent]+(candidates[depth-1][code%width],)
        prefixes[key]=tokens
        if masses is not None:expectation[key]=expectation[parent]+masses[index]
        leaves.pop(parent,None)
        leaves[key]=tokens
    if not leaves:raise ValueError('Ranked tree did not contain a reachable candidate')
    if masses is not None:return [leaves[key] for key in sorted(leaves,key=expectation.get,reverse=True)]
    return list(leaves.values())


def first_leaf_retry_mass(paths,nodes,masses,candidates):
    """Sum the disjoint prefix probabilities that leave the first path."""
    first=paths[0]
    branches=set()
    for path in paths[1:]:
        offset=next((i for i,(a,b) in enumerate(zip(first,path)) if a!=b),min(len(first),len(path)))
        if offset<len(path):
            branches.add(path[:offset+1])
    width=len(candidates[0])
    probabilities=dict(zip(map(tuple,nodes),masses,strict=True))
    retry=0.
    for path in branches:
        code=0
        for step,token in enumerate(path):
            code=code*width+candidates[step].index(token)
        retry+=probabilities[len(path),code]
    return retry


def select_covering_leaves(paths,nodes,masses,candidates,limit,*,minimum_relative_gain=0.):
    """Maximize the joint mass of distinct prefixes retained by a leaf cap."""
    if not 1<=limit<=8 or not paths:
        raise ValueError('Expected a nonempty tree and one through eight leaves')
    if len(paths)<=limit and not minimum_relative_gain:
        return paths
    width=len(candidates[0])
    scores=dict(zip(map(tuple,nodes),masses,strict=True))
    prefixes=[]
    for path in paths:
        code=0
        entries=set()
        for offset,token in enumerate(path):
            code=code*width+candidates[offset].index(token)
            entries.add((offset+1,code))
        prefixes.append(entries)
    def coverage(indices):
        unique=set().union(*(prefixes[index] for index in indices))
        return sum(scores[node] for node in sorted(unique))
    selected=max(combinations(range(len(paths)),min(limit,len(paths))),key=coverage)
    if minimum_relative_gain and len(selected)>1:
        single=max(range(len(paths)),key=lambda index:coverage((index,)))
        if 1.+coverage(selected)<(1.+coverage((single,)))*(1.+minimum_relative_gain):
            return [paths[single]]
    return [paths[index] for index in selected]


def verified_tree_choice(paths, verdicts):
    """Choose the longest verified prefix and check agreement at shared states."""
    if not paths or len(paths)!=len(verdicts):
        raise ValueError('Expected one verifier result per leaf')
    edits={}
    best=None
    for row,(path,verdict) in enumerate(zip(paths,verdicts,strict=True)):
        if len(verdict)!=len(path)+1 or not path:
            raise ValueError('Expected predictions after the anchor and each proposed token')
        accepted=0
        for depth,token in enumerate(verdict):
            prefix=tuple(path[:depth])
            if edits.setdefault(prefix,token)!=token:
                raise ValueError('Shared tree prefix has inconsistent target decisions')
            if depth<len(path) and token==path[depth] and accepted==depth:
                accepted+=1
        if best is None or accepted>best[1]:
            best=(row,accepted,verdict[accepted])
    return best


@dataclass(frozen=True)
class Fixed8Tree:
    tokens: tuple
    parents: tuple
    depths: tuple
    count: int

    def lineage(self, slot):
        path=[]
        while slot>=0:
            path.append(slot)
            slot=self.parents[slot]
        return path[::-1]

    def ancestors(self):
        return _cached_tree_ancestors(self.parents, self.count)

    def _ancestors_uncached(self):
        """The tree occupies scratch KV slots distinct from its rotary positions."""
        width=len(self.tokens)
        return tuple(tuple(i in chain for i in range(width)) for chain in map(self.lineage,range(width)))

    def convolution_windows(self, cache_width, kernel_width):
        return _cached_tree_windows(self.parents, self.count, cache_width, kernel_width)

    def _convolution_windows_uncached(self, cache_width, kernel_width):
        if not 1<=kernel_width<=cache_width+1:
            raise ValueError('The convolution window must fit the cached history')
        windows=[]
        for slot in range(len(self.tokens)):
            path=self.lineage(slot)[-kernel_width:]
            history=range(cache_width-kernel_width+len(path),cache_width)
            windows.append(tuple(history)+tuple(cache_width+i for i in path))
        return tuple(windows)

    def recurrent_leaves(self):
        return _cached_tree_leaves(self.parents, self.count)

    def _recurrent_leaves_uncached(self):
        """Pack leaf chains and map each unique node to its first kernel slot."""
        parents=set(self.parents[1:self.count])
        leaves=[self.lineage(i) for i in range(self.count) if i not in parents]
        output_slots=[-1]*len(self.tokens)
        for row,path in enumerate(leaves):
            for depth,slot in enumerate(path):
                if output_slots[slot]<0:output_slots[slot]=8*row+depth
        padded=tuple(tuple(path+[0]*(8-len(path))) for path in leaves)
        return padded,tuple(output_slots)

    def follow(self, target_tokens):
        if len(target_tokens)<self.count:
            raise ValueError('Missing target predictions for tree nodes')
        children={(self.parents[i],self.tokens[i]):i for i in range(1,self.count)}
        slots=[0]
        while (slots[-1],target_tokens[slots[-1]]) in children:
            slots.append(children[slots[-1],target_tokens[slots[-1]]])
        return slots,target_tokens[slots[-1]]


@lru_cache(maxsize=4096)
def _cached_tree_ancestors(parents, count):
    tree=Fixed8Tree((0,)*len(parents), parents, (), count)
    return tree._ancestors_uncached()

@lru_cache(maxsize=4096)
def _cached_tree_windows(parents, count, cache_width, kernel_width):
    tree=Fixed8Tree((0,)*len(parents), parents, (), count)
    return tree._convolution_windows_uncached(cache_width, kernel_width)

@lru_cache(maxsize=4096)
def _cached_tree_leaves(parents, count):
    tree=Fixed8Tree((0,)*len(parents), parents, (), count)
    return tree._recurrent_leaves_uncached()

def fixed8_tree(anchor, paths, pad, width=8):
    """Pack the tree into scratch slots; each leaf still has eight logical positions."""
    tokens,parents,depths=[anchor],[-1],[0]
    prefixes={():0}
    for path in paths:
        if not 1<=len(path)<=7:
            raise ValueError('Expected a nonempty path no deeper than seven tokens')
        prefix=()
        for depth,token in enumerate(path,1):
            parent=prefixes[prefix]
            prefix=prefix+(token,)
            if prefix in prefixes:continue
            prefixes[prefix]=len(tokens)
            tokens.append(token)
            parents.append(parent)
            depths.append(depth)
    count=len(tokens)
    if width==8 and (count<2 or count>8):
        raise ValueError('Fixed8 tree requires between one and seven distinct proposals')
    if not 2<=count<=width:
        raise ValueError('Tree does not fit its scratch slots')
    return Fixed8Tree(tuple(tokens+[pad]*(width-count)),tuple(parents+[-1]*(width-count)),
                      tuple(depths+[0]*(width-count)),count)


def ragged_recurrent_fields(leaves, output_slots, lanes):
    """Pack active GDN inputs without changing the physical state slot for each token."""
    lengths = [1 + sum(node != 0 for node in leaf) for leaf in leaves]
    lengths.extend([1] * (lanes - len(leaves)))
    physical = [lane * 8 + i for lane, length in enumerate(lengths) for i in range(length)]
    offsets = {slot: i for i, slot in enumerate(physical)}
    nodes = [leaves[slot // 8][slot % 8] if slot // 8 < len(leaves) else 0 for slot in physical]
    padding = [0] * (lanes * 8 - len(physical))
    outputs = [offsets[max(slot, 0)] for slot in output_slots]
    return nodes + padding, outputs, physical + padding, lengths, physical[-1]


def fixed8_tree_attention(ancestry,anchor,positions,dtype):
    """Map tree ancestry to the same eight scratch locations used by fixed8."""
    if ancestry.shape!=(8,8) or positions.ndim!=1 or positions.numel()<8:
        raise ValueError('Expected fixed8 ancestry and a one-dimensional KV axis')
    visible=(positions[None,:]<anchor).expand(8,-1).clone()
    scratch=anchor+torch.arange(8,device=positions.device)
    visible.index_copy_(1,scratch,ancestry)
    return torch.full((1,1,*visible.shape),torch.finfo(dtype).min,device=positions.device,
                      dtype=dtype).masked_fill(visible[None,None],0)


@torch.inference_mode()
def verify_fixed8_leaves(verifier, anchor, paths, cache, *, adaptive=False):
    """Use the B1 graph and leave only the winning trial available to commit."""
    if cache is not verifier.cache or not paths or not all(1<=len(path)<=7 for path in paths):
        raise ValueError('Expected the active fixed8 cache and a nonempty set of leaves')
    # The B1 graph protects the recurrent input. Its convolution trial writes
    # in place and its KV writes are confined to the same eight uncommitted slots.
    saved=[]
    if not getattr(verifier,'preserves_conv_state',False):
        bank=getattr(cache,'conv_bank',None)
        states=cache.conv_states if bank is None else (bank,)
        saved=[(state,state.clone()) for state in states if state is not None]

    def restore():
        for state,before in saved:state.copy_(before)

    verdicts=[]
    try:
        if adaptive:
            remaining=list(paths)
            prefix=()
            while remaining:
                path=remaining.pop(0)
                verdict,hidden,trial=verifier.verify([anchor,*path],cache)
                _,accepted,bonus=verified_tree_choice([path],[verdict])
                if accepted<len(prefix):
                    raise RuntimeError('Verified tree prefix changed after rollback')
                prefix=tuple(path[:accepted])+(bonus,)
                remaining=[leaf for leaf in remaining if tuple(leaf[:len(prefix)])==prefix]
                if not remaining:return path,accepted,bonus,hidden,trial
                restore()
        for row,path in enumerate(paths):
            if row:restore()
            verdict,hidden,trial=verifier.verify([anchor,*path],cache)
            verdicts.append(verdict)
        row,accepted,bonus=verified_tree_choice(paths,verdicts)
        if row!=len(paths)-1:
            restore()
            verdict,hidden,trial=verifier.verify([anchor,*paths[row]],cache)
            if verdict!=verdicts[row]:
                raise RuntimeError('Winning branch failed exact verification after rollback')
        return paths[row],accepted,bonus,hidden,trial
    except BaseException:
        restore()
        raise
