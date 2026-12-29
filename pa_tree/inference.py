"""Portable tree builder, with a three-leaf limit and no target calls."""
from functools import lru_cache
import numpy as np
from .features import features
from .train import forward
from .calibrate import score, parent_index


def solve(ids, top, edges, budget=7, stops=()):
    """Multiple-choice knapsack over children, indexed by node and leaf budgets."""
    if not 1 <= budget <= 7:
        raise ValueError("budget must be 1..7")
    chain = np.cumprod(edges[0,:,0]*np.array([1]+[1.3]*6))
    prior = np.cumprod(top)

    @lru_cache(None)
    def subtree(d, state):
        main = state == 3
        row = edges[0 if main else state,d]
        best = {(0,0):(0.,())}
        for r in np.argsort(-row,kind='stable'):
            token = int(ids[d,r])
            keep = main and r == 0
            w = row[r]*(1.3 if d else 1)*(chain[d-1] if main and d else 1)
            base = w + (.5*max(0,prior[d]-w) if keep else 0)
            choices = {(1,1):(base,((token,),))}
            if d+1 < budget and token not in stops:
                child = subtree(d+1,3 if keep else min(r,2))
                for (n,l),(val,paths) in child.items():
                    if n:
                        choices[n+1,l] = (base+(1 if keep else w)*val,
                                          tuple((token,)+p for p in paths))
            for (n,l),(a,paths) in list(best.items()):
                for (m,k),(b,extra) in choices.items():
                    key = n+m,l+k
                    if n+m <= budget-d and l+k <= 3 and a+b > best.get(key,(-1,()))[0]:
                        best[key] = a+b,paths+extra
        return best

    options = subtree(0,3)
    for n in range(budget,0,-1):
        valid = [v for (size,_),v in options.items() if size==n]
        if valid:
            return max(valid,key=lambda x:x[0])[1]


def propose(model, ids, logits, history, draws, vocab, other, temperature=1.,
            stops=(), budget=7, grid=None, parent=None):
    """Return leaf paths in token IDs. A verifier must preserve each path's ancestors."""
    ids, logits, draws = map(np.asarray,(ids,logits,draws))
    if ids.shape != (7,16) or logits.shape != ids.shape or draws.shape != (7,):
        raise ValueError("expected ids/logits [7,16] and draws [7]")
    if not np.all((draws>=0)&(draws<1)):
        raise ValueError("draws must be uniform values in [0,1)")
    omitted = np.broadcast_to(other,(7,))
    rows = []
    for s in range(3):
        for d in range(7):
            ranks = [0]*(d-1)+[s] if d else []
            prefix = [ids[j,r] for j,r in enumerate(ranks)]
            rows.append(features(ids[d],logits[d],history,prefix,ranks,vocab,
                                 omitted[d],temperature,stops))
    bins,_ = forward(model,[np.stack(x) for x in list(zip(*rows))[:3]])
    edges = np.empty((3,7,16))
    for i,dist in enumerate(bins):
        s,d = divmod(i,7)
        edges[s,d,rows[i][3]] = score(dist,d,draws[d],grid)
        if parent is not None and d:
            edges[s,d] *= parent[parent_index(d,s,edges[s,d])]
    top = 1/np.exp((logits-logits[:,:1])/temperature).sum(1)
    return solve(ids,top,edges,budget,stops)
