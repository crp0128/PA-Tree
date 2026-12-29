"""Optional offline tables. Use disjoint calibration and evaluation data."""
import numpy as np


def intervals(bins):
    hi = np.cumsum(bins, axis=-1)
    return hi[..., :-1:2], hi[..., 1::2]


def teacher_grid(predicted, target, weights=None, k=64):
    """Coarse weighted hit rate on (sqrt(width), midpoint, uniform draw)."""
    lo, hi = intervals(predicted)
    a, b = intervals(target)
    weight = np.ones(len(lo)) if weights is None else np.asarray(weights)
    key = np.minimum((np.sqrt(np.maximum(hi-lo, 0))*k).astype(int), k-1)*k
    key += np.minimum(((hi+lo)*k/2).astype(int), k-1)
    counts = np.zeros(k*k)
    events = np.zeros((k*k,k+1))
    np.add.at(counts, key, weight[:,None])
    for edge, sign in [(a,1), (b,-1)]:
        pos = np.clip(edge*k,0,k)
        i = pos.astype(int)
        for j, f in [(i,1-(pos-i)), (np.minimum(i+1,k),pos-i)]:
            np.add.at(events,(key,j),sign*weight[:,None]*f)
    rate = events[:,:k].cumsum(1)/np.maximum(counts[:,None],1e-12)
    return np.where(counts[:,None]>0,rate.clip(0,1),-1).reshape(k,k,k)


def score(bins, depth, draw, grid=None):
    lo, hi = intervals(bins)
    p = hi-lo
    sigmoid = lambda x: 1/(1+np.exp(-x/.08))
    mix = (.85,.65,.65,.65,0,0,0)[depth]
    base = p + mix*(sigmoid(hi-draw)-sigmoid(lo-draw)-p)
    if grid is None or depth == 0:
        return base
    # Evaluate the coarse grid at the center of the corresponding 192-bin cell.
    k = len(grid)
    coords = np.array([np.sqrt(np.maximum(p,0)), (hi+lo)/2, np.full_like(p,draw)])
    xyz = ((np.clip(np.floor(coords*192),0,191)+.5)*k/192-.5).clip(0,k-1)
    low = xyz.astype(int)
    value = weight = 0
    for corner in np.ndindex(2,2,2):
        off = np.array(corner)[:,None]
        v = grid[tuple(np.minimum(low+off,k-1))]
        w = np.where(off,xyz-low,1-(xyz-low)).prod(0)*(v>=0)
        weight += w
        value += w*v
    return np.where(weight>.01,.5*(base+value/np.maximum(weight,.01)),base)


def parent_index(depth, parent, ranked_scores):
    rank = np.minimum(2,np.arange(16))
    return parent*72 + ((depth>=3)*3+rank)*12 + np.clip((ranked_scores*12).astype(int),0,11)


def fit_parent(records):
    """Each record: depth, previous rank class, scores in draft order, target rank (16 if missing)."""
    hits = np.zeros(288)
    expected = np.zeros(288)
    for d, state, scores, rank in records:
        idx = parent_index(d,state,np.asarray(scores))
        np.add.at(expected,idx,scores)
        np.add.at(hits,idx,np.arange(16)==rank)
    return np.clip((hits+30)/(expected+30),.55,1.65)
