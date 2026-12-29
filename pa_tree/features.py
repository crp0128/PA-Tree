"""One training row corresponds to one parent and one ranked shortlist."""
import numpy as np


def teacher_bins(ids, probability):
    """Compress normalized target probabilities in vocabulary ID order."""
    p = np.asarray(probability, dtype=np.float64)
    ids = np.sort(np.asarray(ids))
    if p.ndim != 1 or (p < 0).any() or not np.isclose(p.sum(), 1):
        raise ValueError("expected a normalized target distribution")
    if ids.shape != (16,) or ids[0] < 0 or ids[-1] >= len(p) or min(np.diff(ids)) <= 0:
        raise ValueError("expected 16 unique vocabulary IDs")
    cdf = np.r_[0., p.cumsum()]
    return np.diff(np.r_[0., cdf[np.column_stack((ids, ids+1)).ravel()], cdf[-1]])


def features(ids, logits, history, prefix, ranks, vocab, other, temperature, stops=()):
    """Return token inputs (in ID order), gap inputs, log priors and rank permutation."""
    ids = np.asarray(ids, dtype=int)
    x = np.asarray(logits, dtype=float)
    if ids.shape != (16,) or len(set(ids)) < 16 or min(ids) < 0 or max(ids) >= vocab:
        raise ValueError("invalid Top-16 IDs")
    if x.shape != (16,) or not np.isfinite(x).all() or np.any(np.diff(x) > 0):
        raise ValueError("supply 16 finite draft logits in descending order")
    if not 0 < other < 1 or temperature <= 0 or len(prefix) != len(ranks) or len(ranks) > 6:
        raise ValueError("invalid omitted mass, temperature or parent path")
    x = (x - x.max()) / temperature
    lp = x - np.log(np.exp(x).sum())
    p = np.exp(lp)
    h = list(history[-96:])
    past = h + list(prefix)
    d = len(prefix)
    rho = sum(ranks) / (16 * max(d, 1))
    r = np.arange(16)
    tok = np.zeros((16, 29))
    tok[:, :12] = np.stack(np.broadcast_arrays(
        1, d/6, r/15, 1/(1+r), lp/8, p, p[0], (lp[0]-lp)/8,
        rho, rho*p, p*d/6, d*r/90), axis=1)
    for k in range(4):
        if len(past) < k:
            continue
        hits = [h[j] for j in range(k, len(h)) if not k or h[j-k:j] == past[-k:]]
        tok[:, 12 if not k else 14+k] = np.log1p([hits.count(i) for i in ids])
    tok[:, 13] = ids == (past[-1] if past else -1)
    tok[:, 14] = np.isin(ids, list(prefix))
    tok[:, 23] = np.isin(ids, list(stops))
    tok[:, 24] = len(h)/96
    order = ids.argsort()
    y = ids[order]
    v = p[order]*(1-other)
    a, b = np.r_[0, y], np.r_[y, 250000]
    valid = np.diff(np.r_[-1, y, vocab]) > 1
    gap = np.zeros((17, 16))
    gap[:, :10] = np.stack(np.broadcast_arrays(
        np.log1p(a)/13, np.log1p(b)/13, np.log1p(np.maximum(b-a-1, 0))/13,
        a/250000, b/250000, np.arange(17)/16, other, d/6, np.r_[0,v], np.r_[v,0]), axis=1)
    prior = np.full(33, -np.inf)
    prior[1::2] = np.log(np.maximum(v, 1e-8))
    if valid.any():
        prior[::2][valid] = np.log(max(other, 1e-8)/valid.sum())
    return tok[order], gap, prior, order
