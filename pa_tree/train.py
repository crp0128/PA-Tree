"""NumPy reference trainer. No downloads or accelerator required."""
import numpy as np


def initialize(seed=791932):
    rng = np.random.default_rng(seed)
    params = {}
    for name, n, width in [('token', 29, 48), ('gap', 16, 24)]:
        params[name+'W'] = rng.uniform(-1/np.sqrt(n), 1/np.sqrt(n), (n, width))
        params[name+'b'] = np.zeros(width)
        params[name+'V'] = np.zeros(width)
        params[name+'c'] = np.zeros(1)
    return params


def forward(model, rows):
    tok, gap, prior = rows
    score = prior.copy()
    cache = {}
    for key, x, start in [('token', tok, 1), ('gap', gap, 0)]:
        a = x @ model[key+'W'] + model[key+'b']
        sig = 1/(1+np.exp(-np.clip(a, -60, 60)))
        h = a*sig
        y = h @ model[key+'V'] + model[key+'c']
        score[:, start::2] += 4*np.tanh(y) if start else y
        cache[key] = (x, a, sig, h, y)
    p = np.exp(score-score.max(1, keepdims=True))
    return p/p.sum(1, keepdims=True), cache


def gradient(model, rows, labels, weights):
    p, cache = forward(model, rows)
    diff = np.cumsum(p-labels, axis=1)
    loss = -(labels*np.log(p.clip(1e-300))).sum(1) + 3*(diff**2).mean(1)
    # Each bin contributes to all CDF boundaries to its right.
    ds = (6/33)*np.cumsum(diff[:, ::-1], axis=1)[:, ::-1]
    g = p-labels + p*(ds-(p*ds).sum(1, keepdims=True))
    w = weights/weights.sum()
    grad = {}
    for key, start in [('token', 1), ('gap', 0)]:
        x, a, sig, h, y = cache[key]
        dy = g[:, start::2]*w[:, None]
        if start:
            dy *= 4*(1-np.tanh(y)**2)
        grad[key+'c'] = np.array([dy.sum()])
        grad[key+'V'] = (h*dy[..., None]).sum((0, 1))
        da = dy[..., None]*model[key+'V']*sig*(1+a*(1-sig))
        grad[key+'b'] = da.sum((0, 1))
        grad[key+'W'] = x.reshape(-1,x.shape[-1]).T @ da.reshape(-1,a.shape[-1])
    return w@loss, grad


def train(samples, labels, anchors=None, reach=None, epochs=10, batch=512, lr=0.0015):
    """Fit both networks. samples are the first three outputs of features()."""
    rows = tuple(np.stack(x) for x in zip(*samples))
    labels = np.asarray(labels, dtype=float)
    n = len(labels)
    if not n or len(rows) != 3 or labels.shape != (n, 33) or rows[2].shape != labels.shape:
        raise ValueError('expected nonempty aligned rows and 33-bin labels')
    if (labels < 0).any() or not np.allclose(labels.sum(1), 1) or (labels[~np.isfinite(rows[2])] > 1e-7).any():
        raise ValueError('invalid label mass or positive mass in empty gaps')
    z = np.ones(n) if reach is None else np.sqrt(np.maximum(reach, 1e-6))
    groups = np.arange(n) if anchors is None else np.unique(anchors, return_inverse=True)[1].ravel()
    weights = z/np.bincount(groups, weights=z)[groups]
    model = initialize()
    m = {k: np.zeros_like(v) for k,v in model.items()}
    v = {k: np.zeros_like(a) for k,a in model.items()}
    rng = np.random.default_rng(1251)
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0,n,batch):
            ix = order[start:start+batch]
            _, grad = gradient(model, [x[ix] for x in rows], labels[ix], weights[ix])
            step += 1
            for k,g in grad.items():
                m[k] = .9*m[k] + .1*g
                v[k] = .999*v[k] + .001*g*g
                model[k] *= 1-lr*.01
                model[k] -= lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
    return model
