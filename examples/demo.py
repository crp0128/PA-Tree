"""Runnable CPU example. Replace synthetic_block with your own model adapters."""
import numpy as np
from pa_tree import features, teacher_bins, train, forward, propose, teacher_grid, score, fit_parent

VOCAB = 64
rng = np.random.default_rng(101)


def synthetic_block():
    teacher = rng.normal(size=(7,VOCAB))*2
    draft = teacher+rng.normal(size=teacher.shape)*.6
    ids = np.argsort(-draft,axis=1)[:,:16]
    logits = np.take_along_axis(draft,ids,axis=1)
    prob = np.exp(teacher)
    prob /= prob.sum(1, keepdims=True)
    # Portable alternative to a pretrained OTHER head: omitted draft probability.
    other = 1-np.exp(logits).sum(1)/np.exp(draft).sum(1)
    return ids, logits, other, prob


def records(n):
    for anchor in range(n):
        ids, logits, other, prob = synthetic_block()
        prefix, ranks = [], []
        history = rng.integers(0,VOCAB,96).tolist()
        reach = 1.
        for d in range(7):
            row = features(ids[d],logits[d],history,prefix,ranks,VOCAB,other[d],1.)
            label = teacher_bins(ids[d],prob[d])
            u = rng.random()
            token = np.searchsorted(prob[d].cumsum(),u,side='right')
            rank = list(ids[d]).index(token) if token in ids[d] else 16
            yield row,label,anchor,reach,d,min(ranks[-1],2) if d else 0,u,rank
            if rank==16:
                break
            prefix.append(token)
            ranks.append(rank)
            reach *= prob[d,token]


def predict(model, rows):
    return forward(model, [np.stack(x) for x in list(zip(*rows))[:3]])[0]


def main():
    rows,y,anchors,reach,*_ = zip(*records(64))
    model = train([r[:3] for r in rows],y,anchors,reach,epochs=3,batch=64)
    rows,y,_,reach,*_ = zip(*records(24))
    grid = teacher_grid(predict(model,rows),np.stack(y),np.asarray(reach))
    rows,_,_,_,depth,state,u,rank = zip(*records(24))
    panel = []
    for i,dist in enumerate(predict(model,rows)):
        ranked = np.empty(16)
        ranked[rows[i][3]] = score(dist,depth[i],u[i],grid)
        panel.append((depth[i],state[i],ranked,rank[i]))
    parent = fit_parent(panel)
    ids,logits,other,_ = synthetic_block()
    paths = propose(model,ids,logits,[],rng.random(7),VOCAB,other,grid=grid,parent=parent)
    nodes = {p[:i+1] for p in paths for i in range(len(p))}
    assert len(nodes)==7 and 1<=len(paths)<=3
    print("Parameters:",sum(w.size for w in model.values()))
    print("Unique nodes:",len(nodes),"Leaf paths:",paths)


if __name__ == '__main__':
    main()
