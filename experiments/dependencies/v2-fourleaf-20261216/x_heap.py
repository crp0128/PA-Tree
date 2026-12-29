"""Sibling/child priority search for position-level scores. Parent is always selected first."""
import heapq
def best(ids,prob,stop,budget,cap,horizon,depth=1.,clip=False):
    heap=[]
    count=0
    leaves={}
    def push(path,parent,j):
        nonlocal count
        i=len(path)
        heapq.heappush(heap,(-parent*min(1. if clip else 2.,prob[i][j]*(depth if i else 1.)),count,path,parent,j))
        count+=1
    push((),1.,0)
    for n in range(budget):
        while heap:
            neg,_,path,parent,j=heapq.heappop(heap)
            key=path+(j,)
            d=len(path)
            if len(leaves)>=cap and path not in leaves:continue
            token=ids[d][j]
            if token in stop and n+1<budget and len(leaves)+(path not in leaves)==cap and all(p==path or len(p)>=horizon or ids[len(p)-1][p[-1]]in stop for p in leaves):
                if j+1<len(ids[d]):push(path,parent,j+1)
                continue
            break
        else:raise RuntimeError('unfillable budget')
        leaves.pop(path,None)
        leaves[key]=n
        if n+1==budget:break
        if j+1<len(ids[d]) and len(leaves)<cap:push(path,parent,j+1)
        if d+1<horizon and token not in stop:push(key,-neg,0)
    paths=tuple(tuple(ids[d][a] for d,a in enumerate(k))for k in sorted(leaves))
    return paths,count

if __name__=='__main__':
    import random
    random.seed(215)
    for j in range(3000):
        h=random.randrange(1,8)
        ids=[random.sample(range(32),16)for i in range(h)]
        prob=[sorted([random.random()for a in x],reverse=True)for x in ids]
        stop={0,1}
        k=random.choice((7,15))
        answers,b=best(ids,prob,stop,k,k,h)
        assert b<=2*k-1
        q=[(1.,())];take=set()
        for t in range(k):
            m,p=max(q);q.remove((m,p));take.add(p)
            if len(p)<h and (not p or p[-1]not in stop):
                q.extend((m*s,p+(tok,))for s,tok in zip(prob[len(p)],ids[len(p)]))
        take.add(max(q)[1]);take.remove(())
        assert take=={p[:a+1]for p in answers for a in range(len(p))}
        paths,_=best(ids,prob,stop,h,3,h)
        assert len(paths)<=3 and len({p[:a+1]for p in paths for a in range(len(p))})==h
    print('3000 OK')
