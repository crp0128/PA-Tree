"""V2-7: parallel first-pass scheduling without changing the proposed tree."""
from itertools import combinations
from pathlib import Path
import json, sys, shutil, math, time, random

def schedule(paths, scores, lanes=3):
    if len(paths)<=lanes:
        return paths
    # The disjoint uncovered frontier is exactly the set of first missing
    # edges whose target match makes a serial replay necessary.
    chains=[tuple(p[:i+1] for i in range(len(p))) for p in paths]
    masses={():1.}
    for chain in chains:
        for d,p in enumerate(chain):
            masses[p]=masses[p[:-1]]*scores[d][p[-1]]
    def loss(group):
        seen=set().union(*(chains[i] for i in group))
        return sum(m for p,m in masses.items() if p and p not in seen and (len(p)==1 or p[:-1] in seen))
    first=min(combinations(range(len(paths)),lanes),key=loss)
    return tuple(paths[i] for i in first)+tuple(p for i,p in enumerate(paths) if i not in first)

def dispatch(paths, router, lanes):
    if len(paths)<=lanes:return paths
    rows=router.pinned['fixed'].view.tolist()
    return schedule(paths,[dict(zip(row[:16],row[16:])) for row in rows],lanes)

def test(base):
    from dataclasses import dataclass
    from functools import lru_cache
    ns=dict(dataclass=dataclass,lru_cache=lru_cache)
    src=(base/'dev01/source/engram_lab/tree_candidates.py').read_text()
    exec(src[src.index('@dataclass(frozen=True)\nclass Fixed8Tree'):src.index('def fixed8_tree_attention')],ns)
    sys.path.insert(0,str(base))
    from x_heap import best
    rng=random.Random(817)
    totals={}
    for cap in [4,7]:
        wide=changed=checks=0
        old=new=0.
        for it in range(3000):
            h=rng.randint(1,7) if it%5==0 else 7
            ids=[rng.sample(range(32),16)for _ in range(h)]
            probs=[]
            for r in ids:
                v=sorted((rng.expovariate(1.)**3 for _ in r),reverse=True)
                probs.append([x/sum(v) for x in v])
            scores=[dict(zip(r,v)) for r,v in zip(ids,probs)]
            paths,_=best(ids,probs,{0,1},h,cap,h,1.3)
            ordered=schedule(paths,scores)
            assert sorted(ordered)==sorted(paths)
            wide+=len(paths)>3
            changed+=ordered[:3]!=paths[:3]
            nodes={p[:i+1] for p in paths for i in range(len(p))}
            assert len(nodes)==h
            def miss(group):
                return sum(math.prod(scores[i][t] for i,t in enumerate(p)) for p in sorted(nodes)
                    if not any(g[:len(p)]==p for g in group) and any(g[:len(p)-1]==p[:-1] for g in group))
            a,b=miss(paths[:3]),miss(ordered[:3])
            assert b<=a+1e-12
            old+=a;new+=b
            for seq,lanes,width in [(paths,3,16),(ordered,3,16),(ordered,3,8),(paths,4,16),(paths,4,8)]:
                layout=ns['fixed8_tree'](55,seq[:lanes],0,width)
                leaves,output=layout.recurrent_leaves()
                packed,slots,physical,lengths,end=ns['ragged_recurrent_fields'](leaves,output,lanes)
                assert len(lengths)==lanes and len(packed)==len(physical)==8*lanes
                assert all(packed[slots[i]]==i for i in range(layout.count))
                for want in nodes|{()}:
                    target=want+(-1,)
                    verdict=[target[min(d,len(want))] for d in layout.depths]
                    route,bonus=layout.follow(verdict)
                    got=tuple(layout.tokens[i] for i in route[1:])
                    prefix=got+(bonus,)
                    rem=[p for p in seq[lanes:] if p[:len(prefix)]==prefix]
                    if rem:
                        assert any(p[:len(want)]==want for p in rem)
                    else: assert got==want and bonus==-1
                    checks+=1
        totals[cap]=dict(trees=3000,wide=wide,reordered=changed,checks=checks,synthetic_before=old/3000,synthetic_after=new/3000)
    print(json.dumps(totals,indent=2))

def build(base,folder,width,lanes,cap,limit):
    assert width in (8,16) and lanes in (3,4) and cap in (4,7) and 1<=limit<=256
    old=base/'dev01'
    folder.mkdir()
    for name in ('inputs.json.gz','weight.txt','runtime.txt','calibrators.pt','fits.json','cdf_dispatch.py','interval_dispatch.py','worker.py'):
        shutil.copyfile(old/name,folder/name)
    for p in old.glob('j5_*.py'):shutil.copyfile(p,folder/p.name)
    shutil.copytree(old/'source',folder/'source',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(__file__,folder/'wide.py')
    engine=folder/'source/engram_lab/engines/qwen35_tree_graph.py'
    def patch(src,a,b):
        assert src.count(a)==1,a
        return src.replace(a,b)
    s=patch(engine.read_text(),'parallel_leaves not in (2,3)','parallel_leaves not in (2,3,4)')
    s=s.replace('two or three parallel leaves','two to four parallel leaves')
    compile(s,str(engine),'exec');engine.write_text(s)
    s=(old/'coverage.py').read_text()
    s=patch(s,'from pathlib import Path','from pathlib import Path\nfrom wide import dispatch')
    s=patch(s,'trial_width=16,',f'trial_width={width},parallel_leaves={lanes},')
    s=patch(s,'leafcap=4',f'leafcap={cap}')
    s=patch(s,"'native-draftgraph', 'interval-B-fast-onepass'","'native-draftgraph', 'interval-B-fast-onepass', 'interval-B-fast-ordered-onepass'")
    s=patch(s,'accepted,bonus,hidden=tree_graph.verify_tree(seq[-1],paths,cache,parallel=use_parallel)',"""physical=dispatch(paths,interval_router,tree_graph.max_leaves) if '-ordered-' in method else paths
                accepted,bonus,hidden=tree_graph.verify_tree(seq[-1],physical,cache,parallel=use_parallel)""")
    s=patch(s,"'timing','maxdepth'","'timing','profiles','maxdepth'")
    s=patch(s,"        result['matched_output']=", """        for key in ('tree_sha256','route_sha256','accepted','rounds','leaf_count'):
            assert len({v[key] for m,v in result['arms'].items() if m.startswith('interval-')})==1,key
        result['matched_output']=""")
    compile(s,'coverage.py','exec');(folder/'coverage.py').write_text(s)
    assignment=json.loads((old/'assignment.json').read_text())
    for side,parts in assignment.items():
        for node,lanes_map in parts.items():
            assert int(node) in range(4)
            for lane,idx in list(lanes_map.items()):
                keep=[i for i in idx if i<limit]
                if keep:lanes_map[lane]=keep
                else:del lanes_map[lane]
    (folder/'assignment.json').write_text(json.dumps(assignment))
    (folder/'protocol.json').write_text(json.dumps(dict(width=width,lanes=lanes,cap=cap,limit=limit)))
    print(folder)

if __name__=='__main__':
    base=Path(__file__).resolve().parent.parent/'v2-fourleaf-20261216'
    if sys.argv[1]=='test':test(base)
    elif sys.argv[1]=='build':build(base,Path(__file__).parent/sys.argv[2],*map(int,sys.argv[3:]))

