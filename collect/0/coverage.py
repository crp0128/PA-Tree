
from pathlib import Path
import numpy as np
import gzip,hashlib,json,os,statistics,sys,time
import torch,torch_npu
from engram_lab.engines import dspine as dsp
from engram_lab.engines.dflash2 import DFlash2Proposer
from engram_lab.engines.loop import OnlineLoop
from engram_lab.engines.physical_batch import PhysicalVerifier
from engram_lab.engines.qwen35 import Qwen35Verifier,snapshot
from engram_lab.engines.qwen35_graph import Fixed8GraphVerifier
from engram_lab.engines.qwen35_tree_graph import AlignedAttentionTreeVerifier
from engram_lab.phase1_graph import GraphSelector
from engram_lab.phase1_io import atomic_json,load_inference
from engram_lab.phase1_selection import Phase1Selector
from engram_lab.phase1_training import CardLease
from engram_lab.tree_candidates import packed_tree_leaves,ranked_prefix_tree,verify_fixed8_leaves
from engram_lab.universal_teacher import normalized_base

root=Path(sys.argv[1])
kind=sys.argv[2]
assert os.environ['MA_JOB_NAME']==root.parent.name
node=int(os.environ['VC_TASK_INDEX'])
lane=int(sys.argv[3])
assign=Path(sys.argv[4])
mode=sys.argv[5]
draft,verifier=2*lane,2*lane+1
plan={'budget':7}
folder=Path(__file__).parent
study=json.loads((root/'isolated-speed'/kind/'study.json').read_text())
cal=json.loads((root/f'calibration-{kind}'/'study.json').read_text())
prompts=json.loads(Path(cal['prompts']).read_text())
assert len(prompts)==64
lock=json.loads((root/'UNIVERSAL_HEAD_LOCK.json').read_text())
torch.set_num_threads(1)
torch.npu.set_device(draft)
leases=[CardLease(i,False) for i in (draft,verifier)]
leaves_count=7
def sync():
    torch.npu.synchronize(draft)
    torch.npu.synchronize(verifier)

with torch.inference_mode():
 try:
    for lease in leases:lease.pause()
    proposer=(dsp.DSpineProposer if kind=='dspine' else DFlash2Proposer)(study['draft'],study['target'],f'npu:{draft}',max_positions=int(os.environ['ENGRAM_EVAL_CONTEXT']),topk=16)
    target=Qwen35Verifier(study['target'],proposer,f'npu:{verifier}',recurrent_backend='npu_native')
    weight=Path((folder/'weight.txt').read_text().strip())
    model,meta=load_inference(str(weight),f'npu:{draft}')
    temperature=lock['temperatures'][kind]
    selector=Phase1Selector(model,lock['lambdas'],mode='dp',orders=model.head.orders,active=16,
          stop=target.stop,restriction='draft_first',first_step_margin=.5,first_residual=0.,
          base_temperature=temperature,batched=True)
    chain=GraphSelector(selector)
    def shortlist(seq,context,horizon,conditional=False):
        candidates,unary=proposer.propose(seq,context,native=False)
        c,u=candidates[:horizon],unary[:horizon]
        base=normalized_base(u,temperature)
        prefix=torch.tensor([selector.prefix_values(seq)],device=c.device,dtype=torch.long)
        if conditional and float(base[0,0]-base[0,1])>plan['gap']:
            chain_path=chain.choose_device(c,u,prefix)[0].tolist()
            stop_at=next((i+1 for i,token in enumerate(chain_path) if token in target.stop),len(chain_path))
            return [tuple(chain_path[:stop_at])]
        probs,_=selector.probabilities(c,base,prefix,model.head.prepare_queries(prefix))
        tree=ranked_prefix_tree(probs,c,selector.stop,plan['budget'])
        paths=packed_tree_leaves(tree.tolist(),c.tolist(),leaves_count)
        return paths+[paths[0]]*(leaves_count-len(paths))
    def prompt_data(row):
        prompt=list(row['prompt'])
        first,hidden,cache=target.prefill(prompt)
        return prompt,[int(first[0])],cache,proposer.context(hidden)


    linear=Fixed8GraphVerifier(target,capture_commit=True,expand_kv=True)
    tree_graph=None
    target.prepare_packed_projections(mlp=True,gdn=True)
    from engram_lab.phase1_graph import TreeGraphSelector,FrontierTreeGraphSelector
    from engram_lab.phase1_inference import prepare_vector_readout
    faster,fastmeta=load_inference(str(weight),f'npu:{draft}')
    assert meta['sha256']==fastmeta['sha256']
    prepare_vector_readout(faster)
    from engram_lab.phase1_inference import prepare_prime_lookup
    from engram_lab.backends.ascend_prime_lookup import lookup as prime_lookup
    prepare_prime_lookup(faster)
    def padded_prime(branch,history,candidates):
        if history.shape[1]<4:
            history=torch.nn.functional.pad(history,(4-history.shape[1],0))
        return prime_lookup(branch,history,candidates,block_c=16)
    for branch in faster.head.branches.values():
        branch._engram_prime_lookup=padded_prime
    proposer.candidate_sort_chunk=512
    fast_selector=Phase1Selector(faster,lock['lambdas'],mode='dp',orders=model.head.orders,active=16,
          stop=target.stop,restriction='draft_first',first_step_margin=.5,first_residual=0.,
          base_temperature=temperature,batched=True,memory_norm='native_rms')
    scoring=TreeGraphSelector(fast_selector,budget=15)
    sparse=FrontierTreeGraphSelector(fast_selector,budget=15,return_mass=True)
    def shortlist_fast(seq,context,horizon,frontier,leaf_cap,relative_gain,budget,use_engram):
        from engram_lab.tree_candidates import first_leaf_retry_mass,select_covering_leaves
        if budget==7 and method.endswith('-onepass'):
            planned=min(7,horizon)
        elif budget==7:
            native_path=proposer.propose(seq,context,native=True)[:horizon].tolist()
            planned=next((i+1 for i,token in enumerate(native_path) if token in target.stop),len(native_path))
        else:
            planned=min(15,horizon if horizon<7 else 15)
        begin_draft=time.perf_counter()
        candidates,unary=proposer.propose(seq,context,native=False)
        interval_router.phase_stats[3]+=time.perf_counter()-begin_draft
        c,u=candidates[:horizon],unary[:horizon]
        if method.startswith('interval-'):
            which=method.split('-')[1]
            if '-fast-' in method:
                t_sel=time.perf_counter()
                selected,filled=fast_select(interval_router,seq,candidates,unary,planned,leaf_cap,target.stop,which,0.5,horizon)
                interval_router.phase_stats[4]+=time.perf_counter()-t_sel
            elif '-fused-' in method and len(c)==7:
                selected,filled=interval_router.fuse(seq,c,u,planned,leaf_cap,target.stop,which)
            else:
                selected,filled=interval_router.choose(seq,c,u,planned,leaf_cap,target.stop,arm=which)
            tree_digest.update(repr((selected,filled,planned)).encode())
            return selected,1.,filled,planned,{}
        if method in ('cdf-no-engram','cdf-e4'):
            focused,filled=cdf_router.choose(seq,c,u,planned,leaf_cap,target.stop,use_engram=method=='cdf-e4')
            return focused,1.,filled,planned,{}
        if use_engram:
            selector=adapter_selectors['stronger' if method.startswith('soft-main-') else method]
            packed,mass=selector.choose(c,u,seq)
            device_nodes=packed[:-c.numel()].reshape(-1,2)
        else:
            probabilities=normalized_base(u,temperature).float().softmax(-1)
            device_nodes,mass=ranked_prefix_tree([row[None,:] for row in probabilities],c,fast_selector.stop,16,with_mass=True)
        packed=torch.cat((device_nodes.flatten().to(torch.int32),c.flatten().to(torch.int32),mass.contiguous().view(torch.int32))).cpu()
        n=device_nodes.numel()
        nodes=packed[:n].reshape(-1,2).tolist()
        lattice=packed[n:n+c.numel()].reshape(horizon,16).tolist()
        masses=packed[n+c.numel():].view(torch.float32).tolist()
        count=planned
        protected=()
        if method in ('engram-protected-tree9-fixed','engram-root-protected-tree9-fixed'):
            main=exact.draft_main_path(lattice,target.stop)
            if method=='engram-root-protected-tree9-fixed':
                main=main[:1]
            if (main[-1] not in target.stop or len(main)+(leaf_cap-1)*horizon>=count):
                protected=(main,)
        proposed,filled=exact.fixed_paths(nodes,masses,lattice,count,leaf_cap,target.stop,protected)
        if method.startswith('soft-main-') or method in ('live_fork_exact','prefix-e4'):
            weight=.25 if method=='soft-main-25' else .50
            draft=normalized_base(u,temperature).float().softmax(-1)
            base_nodes,base_masses=ranked_prefix_tree([row[None,:] for row in draft],c,fast_selector.stop,16,with_mass=True)
            raw=exact.prefix_paths(base_nodes.cpu().tolist(),base_masses.cpu().tolist(),lattice)
            changed=exact.prefix_paths(nodes,masses,lattice)
            main=exact.draft_main_path(lattice,target.stop)
            mixed=branch_audit.soft_main_values(raw,changed,main,weight)
            mixed_tree=exact.choose_exact_paths(mixed,count,leaf_cap)
            if len(exact.prefix_set(mixed_tree))==count:
                proposed,filled=mixed_tree,False
        if protected and main not in exact.prefix_set(proposed):
            raise ValueError('The draft main branch was lost')
        audit={}
        return proposed,1.,filled,planned,audit
    class SampledPath:
        def __init__(self,s):
            self.s=s
        def seed(self, seed):
            import random
            self.rng=random.Random(seed ^ 0x4A355431)
        def choose(self,candidates,unary,sequence):
            s=self.s
            prefix=torch.tensor([s.prefix_values(sequence)],device=candidates.device,dtype=torch.long)
            query=s.head.prepare_queries(prefix)
            history=prefix[:,-4:]
            base=s._base_scores(normalized_base(unary,temperature))
            tokens=[]
            for j in range(len(candidates)):
                residual=s.head.score_rows(history,candidates[j:j+1],query[:,j],s.depth[j:j+1],s.orders,s.memory_norm)[0]
                cdf=(base[j]+s.lambdas[j]*residual).float().softmax(-1).cumsum(-1)
                draw=(self.rng.getrandbits(23)+.5)/2**23
                ix=(cdf<=draw*cdf[-1]).sum().clamp(max=len(cdf)-1).reshape(1)
                token=candidates[j].gather(0,ix)
                tokens.append(token)
                history=torch.cat((history[:,1:],token.reshape(1,1)),1)
            return torch.cat(tokens),None

    stochastic=SampledPath(fast_selector)
    sampled_loop=OnlineLoop(proposer,linear,stochastic,sync,record_proposals=True)
    loop=OnlineLoop(proposer,linear,chain,sync,record_proposals=True)
    def decode(row,cap,enable_tree,trace=False,frontier=False,threshold=0.,leaf_cap=0,relative_gain=0.,budget=15,use_engram=True):
        from collections import defaultdict
        sync();began=time.perf_counter()
        graph=tree_graph if enable_tree else linear
        prompt=list(row['prompt'])
        first,taps,cache=graph.prefill(prompt)
        response=[int(first[0])]
        context=proposer.context(taps)
        if warm and not hasattr(draftgraph,'all_widths'):
            assert isinstance(context,(tuple,list))
            limit=2047 if kind=='dspine' else min(proposer.window_left,2048)
            first_n=min(len(records[i]['tokens'])for i in indices)
            device=proposer.device
            fake_seq=torch.zeros(limit+1,device=device,dtype=torch.long)
            empty=[tuple(t.new_zeros((*t.shape[:2],limit,t.shape[3]))for t in layer)for layer in context]
            for n in [*range(8,limit,16),limit]:
                if n<first_n and n!=limit:continue
                banks=[tuple(t[:,:,:n,:]for t in layer)for layer in empty]
                draftgraph(fake_seq,torch.tensor([n],device=device),banks)
            if kind=='dspine':
                saved=draftgraph.extended
                draftgraph.extended=True
                end=min(len(proposer.cos)-8,max(len(records[i]['tokens'])for i in indices)+2048)
                fake_seq=torch.zeros(end+2,device=device,dtype=torch.long)
                empty=[tuple(t.new_zeros((*t.shape[:2],end+1,t.shape[3]))for t in layer)for layer in context]
                for n in range(2048 if first_n<8192 else 8192,end+1,128):
                    banks=[tuple(t[:,:,:n,:]for t in layer)for layer in empty]
                    draftgraph(fake_seq,torch.tensor([n],device=device),banks)
                draftgraph.extended=saved
            torch.npu.synchronize(device)
            draftgraph.all_widths=True
            print('DRAFT_WARM',draftgraph.captures,draftgraph.fallbacks,flush=True)
            del empty,banks,fake_seq
        samples=[];counts=[]
        routes=[]
        branching=0
        parallel_rounds=0
        profiles=defaultdict(lambda:[0,0.,0.])
        traces=[]
        target_nodes={}
        maxdepth=wide=retry=0
        solver_fallbacks=0
        proposed_nodes=leaf_count=0
        stage={'select_s':0.,'verify_s':0.,'commit_s':0.}
        while len(response)<cap and response[-1] not in target.stop:
            seq=prompt+response
            anchor=len(seq)-1
            s=time.perf_counter()
            choose=shortlist_fast
            horizon=min(7,cap-len(response))
            paths,risk,filled,planned,audit=choose(seq,context,horizon,frontier,leaf_cap,relative_gain,budget,use_engram)
            solver_fallbacks+=filled
            samples.append(interval_router.pinned['p3'].view.copy())
            target_nodes[planned]=target_nodes.get(planned,0)+1
            if '-fast-'in method:
                # Leaves are in DFS order. Count the common prefix once.
                distinct_count=0
                previous=()
                for path in paths:
                    same=0
                    while same<min(len(previous),len(path)) and previous[same]==path[same]:same+=1
                    distinct_count+=len(path)-same
                    previous=path
                distinct=range(distinct_count)
            else:distinct={p[:i] for p in paths for i in range(1,len(p)+1)}
            assert len(distinct)==planned and 1<=planned<=budget and len(paths)<=leaf_cap
            maxdepth+=max(map(len,paths))
            wide+=int(len(paths)>3)
            proposed_nodes+=len(distinct);leaf_count+=len(paths)
            stage['select_s']+=time.perf_counter()-s
            branching+=len(paths)>1
            tick=time.perf_counter()
            if enable_tree:
                select_risk=.10 if tune_risk and cache.length+8<=2048 else threshold
                use_parallel=risk>=select_risk
                parallel_rounds+=use_parallel and len(paths)>1
                accepted,bonus,hidden=tree_graph.verify_tree(seq[-1],paths,cache,parallel=use_parallel)
            elif len(paths)==1:
                path=paths[0]
                verdict,hidden,_=linear.verify([seq[-1],*path],cache)
                from engram_lab.tree_candidates import verified_tree_choice
                _,length,bonus=verified_tree_choice(paths,[verdict])
                accepted=path[:length]
            else:
                path,length,bonus,hidden,_=verify_fixed8_leaves(linear,seq[-1],paths,cache,adaptive=True)
                accepted=path[:length]
            dt=time.perf_counter()-tick
            category='single' if len(paths)==1 else ('narrow' if len(paths)<=3 else 'wide')
            p=profiles[category]
            p[0]+=1;p[1]+=dt
            if enable_tree and len(paths)>3:retry+=int(tree_graph.pending[2])
            stage['verify_s']+=time.perf_counter()-tick
            counts.append(len(accepted));routes.append((tuple(paths),accepted,bonus))
            if not traces:
                audit['committed_sequence']=seq
                audit['stop_ids']=sorted(target.stop)
                audit['horizon']=horizon
            audit.update(offset=len(response),accepted=len(accepted))
            traces.append(audit)
            response.extend(accepted)
            if len(response)<cap and response[-1] not in target.stop:response.append(int(bonus))
            if len(response)>=cap or response[-1] in target.stop:break
            now=time.perf_counter()
            if enable_tree:tree_graph.commit_tree(cache)
            else:linear.commit(cache,anchor,len(accepted)+1)
            context=proposer.append_context(context,hidden[:len(accepted)+1],anchor)
            stage['commit_s']+=time.perf_counter()-now
        sync()
        if not warm and samples:
            np.savez(folder/f'{kind}-{index}.npz',panel=np.stack(samples),answer=np.array(response),offset=np.array([a['offset'] for a in traces]))
        return dict(generated_tokens=len(response),rounds=len(counts),accepted=sum(counts),
                    branch_audit=None,maxdepth=maxdepth,wide=wide,retry=retry,
                    teacher_capture=traces[0] if traces else None,
                    elapsed_s=time.perf_counter()-began,proposed_nodes=proposed_nodes,leaf_count=leaf_count,branching=branching,parallel_rounds=parallel_rounds,depths=counts,timing=stage,profiles=dict(profiles),traces=traces,
                    budget_histogram=target_nodes,budget_fallbacks=solver_fallbacks,route_sha256=hashlib.sha256(repr(routes).encode()).hexdigest(),
                    output_sha256=hashlib.sha256(','.join(map(str,response)).encode()).hexdigest())
    from engram_lab.engines import eval_target_sampling as sampling
    from collections import Counter
    records=json.loads(gzip.decompress((folder/'inputs.json.gz').read_bytes()))
    indices=json.loads(assign.read_text())[kind][str(node)][str(lane)]
    indices=[i for i in indices if (i==2682)==(os.environ.get('NINE_LENGTH_MODE')=='long')]
    assert indices
    target.use_packed_projections(mlp=True,gdn=True)
    budget_selectors={b:FrontierTreeGraphSelector(fast_selector,budget=b,return_mass=True,precompute_bigrams=tuple(model.head.orders)==(2,3,4)) for b in (9,11,15)}
    import engram_lab.tree_candidates as budget_module
    import j5_tree_exact_budget as exact
    from j5_tree_anchor_audit import make_selectors
    budget_module.rank_prefix_frontier=exact.all_frontier_prefixes
    exact_full=FrontierTreeGraphSelector(fast_selector,budget=16,return_mass=True,precompute_bigrams=True)
    from j5_lambda_position_audit import get_selectors
    profiles=get_selectors(fast_selector)
    proportional_selectors=dict(zip(('engram-current-tree7-proportional', 'engram-uniform-tree7-proportional', 'engram-front-tree7-proportional', 'engram-back-tree7-proportional'), (exact_full,profiles['engram-uniform-tree9-fixed'],profiles['engram-front-tree9-fixed'],profiles['engram-back-tree9-fixed'])))
    import j5_branch_anchor_audit as branch_audit
    branch_selectors=branch_audit.prepare(proportional_selectors['engram-back-tree7-proportional'].selector)
    fit=json.loads((folder/'fits.json').read_text())
    assert meta['sha256']==fit['head_sha256']
    from cdf_dispatch import CdfRouter
    from interval_dispatch import IntervalRouter
    interval_router=IntervalRouter(folder/'calibrators.pt',json.loads(Path('/mnt/sfsturbo/pa-tree-user/engram-a5-training/jobs/ma-job-sample01/resume-engram-20261211/cache-cdf/paired-exact-target-intervals.json').read_text()),kind,temperature,branch_selectors['stronger'].selector)
    adapter_selectors={'stronger':branch_selectors['stronger']}
    from copy import copy
    from safetensors.torch import load_file
    for name,record in fit['fits'].items():
        s0=adapter_selectors['stronger']
        checkpoint=Path(record['path'])
        with checkpoint.open('rb') as file:
            assert hashlib.file_digest(file,'sha256').hexdigest()==record['sha256']
        state=load_file(str(checkpoint))
        chosen=copy(s0.selector)
        replica=copy(chosen.model)
        replica._modules=dict(replica._modules)
        head=copy(chosen.head)
        head._modules=dict(head._modules)
        branches=torch.nn.ModuleDict()
        for order,original in chosen.head.branches.items():
            branch=copy(original)
            branch._modules=dict(branch._modules)
            weight=state.pop(f'head.branches.{order}.value.weight')
            assert tuple(weight.shape)==tuple(original.value.weight.shape)
            branch.value=torch.nn.Linear(weight.shape[1],weight.shape[0],bias=False,device=proposer.device)
            branch.value.weight=torch.nn.Parameter(weight.to(proposer.device),requires_grad=False)
            branches[order]=branch
        assert not state
        head.branches=branches
        replica.head=head
        chosen.model=replica
        chosen.head=head
        prepare_vector_readout(replica)
        adapter_selectors[name]=FrontierTreeGraphSelector(chosen,budget=16,return_mass=True,precompute_bigrams=True)

    import sys
    sys.path.insert(0,'/mnt/sfsturbo/pa-tree-user/engram-a5-training/jobs/ma-job-sample06/v2-fourleaf-20261216')
    from vgraph import fast as fast_select
    interval_router.install(f'npu:{draft}')
    interval_router.group=json.loads((root/'calibration.json').read_text())['sides'][kind]
    print('CALIB',kind,interval_router.scale,interval_router.mix,flush=True)
    assert abs(interval_router.scale-interval_router.group['fixed'])<1.e-6
    assert interval_router.mix==(.25 if kind=='dspine'else .5)

    interval_router.replace={}

    print('TABLE_READY',kind,node,lane,flush=True)
    long_serial=int(os.environ['ENGRAM_EVAL_CONTEXT'])>8192
    if not long_serial:
        tree_graph=AlignedAttentionTreeVerifier(target,trial_width=8,parallel_leaves=3,native_state_layout=True,strided_windows=True,
                        banked_replica_kv=True,ragged_gdn=True,compact_attention=True)
    if tree_graph is not None:
        from engram_lab.engines.qwen35_tree_graph import _CompactAttentionTreeVerifier
        spans=tree_graph._compact_verifiers
        spans[1024]=_CompactAttentionTreeVerifier(tree_graph,1024)
        for width in (512,1024,2048):
            verifier2=_CompactAttentionTreeVerifier(tree_graph,width)
            verifier2.max_leaves=2
            spans[10000+width]=verifier2
        tree_graph._compact_verifiers=dict(sorted(spans.items()))
    tune_risk=False
    output=folder/('pilot' if mode=='pilot' else 'results')/kind
    output.mkdir(parents=True,exist_ok=True)
    if kind=='dspine':
        from engram_lab.engines.dspine_bucket_graph import BucketDraftGraph
        draft_attr='block'
    else:
        from engram_lab.engines.dflash2_bucket_graph import BucketDraftGraph
        draft_attr='backbone'
    draftgraph=BucketDraftGraph(proposer,max_graphs=128)
    serial_proposals=[0]
    direct_propose=proposer.propose
    def audited_propose(seq, kv, native=False):
        serial_proposals[0]+=int(native)
        return direct_propose(seq,kv,native=native)
    proposer.propose=audited_propose
    from runtime import Accel
    accel=Accel(proposer)
    original_sample=sampling.sample
    def canonical_sample(logits,index):
        count=logits.shape[0]
        if not 1<=count<=16:raise ValueError('Expected at most 16 sampling rows')
        padded=torch.cat((logits,logits[:1].expand(16-count,-1)),dim=0)
        cdf=padded.float().softmax(-1).cumsum(-1)[:count]
        threshold=sampling.uniforms[index].reshape(-1,1)*cdf[:,-1:]
        return (cdf<=threshold).sum(-1).clamp_max(logits.shape[-1]-1)
    warm_record=json.load(gzip.open('/mnt/sfsturbo/pa-tree-user/engram-a5-training/jobs/ma-job-sample07/resume-engram-20261211/next-plan-20261212/engram-capability-t-20261212/validation64.json.gz'))[0]
    warm_record.update(prompt=warm_record['tokens'],cid=warm_record['id'])
    for index in indices:
        row=records[index]
        row.update(prompt=row['tokens'],cid=row['id'])
        cap=48 if mode=='pilot' else 2048
        result_path=output/f'{index:04d}.json'
        if result_path.exists(): continue
        interval_router.begin(row["seed"],len(row["prompt"]))
        result=dict(index=index,id=row['id'],dataset=row['dataset'],node=node,lane=lane,seed=row['seed'],
                    prompt_tokens=len(row['prompt']),head_sha256=meta['sha256'],arms={})
        methods=[(a,7,0.,False) for a in ['interval-A6-fast-onepass']]
        offset=index%len(methods)
        passes=([True,False] if index==indices[0] else [False])
        for warm in passes:
            row=warm_record if warm else records[index]
            interval_router.begin(row['seed'],len(row['prompt']))
            if warm: cap=64
            else: cap=384
            for ident,budget,gain,engram in methods[offset:]+methods[:offset]:
                method,_,variant=ident.partition('-variant-')
                use_graph=True
                setattr(proposer,draft_attr,draftgraph if use_graph else draftgraph.original)
                sampling.sample=canonical_sample
                tree_digest=hashlib.sha256()
                graph_before=getattr(interval_router,"frontier_replays",0)
                serial_before=serial_proposals[0]
                interval_router.phase_stats=[0.]*6;interval_router.queued=0
                counts_before=(draftgraph.captures,draftgraph.replays,draftgraph.fallbacks)

                tune_risk=method.endswith('-adaptive') or method.endswith('-adaptive-draftgraph')
                sampling.begin(row['seed'],len(row['prompt']),f'npu:{draft}')
                if warm: assert sampling.uniforms.cpu().tolist()==interval_router.draws.tolist()
                draftgraph.extended=True
                draftgraph.native_graph=True
                use_new=variant!='old'
                accel.begin('fast' if use_new else 'both')
                if tree_graph is not None:
                    tree_graph.pair=use_new and True
                    tree_graph.span4=use_new and False
                    tree_graph.span_calls=tree_graph.pair_calls=0
                interval_router.share=use_new and False
                tag=method.split('-')[1]
                leafcap=3
                if method in ('native','native-draftgraph','engram-sampled'):
                    if method in ('native','native-draftgraph'):
                        arm=loop.generate(row,'native',cap)
                    else:
                        stochastic.seed(row['seed'])
                        arm=sampled_loop.generate(row,'engram',cap)
                    arm['proposed_nodes']=sum(arm['proposed'])
                    arm['leaf_count']=arm['rounds']
                else:
                    arm=decode(row,cap,not long_serial,frontier=True,threshold=0.,leaf_cap=leafcap,
                               relative_gain=gain,budget=budget,use_engram=engram)
                result['arms'][ident]={k:arm[k] for k in ('generated_tokens','rounds','accepted','elapsed_s','output_sha256','proposed_nodes','leaf_count')}
                result['arms'][ident].update({k:arm[k] for k in ('budget_histogram','budget_fallbacks','timing','profiles','maxdepth','wide','retry') if k in arm})
                result['arms'][ident]['serial_proposals']=serial_proposals[0]-serial_before
                result['arms'][ident]['enqueues']=interval_router.queued
                result['arms'][ident]['tree_sha256']=tree_digest.hexdigest()
                result['arms'][ident]['router_phases_s']=interval_router.phase_stats[:]
                result['arms'][ident]['frontier_graph_rounds']=getattr(interval_router,"frontier_replays",0)-graph_before
                if method.endswith('-onepass'):
                    assert result['arms'][ident]['serial_proposals']==0
                elif method.startswith('interval-'):
                    assert result['arms'][ident]['serial_proposals']==arm['rounds']
                result['branch_audit']=arm.get('branch_audit')
                result['teacher_capture']=arm.get('teacher_capture')
                if 'route_sha256' in arm:result['arms'][ident]['route_sha256']=arm['route_sha256']
                if use_graph:
                    now=(draftgraph.captures,draftgraph.replays,draftgraph.fallbacks)
                    result['arms'][ident]['draft_graph_delta']=dict(zip(('captures','replays','fallbacks'),(x-y for x,y in zip(now,counts_before))))
                result['arms'][ident]['extra_calls']=[tree_graph.pair_calls,tree_graph.span_calls] if tree_graph is not None else [0,0]
                result['arms'][ident]['accel']=[accel.graph_calls,accel.sample_calls]
                if 'proposal_paths_sha256' in arm:result['arms'][ident]['route_sha256']=arm['proposal_paths_sha256']
                result['arms'][ident]['memory_MiB']=int(torch.npu.max_memory_allocated(verifier)/2**20)
                print('NINE_ARM',kind,node,lane,index,ident,result['arms'][ident],flush=True)
        result['performance_cap']=cap
        for m,v in result['arms'].items():
            assert v['output_sha256']==next(iter(result['arms'].values()))['output_sha256']
            if not m.startswith('native-'):assert v['serial_proposals']==0 and v['frontier_graph_rounds']==v['rounds']

        for m,v in result['arms'].items():
            base=m.partition('-variant-')[0]
            v['same_path']=all(v[key]==result['arms'][base][key]for key in ('route_sha256','tree_sha256','rounds','accepted'))
            if not v['same_path']:print('PATH_MISMATCH',index,m,flush=True)
        result['matched_output']=len({a['output_sha256'] for a in result['arms'].values()})==1
        atomic_json(result_path,result)
    print('NINE_FINISHED',kind,node,lane,len(indices),flush=True)
 finally:
    if 'accel' in locals():accel.close()
    if 'draftgraph' in locals():draftgraph.close()
    if 'tree_graph' in locals() and tree_graph is not None:tree_graph.close()
    if 'linear' in locals():linear.close()
    for lease in leases:lease.resume()
