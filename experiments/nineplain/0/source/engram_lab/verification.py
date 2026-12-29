"""Locked held-out online comparisons; engineering uses DEV, never TEST outcomes."""
import argparse
import json
import os
from pathlib import Path
import time

from .spec import digest
from .top16_cache import digest as file_sha


def read_study(path):
    study=json.loads(Path(path).read_text())
    if study['schema']!='engram-locked-online-study-v1' or study['cap']!=2048:
        raise ValueError('Invalid locked study')
    counts=(16,) if study.get('speed_probe',False) else (64,128,256)
    if not 1<=study['workers']<=128 or study['count'] not in counts:
        raise ValueError('Invalid cohort or worker count')
    if study.get('speed_probe',False) and study['workers']!=1:
        raise ValueError('Isolated speed probe requires one physical instance')
    fixed8_graph=study.get('verifier_fixed8_graph',False)
    if type(fixed8_graph) is not bool or fixed8_graph and (
            study.get('temperature_probe',False) or study.get('draft_kind','dspine') not in ('dspine','dflash2')):
        raise ValueError('Fixed8 verifier graph requires DSpine or DFlash2 and greedy target verification')
    commit_graph=study.get('verifier_commit_graph',False)
    if type(commit_graph) is not bool or commit_graph and not fixed8_graph:
        raise ValueError('GDN commit graph requires the fixed8 verifier graph')
    expand_kv=study.get('verifier_expand_kv',False)
    if type(expand_kv) is not bool or expand_kv and not fixed8_graph:
        raise ValueError('Preexpanded KV heads require the fixed8 verifier graph')
    if 'candidate_sort_chunk' in study and (type(study['candidate_sort_chunk']) is not int or study['candidate_sort_chunk']!=512
            or study.get('draft_kind','dspine') not in ('dspine','dflash2')):
        raise ValueError('Chunked candidate sorting is available for DSpine and DFlash2 with 512-token chunks')
    cases=study['variants'];names=[c['name'] for c in cases]
    if len(set(names))!=len(names) or not all(__import__('re').fullmatch('[a-zA-Z0-9_-]{1,79}',n) for n in names):
        raise ValueError('Duplicate or unsafe case names')
    if not any(c==dict(name='native-top16',method='native',topk=16) for c in cases):
        raise ValueError('Fresh native16 control required')
    if study.get('temperature_probe',False) and (
            study['count']!=64 or study['prompt_sha256']!='2bcea96b8040568608548a7925226bf5db06dd748f267f3976fbfe43c27de79c'
            or study.get('draft_kind','dspine') not in ('dspine','dflash2') or study['heads']
            or {c['method'] for c in cases}!={'native','unary'}):
        raise ValueError('Temperature probe is restricted to the sealed DEV64 and frozen drafts')
    for c in cases:
        if c['method']=='native':
            if (not {'name','method','topk'}<=set(c)<={'name','method','topk','full_vocab_markov'}
                    or c['topk'] not in (8,16) or type(c.get('full_vocab_markov',False)) is not bool
                    or study.get('draft_kind')=='dflash2' and c['topk']!=16
                    or c.get('full_vocab_markov',False) and study.get('draft_kind')!='dspark'):
                raise ValueError('Invalid native width/Markov support')
        elif c['method']=='unary':
            if set(c)!={'name','method','topk'} or c['topk']!=16:raise ValueError('Invalid unary control')
        elif c['method']=='engram':
            required={'name','method','head','selector','orders','lambdas'}
            if not required<=set(c)<=required|{'topk','batched','memory_norm','active','input_transfer','device_context','audit_device_context','restriction','unary_scale','corrected','first_step_margin','locked_prefix_steps','base_temperature','selector_engine','dp_discount','reachable_only','fused_bellman','first_residual'} or c['head'] not in study['heads']:
                raise ValueError('Invalid Engram case')
            width=c.get('topk',16);active=c.get('active',width)
            if type(width) is not int or width not in (8,16):raise ValueError('Invalid Engram candidate width')
            if (c.get('restriction','score') not in ('score','draft_first')
                    or type(c.get('unary_scale',1)) not in (int,float) or c.get('unary_scale',1) not in (0,1)):
                raise ValueError('Invalid candidate restriction or unary scale')
            if c['selector'] not in ('greedy','dp') or c['orders'] not in ([2,3],[2,3,4]) or len(c['lambdas'])!=7 or any(not 0<=x<=4 for x in c['lambdas']):
                raise ValueError('Invalid fixed selector')
            discount=c.get('dp_discount',1.)
            if type(discount) not in (int,float) or not 0.<=discount<=1.:
                raise ValueError('Expected DP discount in [0, 1]')
            if (type(c.get('batched',False)) is not bool or c.get('memory_norm','torch') not in ('torch','native_rms')
                    or active not in (6,8,16) or active>width or c['selector']=='greedy' and active!=width):
                raise ValueError('Invalid implementation/pruning options')
            if c.get('input_transfer','device_temporary') not in ('device_temporary','direct_host','pinned_host'):
                raise ValueError('Invalid prefix transfer')
            if (type(c.get('device_context',False)) is not bool or type(c.get('audit_device_context',False)) is not bool
                    or c.get('device_context',False) and c.get('input_transfer','device_temporary')!='device_temporary'
                    or c.get('audit_device_context',False) and not c.get('device_context',False)):
                raise ValueError('Invalid device context/audit mode')
            if (type(c.get('corrected',False)) is not bool or c.get('corrected',False) and
                    (c['selector']!='dp' or active!=width or c.get('batched',False)
                     or c.get('device_context',False) or c.get('unary_scale',1)!=1)):
                raise ValueError('Conditional composition requires full DP, original unary calibration and graph inputs')
            if study.get('draft_kind')=='dflash2' and (width!=16 or c.get('corrected',False)):
                raise ValueError('DFlash2 replacement requires uncorrected Top16 candidates')
            if 'first_step_margin' in c and (type(c['first_step_margin']) not in (int,float)
                    or not 0<=c['first_step_margin']<=4 or c['selector']!='dp'
                    or (active!=width and c.get('restriction')!='draft_first')
                    or c['lambdas'][0]!=0 or c.get('unary_scale',1)!=1 or c.get('corrected',False)):
                raise ValueError('Invalid first-step unary constraint')
            first_residual=c.get('first_residual',0.)
            if type(first_residual) not in (int,float) or not 0.<=first_residual<=1. or first_residual and (
                    not c.get('first_step_margin') or 'base_temperature' not in c or active!=width):
                raise ValueError('First residual requires universal full DP with soft unary eligibility')
            if (type(c.get('reachable_only',False)) is not bool or c.get('reachable_only',False)
                    and (not c.get('batched',False) or c.get('first_step_margin')!=0 or c.get('corrected',False))):
                raise ValueError('Reachable-state scoring requires uncorrected batched DP with a locked first rank')
            if (type(c.get('fused_bellman',False)) is not bool or c.get('fused_bellman',False)
                    and (not c.get('batched',False) or c.get('first_step_margin') is None or c.get('corrected',False))):
                raise ValueError('Fused Bellman requires first-step-constrained batched DP')
            if 'locked_prefix_steps' in c:
                locked=c['locked_prefix_steps']
                if (type(locked) is not int or not 1<=locked<=3 or 'first_step_margin' in c
                        or c['selector']!='dp' or active!=width or any(c['lambdas'][:locked])
                        or c.get('unary_scale',1)!=1 or c.get('corrected',False)):
                    raise ValueError('Invalid locked unary prefix')
            if 'base_temperature' in c and (type(c['base_temperature']) not in (int,float)
                    or not 0<c['base_temperature']<float('inf') or width!=16
                    or c.get('unary_scale',1)!=1 or c['lambdas'][0]!=0
                    or c.get('corrected',False) or c['selector']=='dp' and c.get('first_step_margin') is None):
                raise ValueError('Invalid universal inference calibration')
            if (c.get('selector_engine','graph') not in ('eager','graph')
                    or c.get('selector_engine')=='eager' and
                    (c.get('corrected',False) or c.get('device_context',False) or 'input_transfer' in c)):
                raise ValueError('Eager scoring cannot use graph-only adapters')
        else:raise ValueError('Unknown method')
    for h in study['heads'].values():
        w=h.get('counterfactual_candidate_topk')
        if w is not None and (type(w) is not int or w not in (8,16)):raise ValueError('Invalid counterfactual candidate width')
        disabled=h.get('disable_components',[])
        if (not isinstance(disabled,list) or any(type(x) is not str or x not in ('semantic','context','other') for x in disabled)
                or len(set(disabled))!=len(disabled)):raise ValueError('Invalid head component lesion')
        if disabled and any(h.get(k,False) for k in ('greedy_feedback','semantic_features')):
            raise ValueError('Component lesions use the reference scoring implementation')
        if type(h.get('frozen_constants',False)) is not bool:raise ValueError('Invalid frozen cache option')
        if type(h.get('prime_lookup',False)) is not bool:raise ValueError('Invalid prime lookup option')
        if type(h.get('vector_readout',False)) is not bool:raise ValueError('Invalid vector readout option')
        if type(h.get('greedy_feedback',False)) is not bool:raise ValueError('Invalid feedback option')
        if type(h.get('semantic_features',False)) is not bool:raise ValueError('Invalid semantic option')
        if type(h.get('normalized_lookup',False)) is not bool:raise ValueError('Invalid normalized lookup option')
    if study.get('draft_kind','dspine') not in ('dspine','dspark','dflash2'):
        raise ValueError('Unknown pinned draft adapter')
    for pair in study.get('equivalence_pairs',[]):
        if len(pair)!=2 or pair[0]==pair[1] or any(n not in names for n in pair):raise ValueError('Invalid equivalence pair')
        a,b=[next(c for c in cases if c['name']==n) for n in pair]
        if (a['method']!='engram' or b['method']!='engram'
                or a.get('topk',16)!=b.get('topk',16)
                or any(a.get(k,a.get('topk',16) if k=='active' else None)!=b.get(k,b.get('topk',16) if k=='active' else None) for k in ('selector','orders','lambdas','active'))
                or a.get('restriction','score')!=b.get('restriction','score') or a.get('unary_scale',1)!=b.get('unary_scale',1)
                or a.get('first_step_margin')!=b.get('first_step_margin')
                or a.get('first_residual',0.)!=b.get('first_residual',0.)
                or a.get('locked_prefix_steps')!=b.get('locked_prefix_steps')
                or a.get('base_temperature')!=b.get('base_temperature')
                or a.get('dp_discount',1.)!=b.get('dp_discount',1.)
                or a.get('corrected',False)!=b.get('corrected',False)
                or set(study['heads'][a['head']].get('disable_components',[]))!=set(study['heads'][b['head']].get('disable_components',[]))
                or study['heads'][a['head']]['sha256']!=study['heads'][b['head']]['sha256']):
            raise ValueError('Equivalence pair changes checkpoint or search')
    return study


def main():
    import torch
    import torch_npu  # noqa: F401
    from .evaluation import prompt_rows,code_identity,software_identity,verifier_checks
    from .phase1_io import load_inference,atomic_json
    from .phase1_selection import Phase1Selector
    from .phase1_graph import GraphSelector
    from .phase1_training import CardLease
    from .engines.dspine import DSpineProposer,NATIVE_PROTOCOL
    from .engines.composed import ComposedDSpineProposer
    from .conditional_selection import ConditionalSelector,ConditionalGraphSelector
    from .engines.qwen35 import Qwen35Verifier
    from .engines.loop import OnlineLoop
    p=argparse.ArgumentParser()
    p.add_argument('--study',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=('engineering','formal'),required=True)
    p.add_argument('--certificate');p.add_argument('--worker',type=int,default=0)
    p.add_argument('--draft-device',type=int,default=0);p.add_argument('--target-device',type=int,default=1)
    args=p.parse_args();study=read_study(args.study)
    if not 0<=args.worker<study['workers'] or args.draft_device==args.target_device:
        raise ValueError('Invalid assigned worker/devices')
    if os.environ.get('ENGRAM_OCCUPANCY_SUPERVISED')!='1':raise ValueError('External keeper restoration required')
    rows=prompt_rows(study['prompts'],study['prompt_sha256'],formal=False)
    if len(rows)!=study['count']:raise ValueError('Changed cohort size')
    engineering=prompt_rows(study['engineering_prompts'],study['engineering_prompt_sha256'])
    if file_sha(study['weights_audit'])!=study['weights_audit_sha256'] or file_sha(study['draft'])!=study['draft_sha256']:
        raise ValueError('Changed frozen teacher/draft identity')
    draft_kind = study.get('draft_kind','dspine')
    proposer_class = ComposedDSpineProposer
    native_protocol = NATIVE_PROTOCOL
    if draft_kind == 'dspark':
        from .engines.dspark import DSparkProposer
        proposer_class = DSparkProposer
        native_protocol = 'dspark-bf16-vanilla256-v2;native-support=per-pinned-case'
    elif draft_kind == 'dflash2':
        from .engines.dflash2 import DFLASH2_NATIVE_PROTOCOL, DFlash2Proposer
        proposer_class = DFlash2Proposer
        native_protocol = DFLASH2_NATIVE_PROTOCOL
    if draft_kind != 'dspine' and file_sha(Path(study['draft']).with_name('config.json'))!=study['draft_config_sha256']:
        raise ValueError('Changed pinned draft configuration')
    candidate_sort_chunk=study.get('candidate_sort_chunk')
    if candidate_sort_chunk is not None:
        native_protocol+=';candidate_sort=stable_chunk512'
    identity=dict(study_sha256=file_sha(args.study),code=code_identity(),software=software_identity(),
                  prompt_sha256=study['prompt_sha256'],native_protocol=native_protocol)
    cert=json.loads(Path(args.certificate).read_text()) if args.certificate else {}
    if args.mode=='formal' and (not cert.get('passed') or any(cert.get(k)!=v for k,v in identity.items())):
        raise ValueError('Missing matching engineering certificate')
    output=Path(args.output);output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1);torch.npu.set_device(args.draft_device)
    leases=[CardLease(i,True) for i in (args.draft_device,args.target_device)]
    def sync():
        for i in (args.draft_device,args.target_device):torch.npu.synchronize(i)
    graph_verifier=None
    with torch.inference_mode():
        try:
            for lease in leases:lease.pause()
            proposer=proposer_class(study['draft'],study['target'],f'npu:{args.draft_device}',topk=16)
            if candidate_sort_chunk is not None:proposer.candidate_sort_chunk=candidate_sort_chunk
            reference=Qwen35Verifier(study['target'],proposer,f'npu:{args.target_device}',recurrent_backend='npu_native')
            verifier=reference
            fixed8_graph=study.get('verifier_fixed8_graph',False)
            if fixed8_graph:
                from .engines.qwen35_graph import Fixed8GraphVerifier
                graph_verifier=Fixed8GraphVerifier(reference,capture_commit=study.get('verifier_commit_graph',False),
                                                  expand_kv=study.get('verifier_expand_kv',False))
                verifier=graph_verifier
            identity.update(device_names=[torch.npu.get_device_name(i) for i in (args.draft_device,args.target_device)],
                            verifier_protocol=verifier.protocol,verifier_taps=list(verifier.tap_layers))
            if args.mode=='formal' and any(cert.get(k)!=identity[k] for k in ('device_names','verifier_protocol','verifier_taps')):
                raise ValueError('Changed hardware/verifier')
            models={};selectors={}
            for name,head in study['heads'].items():
                if file_sha(Path(head['path']).with_suffix('.json'))!=head['sidecar_sha256']:
                    raise ValueError('Head sidecar changed')
                model,meta=load_inference(head['path'],f'npu:{args.draft_device}')
                if meta['sha256']!=head['sha256']:raise ValueError('Changed head weight')
                from .head_ablations import apply_head_ablation
                apply_head_ablation(model,head)
                if head.get('frozen_constants',False):
                    from .phase1_inference import prepare_frozen_constants
                    prepare_frozen_constants(model)
                if head.get('prime_lookup',False):
                    from .phase1_inference import prepare_prime_lookup
                    prepare_prime_lookup(model)
                if head.get('vector_readout',False):
                    from .phase1_inference import prepare_vector_readout
                    prepare_vector_readout(model)
                if head.get('greedy_feedback',False):
                    from .phase1_inference import prepare_greedy_step
                    prepare_greedy_step(model)
                if head.get('semantic_features',False):
                    from .phase1_inference import prepare_semantic_features
                    prepare_semantic_features(model)
                if head.get('normalized_lookup',False):
                    from .phase1_inference import prepare_normalized_lookup
                    prepare_normalized_lookup(model)
                models[name]=model
            for case in study['variants']:
                if case['method']=='engram':
                    if models[case['head']].candidate_topk!=case.get('topk',16):
                        raise ValueError('Checkpoint training width differs from online candidates')
                    selector_class = ConditionalSelector if case.get('corrected',False) else Phase1Selector
                    options={key:case[key] for key in ('first_step_margin','locked_prefix_steps','base_temperature','dp_discount','first_residual') if key in case}
                    options.update({key:True for key in ('reachable_only','fused_bellman') if case.get(key,False)})
                    selector=selector_class(models[case['head']],case['lambdas'],
                        mode=case['selector'],orders=case['orders'],active=case.get('active',case.get('topk',16)),stop=verifier.stop,
                        batched=case.get('batched',False),memory_norm=case.get('memory_norm'),restriction=case.get('restriction','score'),
                        unary_scale=case.get('unary_scale',1),**options)
                    if case.get('selector_engine')=='eager':
                        selectors[case['name']]=selector
                    else:
                        selectors[case['name']] = (ConditionalGraphSelector(selector) if case.get('corrected',False) else
                            GraphSelector(selector,input_transfer=case.get('input_transfer','device_temporary')))
                    if case.get('device_context',False):
                        if selector.prefix_width!=24:
                            raise ValueError('Device ring currently retains only 24 verified tokens')
                        from .device_context import DeviceContextSelector
                        selectors[case['name']]=DeviceContextSelector(selectors[case['name']].selector,audit_prefix=case.get('audit_device_context',False))
            loop=OnlineLoop(proposer,verifier,None,sync,record_proposals=True)
            selected=[21,46] if args.mode=='engineering' else list(range(args.worker,len(rows),study['workers']))
            source=engineering if args.mode=='engineering' else rows
            if args.mode=='engineering':
                loop.verifier=reference
                for i in selected:verifier_checks(loop,source[i])
                if draft_kind=='dspark':
                    first,hidden,_=verifier.prefill(source[selected[0]]['prompt'])
                    proposer.check_reference(source[selected[0]]['prompt']+[int(first[0])],hidden)
                elif draft_kind=='dflash2':
                    first,hidden,_=reference.prefill(source[selected[0]]['prompt'])
                    proposer.check_context(source[selected[0]]['prompt']+[int(first[0])],hidden)
                loop.verifier=verifier
            else:
                # Prewarm on DEV, before any timed TEST response or graph capture.
                for c in study['variants']:
                    proposer.score_mode='conditional' if c.get('corrected',False) else 'unary'
                    proposer.full_vocab_markov=c.get('full_vocab_markov',False)
                    proposer.topk=c.get('topk',16);loop.selector=selectors.get(c['name'])
                    loop.generate(engineering[21],c['method'],16)
            records=[];began=time.time()
            for index in selected:
                answers=[];offset=index%len(study['variants'])
                cases=study['variants'][offset:]+study['variants'][:offset]
                for c in cases:
                    proposer.score_mode='conditional' if c.get('corrected',False) else 'unary'
                    proposer.full_vocab_markov=c.get('full_vocab_markov',False)
                    proposer.topk=c.get('topk',16);loop.selector=selectors.get(c['name'])
                    record=loop.generate(source[index],c['method'],64 if args.mode=='engineering' else 2048,
                        record_temperature=study.get('temperature_probe',False) and c['method']=='unary')
                    if args.mode=='engineering' and fixed8_graph:
                        loop.verifier=reference
                        eager=loop.generate(source[index],c['method'],64)
                        loop.verifier=verifier
                        if any(record[key]!=eager[key] for key in ('y','lengths','selector_paths_sha256','proposal_paths_sha256')):
                            raise ValueError(f'Fixed8 graph changed output or path for {c["name"]} on DEV {index}')
                    record.update(variant=c['name'],worker=args.worker,prompt_index=index,topk=proposer.topk,
                                  cap=64 if args.mode=='engineering' else 2048,
                                  native_full_vocab_markov=c.get('full_vocab_markov',False),
                                  selector_protocol=None if loop.selector is None else loop.selector.protocol)
                    atomic_json(output/f'prompt-{index:03d}-{c["name"]}.json',record)
                    records.append(record);answers.append(record['y'])
                    print('LOCKED_STUDY_PROMPT_DONE',index,c['name'],record['mean_acceptance'],flush=True)
                if any(x!=answers[0] for x in answers):raise ValueError('Paired fresh target outputs differ')
            if args.mode=='engineering':
                scope='DEV21/46 only; cache checks and all fixed arms cap64; TEST outcomes not read'
                if fixed8_graph:scope+='; exact paired eager verifier output and paths'
                atomic_json(output/'certificate.json',dict(passed=True,**identity,scope=scope,completed=time.time()))
            else:
                atomic_json(output/'complete.json',dict(complete=True,**identity,worker=args.worker,
                    workers=study['workers'],stop_ids=sorted(verifier.stop),records=records,started=began,completed=time.time()))
        finally:
            try:
                if graph_verifier is not None:graph_verifier.close()
            finally:
                for lease in leases:lease.resume()


if __name__=='__main__':main()
