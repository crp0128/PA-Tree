"""Pinned checkpoint sweeps with fresh native controls and complete DEV64 outputs."""
import argparse
import json
import os
import re
from pathlib import Path
import time
import torch
from .phase1_io import load_inference,atomic_json
from .phase1_training import CardLease
from .phase1_selection import Phase1Selector
from .top16_cache import digest as file_sha
from .spec import digest
from .phase1_reports import requests_for


def signature(config):
    return digest(dict(head=config['head'],loss=config['loss'],semantic_sha256=(config.get('semantic') or {}).get('sha256')))


def read_sweep(path):
    data=json.loads(Path(path).read_text())
    if (data.get('schema')!='engram-phase1-online-sweep-v1' or data.get('cap')!=2048
            or not 1<=data.get('workers_per_checkpoint',0)<=64 or not data.get('checkpoints')):
        raise ValueError('Invalid formal checkpoint sweep')
    checkpoints=data['checkpoints'];variants=data['variants']
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]{1,79}',r['name']) for r in checkpoints+variants):raise ValueError('Unsafe artifact name')
    if len({r['name'] for r in checkpoints})!=len(checkpoints) or len({r['name'] for r in variants})!=len(variants):
        raise ValueError('Duplicate checkpoint/variant names')
    if not any(v==dict(name='native-top16',method='native') for v in variants):raise ValueError('Fresh native control is required')
    for case in variants:
        if case['method'] in ('native','unary'):
            if set(case)!={'name','method'}:raise ValueError('Invalid baseline variant')
        elif case['method']=='engram':
            required={'name','method','lambdas','selector'}
            if not required<=set(case)<=required|{'orders','active','batched','execution','memory_norm'} or case['selector'] not in ('greedy','dp'):raise ValueError('Unsupported selector variant')
            if 'memory_norm' in case and case['memory_norm'] not in ('torch','native_rms'):raise ValueError('Invalid memory normalization')
            if len(case['lambdas'])!=7 or any(not 0<=v<=4 for v in case['lambdas']):raise ValueError('Invalid residual scale')
            if case.get('orders',[2,3,4]) not in ([2,3],[2,3,4]) or case.get('active',16) not in (6,8,16):raise ValueError('Invalid cumulative orders/active width')
            if case['selector']=='greedy' and case.get('active',16)!=16:raise ValueError('Pruning requires a DP selector')
            if type(case.get('batched',False)) is not bool or case.get('execution','eager') not in ('eager','graph'):raise ValueError('Invalid scoring execution backend')
        else:raise ValueError('Unknown online method')
    names={v['name']:v for v in variants}
    for pair in data.get('equivalence_pairs',[]):
        if len(pair)!=2 or pair[0]==pair[1] or any(v not in names for v in pair):raise ValueError('Invalid optimization equivalence pair')
        # Native RMS has roundoff differences; these pairs certify actual paths,
        # not bitwise probabilities, for each checkpoint and prompt evaluated.
        a,b=[{k:v for k,v in names[n].items() if k not in ('name','execution','batched','memory_norm')} for n in pair]
        if a!=b:raise ValueError('Optimization comparison changes the scoring/search configuration')
    if data.get('equivalence_pairs') and not data.get('record_proposals'):raise ValueError('Equivalence checks require proposal-path recording')
    requests_for(data,0)
    return data


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    for name in ('manifest','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--mode',choices=['engineering','formal'],required=True)
    parser.add_argument('--certificate');parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--draft-device',type=int,default=0);parser.add_argument('--target-device',type=int,default=1)
    args=parser.parse_args()
    import torch_npu  # noqa: F401
    from .evaluation import prompt_rows,verifier_checks,code_identity,software_identity
    from .engines.dspine import DSpineProposer,NATIVE_PROTOCOL
    from .engines.qwen35 import Qwen35Verifier
    from .engines.loop import OnlineLoop
    sweep=read_sweep(args.manifest);matrix_sha=file_sha(args.manifest)
    if args.draft_device==args.target_device:raise ValueError('Separate complete-target/draft NPUs are required')
    if os.environ.get('ENGRAM_OCCUPANCY_SUPERVISED')!='1':raise ValueError('External occupancy restoration is required')
    checkpoints=sweep['checkpoints'];per=sweep['workers_per_checkpoint'];workers=len(checkpoints)*per
    if not 0<=args.worker<workers:raise ValueError('Invalid global worker')
    if file_sha(sweep['weights_audit'])!=sweep['weights_audit_sha256']:raise ValueError('Target weight audit changed')
    if file_sha(sweep['draft'])!=sweep['draft_sha256']:raise ValueError('Draft weights changed')
    identities=dict(matrix_sha256=matrix_sha,matrix_canonical_sha256=digest(sweep),code=code_identity(),software=software_identity(),prompt_sha256=sweep['prompt_sha256'],
                    weights_audit_sha256=sweep['weights_audit_sha256'],draft_sha256=sweep['draft_sha256'],native_protocol=NATIVE_PROTOCOL)
    cert=json.loads(Path(args.certificate).read_text()) if args.certificate else {}
    if args.mode=='formal' and (not cert.get('passed') or any(cert.get(k)!=v for k,v in identities.items())):
        raise ValueError('Formal evaluation requires matching engineering certificate')
    if args.mode=='formal' and cert['signatures']!=sorted({c['signature'] for c in checkpoints}):raise ValueError('Engineering gate did not cover all head signatures')
    rows=prompt_rows(sweep['prompts'],sweep['prompt_sha256']);output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.npu.set_device(args.draft_device)
    leases=[CardLease(i,True) for i in (args.draft_device,args.target_device)]
    def sync():
        for i in (args.draft_device,args.target_device):torch.npu.synchronize(i)
    try:
        print('LOADING_DRAFT',flush=True)
        proposer=DSpineProposer(sweep['draft'],sweep['target'],f'npu:{args.draft_device}',topk=16)
        print('LOADING_TARGET',flush=True)
        verifier=Qwen35Verifier(sweep['target'],proposer,f'npu:{args.target_device}',recurrent_backend='npu_native')
        devices=[torch.npu.get_device_name(i) for i in (args.draft_device,args.target_device)]
        if args.mode=='formal' and (cert['device_names']!=devices or cert['verifier_protocol']!=verifier.protocol):
            raise ValueError('Hardware/verifier differs from engineering gate')
        identities.update(device_names=devices,verifier_protocol=verifier.protocol)
        checked=set();records=[];protocols={}
        if args.mode=='engineering':
            selected=[]
            for i,checkpoint in enumerate(checkpoints):
                if checkpoint['signature'] not in checked:selected.append(i);checked.add(checkpoint['signature'])
        else:selected=[args.worker//per]
        for index in selected:
            checkpoint=checkpoints[index]
            if file_sha(Path(checkpoint['path']).with_suffix('.json'))!=checkpoint['sidecar_sha256']:
                raise ValueError('Checkpoint configuration/provenance changed')
            model,artifact=load_inference(checkpoint['path'],f'npu:{args.draft_device}')
            if artifact['sha256']!=checkpoint['sha256'] or signature(artifact['config'])!=checkpoint['signature']:
                raise ValueError('Checkpoint identity or architecture changed')
            selectors={}
            for case in sweep['variants']:
                if case['method']!='engram':continue
                selector=Phase1Selector(model,case['lambdas'],mode=case['selector'],orders=case.get('orders'),active=case.get('active',16),stop=verifier.stop,batched=case.get('batched',False),memory_norm=case.get('memory_norm'))
                if case.get('execution')=='graph':
                    from .phase1_graph import GraphSelector
                    selector=GraphSelector(selector)
                selectors[case['name']]=selector
            selector=None
            protocol=json.loads(json.dumps({name:selector.protocol for name,selector in selectors.items()}))
            protocols[checkpoint['signature']]=protocol
            if args.mode=='formal' and protocol!=cert['selector_protocols'][checkpoint['signature']]:raise ValueError('Selector protocol differs from engineering gate')
            loop=OnlineLoop(proposer,verifier,None,sync,record_proposals=sweep.get('record_proposals',False))
            for lease in leases:lease.pause()
            assigned=None if args.mode=='engineering' else set(requests_for(sweep,args.worker%per))
            indices=[21,46] if assigned is None else list(dict.fromkeys(i for i,_ in requests_for(sweep,args.worker%per)))
            if args.mode=='formal':
                for case in sweep['variants']:
                    loop.selector=selectors.get(case['name']);loop.generate(rows[indices[0]],case['method'],16)
            for prompt_index in indices:
                if args.mode=='engineering':verifier_checks(loop,rows[prompt_index])
                offset=(prompt_index+index)%len(sweep['variants']);cases=sweep['variants'][offset:]+sweep['variants'][:offset]
                if assigned is not None:cases=[case for case in cases if (prompt_index,case['name']) in assigned]
                answers=[];prompt_records={}
                for case in cases:
                    loop.selector=selectors.get(case['name'])
                    result=loop.generate(rows[prompt_index],case['method'],64 if args.mode=='engineering' else 2048)
                    result.update(variant=case['name'],checkpoint=checkpoint['name'],cap=64 if args.mode=='engineering' else 2048,
                                  worker=args.worker,topk=16,prompt_index=prompt_index,selector_protocol=protocol.get(case['name']))
                    atomic_json(output/f'{checkpoint["name"]}-prompt-{prompt_index}-{case["name"]}.json',result)
                    records.append(result);answers.append(result['y']);prompt_records[case['name']]=result
                    print('SWEEP_PROMPT_DONE',checkpoint['name'],prompt_index,case['name'],result['mean_acceptance'],flush=True)
                if any(y!=answers[0] for y in answers):raise ValueError('Fresh paired outputs differ')
                for a,b in sweep.get('equivalence_pairs',[]):
                    if a not in prompt_records or b not in prompt_records:continue  # Complete cross-instance audit runs before publishing results.
                    for key in ('lengths','proposed','accepted','rounds','proposal_paths_sha256'):
                        if prompt_records[a][key]!=prompt_records[b][key]:raise ValueError('Optimized selector changed proposal paths or acceptance')
            for lease in leases:lease.resume()
            del selectors,loop,model;torch.npu.empty_cache()
        if args.mode=='engineering':
            atomic_json(output/'certificate.json',dict(passed=True,**identities,signatures=sorted(checked),
                        stop_ids=sorted(verifier.stop),selector_protocols=protocols,scope='Two prompts per head signature, cap64, all variants, cache rollback and paired outputs; not DEV64 quality',completed=time.time()))
            print('SWEEP_ENGINEERING_PASS',flush=True)
        else:
            atomic_json(output/'complete.json',dict(complete=True,mode='fresh_online',cap=2048,**identities,checkpoint=checkpoints[selected[0]]['name'],
                        checkpoint_sha256=checkpoints[selected[0]]['sha256'],signature=checkpoints[selected[0]]['signature'],worker=args.worker,workers=workers,
                        workers_per_checkpoint=per,records=records,stop_ids=sorted(verifier.stop),completed=time.time()))
    finally:
        for lease in leases:lease.resume()


if __name__=='__main__':main()
