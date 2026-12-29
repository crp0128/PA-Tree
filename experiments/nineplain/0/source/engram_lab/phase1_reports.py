"""Fail-closed auditing of complete fresh-online Phase1 checkpoint sweeps."""
import hashlib
import math
import re
from .spec import digest


def require(value,message):
    if not value:raise ValueError(message)


def requests_for(matrix,worker):
    per=matrix['workers_per_checkpoint'];names=[v['name'] for v in matrix['variants']]
    require(type(per) is int and 1<=per<=64 and 0<=worker<per,'Invalid local worker partition')
    groups=matrix.get('request_assignments')
    if groups is None:return [(i,v) for i in range(worker,64,per) for v in names]
    require(isinstance(groups,list) and len(groups)==per and all(isinstance(g,list) and g for g in groups),'Empty or invalid request worker')
    flat=[item for group in groups for item in group]
    require(all(isinstance(t,list) and len(t)==2 and type(t[0]) is int and 0<=t[0]<64
                and isinstance(t[1],str) and t[1] in names for t in flat),'Invalid prompt/variant request')
    expected={(i,v) for i in range(64) for v in names}
    require(len(flat)==len(expected) and {tuple(t) for t in flat}==expected,'Duplicate or missing request assignment')
    return [tuple(t) for t in groups[worker]]


def check_record(record,stop,topks=(16,)):
    y=record['y'];lengths=record['lengths'];proposed=record['proposed'];rounds=len(lengths)
    require(y and all(type(t) is int and t>=0 for t in y),'Invalid output IDs')
    require(record['generated_tokens']==len(y)<=2048 and record['cap']==2048 and record['topk'] in topks,'Incomplete or unexpected candidate width response')
    require(rounds==record['rounds']==len(proposed),'Round counts differ')
    require(all(type(a) is int and type(p) is int and 0<=a<=p<=7 and p>=1 for a,p in zip(lengths,proposed)),'Invalid accepted/proposed counts')
    require(record['accepted']==sum(lengths),'Accepted numerator differs')
    require(len(y) in (1+sum(lengths)+rounds,sum(lengths)+rounds),'Bonus token accounting differs')
    require(math.isclose(record['mean_acceptance'],sum(lengths)/max(1,rounds),abs_tol=1e-12),'Stored AL differs')
    require(not any(t in stop for t in y[:-1]) and record['ended_eos']==(y[-1] in stop),'EOS accounting differs')
    require(record['ended_eos'] or len(y)==2048,'Prematurely truncated output')
    require(record['output_sha256']==hashlib.sha256(','.join(map(str,y)).encode()).hexdigest(),'Output hash differs')
    require(record['profile_stages'] is False,'Profiling changes timing protocol')
    elapsed=record['elapsed_s']
    require(type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>0,'Invalid elapsed time')
    require(math.isclose(record['tokens_per_second'],len(y)/elapsed,rel_tol=1e-10),'Stored throughput differs')
    expected=dict(proposed=[sum(p>j for p in proposed) for j in range(7)],
                  reached=[sum(p>j and a>=j for p,a in zip(proposed,lengths)) for j in range(7)],
                  accepted=[sum(a>j for a in lengths) for j in range(7)])
    require(record['depth']==expected,'Depth counters differ')


def summarize(records):
    rounds=sum(r['rounds'] for r in records);accepted=sum(r['accepted'] for r in records)
    seconds=sum(r['elapsed_s'] for r in records);tokens=sum(r['generated_tokens'] for r in records)
    depth={k:[sum(r['depth'][k][j] for r in records) for j in range(7)] for k in ('proposed','reached','accepted')}
    return dict(prompts=len(records),accepted=accepted,rounds=rounds,mean_acceptance=accepted/max(1,rounds),
                generated_tokens=tokens,emitted_tokens_per_round=tokens/max(1,rounds),summed_instance_elapsed_s=seconds,
                pooled_per_instance_tokens_per_second=tokens/seconds,natural_eos_prompts=sum(r['ended_eos'] for r in records),depth=depth,
                conditional_acceptance=[a/r if r else None for a,r in zip(depth['accepted'],depth['reached'])])


def aggregate_sweep(shards,prompts,matrix,certificate):
    require(certificate.get('passed') is True,'Engineering gate did not pass')
    require(certificate['matrix_canonical_sha256']==digest(matrix),'Sweep configuration changed')
    require(len(prompts)==64 and len({str(p['cid']) for p in prompts})==64,'Expected distinct DEV64 prompts')
    require(digest(prompts)==matrix['prompt_sha256']==certificate['prompt_sha256'],'Prompt identity changed')
    checkpoints=matrix['checkpoints'];variants={r['name']:r for r in matrix['variants']};per=matrix['workers_per_checkpoint']
    workers=len(checkpoints)*per
    require(len(shards)==workers and {r['worker'] for r in shards}==set(range(workers)),'Incomplete or duplicate workers')
    identity=('matrix_sha256','matrix_canonical_sha256','code','software','prompt_sha256','weights_audit_sha256','draft_sha256','native_protocol','device_names','verifier_protocol')
    groups={cp['name']:{v:[] for v in variants} for cp in checkpoints};global_outputs={};by_prompt={}
    for shard in shards:
        require(shard.get('complete') is True and shard.get('mode')=='fresh_online' and shard['cap']==2048,'Incomplete/nonformal worker')
        require(all(shard[k]==certificate[k] for k in identity),'Worker identity differs')
        cp=checkpoints[shard['worker']//per]
        require(shard['workers']==workers and shard['workers_per_checkpoint']==per,'Worker partition changed')
        require(shard['checkpoint']==cp['name'] and shard['checkpoint_sha256']==cp['sha256'] and shard['signature']==cp['signature'],'Checkpoint identity changed')
        require(shard['stop_ids']==certificate['stop_ids'] and bool(shard['stop_ids']),'EOS protocol changed')
        stop=set(shard['stop_ids']);expected=set(requests_for(matrix,shard['worker']%per))
        seen=set();responses={}
        for r in shard['records']:
            index=r['prompt_index'];v=r['variant'];key=(index,v)
            require(key in expected and key not in seen,'Unexpected/duplicate result')
            require(r['worker']==shard['worker'] and r['checkpoint']==cp['name'] and str(r['cid'])==str(prompts[index]['cid']),'Prompt/worker allocation changed')
            require(r['method']==variants[v]['method'],'Method differs from pinned variant')
            if matrix.get('selection_protocol_version',1)>=2:
                expected_protocol=certificate['selector_protocols'][cp['signature']].get(v)
                require(r.get('selector_protocol')==expected_protocol,'Selector protocol differs from the certified variant')
            check_record(r,stop)
            if matrix.get('record_proposals'):
                require(isinstance(r.get('proposal_paths_sha256'),str) and re.fullmatch('[0-9a-f]{64}',r['proposal_paths_sha256']),'Invalid proposal-path digest')
            if index in responses:require(r['y']==responses[index],'Paired output IDs differ')
            if index in global_outputs:require(r['y']==global_outputs[index],'Target outputs differ across checkpoints')
            global_outputs[index]=r['y']
            responses[index]=r['y'];seen.add(key);groups[cp['name']][v].append(r)
            by_prompt[cp['name'],index,v]=r
        require(seen==expected,'Missing prompt variant')
    # A reference and its optimized request can run on different instances.
    for cp in checkpoints:
        for i in range(64):
            for a,b in matrix.get('equivalence_pairs',[]):
                left,right=by_prompt[cp['name'],i,a],by_prompt[cp['name'],i,b]
                for key in ('lengths','proposed','accepted','rounds','proposal_paths_sha256'):
                    require(key in left and key in right and left[key]==right[key],'Optimized selector changed proposed paths or acceptance')
    metrics={name:{v:summarize(records) for v,records in group.items()} for name,group in groups.items()}
    best={}
    for cp in checkpoints:
        for variant,scores in metrics[cp['name']].items():
            require(scores['prompts']==64,'Incomplete DEV64 group')
            if variants[variant]['method']!='engram':continue
            result=dict(checkpoint=cp['name'],checkpoint_sha256=cp['sha256'],variant=variant,**scores)
            exp=cp['experiment']
            if exp not in best or (result['mean_acceptance'],result['pooled_per_instance_tokens_per_second'])>(best[exp]['mean_acceptance'],best[exp]['pooled_per_instance_tokens_per_second']):best[exp]=result
    return dict(complete=True,cap=2048,prompts=64,metrics=metrics,best_by_experiment=best,paired_outputs_equal=True,
                optimization_equivalence_pairs=matrix.get('equivalence_pairs',[]),
                identity={k:certificate[k] for k in identity},throughput_scope='Pooled per-instance request time under concurrent workers; not isolated speed or cluster throughput')
