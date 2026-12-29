"""Fail-closed paired conversation analysis for the preregistered blind study."""
import numpy as np
from .phase1_reports import check_record,summarize


def analyze_study(study,prompts,shards,certificate,protocol):
    names=[v['name'] for v in study['variants']]
    if len(prompts)!=study['count'] or not certificate.get('passed'):
        raise ValueError('Missing cohort or engineering pass')
    if len(shards)!=study['workers'] or {s['worker'] for s in shards}!=set(range(study['workers'])):
        raise ValueError('Missing/duplicate workers')
    grouped={n:{} for n in names};identity=('study_sha256','code','software','prompt_sha256','native_protocol','device_names','verifier_protocol')
    for shard in shards:
        if not shard['complete'] or any(shard[k]!=certificate[k] for k in identity):
            raise ValueError('Changed worker identity or incomplete worker')
        for row in shard['records']:
            index=row['prompt_index'];name=row['variant']
            if name not in grouped or not 0<=index<len(prompts) or row['cid']!=prompts[index]['cid'] or index%study['workers']!=shard['worker']:
                raise ValueError('Wrong cohort, case or worker assignment')
            if index in grouped[name]:raise ValueError('Duplicate prompt/case')
            expected=next(v for v in study['variants'] if v['name']==name)
            if row['topk']!=expected.get('topk',16) or row['method']!=expected['method']:
                raise ValueError('Wrong candidate width/method')
            check_record(row,shard['stop_ids'],topks=(8,16));grouped[name][index]=row
    if any(set(g)!=set(range(len(prompts))) for g in grouped.values()):raise ValueError('Missing prompt/case')
    for i in range(len(prompts)):
        if any(grouped[n][i]['y']!=grouped[names[0]][i]['y'] for n in names):
            raise ValueError('Paired target outputs differ')
        for a,b in study.get('equivalence_pairs',[]):
            for key in ('lengths','proposed','accepted','rounds','selector_paths_sha256','proposal_paths_sha256'):
                if key not in grouped[a][i] or key not in grouped[b][i] or grouped[a][i][key]!=grouped[b][i][key]:
                    raise ValueError('Optimized implementation changed full selector/proposal paths or acceptance')
    metrics={n:summarize([grouped[n][i] for i in range(len(prompts))]) for n in names}
    cfg=protocol['bootstrap'];draws=np.random.default_rng(cfg['seed']).integers(0,len(prompts),size=(cfg['replicates'],len(prompts)))
    samples={}
    for name in names:
        accepted=np.array([grouped[name][i]['accepted'] for i in range(len(prompts))],dtype=np.float64)
        rounds=np.array([grouped[name][i]['rounds'] for i in range(len(prompts))],dtype=np.float64)
        samples[name]=accepted[draws].sum(1)/rounds[draws].sum(1)
    comparisons={}
    for contrast in protocol['primary_contrasts']+protocol['secondary_contrasts']:
        a,b=contrast.split(' minus ');delta=samples[a]-samples[b]
        comparisons[contrast]=dict(delta_al=metrics[a]['mean_acceptance']-metrics[b]['mean_acceptance'],
            paired_cid_percentile_ci95=np.quantile(delta,[.025,.975]).tolist(),
            paired_cid_percentile_ci975=np.quantile(delta,[.0125,.9875]).tolist(),
            primary=contrast in protocol['primary_contrasts'])
    if len(protocol['primary_contrasts'])!=2:raise ValueError('Changed preregistered primary family')
    passed=all(comparisons[n]['paired_cid_percentile_ci975'][0]>0 for n in protocol['primary_contrasts'])
    return dict(complete=True,cohort_count=len(prompts),paired_outputs_equal=True,metrics=metrics,
                equivalence_pairs_verified=study.get('equivalence_pairs',[]),
                comparisons=comparisons,primary_familywise95_al_gate_passed=passed,bootstrap=cfg,
                gate_scope='Two preregistered AL contrasts, Bonferroni two-sided97.5% percentile intervals. Not isolated C1 speed or independent repeated hardware measurements.',
                test_tuning_performed=False)
