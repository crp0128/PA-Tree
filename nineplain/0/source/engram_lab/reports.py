"""Complete paired-online reports and per-run best-epoch selection. No device imports."""
import hashlib
import json
import math
from pathlib import Path

from .spec import comparable_evaluations


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as out:
        json.dump(value, out, indent=2, allow_nan=False)


def valid_record(row, index, method, cap):
    y, accepted, proposed = row['y'], row['lengths'], row['proposed']
    if (row.get('prompt_index') != index or row.get('method') != method or row.get('cap') != cap
            or not y or len(y) > cap or any(type(x) is not int or x < 0 for x in y)
            or len(accepted) != len(proposed) or row['rounds'] != len(accepted)
            or any(type(a) is not int or type(p) is not int or not 0 <= a <= p <= 7 or p < 1
                   for a, p in zip(accepted, proposed))
            or row['accepted'] != sum(accepted) or row['generated_tokens'] != len(y)
            or row['output_sha256'] != hashlib.sha256(','.join(map(str, y)).encode()).hexdigest()
            or not math.isfinite(row['elapsed_s']) or row['elapsed_s'] <= 0
            or type(row['ended_eos']) is not bool or (len(y) < cap and not row['ended_eos'])):
        raise ValueError(f'Incomplete or inconsistent online result: {index}/{method}')
    # Each speculative round emits its accepted prefix and at most one verified correction/bonus.
    if not sum(accepted) <= len(y)-1 <= sum(accepted)+len(accepted):
        raise ValueError('Online emission count differs from actual accepted rounds')


def metrics(rows):
    rounds = sum(row['rounds'] for row in rows)
    accepted = sum(row['accepted'] for row in rows)
    tokens = sum(row['generated_tokens'] for row in rows)
    elapsed = sum(row['elapsed_s'] for row in rows)
    return {'prompts': len(rows), 'rounds': rounds, 'accepted_proposals': accepted, 'generated_tokens': tokens,
            'mean_acceptance': accepted/rounds if rounds else 0.,
            'emitted_tokens_per_round': (tokens-len(rows))/rounds if rounds else 0.,
            'mean_instance_tokens_per_second': tokens/elapsed,
            'sum_instance_elapsed_s': elapsed,
            'prefix_survival': [
                {'step': j, 'accepted_rounds': sum(a >= j for row in rows for a in row['lengths']),
                 'eligible_rounds': sum(p >= j for row in rows for p in row['proposed'])}
                for j in range(1, 8)],
            'throughput_scope': 'sum(tokens)/sum(instance wall time); not concurrent system throughput'}


def aggregate(directories, output):
    summaries, all_rows = [], {'native': [], 'engram': []}
    baseline, seen_workers, seen_indices = None, set(), set()
    for directory in directories:
        folder = Path(directory)
        summary = read(folder/'complete.json')
        if not summary.get('complete') or not summary.get('formal') or summary.get('cap') != 2048:
            raise ValueError('Only completed formal 64-prompt evaluations can enter a quality report')
        keys = ('source', 'science_id', 'model_signature', 'config', 'weights', 'code', 'software',
                'checkpoint', 'cap', 'protocol', 'workers')
        identity = {k: summary[k] for k in keys}
        identity['device_names'] = summary['allocation']['device_names']
        # Workers may mount the same verified checkpoint at different paths.
        identity['checkpoint'] = {k: v for k, v in summary['checkpoint'].items() if k != 'marker_path'}
        if baseline is None:
            baseline = identity
        elif identity != baseline:
            raise ValueError('Workers differ in checkpoint, source, configuration or evaluation protocol')
        worker, workers = summary['worker'], summary['workers']
        if not 0 <= worker < workers <= 64 or worker in seen_workers:
            raise ValueError('Duplicate or invalid worker partition')
        seen_workers.add(worker)
        indices = summary['prompt_indices']
        if indices != list(range(worker, 64, workers)):
            raise ValueError('Worker did not finish its complete static prompt partition')
        for index in indices:
            if index in seen_indices:
                raise ValueError('Duplicate prompt in online report')
            seen_indices.add(index)
            pair = {m: read(folder/f'{index:02d}-{m}.json') for m in all_rows}
            for method, row in pair.items():
                valid_record(row, index, method, 2048)
                all_rows[method].append(row)
            if pair['native']['cid'] != pair['engram']['cid'] or pair['native']['y'] != pair['engram']['y']:
                raise ValueError('Paired target responses differ; quality ranking is invalid')
        summaries.append({'directory': str(folder.resolve()), 'allocation': summary['allocation'],
                          'completion_sha256': hashlib.sha256((folder/'complete.json').read_bytes()).hexdigest()})
    if baseline is None or seen_indices != set(range(64)) or seen_workers != set(range(baseline['workers'])):
        raise ValueError('Online report requires all workers and all 64 distinct prompts')
    config, protocol = baseline['config'], baseline['protocol']
    if (protocol.get('mode') != 'fresh_online' or protocol.get('natural_eos') is not True
            or protocol.get('native') != 'dspine-fp32-last-write-v1'):
        raise ValueError('Expected fresh online target validation with pinned native serial control')
    identity = {'prompt_sha256': config['evaluation']['prompt_sha256'], 'target_protocol': protocol['target'],
                'native_protocol': protocol['native'], 'max_new_tokens': 2048, 'mode': 'fresh_online',
                'natural_eos': True, 'topk': config['decoding']['topk'],
                'proposal_steps': config['decoding']['proposal_steps'],
                'acceptance_definition': protocol['acceptance_definition'], 'weights': baseline['weights'],
                'instance_batch': protocol['instance_batch'], 'precision': config['runtime']['precision'],
                'device_names': baseline['device_names'],
                'profile_stages': config['runtime'].get('profile_stages', False)}
    values = {method: metrics(rows) for method, rows in all_rows.items()}
    result = {'complete': True, 'formal': True, **baseline, 'evaluation_identity': identity,
              'workers_evidence': summaries, 'metrics': values,
              'paired_acceptance_delta': values['engram']['mean_acceptance']-values['native']['mean_acceptance'],
              'paired_speed_ratio': values['engram']['mean_instance_tokens_per_second']/values['native']['mean_instance_tokens_per_second']}
    write(output, result)
    return result


def select_best(paths, output):
    reports = [(Path(path), read(path)) for path in paths]
    if not reports:
        raise ValueError('Provide complete epoch reports')
    first = reports[0][1]
    run_id = (first['checkpoint']['marker'].get('provenance') or {}).get('training_run_id')
    if not run_id:
        raise ValueError('Best-epoch selection requires an identified training run')
    epochs, entries = set(), []
    for path, report in reports:
        if not report.get('complete') or not report.get('formal'):
            raise ValueError('Checkpoint ranking requires completed formal online reports')
        comparable_evaluations(first['evaluation_identity'], report['evaluation_identity'])
        if (report['science_id'] != first['science_id'] or report['evaluation_identity'] != first['evaluation_identity']
                or report['software'] != first['software'] or report['code'] != first['code']):
            raise ValueError('Best-epoch selection requires one experiment and matching online execution protocol')
        marker = report['checkpoint']['marker']
        if (marker.get('provenance') or {}).get('training_run_id') != run_id:
            raise ValueError('Do not combine epochs from different training runs')
        epoch = marker['epoch']
        if (marker.get('engineering') or epoch in epochs or not 1 <= epoch <= first['config']['training']['epochs']
                or (marker.get('provenance') or {}).get('training_under_current_config') is False):
            raise ValueError('Duplicate, engineering or converted-only checkpoint is not a trained epoch candidate')
        epochs.add(epoch)
        entries.append({'epoch': epoch, 'checkpoint': report['checkpoint'],
                        'report': str(path.resolve()), 'report_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'acceptance': report['metrics']['engram']['mean_acceptance'],
                        'tokens_per_second': report['metrics']['engram']['mean_instance_tokens_per_second']})
    if epochs != set(range(1, first['config']['training']['epochs']+1)):
        raise ValueError('Evaluate every configured epoch before selecting best')
    best = max(entries, key=lambda e: (e['acceptance'], e['tokens_per_second'], -e['epoch']))
    result = {'science_id': first['science_id'], 'training_run_id': run_id,
              'criterion': 'highest online mean acceptance; speed then earlier epoch break ties',
              'best': best, 'all_epochs': sorted(entries, key=lambda e: e['epoch']),
              'cleanup_candidates': [e['checkpoint'] for e in entries if e is not best],
              'deleted_artifacts': False}
    write(output, result)
    return result
