"""Resolved experiment identity; no hardware imports or hidden config inheritance."""
import hashlib
import json
import math
import re
from pathlib import Path

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def positive_int(value):
    return type(value) is int and value > 0

def validate(spec):
    require(isinstance(spec, dict), 'Expected an experiment object')
    require(spec.get('schema_version') == 1, 'Expected schema_version=1')
    require(isinstance(spec.get('name'), str) and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', spec['name']), 'Unsafe experiment name')
    required = {'schema_version', 'name', 'model', 'objective', 'data', 'training', 'decoding', 'evaluation', 'runtime'}
    require(set(spec) == required, 'Experiment fields must exactly match schema v1')
    features = spec['model'].get('features', [])
    require(isinstance(features, list) and features, 'At least one model feature is required')
    names = []
    for feature in features:
        require(set(feature) == {'name', 'context', 'ngram', 'hash_scheme', 'buckets_per_hash', 'hash_heads', 'embedding_dim'}, 'Unknown/missing feature field')
        names.append(feature['name'])
        require(feature['context'] in ('rolling', 'real_anchor2_local2'), 'Unsupported feature context')
        require(type(feature['ngram']) is int and 2 <= feature['ngram'] <= 5, 'ngram must be 2..5')
        if feature['context'] == 'real_anchor2_local2':
            require(feature['ngram'] == 5, 'Real-anchor2 + local2 is a five-token feature')
        expected = 'independent_seed_fold_v1' if feature['ngram'] == 5 else 'fold_then_salt_v1'
        require(feature['hash_scheme'] == expected, 'Hash scheme differs from this feature contract')
        bucket = feature['buckets_per_hash']
        require(positive_int(bucket) and bucket & (bucket - 1) == 0, 'Buckets must be a positive power of two')
        require(positive_int(feature['hash_heads']) and positive_int(feature['embedding_dim']), 'Invalid embedding layout')
        require(feature['hash_heads'] * bucket < 2**31, 'Table indices must fit signed int32')
    require(len(names) == len(set(names)), 'Duplicate feature names')
    require(spec['model'].get('mix') == 'learned_convex', 'Expected learned_convex mixing')
    require(spec['model'].get('normalization') == 'rms_fp32_eps1e-6', 'Normalization must be explicit')
    objective = spec['objective']
    require(objective.get('name') in ('position_ce', 'prefix7_suffix', 'soft_hard_dpace'), 'Unsupported objective')
    has_anchor = any(f['context'] == 'real_anchor2_local2' for f in features)
    require(objective.get('anchor_policy') in ('none', 'suffix_start', 'fixed_round'), 'Explicit anchor policy is required')
    require((objective['anchor_policy'] != 'none') == has_anchor, 'Anchor policy and features disagree')
    weights = ('soft_ce_weight', 'hard_ce_weight', 'prefix_weight', 'suffix_weight')
    for field in weights:
        if field in objective:
            require(type(objective[field]) in (int, float) and math.isfinite(objective[field]) and objective[field] >= 0, f'Invalid {field}')
    require(objective.get('weighting', 'dpace') in ('plain', 'dpace'), 'Unknown hard-CE weighting')
    require(type(objective.get('smoothing', .5)) in (int, float) and 0 <= objective.get('smoothing', .5) <= 1, 'Invalid D-PACE smoothing')
    for field in ('manifest_sha256', 'tokenizer_sha256', 'teacher_model_sha256'):
        require(isinstance(spec['data'].get(field), str) and re.fullmatch('[0-9a-f]{64}', spec['data'][field]), f'Expected real {field}')
    train = spec['training']
    for key in ('epochs', 'world_size', 'global_blocks', 'micro_blocks', 'horizon', 'topk'):
        require(positive_int(train.get(key)), f'{key} must be positive')
    require(train['horizon'] == 7 and train['topk'] == 8, 'Current training contract is seven-token blocks with Top8')
    require(train['global_blocks'] % train['world_size'] == 0, 'Global blocks must divide across ranks')
    require(train['global_blocks'] // train['world_size'] % train['micro_blocks'] == 0, 'Microbatch must divide local batch')
    for key in ('table_lr', 'mlp_lr'):
        require(type(train.get(key)) in (int, float) and math.isfinite(train[key]) and train[key] > 0, f'Invalid {key}')
    initial = train.get('initialization', {'mode': 'random'})
    require(initial.get('mode') in ('random', 'legacy_common', 'checkpoint'), 'Unknown initialization mode')
    if initial['mode'] != 'random':
        require(isinstance(initial.get('sha256'), str) and re.fullmatch('[0-9a-f]{64}', initial['sha256']), 'Initial checkpoint SHA256 required')
    require(0 <= train.get('warmup_fraction', .02) <= 1 and 0 <= train.get('cosine_floor', .1) <= 1, 'Invalid LR schedule')
    require(train.get('gradient_clip', 1.) > 0, 'gradient_clip must be positive')
    decode = spec['decoding']
    require(decode.get('serial_correction') is False, 'Engram replacement experiment must disable serial correction')
    require(decode.get('selector') in ('greedy', 'dp'), 'Unknown selector')
    require(decode.get('topk') == 8 and decode.get('proposal_steps') == 7, 'Online contract is Top8/seven proposals')
    require(type(decode.get('alpha')) in (int, float) and math.isfinite(decode['alpha']) and 0 <= decode['alpha'] <= 1, 'Invalid alpha')
    ev = spec['evaluation']
    require(ev.get('mode') == 'fresh_online' and ev.get('natural_eos') is True, 'Quality evaluation must use fresh online generation and natural EOS')
    require(ev.get('native_control') == 'pinned_fp32_serial', 'Pinned native serial control is required')
    require(ev.get('prompts') == 64 and ev.get('max_new_tokens') == 2048, 'Formal evaluation requires 64 prompts with cap2048')
    require(isinstance(ev.get('prompt_sha256'), str) and re.fullmatch('[0-9a-f]{64}', ev['prompt_sha256']), 'Expected actual prompt-set SHA256')
    require(ev.get('select_checkpoint') == 'best_online_acceptance', 'Checkpoint selection must compare each run best online result')
    runtime = spec['runtime']
    require(runtime.get('backend') in ('torch_reference', 'ascend_npu'), 'Unsupported backend')
    require(positive_int(runtime.get('instance_batch')), 'Expected actual per-instance batch')
    require(runtime.get('precision') == {'master': 'fp32', 'table': 'bf16', 'mlp': 'bf16', 'dp': 'fp32'}, 'Precision contract must be explicit')
    require(isinstance(runtime.get('optimization'), str) and runtime['optimization'], 'Optimization implementation required')
    canonical(spec)
    return spec

def load(path):
    return validate(json.loads(Path(path).read_text(encoding='utf-8-sig')))

def model_signature(spec):
    return digest(spec['model'])

def science_id(spec):
    return digest({k: spec[k] for k in ('model', 'objective', 'data', 'training', 'decoding', 'evaluation')})

def resolved_id(spec):
    return digest(spec)

def plan(spec):
    validate(spec)
    train = spec['training']
    order = max(2 if f['context'] == 'real_anchor2_local2' else f['ngram'] - 1 for f in spec['model']['features'])
    return {
        'name': spec['name'], 'model_signature': model_signature(spec),
        'science_id': science_id(spec), 'resolved_id': resolved_id(spec),
        'dp_order': order, 'max_dp_states': spec['decoding']['topk'] ** min(order, 6),
        'global_blocks': train['global_blocks'],
        'max_positions_per_step': train['global_blocks'] * train['horizon'],
        'actual_positions': 'Sum of valid lengths; max positions is an upper bound',
        'gradient_accumulation': train['global_blocks'] // train['world_size'] // train['micro_blocks'],
        'world_size': train['world_size'], 'instance_batch': spec['runtime']['instance_batch'],
    }

def compatible_checkpoint(spec, checkpoint):
    require(checkpoint.get('model_signature') == model_signature(spec), 'Checkpoint feature/hash/memory signature mismatch')
    for key in ('tokenizer_sha256', 'teacher_model_sha256'):
        require(checkpoint.get(key) == spec['data'][key], f'Checkpoint {key} mismatch')

def comparable_evaluations(left, right):
    keys = ('prompt_sha256', 'target_protocol', 'native_protocol', 'max_new_tokens',
            'mode', 'natural_eos', 'topk', 'proposal_steps', 'acceptance_definition')
    require(all(key in left and key in right for key in keys), 'Missing evaluation identity')
    require(left['mode'] == right['mode'] == 'fresh_online', 'Replay is not an online quality result')
    require(all(left[key] == right[key] for key in keys), 'Evaluation protocols differ; compare paired controls within each protocol')
