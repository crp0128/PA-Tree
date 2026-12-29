"""Fresh online evaluation entry points, protected by hardware validation evidence."""
import importlib.metadata
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoints import load_weights
from .data import file_sha256
from .environment import load_environment
from .model import EngramHead
from .registry import source_identity
from .selection import ReferenceSelector, prepare_inference
from .spec import digest, load, model_signature, science_id


def code_identity():
    root = Path(__file__).resolve().parent
    return {str(path.relative_to(root)): file_sha256(path) for path in sorted(root.rglob('*.py'))}


def prompt_rows(path, expected_sha, formal=True):
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, list):
        raise ValueError('Expected a list of pretokenized prompts')
    rows = []
    for row in raw:
        if (not isinstance(row, dict) or type(row.get('cid')) not in (str, int)
                or not isinstance(row.get('prompt'), list) or not row['prompt']
                or any(type(i) is not int or i < 0 for i in row['prompt'])):
            raise ValueError('Prompts must contain pretokenized nonnegative IDs')
        # Deliberately discard stored y/response or any other answer fields.
        rows.append({'cid': row['cid'], 'prompt': row['prompt']})
    if len({str(row['cid']) for row in rows}) != len(rows) or (formal and len(rows) != 64):
        raise ValueError('Expected distinct prompt IDs, with exactly 64 for formal evaluation')
    if digest(rows) != expected_sha:
        raise ValueError('Prompt-set canonical SHA256 mismatch')
    return rows


def artifact_identity(config, env, formal):
    paths = env['paths']
    if file_sha256(paths['tokenizer_identity']) != config['data']['tokenizer_sha256']:
        raise ValueError('Tokenizer identity changed')
    if file_sha256(paths['teacher_identity']) != config['data']['teacher_model_sha256']:
        raise ValueError('Target identity manifest changed')
    folder = Path(paths['target_weights']).resolve()
    verified = json.loads(Path(paths['teacher_identity']).read_text(encoding='utf-8')).get('files')
    if not isinstance(verified, dict) or not verified:
        raise ValueError('Online target identity requires a files:{relative_path:SHA256} manifest')
    index = json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
    required = set(index.values()) | {'config.json', 'generation_config.json', 'model.safetensors.index.json'}
    if not required.issubset(verified):
        raise ValueError('Target identity manifest must cover all loaded weight shards and model/generation/index config')
    for name in sorted(required):
        path = (folder/name).resolve()
        if not path.is_relative_to(folder) or file_sha256(path) != verified[name]:
            raise ValueError(f'Target file failed identity verification: {name}')
    draft_sha = file_sha256(paths['draft_weights'])
    if formal and config['evaluation'].get('draft_sha256') != draft_sha:
        raise ValueError('Formal evaluation requires evaluation.draft_sha256 to match the frozen DSpine weights')
    return {'teacher_identity': config['data']['teacher_model_sha256'],
            'tokenizer_identity': config['data']['tokenizer_sha256'], 'draft_sha256': draft_sha}


def software_identity():
    names = ('torch', 'torch-npu', 'transformers', 'vllm-ascend', 'triton')
    values = {}
    for name in names:
        try:
            values[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            values[name] = None
    values['machine'] = platform.machine()
    values['cann'] = getattr(torch.version, 'cann', None)
    return values


def allocation_identity(env):
    devices = [env.get('draft_device', 'npu:0'), env.get('target_device', 'npu:1')]
    return {'hostname': socket.gethostname(), 'logical_devices': devices,
            'device_names': [torch.npu.get_device_name(torch.device(device)) for device in devices],
            'visibility': {name: os.environ.get(name) for name in
                           ('ASCEND_RT_VISIBLE_DEVICES', 'ASCEND_VISIBLE_DEVICES', 'RANK', 'LOCAL_RANK')}}


def certificate_identity(config, weights, marker):
    return {'model_signature': model_signature(config), 'decoding': config['decoding'],
            'runtime': config['runtime'], 'weights': weights, 'checkpoint_sha256': file_sha256(marker)}


def check_certificate(path, config, weights, marker):
    if not path:
        raise ValueError('Run validate-online on idle hardware first; formal evaluation requires a matching certificate')
    cert = json.loads(Path(path).read_text(encoding='utf-8'))
    expected = certificate_identity(config, weights, marker)
    if (not cert.get('passed') or cert.get('code') != code_identity()
            or cert.get('software') != software_identity() or cert.get('identity') != expected):
        raise ValueError('Hardware certificate differs in code, software, runtime, model, decoding or checkpoint identity')
    return cert


def build(config, env, marker):
    # Must precede every device selection or Head.to(NPU), as required by vendor registration.
    import torch_npu  # noqa: F401
    recurrent_backend = config['runtime'].get('recurrent_backend', 'vllm_custom')
    if recurrent_backend == 'vllm_custom':
        from vllm_ascend.utils import enable_custom_op
        if not enable_custom_op():
            raise RuntimeError('Ascend custom recurrent op could not be registered')
    if config['runtime']['instance_batch'] != 1:
        raise ValueError('The migrated online adapter currently supports actual instance_batch=1; batch2 port remains pending')
    from .engines.dspine import DSpineProposer
    from .engines.qwen35 import Qwen35Verifier
    from .engines.loop import OnlineLoop
    draft_device = env.get('draft_device', 'npu:0')
    target_device = env.get('target_device', 'npu:1')
    if draft_device == target_device:
        raise ValueError('This verifier adapter requires separate draft and complete-target NPUs')
    torch.npu.set_device(torch.device(draft_device))
    model = EngramHead(config)
    state = load_weights(model, marker, config)
    prepare_inference(model.to(draft_device))
    # The oracle uses ordinary torch arithmetic, independently of both Triton hash kernels.
    for feature in model.branches.values():
        feature.backend = 'torch_reference'
    proposer = DSpineProposer(env['paths']['draft_weights'], env['paths']['target_weights'], draft_device,
                             topk=config['decoding']['topk'])
    verifier = Qwen35Verifier(env['paths']['target_weights'], proposer, target_device,
                             recurrent_backend=recurrent_backend)
    reference = ReferenceSelector(model, config, verifier.stop)
    if config['runtime']['backend'] == 'ascend_npu':
        from .backends.ascend_selector import NPUSelector
        selector = NPUSelector(model, config, verifier.stop)
        for horizon in range(1, 8):
            selector.warm(1, horizon)
    else:
        selector = reference

    def sync():
        torch.npu.synchronize(torch.device(draft_device))
        torch.npu.synchronize(torch.device(target_device))

    loop = OnlineLoop(proposer, verifier, selector, sync, config['runtime'].get('profile_stages', False))
    return loop, model, state, reference


def cache_equal(left, right):
    if not hasattr(left, 'layers'):
        for name in ('conv_states', 'recurrent_states', 'key_cache', 'value_cache'):
            for a, b in zip(getattr(left, name), getattr(right, name)):
                if (a is None) != (b is None) or (a is not None and not torch.equal(a, b)):
                    raise RuntimeError(f'Verifier cache composition differs: {name}')
        return
    for a, b in zip(left.layers, right.layers):
        fields = ('conv_states', 'recurrent_states') if hasattr(a, 'conv_states') else ('keys', 'values')
        for key in fields:
            if not torch.equal(getattr(a, key), getattr(b, key)):
                raise RuntimeError(f'Verifier cache composition differs: {key}')


def verifier_checks(loop, row):
    from .engines.qwen35 import snapshot
    fresh = loop.generate(row, 'native', 16)['y']
    tokens = (fresh+[min(loop.stop)]*8)[:8]
    _, _, initial = loop.verifier.prefill(row['prompt'])
    base = snapshot(initial)
    ga, ha, trial = loop.verifier.verify(tokens, snapshot(base))
    full = snapshot(loop.verifier.commit(trial, len(row['prompt']), 8))
    ga, ha = list(ga), ha.clone()
    gb, hb, trial = loop.verifier.verify(tokens[:3], snapshot(base))
    partial = loop.verifier.commit(trial, len(row['prompt']), 3)
    partial_saved, hb = snapshot(partial), hb.clone()
    gc, hc, trial = loop.verifier.verify(tokens[3:], partial)
    composed = loop.verifier.commit(trial, len(row['prompt'])+3, 5)
    if ga != gb+gc or not torch.equal(ha, torch.cat((hb, hc))):
        raise RuntimeError('Physical8 verifier changed predictions/hidden states under3+5 composition')
    cache_equal(full, composed)
    changed = tokens[:3]+[11, 22, 33, 44, 55]
    g, h, trial = loop.verifier.verify(changed, snapshot(base))
    prefix = loop.verifier.commit(trial, len(row['prompt']), 3)
    if ga[:3] != g[:3] or not torch.equal(ha[:3], h[:3]):
        raise RuntimeError('Rejected future tokens changed accepted-prefix predictions/hidden states')
    cache_equal(partial_saved, prefix)
    return {'composition_3_plus_5_exact': True, 'rejected_future_independent': True,
            'fresh_response_tokens': len(fresh), 'short_response_probe_padded_eos': len(fresh) < 8}


@torch.inference_mode()
def validate_online(config_path, environment_path, marker, output):
    config, env = load(config_path), load_environment(environment_path, 'inference')
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new certificate path')
    source = source_identity(Path(__file__).resolve().parents[2])
    weights = artifact_identity(config, env, formal=False)
    rows = prompt_rows(env['paths']['prompts'], config['evaluation']['prompt_sha256'], formal=True)
    loop, model, state, reference = build(config, env, marker)
    checks = []
    for index in (21, 46):
        row = rows[index]
        cache = verifier_checks(loop, row)
        selected = loop.selector
        native = loop.generate(row, 'native', 128)
        loop.selector = reference
        old = loop.generate(row, 'engram', 128)
        loop.selector = selected
        new = loop.generate(row, 'engram', 128)
        if not native['y'] == old['y'] == new['y']:
            raise RuntimeError('New package native/reference/optimized online responses differ')
        if old['lengths'] != new['lengths'] or old['proposed'] != new['proposed']:
            raise RuntimeError('New selector changed online accepted/proposed lengths')
        checks.append({'prompt_index': index, **cache, 'outputs_equal': True, 'acceptance_lengths_equal': True})
    result = {'passed': True, 'source': source, 'code': code_identity(), 'software': software_identity(),
              'identity': certificate_identity(config, weights, marker),
              'allocation': allocation_identity(env),
              'checks': checks, 'time': time.time(), 'scope': 'New-package engineering equivalence; not online64 quality ranking'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2)
    return result


@torch.inference_mode()
def evaluate(config_path, environment_path, marker, output, certificate=None, worker=0, workers=1, engineering_count=0):
    config, env = load(config_path), load_environment(environment_path, 'inference')
    if not 0 <= worker < workers <= 64 or engineering_count < 0:
        raise ValueError('Invalid worker or engineering limit')
    formal = engineering_count == 0
    source = source_identity(Path(__file__).resolve().parents[2])
    weights = artifact_identity(config, env, formal)
    rows = prompt_rows(env['paths']['prompts'], config['evaluation']['prompt_sha256'], formal=True)
    if formal:
        cert = check_certificate(certificate, config, weights, marker)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    loop, model, state, _ = build(config, env, marker)
    allocation = allocation_identity(env)
    if formal and allocation['device_names'] != cert['allocation']['device_names']:
        raise ValueError('Certificate uses another NPU device type; validate on this hardware first')
    if formal and state.get('engineering'):
        raise ValueError('Engineering-limited training weights cannot be promoted into a formal checkpoint ranking')
    selected = list(range(worker, 64, workers))
    if engineering_count:
        selected = selected[:engineering_count]
    cap = 2048 if formal else 128
    for method in ('native', 'engram'):
        loop.generate(rows[selected[0]], method, 16)
    for index in selected:
        pair = {}
        methods = ('native', 'engram') if index % 2 == 0 else ('engram', 'native')
        for method in methods:
            result = loop.generate(rows[index], method, cap)
            result.update(prompt_index=index, cap=cap)
            with (output/f'{index:02d}-{method}.json').open('x', encoding='utf-8') as out:
                json.dump(result, out)
            pair[method] = result
        if pair['native']['y'] != pair['engram']['y']:
            raise RuntimeError('Paired online responses differ; report not promoted')
        print('ONLINE_PAIR', index, pair['native']['rounds'], pair['engram']['rounds'], flush=True)
    summary = {'complete': True, 'formal': formal, 'worker': worker, 'workers': workers,
               'source': source, 'science_id': science_id(config), 'model_signature': model_signature(config),
               'config': config, 'weights': weights, 'code': code_identity(), 'software': software_identity(),
               'allocation': allocation,
               'checkpoint': {'marker_sha256': file_sha256(marker), 'marker': json.loads(Path(marker).read_text()),
                              'marker_path': str(Path(marker).resolve())},
               'prompt_indices': selected, 'cap': cap, 'time': time.time(),
               'protocol': {'mode': 'fresh_online', 'target': loop.verifier.protocol,
                            'native': 'dspine-fp32-last-write-v1', 'instance_batch': 1,
                            'acceptance_definition': 'accepted_proposals_per_actual_round', 'natural_eos': True}}
    with (output/'complete.json').open('x', encoding='utf-8') as out:
        json.dump(summary, out, indent=2)
    return summary
