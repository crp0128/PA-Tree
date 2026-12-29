"""One independently verifiable checkpoint per epoch, without implicit continuation."""
import json
import uuid
from pathlib import Path

import torch

from .data import file_sha256
from .spec import compatible_checkpoint, model_signature


def save(folder, model, optimizer, config, epoch, step, source, engineering=False, provenance=None):
    folder = Path(folder)
    filename = f'epoch-{epoch:02d}-{uuid.uuid4().hex[:8]}.pt'
    path = folder / filename
    state = {
        'schema_version': 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict() if optimizer else None,
        'config': config, 'epoch': epoch, 'step': step, 'source': source,
        'model_signature': model_signature(config),
        'tokenizer_sha256': config['data']['tokenizer_sha256'],
        'teacher_model_sha256': config['data']['teacher_model_sha256'],
        'engineering': engineering,
        'provenance': provenance,
    }
    with path.open('xb') as output:
        torch.save(state, output)
    record = {k: state[k] for k in ('schema_version', 'epoch', 'step', 'source', 'model_signature',
                                     'tokenizer_sha256', 'teacher_model_sha256', 'engineering', 'provenance')}
    record.update(file=filename, bytes=path.stat().st_size, sha256=file_sha256(path))
    marker = folder / (filename + '.json')
    with marker.open('x', encoding='utf-8') as output:
        json.dump(record, output, indent=2)
    return record


def load_weights(model, marker, config):
    marker = Path(marker)
    record = json.loads(marker.read_text(encoding='utf-8'))
    compatible_checkpoint(config, record)
    path = (marker.parent / record['file']).resolve()
    if not path.is_relative_to(marker.parent.resolve()):
        raise ValueError('Checkpoint marker points outside its artifact directory')
    if path.stat().st_size != record['bytes'] or file_sha256(path) != record['sha256']:
        raise ValueError('Checkpoint size/SHA256 mismatch')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    compatible_checkpoint(config, state)
    if any(record.get(key) != state.get(key) for key in ('schema_version', 'epoch', 'step', 'source', 'engineering', 'provenance')):
        raise ValueError('Checkpoint marker metadata differs from the verified checkpoint state')
    model.load_state_dict(state['model'], strict=True)
    return state


def convert_legacy(path, expected_sha, config, output):
    from .model import EngramHead, load_legacy_weights
    from .registry import source_identity
    from .spec import digest
    path, output = Path(path), Path(output)
    if file_sha256(path) != expected_sha:
        raise ValueError('Legacy checkpoint SHA256 mismatch')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    old = state['config']
    if old.get('hash_scheme') not in (None, 'fold_then_salt_v1', 'v1-uint32-murmur-finalizer'):
        raise ValueError('Legacy hash scheme differs; independent-hash weights cannot use folded indices')
    features = config['model']['features']
    orders = [f['ngram'] for f in features]
    if len(orders) != len(set(orders)) or old.get('orders') != orders:
        raise ValueError('Legacy branch set differs; cannot infer custom feature combinations')
    for f in features:
        n = f['ngram']
        if (old.get('buckets', {}).get(str(n)) != f['buckets_per_hash']
                or old.get('hash_heads') != f['hash_heads']
                or old.get('embedding_dim') != f['embedding_dim']):
            raise ValueError('Legacy hash/memory layout differs')
        if n == 5:
            if old.get('fifth_hash_protocol') != 'four-independent-seeds-before-token-fold-v1':
                raise ValueError('Unknown legacy fifth-feature hash protocol')
            expected = 'anchor' if f['context'] == 'real_anchor2_local2' else 'rolling'
            if old.get('context_mode') != expected:
                raise ValueError('Legacy fifth-feature context differs')
    source = source_identity(Path(__file__).resolve().parents[2])
    model = EngramHead(config)
    load_legacy_weights(model, state['model'])
    output.mkdir(parents=True, exist_ok=False)
    return save(output, model, None, config, 0, 0, source, provenance={
        'kind': 'legacy_weight_conversion', 'source_sha256': expected_sha,
        'legacy_config_sha256': digest(old), 'legacy_step': state['step'],
        'training_under_current_config': False, 'optimizer_imported': False,
    })
