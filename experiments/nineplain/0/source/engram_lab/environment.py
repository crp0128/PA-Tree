"""Machine-specific paths are kept outside the scientific experiment config."""
import json
import tomllib
from pathlib import Path

from .data import file_sha256


def load_environment(path, purpose='training'):
    if purpose not in ('training', 'inference'):
        raise ValueError('Expected training or inference environment')
    path = Path(path).resolve()
    text = path.read_text(encoding='utf-8-sig')
    env = json.loads(text) if path.suffix == '.json' else tomllib.loads(text)
    paths = env.get('paths', {})
    required = (('dataset_manifest', 'block_cache', 'tokenizer_identity', 'teacher_identity') if purpose == 'training'
                else ('target_weights', 'draft_weights', 'prompts', 'tokenizer_identity', 'teacher_identity'))
    for key in required:
        if not paths.get(key):
            raise ValueError(f'Environment requires paths.{key}')
    for key, value in paths.items():
        p = Path(value).expanduser()
        paths[key] = str(p if p.is_absolute() else path.parent / p)
    return env


def preflight(config, environment):
    from .data import Blocks
    paths = environment['paths']
    for key, identity in [('dataset_manifest', 'manifest_sha256'),
                          ('tokenizer_identity', 'tokenizer_sha256'),
                          ('teacher_identity', 'teacher_model_sha256')]:
        if file_sha256(paths[key]) != config['data'][identity]:
            raise ValueError(f'{key} identity differs from experiment configuration')
    data = Blocks(paths['dataset_manifest'], paths['block_cache'], config['data']['manifest_sha256'])
    initialization = config['training'].get('initialization', {'mode': 'random'})
    if initialization['mode'] != 'random':
        path = paths.get('initial_checkpoint')
        if not path or file_sha256(path) != initialization['sha256']:
            raise ValueError('Initial checkpoint is missing or has another SHA256')
    # Check cache schema/values before initializing accelerators or distributed collectives.
    data.get(0, min(2, data.meta['blocks']))
    return data
