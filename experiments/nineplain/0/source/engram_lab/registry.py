"""Unique immutable local manifests; SFS is artifact storage, never a task-claim lock."""
import json
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from .spec import canonical, load, plan, resolved_id

def source_identity(repository):
    def git(*args):
        return subprocess.run(['git', '-C', str(repository), *args], capture_output=True, text=True, check=False)
    head = git('rev-parse', 'HEAD')
    if head.returncode:
        raise ValueError('Register from a committed Git worktree')
    status = git('status', '--porcelain', '--untracked-files=normal')
    if status.returncode or status.stdout:
        raise ValueError('Commit source/config changes before registering a reproducible run')
    return {'git_commit': head.stdout.strip(), 'dirty': False}

def register(config, directory, repository):
    spec = load(config)
    source = source_identity(repository)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + resolved_id(spec)[:10] + '-' + uuid.uuid4().hex[:8]
    folder = Path(directory) / run_id
    folder.mkdir(parents=True, exist_ok=False)
    record = {'schema_version': 1, 'run_id': run_id, 'stage': 'planned',
              'observed_at': datetime.now(timezone.utc).isoformat(),
              'source': source, 'plan': plan(spec), 'config': spec}
    with (folder / 'manifest.json').open('x', encoding='utf-8') as out:
        out.write(canonical(record) + '\n')
    return record

def records(directory):
    for path in sorted(Path(directory).glob('*/manifest.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        folder = path.parent
        if (folder / 'training-complete.json').exists() or (folder / 'engineering-complete.json').exists():
            record['stage'] = 'succeeded'
        elif list(folder.glob('failed-rank-*.json')):
            record['stage'] = 'failed'
        elif (folder / 'running.json').exists():
            record['stage'] = 'running'
        yield record

def import_inventory(source, destination):
    raw = json.loads(Path(source).read_text(encoding='utf-8'))
    rows = []
    for item in raw['experiments']:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', item['id']):
            raise ValueError('Unsafe legacy experiment identifier')
        rows.append({'id': item['id'], 'stage': 'training_complete' if item['training_complete'] else 'observed_incomplete',
                     'observed_at': raw['observed_at'], 'epochs_recorded': item['epochs_recorded'],
                     'config_sha256': item['config_sha256'], 'legacy_relative_path': 'runs/Engram-search-v1/' + item['id'],
                     'objective': item['config'].get('objective'), 'context_mode': item['config'].get('context_mode'),
                     'status_source': 'shared storage snapshot; not current process health'})
    result = {'schema_version': 1, 'source_kind': 'legacy_storage_snapshot', 'observed_at': raw['observed_at'], 'experiments': rows}
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8') as out:
        out.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result
