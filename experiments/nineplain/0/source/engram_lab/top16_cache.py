"""Verified block caches and reproducible global epoch cursors for Top16 runs."""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from .top16_data import DTYPE, keep_conversations, materialize


SCHEMA = 'engram-top16-block-cache-v1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def cache_paths(root, entry, split):
    if split not in ('train', 'screen'):
        raise ValueError('Expected TRAIN or its fixed SCREEN subset')
    sha = entry['sha256']
    if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError('Invalid source SHA256')
    return Path(root)/sha[:2]/f'{sha}.{split}.npy'


def prepare_file(source_root, cache_root, entry):
    """One writer per source; partial files never count as usable caches."""
    from safetensors.numpy import load_file
    # The sealed data/ alias may itself target a previous job's persistent folder.
    source_root = (Path(source_root)/'data').resolve()
    relative = Path(entry['file']).relative_to('data')
    source = (source_root/relative).resolve()
    if not source.is_relative_to(source_root):
        raise ValueError('Source escapes dataset root')
    train = cache_paths(cache_root, entry, 'train')
    meta = train.with_suffix('.json')
    if meta.exists():
        return validate_file(cache_root, entry, verify_sha=True)
    train.parent.mkdir(parents=True, exist_ok=True)
    lock = train.with_suffix('.lock')
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(fd)
        if source.stat().st_size != entry['bytes'] or digest(source) != entry['sha256']:
            raise ValueError(f'Source identity mismatch: {entry["file"]}')
        blocks = materialize(load_file(str(source)))
        screen = np.zeros(len(blocks), dtype=bool)
        if len(blocks):
            unique, inverse = np.unique(blocks['cid'], return_inverse=True)
            screen = keep_conversations(unique, screening=True)[inverse]
        outputs = {}
        for split, values in [('train', blocks), ('screen', blocks[screen])]:
            expected = entry['splits'][split]
            if len(values) != expected['blocks'] or int(values['length'].sum()) != expected['positions']:
                raise ValueError(f'Block index mismatch: {entry["file"]} {split}')
            path = cache_paths(cache_root, entry, split)
            if path.exists():
                raise FileExistsError(f'Uncommitted cache exists: {path}')
            temporary = path.with_suffix('.npy.partial')
            with temporary.open('xb') as f:
                np.save(f, values, allow_pickle=False)
                f.flush(); os.fsync(f.fileno())
            os.replace(temporary, path)
            outputs[split] = dict(blocks=len(values), positions=int(values['length'].sum()),
                                  sha256=digest(path), bytes=path.stat().st_size)
        record = dict(schema=SCHEMA, source_sha256=entry['sha256'], dtype=DTYPE.descr, outputs=outputs,
                      materializer_sha256=digest(materialize.__code__.co_filename))
        temporary = meta.with_suffix('.json.partial')
        with temporary.open('x') as f:
            json.dump(record, f, separators=(',', ':')); f.flush(); os.fsync(f.fileno())
        os.replace(temporary, meta)
        return record
    finally:
        lock.unlink()


def validate_file(cache_root, entry, verify_sha=False):
    meta = cache_paths(cache_root, entry, 'train').with_suffix('.json')
    record = json.loads(meta.read_text())
    # JSON maps dtype shape tuples to lists; compare its canonical serialized form.
    if (record.get('schema') != SCHEMA or record.get('source_sha256') != entry['sha256']
            or json.dumps(record.get('dtype')) != json.dumps(DTYPE.descr)
            or record.get('materializer_sha256') != digest(materialize.__code__.co_filename)):
        raise ValueError('Cache schema/source identity mismatch')
    for split in ('train', 'screen'):
        path = cache_paths(cache_root, entry, split)
        output = record['outputs'][split]
        expected = entry['splits'][split]
        if (output['blocks'] != expected['blocks'] or output['positions'] != expected['positions']
                or path.stat().st_size != output['bytes']):
            raise ValueError('Cache counts/size mismatch')
        if verify_sha and digest(path) != output['sha256']:
            raise ValueError('Cache SHA256 mismatch')
    return record


class EpochBlocks:
    """Global block order: shuffled shards, then independently shuffled shard rows.

    All ranks share (seed, epoch, cursor); rank partitions slice the same next
    global batch. No distributed sampler padding or dropped epoch tails.
    """
    def __init__(self, index, cache_root, split='train', seed=42, epoch=0, open_files=8, prefix_cache=None):
        if index['schema'] != 'engram-top16-block-index-v1' or split not in ('train', 'screen'):
            raise ValueError('Invalid Top16 index/split')
        if seed < 0 or epoch < 0 or open_files < 1:
            raise ValueError('Invalid epoch configuration')
        self.root, self.split, self.seed, self.epoch = Path(cache_root), split, seed, epoch
        if prefix_cache is not None and split != 'train':
            raise ValueError('Extended prefixes are available only on TRAIN')
        self.prefix_cache = Path(prefix_cache) if prefix_cache is not None else None
        self.dtype = DTYPE if self.prefix_cache is None else np.dtype(DTYPE.descr+[('prefix40','<i4',(40,))])
        self.entries = index['files']
        self.order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(self.entries))
        self.ends = np.cumsum([self.entries[int(i)]['splits'][split]['blocks'] for i in self.order], dtype=np.int64)
        self.total = int(self.ends[-1]) if len(self.ends) else 0
        if self.total != index['totals'][split]['blocks']:
            raise ValueError('Index total mismatch')
        self.handles, self.open_files = OrderedDict(), open_files

    def _open(self, file_index):
        if file_index not in self.handles:
            entry = self.entries[file_index]
            validate_file(self.root, entry)
            values = np.load(cache_paths(self.root, entry, self.split), mmap_mode='r', allow_pickle=False)
            if values.dtype != DTYPE or values.shape != (entry['splits'][self.split]['blocks'],):
                raise ValueError('Cache dtype/shape mismatch')
            permutation = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, file_index, 1])).permutation(len(values))
            prefix = None
            if self.prefix_cache is not None:
                key = entry['sha256']
                prefix = np.load(self.prefix_cache/key[:2]/f'{key}.prefix40.npy', mmap_mode='r', allow_pickle=False)
                if prefix.dtype != np.dtype('<i4') or prefix.shape != (len(values),40):
                    raise ValueError('Extended prefix dtype/shape mismatch')
            self.handles[file_index] = values, permutation, prefix
            if len(self.handles) > self.open_files:
                _, (old, _, old_prefix) = self.handles.popitem(last=False)
                old._mmap.close()
                if old_prefix is not None:
                    old_prefix._mmap.close()
        self.handles.move_to_end(file_index)
        return self.handles[file_index]

    def close(self):
        for values, _, prefix in self.handles.values():
            values._mmap.close()
            if prefix is not None:
                prefix._mmap.close()
        self.handles.clear()

    def read(self, cursor, count):
        if cursor < 0 or cursor > self.total or count < 0:
            raise ValueError('Invalid global block cursor/count')
        count = min(count, self.total-cursor)
        result = np.empty(count, dtype=self.dtype)
        written = 0
        while written < count:
            slot = int(np.searchsorted(self.ends, cursor, side='right'))
            first = int(self.ends[slot-1]) if slot else 0
            take = min(count-written, int(self.ends[slot])-cursor)
            values, permutation, prefix = self._open(int(self.order[slot]))
            selected = permutation[cursor-first:cursor-first+take]
            batch = result[written:written+take]
            if prefix is None:
                batch[:] = values[selected]
            else:
                rows = values[selected]
                for name in DTYPE.names:
                    batch[name] = rows[name]
                batch['prefix40'] = prefix[selected]
            cursor += take; written += take
        return result

class BalancedEpochBlocks:
    def __init__(self, primary, secondary, phase):
        if primary.total!=secondary.total or primary.dtype!=secondary.dtype:
            raise ValueError('Mixed epoch streams require matching size and dtype')
        self.primary,self.secondary,self.phase=primary,secondary,phase
        self.total,self.dtype=primary.total,primary.dtype

    def read(self,cursor,count):
        if cursor<0 or cursor>self.total or count<0:
            raise ValueError('Invalid mixed cursor/count')
        end=min(cursor+count,self.total)
        n=np.empty(end-cursor,dtype=self.dtype)
        first=(1-self.phase+cursor)//2
        last=(1-self.phase+end)//2
        parity=(cursor+self.phase)%2
        if last>first:
            n[parity::2]=self.primary.read(first,last-first)
        secondary_first=cursor-first
        secondary_last=end-last
        if secondary_last>secondary_first:
            n[1-parity::2]=self.secondary.read(secondary_first,secondary_last-secondary_first)
            n['u'][1-parity::2]*=0.9079351672831442
        return n

    def close(self):
        self.primary.close()
        self.secondary.close()
