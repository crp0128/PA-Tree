"""Portable access to the existing verified teacher-Top8 seven-token cache."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

BLOCK_DTYPE = np.dtype([
    ('seq', '<i4', (11,)), ('c', '<i4', (7, 8)),
    ('lp', '<f2', (7, 8)), ('length', '<i4'),
])


def file_sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


class Blocks:
    def __init__(self, manifest, cache, expected_sha256, epoch=0):
        self.path = Path(manifest)
        if file_sha256(self.path) != expected_sha256:
            raise ValueError('Dataset manifest SHA256 mismatch')
        self.meta = json.loads(self.path.read_text(encoding='utf-8'))
        self.cache = Path(cache)
        self.files = list(self.meta['files'])
        if not self.files or any(len(row) < 4 or int(row[2]) <= 0 for row in self.files):
            raise ValueError('Expected nonempty legacy full-manifest file entries')
        for _, sha, *_ in self.files:
            if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
                raise ValueError('Invalid cache identity')
        if sum(int(row[2]) for row in self.files) != self.meta['blocks']:
            raise ValueError('Dataset block totals disagree')
        if sum(int(row[3]) for row in self.files) != self.meta['response_tokens']:
            raise ValueError('Dataset valid-position totals disagree')
        np.random.default_rng(42 + epoch).shuffle(self.files)
        self.ends = np.cumsum([r[2] for r in self.files])
        self.epoch = epoch

    @lru_cache(maxsize=6)
    def read(self, sha, count):
        path = self.cache / (sha + '.npy')
        if not path.exists():
            raise FileNotFoundError(f'Prepare the seven-token cache first: {path}')
        data = np.load(path, mmap_mode='r', allow_pickle=False)
        if data.dtype != BLOCK_DTYPE or len(data) != count:
            raise ValueError(f'Cache schema/count mismatch: {path}')
        order = np.random.default_rng(42 + self.epoch + int(sha[:8], 16)).permutation(count)
        return data[order]

    def get(self, start, count):
        if start < 0 or count < 1 or start + count > self.meta['blocks']:
            raise ValueError('Batch outside dataset')
        chunks = []
        while count:
            i = int(np.searchsorted(self.ends, start, side='right'))
            _, sha, size, *_ = self.files[i]
            offset = start - (int(self.ends[i - 1]) if i else 0)
            take = min(count, size - offset)
            chunks.append(self.read(sha, size)[offset:offset + take])
            start += take
            count -= take
        result = np.concatenate(chunks)
        lengths = result['length']
        active = np.arange(7)[None, :] < lengths[:, None]
        if (lengths < 1).any() or (lengths > 7).any() or not np.isfinite(result['lp']).all():
            raise ValueError('Invalid teacher block lengths/logprobs')
        if (result['seq'][:, 4:][active] < 0).any() or (result['c'] < 0).any():
            raise ValueError('Invalid token IDs in supervised positions/candidates')
        return result


def prepare_file(source, entry, cache):
    """Materialize one existing safetensors shard; no model generation."""
    from safetensors import safe_open
    name, sha, count, positions, *_ = entry
    source = Path(source).resolve()
    path = (source / name).resolve()
    if not path.is_relative_to(source) or file_sha256(path) != sha:
        raise ValueError('Source shard escaped root or failed SHA256 check')
    dest = Path(cache) / (sha + '.npy')
    if dest.exists():
        array = np.load(dest, mmap_mode='r', allow_pickle=False)
        if array.dtype != BLOCK_DTYPE or len(array) != count:
            raise ValueError(f'Existing cache differs: {dest}')
        return
    with safe_open(path, framework='numpy') as tensors:
        cids = tensors.get_tensor('conversation_id')
        offsets = tensors.get_tensor('sequence_offsets')
        response = tensors.get_tensor('response_offsets')
        starts = tensors.get_tensor('response_start')
        ids = tensors.get_tensor('input_ids')
        candidates = tensors.get_tensor('teacher_top8_ids')
        lp = tensors.get_tensor('teacher_top8_logprobs')
    keep = np.array([int.from_bytes(hashlib.sha256(f'42/{int(cid)}'.encode()).digest()[:8], 'big') % 10000 >= 200 for cid in cids])
    lengths = np.diff(response)
    repeats = np.where(keep, (lengths + 6) // 7, 0)
    row = np.repeat(np.arange(len(cids)), repeats)
    within = np.arange(len(row)) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    first = offsets[row] + starts[row] + 7 * within
    size = np.minimum(7, lengths[row] - 7 * within)
    if len(row) != count or int(size.sum()) != positions:
        raise ValueError('Materialized counts differ from sealed manifest')
    pos = first[:, None] + np.arange(-4, 7)[None, :]
    valid = (pos >= offsets[row, None]) & (pos < offsets[row + 1, None])
    result = np.empty(count, dtype=BLOCK_DTYPE)
    result['seq'] = np.where(valid, ids[np.clip(pos, 0, len(ids) - 1)], -1)
    index = response[row, None] + 7 * within[:, None] + np.arange(7)[None, :]
    index = np.minimum(index, response[row + 1, None] - 1)
    result['c'], result['lp'], result['length'] = candidates[index], lp[index], size
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Prepare once per node before torchrun; exclusive creation is not a cross-node SFS lock.
    with dest.open('xb') as stream:
        np.save(stream, result)
