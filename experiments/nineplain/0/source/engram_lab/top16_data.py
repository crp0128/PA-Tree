"""Seven-position training blocks from sealed teacher/draft Top16 trajectories."""
import hashlib
import numpy as np


DTYPE = np.dtype([
    ('seq', '<i4', (11,)), ('context', '<i4', (24,)), ('c', '<i4', (7, 16)),
    ('u', '<f4', (7, 16)), ('lp', '<f2', (7, 16)), ('mass', '<f4', (7,)),
    ('teacher_argmax', '<i4', (7,)), ('greedy_valid', 'u1', (7,)),
    ('length', '<i4'), ('cid', '<i8'), ('turn', '<i4'),
])


def cid_bucket(cid, domain='42'):
    return int.from_bytes(hashlib.sha256(f'{domain}/{int(cid)}'.encode()).digest()[:8], 'big') % 10000


def keep_conversations(cids, split='train', screening=False):
    if split not in ('train', 'val', 'test') or (screening and split != 'train'):
        raise ValueError('Screening is a fixed subset of TRAIN only')
    buckets = np.array([cid_bucket(cid) for cid in cids])
    keep = (buckets >= 200) if split == 'train' else ((buckets < 100) if split == 'val' else ((buckets >= 100) & (buckets < 200)))
    if screening:
        keep &= np.array([cid_bucket(cid, 'screen/42') < 1000 for cid in cids])
    return keep


def block_counts(cids, response_offsets, split='train', screening=False):
    lengths = np.diff(response_offsets)
    keep = keep_conversations(cids, split, screening)
    if len(lengths) != len(cids) or np.any(lengths < 1):
        raise ValueError('Invalid response offsets')
    return int(np.where(keep, (lengths+6)//7, 0).sum()), int(lengths[keep].sum())


def materialize(data, split='train', screening=False, vocab=248320):
    ids, offsets, response, starts, cids = [data[k] for k in
        ('input_ids', 'sequence_offsets', 'response_offsets', 'response_start', 'conversation_id')]
    candidates, unary, lp, mass, argmax, valid = [data[k] for k in
        ('draft_top16_ids', 'draft_top16_logits', 'teacher_logprobs_on_draft',
         'teacher_mass_on_draft', 'teacher_argmax_ids', 'greedy_prefix_valid')]
    turns, total = len(cids), len(candidates)
    if (offsets.shape != (turns+1,) or response.shape != (turns+1,) or starts.shape != (turns,)
            or offsets[0] != 0 or response[0] != 0 or offsets[-1] != len(ids) or response[-1] != total
            or np.any(np.diff(offsets) < 1) or np.any(np.diff(response) < 1)):
        raise ValueError('Sequence/response boundaries are inconsistent')
    lengths = np.diff(response)
    if np.any(starts < 1) or np.any(starts+lengths > np.diff(offsets)) or np.any(lengths > 4096):
        raise ValueError('Invalid response geometry')
    for a in (candidates, unary, lp):
        if a.shape != (total, 16):
            raise ValueError('Expected aligned Top16 rows')
    if any(a.shape != (total,) for a in (mass, argmax, valid)) or data['turn_index'].shape != (turns,):
        raise ValueError('Auxiliary labels are misaligned')
    if (not all(np.isfinite(a).all() for a in (unary, lp, mass)) or np.any(mass < 0) or np.any(mass > 1.0001)
            or np.any((valid != 0) & (valid != 1))):
        raise ValueError('Invalid probability/validity values')
    if (np.any(ids < 0) or np.any(ids >= vocab) or np.any(candidates < 0) or np.any(candidates >= vocab)
            or np.any(argmax < 0) or np.any(argmax >= vocab)
            or np.any(np.diff(np.sort(candidates, axis=-1), axis=-1) <= 0)):
        raise ValueError('Invalid/repeated candidate token IDs')
    keep = keep_conversations(cids, split, screening)
    repeats = np.where(keep, (lengths+6)//7, 0)
    row = np.repeat(np.arange(turns), repeats)
    within = np.arange(len(row)) - np.repeat(np.cumsum(repeats)-repeats, repeats)
    first = offsets[row]+starts[row]+7*within
    size = np.minimum(7, lengths[row]-7*within)
    result = np.zeros(len(row), dtype=DTYPE)
    pos = first[:, None]+np.arange(-4, 7)[None, :]
    allowed = (pos >= offsets[row, None]) & (pos < (first+size)[:, None])
    result['seq'] = np.where(allowed, ids[np.clip(pos, 0, len(ids)-1)], -1)
    ctx = first[:, None]+np.arange(-24, 0)[None, :]
    result['context'] = np.where(ctx >= offsets[row, None], ids[np.clip(ctx, 0, len(ids)-1)], -1)
    label = response[row, None]+7*within[:, None]+np.arange(7)[None, :]
    label = np.minimum(label, response[row+1, None]-1)
    for target, source in [('c', candidates), ('u', unary), ('lp', lp), ('mass', mass), ('teacher_argmax', argmax)]:
        result[target] = source[label]
    result['greedy_valid'] = valid[label]*(np.arange(7)[None, :] < size[:, None])
    result['length'], result['cid'], result['turn'] = size, cids[row], data['turn_index'][row]
    return result
