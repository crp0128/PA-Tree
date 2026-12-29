"""Exact lexicographic Top-K candidates for finite draft logits."""
import torch


def chunked_stable_topk(logits, width, chunk_size=4096):
    """Merge local stable rankings, using ascending token IDs to break ties."""
    vocab = logits.shape[-1]
    if not 1 <= width <= min(vocab, chunk_size):
        raise ValueError('Invalid vocabulary/chunk Top-K width')
    full_chunks, tail = divmod(vocab, chunk_size)
    if not full_chunks:
        return logits.argsort(dim=-1, descending=True, stable=True)[..., :width]

    blocks = logits[..., :full_chunks * chunk_size].reshape(*logits.shape[:-1], full_chunks, chunk_size)
    ranks = blocks.argsort(dim=-1, descending=True, stable=True)[..., :width]
    offsets = torch.arange(full_chunks, device=logits.device, dtype=ranks.dtype) * chunk_size
    indices = (ranks + offsets[:, None]).flatten(-2)
    if tail:
        end = logits[..., full_chunks * chunk_size:]
        end_ranks = end.argsort(dim=-1, descending=True, stable=True)[..., :width]
        indices = torch.cat((indices, end_ranks + full_chunks * chunk_size), dim=-1)
    scores = logits.gather(-1, indices)
    merged = scores.argsort(dim=-1, descending=True, stable=True)[..., :width]
    return indices.gather(-1, merged)


def stable_topk(logits, width, chunk_size=None):
    if chunk_size is None:
        return logits.argsort(dim=-1, descending=True, stable=True)[..., :width]
    return chunked_stable_topk(logits, width, chunk_size)
