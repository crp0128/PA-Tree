"""Host-side CDF features with a native implementation of token history lookups."""

import ctypes

import numpy as np


def load_feature_builder(path):
    history_columns = ctypes.CDLL(str(path)).cdf_history_features
    integers = ctypes.POINTER(ctypes.c_int32)
    history_columns.argtypes = (integers, ctypes.c_int, integers, integers, ctypes.c_int, ctypes.c_int, integers,
                               ctypes.POINTER(ctypes.c_float))
    history_columns.restype = None
    choices = np.arange(16)

    def build(seq, parents, lattice, ranks, logp, residues, stop):
        recent = np.asarray(seq[-96:], dtype=np.int32)
        lattice_ids = np.ascontiguousarray(lattice, dtype=np.int32)
        depth = np.asarray([len(parent) for parent in parents], dtype=np.int32)
        width = max(1, max(depth, default=0))
        histories = np.full((len(parents), width), -1, dtype=np.int32)
        for i, parent in enumerate(parents):
            histories[i, :len(parent)] = parent
        if not len(recent) or lattice_ids.ndim != 2 or lattice_ids.shape[1] != len(choices):
            raise ValueError("expected a nonempty verified prefix and a Top16 candidate lattice")
        if len(depth) and depth.max() >= len(lattice_ids):
            raise ValueError("parent depth exceeds the candidate lattice")
        lexical = np.empty((len(parents), len(choices), 6), dtype=np.float32)
        history_columns(
            recent.ctypes.data_as(integers), len(recent), histories.ctypes.data_as(integers),
            depth.ctypes.data_as(integers), len(depth), int(width), lattice_ids.ctypes.data_as(integers),
            lexical.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

        p = np.exp(logp)[depth]
        row_log = logp[depth]
        tokens = lattice_ids[depth]
        mean_rank = np.asarray([sum(ranks[i][v] for i, v in enumerate(parent)) / (16 * len(parent)) if parent else 0.
                                for parent in parents])
        view = np.zeros((len(parents), 17, 29), dtype=np.float32)
        token = view[:, :16]
        token[..., 0] = 1
        token[..., 1] = depth[:, None] / 6
        token[..., 2] = choices / 15
        token[..., 3] = 1 / (choices + 1)
        token[..., 4] = row_log / 8
        token[..., 5] = p
        token[..., 6] = p[:, :1]
        token[..., 7] = (row_log[:, :1] - row_log) / 8
        token[..., 8] = mean_rank[:, None]
        token[..., 9] = mean_rank[:, None] * p
        token[..., 10] = p * depth[:, None] / 6
        token[..., 11] = depth[:, None] * choices[None, :] / 90
        token[..., 12:18] = lexical
        token[..., 23] = np.isin(tokens, list(stop))
        token[..., 24] = len(recent) / 96
        token[..., 26:] = residues.transpose(1, 2, 0).clip(-8, 8) / 4
        view[:, 16, 0] = 1
        view[:, 16, 1] = depth / 6
        view[:, 16, 6] = p[:, 0]
        view[:, 16, 8] = mean_rank
        view[:, 16, 24] = len(recent) / 96
        view[:, 16, 25] = 1
        return view

    return build
