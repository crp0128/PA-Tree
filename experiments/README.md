# PA-Tree: Sparse CDF Distillation for Sampling-Aware Speculative Decoding

PA-Tree estimates target sampling intervals from a parallel drafter's candidates. It scores branches using a shared draw at each position and allocates a limited verification budget with dynamic programming.

## Source map

- [Inference](nineplain/0) — start with `worker.py` and `coverage.py`. The scoring path uses `vgraph.py`, `vbins.py` and `vlut.py`. The tree solver is in [pathsolver.py](nineplain/0/pathsolver.py) and [path.cpp](nineplain/0/path.cpp).
- [Calibration data collection](collect/0) and [fitting](fit.py) — the fitting script reads local calibration records and produces coefficients. [patch.py](patch.py) generates the coefficient-bearing C++ source and builds its shared library.
- [Online evaluation](online/0), [verification](verify9.py) and [aggregation](compare.py).

## Running the research code

This is a source snapshot. The original setup used Linux AArch64, Ascend NPUs, CANN, PyTorch, torch_npu and a C++17 compiler. Supply compatible target and draft checkpoints, sparse CDF estimator weights, lookup tables, input data and the external project dependencies separately. Generated code with fitted coefficients, binaries, datasets and experiment outputs are excluded.

Replace example paths, job names and shard assignments before running. The orchestration scripts (including `manage.py`, `pause9.py` and `resume9.py`) assume a specific cluster layout and can control processes. Review them before use.
