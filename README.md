# PA-Tree

**Sparse CDF Distillation for Sampling-Aware Speculative Decoding**

A token's probability tells you the width of its sampling interval. Where does that interval start? PA-Tree estimates the missing probability mass between shortlisted tokens and uses the target sampler's next uniform draws to decide which branches to verify.

| Step | Implementation | Output |
| --- | --- | --- |
| 1. Prepare supervision | [features.py](pa_tree/features.py) | 16 token masses interleaved with 17 gap masses |
| 2. Distill the sparse CDF | [train.py](pa_tree/train.py) | Two small MLPs, 1,922 trainable parameters |
| 3. Calibrate scores (optional) | [calibrate.py](pa_tree/calibrate.py) | A hit-rate grid and parent-state multipliers |
| 4. Build the tree | [inference.py](pa_tree/inference.py) | Up to seven unique draft nodes on at most three leaf paths |

## Quick start

From the repository root with Python 3.10+ and NumPy:

```bash
python -m pip install numpy
python -m examples.demo
python -m unittest discover -s tests -v
```

The [CPU demo](examples/demo.py) trains from scratch on synthetic data, fits both optional tables on separate samples, and prints the proposed paths. It requires no checkpoint, NPU or dataset download. The demo checks the mechanics only. It does not measure acceptance length or reproduce the paper's results.

## Use your own models

Read [Training and integration](docs/guide.md) for input shapes, teacher labels, calibration, saving weights, and verification. Both models must share the same token IDs and vocabulary order.

```python
from pa_tree import propose

paths = propose(model, ids, logits, history, draws, vocab, other,
                temperature=tau, stops=eos_ids, budget=7,
                grid=grid, parent=parent)
```

The returned tuples are candidate token IDs. Merge shared prefixes, verify each node using its true ancestors, and sample from the target. Only verified tokens and the target continuation can be committed.

## Implementation scope

- [pa_tree/](pa_tree/) contains a new, portable NumPy implementation for training and tree construction. Its checkpoints are specific to this implementation.
- [experiments/](experiments/) preserves the original Ascend research scripts with their relative paths. See the [source map](experiments/README.md) for the C++ solver, NPU graph code and cluster-specific dependencies.
- [tests/](tests/) checks interval labels, gradients, stopping rules, tree budgets and small-tree optimality.

This is a source-only release. Supply your own models, traces and runtime. The CPU implementation has not been validated for numerical parity with the original Ascend pipeline.
