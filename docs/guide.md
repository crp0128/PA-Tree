# Training and integration

Start with [the executable demo](../examples/demo.py). The reference code is intended for small experiments and holds the feature arrays in memory. For large datasets use a sharded data pipeline. Keep training, calibration and evaluation prompts disjoint.

## 1. Collect a row at a real parent

Freeze the drafter and target. At each anchor, run the parallel drafter once, before its native sequential correction. Save the top 16 token IDs and logits at each of seven positions in descending score order. For a selected parent at depth d, evaluate the target on the committed history followed by the **actual** parent tokens. Apply the target sampling policy, including any masks, before taking probabilities. Only the offline label builder needs this full distribution.

```python
import numpy as np
from pa_tree import features, teacher_bins, train

samples, labels, anchors, reach = [], [], [], []
for row in records:
    token, gap, prior, order = features(
        row.ids, row.logits, row.history, row.prefix, row.ranks,
        row.vocab, row.other, row.temperature, row.stops)
    samples.append((token, gap, prior))
    labels.append(teacher_bins(row.ids, row.target_prob))
    anchors.append(row.anchor)
    reach.append(row.reach)

model = train(samples, labels, anchors, reach)
np.savez("model.npz", **model)
with np.load("model.npz", allow_pickle=False) as f:
    model = dict(f)
```

| Field | Meaning |
| --- | --- |
| ids, logits | One row of 16 distinct IDs and 16 logits at depth d |
| history | Committed token IDs. The last 96 are used |
| prefix, ranks | Actual preceding draft tokens in this block and their zero-based draft ranks. Both are empty at the root |
| vocab, stops | Vocabulary size and a sequence of terminal token IDs |
| temperature | Positive draft temperature. Fit on separate first-step probes. The original DSpine and DFlash2 settings were 1.490752 and 1.353506 |
| other | Probability outside the shortlist, strictly between zero and one. Use a frozen estimator or the complement of the Top-16 mass under the **draft** softmax. Clip away from 0 and 1. Use the same rule at inference |
| target_prob | Normalized target probabilities in token ID order, shape [vocab] |
| anchor, reach | Unique block identifier shared by its rows and product of target probabilities along the parent path. Root reach is one |

The labels follow vocabulary order, beginning with the gap before the first candidate. Empty gaps have zero mass. The loss adds soft cross-entropy to three times the mean squared CDF boundary error. Weights are proportional to the square root of reach floored at 1e-6 and normalized per anchor. Defaults are AdamW, learning rate 0.0015, 512 rows per batch and ten epochs.

## 2. Optional calibration

The simplest baseline leaves both `grid` and `parent` as `None`. For the calibrated version follow the two calibration passes in [demo.py](../examples/demo.py).

1. Compute 33-bin predicted and teacher distributions on calibration rows. Pass the two [N,33] arrays and optional nonnegative row weights to `teacher_grid`. This estimates fractional interval overlap on a 64³ grid. The reference interpolates at 192-bin centers on demand. The original accelerator implementation precomputes a dense lookup.
2. On another split, apply `score` to each predicted row with its actual uniform draw. Restore draft order with `ranked[order] = scores`. Fit `fit_parent` on tuples of (zero-based depth, previous rank capped at two, ranked scores, target rank). Use parent class zero at the root and target rank 16 when absent. Stop collecting a continuation once the preceding target leaves the shortlist.
3. Save the arrays locally using `np.savez("tables.npz", grid=grid, parent=parent)`. Pass them to `propose` with the trained model. Keep the tables fixed during evaluation.

## 3. Connect a verifier

At inference, pass the complete [7,16] arrays, seven omitted-mass estimates and seven uniform draws indexed by absolute output position. The committed history must match the drafter's context. The scorer shares rows across parents by last draft rank (first, second, remaining). The DP tracks the all-first-choice path separately.

Merge identical prefixes in the returned paths. Mask siblings from one another during target verification. For each depth, sample the target in vocabulary ID order with the same uniform draw used during construction. Follow the matching child when available. If it is absent, emit the target token and end the round. After a matched leaf, emit the extra target token if allowed. Honor EOS and the output limit at every step. Retain only the committed KV path. Never resample a draw based on which tree was selected.

The reference returns a tree only. Your engine must implement the target forward pass, attention mask, sampler and KV updates. The synthetic demo uses a draft softmax for omitted mass and simple synthetic prefixes. It does not implement the original teacher-parent mixture sampler or load the original accelerator weights.
