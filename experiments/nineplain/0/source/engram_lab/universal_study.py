"""Freeze the pure-teacher recipes and select a single cross-draft checkpoint."""

import math

MARGINAL_PRIMES = (
    (32771, 32779, 32783, 32789, 32797, 32801, 32803, 32831),
    (32833, 32839, 32843, 32869, 32887, 32909, 32911, 32917),
    (32933, 32939, 32941, 32957, 32969, 32971, 32983, 32987),
)
ARMS = ("J1-Base", "J2-HardNeg", "J3-PMI", "J4-PMI-Calib", "J5-PureSoft",
        "J6-BMined", "J7-Bellman", "J8-Fast23", "J10-GentleLR")
RAMP_ARM = "J9-RampLambda"
DRAFT_REFERENCE = "J10-DSpineRef"
LAMBDAS = (0., 1., .9, .8, .7, .7, .7)


def training_config(arm, stop_ids, bellman_chunk=4, reference_temperature=None):
    if arm==DRAFT_REFERENCE:
        if reference_temperature is None or not 0<reference_temperature<float('inf'):
            raise ValueError("DSpine reference needs its calibrated draft temperature")
        config=training_config("J4-PMI-Calib",stop_ids)
        config.update(stage=arm,candidate_source="draft",score_base="draft_unary",
                      universal_teacher=dict(reference_temperature=reference_temperature))
        return config
    if arm not in (*ARMS, RAMP_ARM):
        raise ValueError("Expected a pure-teacher training arm")
    number = int(arm.split("-")[0][1:])
    pmi = number >= 3
    calibrated = number >= 4
    recipe = dict(synthetic=number >= 2, drop_top1=calibrated,
                  pure_soft=number in (5, 6, 8, 9, 10), mine=number == 6,
                  positive_width=6 if number == 6 else 8)
    if pmi:
        recipe["marginal_primes"] = MARGINAL_PRIMES
    if arm == RAMP_ARM:
        recipe["ramp_lambda"] = True
    if number == 7:
        if not stop_ids or bellman_chunk < 1:
            raise ValueError("J7 needs the frozen target's EOS tokens and a search chunk")
        recipe.update(bellman=True, bellman_chunk=bellman_chunk, stop_ids=tuple(stop_ids))
    return dict(stage=arm, head=dict(orders=[2, 3] if number == 8 else [2, 3, 4],
                                     architecture="token_context", vocab=248320),
                loss="f0_calib17_pmi" if calibrated else "f0",
                candidate_source="teacher", candidate_topk=16,
                score_base="marginal_pmi" if pmi else "head_only",
                universal_teacher=recipe, semantic=None, split="train",
                global_blocks=65536, micro_blocks=1024, epochs=10,
                table_lr=.0008 if number == 10 else .002, dense_lr=.0004,
                extra_first_epoch_exports=False)


def select_head(rows, native_by_draft, arms=ARMS[:8]):
    """Require the full development sweep and return its one frozen winner."""
    drafts = ("dspine", "dflash2")
    if set(native_by_draft) != set(drafts) or not all(math.isfinite(v) for v in native_by_draft.values()):
        raise ValueError("Both online native baselines are required")
    expected = {(arm, epoch) for arm in arms for epoch in range(1, 11)}
    indexed = {}
    for row in rows:
        key = (row["arm"], row["epoch"])
        if key in indexed or key not in expected or set(row["al"]) != set(drafts) or not row["sha256"]:
            raise ValueError("Missing, duplicate or non-teacher development candidate")
        if not all(math.isfinite(v) for v in row["al"].values()):
            raise ValueError("Development acceptance lengths must be finite")
        gain = sum(row["al"][draft] - native_by_draft[draft] for draft in drafts) / 2
        indexed[key] = dict(row, equal_weight_gain=gain)
    if indexed.keys() != expected:
        raise ValueError("Development sweep must cover all epochs on both drafts")
    return min(indexed.values(), key=lambda row: (-row["equal_weight_gain"], row["epoch"], row["arm"]))
