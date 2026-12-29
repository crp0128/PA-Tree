"""Fit a single draft temperature from first-step DEV64 teacher probes."""

import torch


def fit_temperature(unary, teacher_logits):
    """Minimize conditional teacher cross-entropy over positive temperatures."""
    unary = torch.as_tensor(unary, dtype=torch.float64, device="cpu")
    teacher = torch.as_tensor(teacher_logits, dtype=torch.float64, device="cpu")
    if (unary.ndim != 2 or unary.shape[1] != 16 or unary.shape != teacher.shape
            or not len(unary) or not torch.isfinite(unary).all() or not torch.isfinite(teacher).all()):
        raise ValueError("Expected aligned finite draft/teacher Top16 probes")
    unary = unary - unary.amax(-1, keepdim=True)
    target = teacher.softmax(-1)
    target_score = (target * unary).sum(-1).mean()

    def slope(inverse_temperature):
        expected_score = (unary * (inverse_temperature * unary).softmax(-1)).sum(-1).mean()
        return float(expected_score - target_score)

    left, right = 0.0, 1.0
    if slope(left) >= -1e-12:
        raise ValueError("Probe does not identify a finite positive temperature")
    while slope(right) < 0 and right < 2**20:
        right *= 2
    if slope(right) <= 0:
        raise ValueError("Probe optimum is at zero temperature or beyond the numeric bracket")
    for _ in range(60):
        center = (left + right) / 2
        if slope(center) < 0:
            left = center
        else:
            right = center
    inverse = (left + right) / 2

    def conditional_ce(scale):
        return float(-(target * (scale * unary).log_softmax(-1)).sum(-1).mean())

    return dict(temperature=1 / inverse, rows=len(unary), conditional_ce=conditional_ce(inverse),
                unit_temperature_ce=conditional_ce(1.0))
