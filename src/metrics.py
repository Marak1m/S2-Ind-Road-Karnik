"""IoU / Jaccard metrics + threshold sweep.

Week 1 reports IoU at threshold = 0.5.
Week 2 sweeps the threshold on val to maximise IoU, then reports
test IoU at that frozen value (per final_approach.md §Week 2 step 2).
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch


def binary_iou(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> float:
    """IoU on already-binarised tensors (any shape, broadcastable)."""
    p = pred.bool()
    t = target.bool()
    inter = (p & t).sum().item()
    union = (p | t).sum().item()
    if union == 0:
        # Both empty → conventionally 1.0. This rarely matters because
        # we aggregate via summed TP/FP/FN below, not per-image IoU.
        return 1.0
    return inter / (union + eps)


def confusion_counts(
    prob: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
) -> tuple[int, int, int]:
    """Return (TP, FP, FN) for a single (prob, target) pair at threshold."""
    p = prob >= threshold
    t = target.bool()
    tp = (p & t).sum().item()
    fp = (p & ~t).sum().item()
    fn = (~p & t).sum().item()
    return int(tp), int(fp), int(fn)


def iou_from_counts(tp: int, fp: int, fn: int, eps: float = 1e-7) -> float:
    return tp / (tp + fp + fn + eps)


def threshold_sweep(
    probs_and_targets: Iterable[tuple[torch.Tensor, torch.Tensor]],
    thresholds: Iterable[float] | None = None,
) -> tuple[float, dict[float, float]]:
    """Sweep `thresholds` on a (probs, targets) iterator. Return (best_t, all).

    Counts are aggregated dataset-wide (one TP/FP/FN sum per threshold)
    then IoU is computed once — this is what the Karnik paper and
    standard segmentation benchmarks report.
    """
    if thresholds is None:
        thresholds = [round(0.05 * i, 2) for i in range(2, 19)]  # 0.10..0.90 step 0.05
    thresholds = list(thresholds)
    counts = {t: [0, 0, 0] for t in thresholds}

    for prob, target in probs_and_targets:
        for t in thresholds:
            tp, fp, fn = confusion_counts(prob, target, t)
            counts[t][0] += tp
            counts[t][1] += fp
            counts[t][2] += fn

    ious = {t: iou_from_counts(*counts[t]) for t in thresholds}
    best_t = max(ious, key=ious.get)
    return best_t, ious


def f1_from_counts(tp: int, fp: int, fn: int, eps: float = 1e-7) -> float:
    """For Karnik comparability — paper reports F1, not IoU."""
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return 2 * precision * recall / (precision + recall + eps)
