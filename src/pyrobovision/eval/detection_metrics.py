"""Detection evaluation: IoU-matched P/R/F1 sweep + 11-point AP (Task 3.4).

Ground truth = per-frame bboxes (worldstate-v1 bbox2d sequence convention);
predictions = per-frame ``(bbox, confidence)`` pairs. Matching is SORT-style
greedy IoU (default threshold 0.5), evaluated cumulatively over a confidence
threshold sweep; AP uses the classic 11-point interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["DetBox", "iou", "evaluate_detections", "average_precision"]

_IOU = 0.5

_TP_FP_R = Tuple[float, float]  # (precision, recall)


@dataclass
class DetBox:
    bbox: np.ndarray
    confidence: float


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    lt = np.maximum(a[:2], b[:2])
    rb = np.minimum(a[2:], b[2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = float(wh[0] * wh[1])
    area_a = float(np.prod(np.clip(a[2:] - a[:2], 0.0, None)))
    area_b = float(np.prod(np.clip(b[2:] - b[:2], 0.0, None)))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _matching_curve(
    frames: Dict[int, Tuple[Sequence[np.ndarray], Sequence[DetBox]]],
    iou_threshold: float,
) -> List[Tuple[float, float, float, int, int]]:
    """Sweep (conf, precision, recall, cum_tp, cum_fp), descending confidence.

    Each tier includes every detection with ``conf >= tier_conf``. Ties in
    confidence are collapsed into a single tier.
    """
    dets: List[Tuple[float, int, int]] = []
    for fid, (_gts, preds) in frames.items():
        for di, det in enumerate(preds):
            dets.append((float(det.confidence), fid, di))
    dets.sort(key=lambda d: -d[0])

    tiers: List[Tuple[float, float, float, int, int]] = []
    matched_dets: set = set()
    matched_gts: set = set()
    cum_tp = cum_fp = 0
    for k, (conf, fid, di) in enumerate(dets):
        det = frames[fid][1][di]
        best_iou, best_gi = 0.0, -1
        for gi, gt in enumerate(frames[fid][0]):
            if (fid, gi) in matched_gts:
                continue
            v = iou(np.asarray(gt, np.float64), np.asarray(det.bbox, np.float64))
            if v > best_iou:
                best_iou, best_gi = v, gi
        if best_iou >= iou_threshold and best_gi >= 0:
            matched_gts.add((fid, best_gi))
            matched_dets.add((fid, di))
            cum_tp += 1
        else:
            cum_fp += 1
        nxt = dets[k + 1][0] if k + 1 < len(dets) else None
        if nxt is None or nxt != conf:
            p = cum_tp / (cum_tp + cum_fp) if (cum_tp + cum_fp) else 0.0
            n_gt = sum(len(g) for g, _ in frames.values())
            r = cum_tp / n_gt if n_gt else 0.0
            tiers.append((conf, p, r, cum_tp, cum_fp))
    return tiers


def evaluate_detections(
    frames: Dict[int, Tuple[Sequence[np.ndarray], Sequence[DetBox]]],
    iou_threshold: float = _IOU,
) -> Dict[str, float]:
    """IoU-matched detection metrics over a confidence threshold sweep.

    Args:
        frames: ``{frame_idx: ([gt_bboxes], [DetBox])}``.

    Returns:
        ``precision``/``recall``/``f1`` at the operating point that maximizes
        F1 (ties break toward higher confidence), ``ap`` via 11-point
        interpolation over the sweep, the ``pr_curve``
        (``[(conf, precision, recall)]`` descending by confidence), and
        ``tp/fp/fn`` counts at the operating point.
    """
    tiers = _matching_curve(frames, iou_threshold)
    n_gt = sum(len(g) for g, _ in frames.values())
    if not tiers:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "ap": 1.0 if n_gt == 0 else 0.0,
            "pr_curve": [],
            "tp": 0,
            "fp": 0,
            "fn": n_gt,
        }

    def _f1(t) -> float:
        c, p, r, _tp, _fp = t
        return 2 * p * r / (p + r) if (p + r) else 0.0

    best = max(tiers, key=lambda t: (_f1(t), t[0]))
    _conf_op, p_op, r_op, tp_op, fp_op = best
    f1_op = _f1(best)

    ap = 0.0
    for r_level in np.linspace(0.0, 1.0, num=11):
        p_at = max((p for _c, p, r, _t, _f in tiers if r >= r_level), default=0.0)
        ap += p_at
    ap = float(ap / 11.0)

    return {
        "precision": float(p_op),
        "recall": float(r_op),
        "f1": float(f1_op),
        "ap": ap,
        "pr_curve": [(c, p, r) for c, p, r, _t, _f in tiers],
        "tp": int(tp_op),
        "fp": int(fp_op),
        "fn": int(n_gt - tp_op),
    }


def average_precision(
    frames: Dict[int, Tuple[Sequence[np.ndarray], Sequence[DetBox]]],
    iou_threshold: float = _IOU,
) -> float:
    """11-point-interpolated AP over the confidence sweep."""
    return float(evaluate_detections(frames, iou_threshold)["ap"])
