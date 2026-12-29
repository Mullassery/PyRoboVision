"""MOT evaluation metrics (ECOSYSTEM Phase 3, Task 3.3).

``evaluate`` compares ground-truth tracklets with predicted tracklets using
SORT-style per-frame greedy IoU matching.

Ground truth follows the worldstate-v1 bbox2d convention: one tracklet per
entity — a ``{frame_index: bbox}`` mapping of ``[x1, y1, x2, y2]`` arrays, with
``None``, a missing frame, or an all-NaN box marking the entity as not
visible. (PyRoboFrames stores "not visible" as NaN rows in its
``annotations.gt.*`` columns, so its arrays can be passed in directly.)

Returned metrics: ``precision``, ``recall``, ``id_switches``,
``mostly_tracked_ratio``, ``fragmentations``, ``mean_center_error_px``,
``mota``, ``idf1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

__all__ = ["Tracklet", "iou_matrix", "greedy_match", "evaluate"]

_IOU_THRESHOLD = 0.3


@dataclass
class Tracklet:
    """One object's per-frame trajectory: bbox or None (not visible)."""

    track_id: Any
    frames: Dict[int, Optional[np.ndarray]] = field(default_factory=dict)


def iou_matrix(
    boxes_a: Sequence[np.ndarray], boxes_b: Sequence[np.ndarray]
) -> np.ndarray:
    """Pairwise IoU between two bbox sets (``[x1, y1, x2, y2]``)."""
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64).reshape(len(boxes_a), 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(len(boxes_b), 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.prod(np.clip(a[:, 2:] - a[:, :2], 0.0, None), axis=1)
    area_b = np.prod(np.clip(b[:, 2:] - b[:, :2], 0.0, None), axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou


def greedy_match(
    iou_mat: np.ndarray, threshold: float = _IOU_THRESHOLD
) -> list[Tuple[int, int]]:
    """SORT-style greedy IoU matching: best (-IoU) pairs first, ≥ threshold."""
    if iou_mat.size == 0:
        return []
    pairs = [
        (float(iou_mat[i, j]), i, j)
        for i in range(iou_mat.shape[0])
        for j in range(iou_mat.shape[1])
        if iou_mat[i, j] >= threshold
    ]
    pairs.sort(key=lambda p: -p[0])
    used_a, used_b, out = set(), set(), []
    for score, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j))
    return out


def _box_or_none(bbox: Any) -> Optional[np.ndarray]:
    """Normalize one frame's box: None / NaN (not visible) -> None."""
    if bbox is None:
        return None
    arr = np.asarray(bbox, dtype=np.float64).reshape(-1)
    if arr.size != 4 or np.isnan(arr).any():
        return None
    return arr


def _center(bbox: np.ndarray) -> np.ndarray:
    bbox = np.asarray(bbox, dtype=np.float64)
    return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])


def _idf1(gt_map: Dict, pred_by_id: Dict, iou_threshold: float) -> Optional[float]:
    """ID F1: 2*IDTP / (GT boxes + predicted boxes), identities matched one to one."""
    gts = [{f: b for f, b in frames.items() if b is not None} for frames in gt_map.values()]
    preds = list(pred_by_id.values())
    n_gt, n_pred = sum(map(len, gts)), sum(map(len, preds))
    if n_gt == 0:
        return None
    if n_pred == 0:
        return 0.0
    shared = np.zeros((len(gts), len(preds)))
    for i, gt in enumerate(gts):
        for j, pred in enumerate(preds):
            common = gt.keys() & pred.keys()
            shared[i, j] = sum(
                iou_matrix([gt[f]], [pred[f]])[0, 0] >= iou_threshold for f in common
            )
    rows, cols = linear_sum_assignment(-shared)
    return float(2 * shared[rows, cols].sum() / (n_gt + n_pred))


def evaluate(
    gt_tracklets: Sequence[Tracklet],
    pred_tracklets: Sequence[Tracklet],
    iou_threshold: float = _IOU_THRESHOLD,
) -> Dict[str, Optional[float]]:
    """Evaluate predicted tracklets against ground truth (SORT conventions).

    Args:
        gt_tracklets: worldstate-v1 style GT (one Tracklet per entity; None =
            not visible that frame).
        pred_tracklets: predictions (one Tracklet per tracked identity).
        iou_threshold: matching threshold (SORT default 0.3).

    Returns:
        ``precision`` (TP/(TP+FP)), ``recall`` (TP/(TP+FN)), ``id_switches``,
        ``mostly_tracked_ratio`` (share of GT tracks with ≥80% matched frames),
        ``fragmentations`` (matched→unmatched→matched transitions),
        ``mean_center_error_px`` (mean matched-frame center distance, None
        when nothing matched), ``mota`` (1 - (FN+FP+switches)/GT boxes) and
        ``idf1`` (F1 of the best one-to-one identity assignment); both are
        None without GT boxes. Predictions in frames without GT are false
        positives.
    """
    gt_map = {
        t.track_id: {f: _box_or_none(b) for f, b in t.frames.items()} for t in gt_tracklets
    }
    pred_by_id = {
        t.track_id: {f: b for f, b in ((f, _box_or_none(b)) for f, b in t.frames.items())
                     if b is not None}
        for t in pred_tracklets
    }

    frame_ids = sorted(
        {f for frames in gt_map.values() for f in frames}
        | {f for frames in pred_by_id.values() for f in frames}
    )
    total_frames = len(frame_ids)

    visible = {
        gt_id: {f for f in frame_ids if frames.get(f) is not None}
        for gt_id, frames in gt_map.items()
    }

    tp = fp = fn = 0
    id_switches = 0
    fragmentations = 0
    center_err = []
    last_pred_for_gt: Dict[Any, Any] = {}
    resolved: Dict[Any, set] = {gt_id: set() for gt_id in gt_map}
    matched_prev: Dict[Any, bool] = {gt_id: False for gt_id in gt_map}

    for f in frame_ids:
        gts_f = [gt_id for gt_id in gt_map if f in visible[gt_id]]
        pred_boxes = [
            (pid, pred_by_id[pid][f])
            for pid in pred_by_id
            if isinstance(pred_by_id[pid].get(f), (list, tuple, np.ndarray))
        ]
        gt_boxes = [gt_map[gid][f] for gid in gts_f]
        iou_mat = iou_matrix(gt_boxes, [p[1] for p in pred_boxes])
        matches = greedy_match(iou_mat, iou_threshold)

        matched_gts, matched_preds = set(), set()
        for gi, pj in matches:
            gt_id, pred_id = gts_f[gi], pred_boxes[pj][0]
            matched_gts.add(gt_id)
            matched_preds.add(pred_id)
            tp += 1
            prev = last_pred_for_gt.get(gt_id)
            if prev is not None and prev != pred_id:
                id_switches += 1
            last_pred_for_gt[gt_id] = pred_id
            center_err.append(
                float(np.linalg.norm(_center(gt_map[gt_id][f]) - _center(pred_boxes[pj][1])))
            )

        for gt_id in gts_f:
            is_m = gt_id in matched_gts
            # CLEAR-MOT fragmentation: the GT object leaves the tracked state
            if is_m:
                resolved[gt_id].add(f)
            if matched_prev[gt_id] and not is_m:
                fragmentations += 1
            matched_prev[gt_id] = is_m

        fp += len(pred_boxes) - len(matched_preds)
        fn += len(gts_f) - len(matched_gts)

    matched_counts = {gt_id: len(resolved[gt_id]) for gt_id in gt_map}
    visible_counts = {gt_id: len(v) for gt_id, v in visible.items()}
    mostly = sum(
        1
        for gt_id, n_vis in visible_counts.items()
        if n_vis > 0 and matched_counts[gt_id] / n_vis >= 0.8
    )
    total_gt_with_obs = sum(1 for n in visible_counts.values() if n > 0)

    return {
        "precision": (tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": (tp / (tp + fn)) if (tp + fn) else 0.0,
        "id_switches": int(id_switches),
        "mostly_tracked_ratio": mostly / total_gt_with_obs
        if total_gt_with_obs
        else 0.0,
        "fragmentations": int(fragmentations),
        "mean_center_error_px": float(np.mean(center_err)) if center_err else None,
        "mota": 1.0 - (fn + fp + id_switches) / (tp + fn) if (tp + fn) else None,
        "idf1": _idf1(gt_map, pred_by_id, iou_threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "frames": int(total_frames),
    }
