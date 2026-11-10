"""Detection evaluation: precision/recall/F1 sweep + 11-point AP (Task 3.4).

GT = per-frame ground-truth bboxes (worldstate-v1 bbox2d style); preds =
per-frame detections with confidence. IoU-matched (default 0.5), SORT-style
greedy matching at each confidence tier; AP computed via the classic 11-point
interpolation.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyrobovision.eval.detection_metrics import (
    DetBox,
    evaluate_detections,
    average_precision,
    iou,
)


def _b(x1, y1, x2, y2) -> np.ndarray:
    return np.array([x1, y1, x2, y2], dtype=np.float64)


class TestIoU:
    def test_iou_values(self):
        a, b = _b(0, 0, 10, 10), _b(5, 0, 15, 10)
        assert iou(a, b) == pytest.approx(1 / 3)
        assert iou(a, a) == pytest.approx(1.0)
        assert iou(a, _b(100, 100, 110, 110)) == 0.0


class TestPrecisionRecall:
    def test_perfect_detections(self):
        frames = {0: ([_b(0, 0, 10, 10)], [DetBox(_b(0, 0, 10, 10), 0.9)])}
        m = evaluate_detections(frames, iou_threshold=0.5)
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0
        assert m["ap"] == 1.0

    def test_false_positive_lowers_precision(self):
        """An FP ranked above the TP caps precision at its tier."""
        frames = {
            0: (
                [_b(0, 0, 10, 10)],
                [DetBox(_b(100, 0, 110, 10), 0.95), DetBox(_b(0, 0, 10, 10), 0.9)],
            )
        }
        m = evaluate_detections(frames)
        assert m["precision"] == pytest.approx(0.5)
        assert m["recall"] == 1.0
        assert m["f1"] == pytest.approx(2 * 0.5 / 1.5)
        assert m["ap"] == pytest.approx(0.5)  # only the p=0.5 tier ranks

    def test_missed_detection_lowers_recall(self):
        frames = {
            0: ([_b(0, 0, 10, 10)], [DetBox(_b(0, 0, 10, 10), 0.9)]),
            1: ([_b(5, 5, 15, 15)], []),  # GT visible, nothing predicted
        }
        m = evaluate_detections(frames)
        assert m["precision"] == 1.0
        assert m["recall"] == pytest.approx(0.5)
        assert m["fp"] == 0
        assert m["fn"] == 1

    def test_low_conf_false_positive_is_swept(self):
        """A low-confidence FP only enters the sweep at its own tier."""
        frames = {
            0: (
                [_b(0, 0, 10, 10)],
                [
                    DetBox(_b(0, 0, 10, 10), 0.9),
                    DetBox(_b(100, 0, 110, 10), 0.2),
                ],
            )
        }
        m = evaluate_detections(frames)
        curve = m["pr_curve"]
        # at conf >= 0.9 precision is 1.0 already; the 0.2 tier drops it
        high = [p for (c, p, r) in curve if c >= 0.5]
        assert all(p == pytest.approx(1.0) for p in high)
        low = [p for (c, p, r) in curve if c < 0.5]
        assert low and low[-1] == pytest.approx(0.5)


class TestAveragePrecision:
    def test_ap_single_detection(self):
        frames = {
            0: ([_b(0, 0, 10, 10)], [DetBox(_b(0, 0, 10, 10), 0.9)]),
            1: ([_b(0, 0, 10, 10)], [DetBox(_b(0, 0, 10, 10), 0.8)]),
        }
        ap = average_precision(frames, iou_threshold=0.5)
        assert ap == pytest.approx(1.0)

    def test_ap_honors_iou_threshold(self):
        """Boundary matching: near-miss detector vs matching threshold."""
        gt, pred = _b(0, 0, 10, 10), _b(2.5, 2.5, 12.5, 12.5)
        frames = {0: ([gt], [DetBox(pred, 0.9)])}
        assert iou(gt, pred) == pytest.approx(0.3913, abs=1e-4)
        assert average_precision(frames, iou_threshold=0.39) == pytest.approx(1.0)
        assert average_precision(frames, iou_threshold=0.5) == pytest.approx(0.0)

    def test_missing_gt_caps_recall(self):
        frames = {
            0: ([_b(0, 0, 10, 10)] * 2, [DetBox(_b(0, 0, 10, 10), 0.9)])
        }
        m = evaluate_detections(frames)
        assert m["recall"] == pytest.approx(0.5)
        # tier (p=1, r=0.5): r>=0.5 covers 11-pt levels 0.0..0.5 -> 6 bins
        assert m["ap"] == pytest.approx(6 / 11)
