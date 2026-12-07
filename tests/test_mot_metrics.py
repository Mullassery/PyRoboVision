"""MOT evaluation metrics (ECOSYSTEM Phase 3, Task 3.3).

``evaluate`` compares ground-truth tracklets (worldstate-v1 bbox2d sequences —
one tracklet per entity, per-frame ``[x1, y1, x2, y2]`` or ``None`` when the
entity is not visible) with predicted tracklets, using SORT-style IoU ≥ 0.3
greedy matching, and reports precision / recall / id_switches /
mostly_tracked_ratio / fragmentations / mean_center_error_px.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyrobovision.eval.mot_metrics import Tracklet, evaluate, iou_matrix


def _box(x1, y1, x2, y2) -> np.ndarray:
    return np.array([x1, y1, x2, y2], dtype=np.float64)


class TestIoU:
    def test_iou_matrix_basic(self):
        a = [_box(0, 0, 10, 10)]
        b = [_box(5, 0, 15, 10), _box(100, 100, 110, 110)]
        m = iou_matrix(a, b)
        assert m.shape == (1, 2)
        assert m[0, 0] == pytest.approx(1 / 3)
        assert m[0, 1] == pytest.approx(0.0)


class TestPerfectTracking:
    def test_single_track_perfect(self):
        boxes = {i: _box(10 * i, 0, 10 * i + 20, 20) for i in range(10)}
        gt = [Tracklet(track_id="ent:robot", frames=boxes)]
        preds = [Tracklet(track_id=1, frames=dict(boxes))]
        m = evaluate(gt, preds)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)
        assert m["id_switches"] == 0
        assert m["fragmentations"] == 0
        assert m["mostly_tracked_ratio"] == pytest.approx(1.0)
        assert m["mean_center_error_px"] == pytest.approx(0.0)


class TestIdentitySwitches:
    def test_id_switch_counts(self):
        """GT crosses paths; the two predictions swap identities mid-video."""
        gt = [
            Tracklet(
                track_id="ent:a",
                frames={
                    i: _box(10 * i, 10, 10 * i + 10, 20) for i in range(10)
                },
            ),
            Tracklet(
                track_id="ent:b",
                frames={
                    i: _box(90 - 10 * i, 50, 100 - 10 * i, 60)
                    for i in range(10)
                },
            ),
        ]
        preds = [
            Tracklet(
                track_id=1,
                frames={
                    i: gt[0].frames[i] if i < 5 else gt[1].frames[i]
                    for i in range(10)
                },
            ),
            Tracklet(
                track_id=2,
                frames={
                    i: gt[1].frames[i] if i < 5 else gt[0].frames[i]
                    for i in range(10)
                },
            ),
        ]
        m = evaluate(gt, preds)
        # every predicted box still matches *a* GT box exactly (IoU=1), but the
        # identity each GT was matched to changes at the crossing frames
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)
        assert m["id_switches"] == 2


class TestCoverage:
    def test_partial_recall(self):
        gt = [
            Tracklet(
                track_id="ent:a",
                frames={i: _box(0, 0, 10, 10) for i in range(10)},
            )
        ]
        # pred only tracks frames 0..4
        preds = [
            Tracklet(
                track_id=1, frames={i: _box(0, 0, 10, 10) for i in range(5)}
            )
        ]
        m = evaluate(gt, preds)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(0.5)

    def test_fragmentation_when_prediction_interrupted(self):
        """Pred matched, then unmatched for >= 1 frame, then matched again."""
        gt = [
            Tracklet(
                track_id="ent:a",
                frames={i: _box(0, 0, 10, 10) for i in range(10)},
            )
        ]
        frames = {i: _box(0, 0, 10, 10) for i in list(range(4)) + list(range(6, 10))}
        preds = [Tracklet(track_id=1, frames=frames)]
        m = evaluate(gt, preds)
        assert m["fragmentations"] == 1
        assert m["precision"] == pytest.approx(1.0)
        # visible in 9/10 frames -> 90% coverage counts as mostly tracked
        assert m["mostly_tracked_ratio"] == pytest.approx(1.0)

    def test_none_frames_ignored(self):
        """GT frames with None (not visible) are not counted as FN."""
        gt = [
            Tracklet(
                track_id="ent:a",
                frames={
                    **{i: _box(0, 0, 10, 10) for i in range(5)},
                    5: None,
                    **{i: _box(0, 0, 10, 10) for i in range(6, 10)},
                },
            )
        ]
        preds = [
            Tracklet(
                track_id=1,
                frames={**{i: _box(0, 0, 10, 10) for i in range(5)},
                        5: None,
                        **{i: _box(0, 0, 10, 10) for i in range(6, 10)}},
            )
        ]
        m = evaluate(gt, preds)
        # GT visible frames: 10 - 1 (the None) = 9; all 9 matched
        assert m["recall"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["mostly_tracked_ratio"] == pytest.approx(1.0)

    def test_mean_center_error(self):
        # IoU = 0.39 >= 0.3 -> matched; centers are (10,5) and (7.5, 7.5)
        gt = [
            Tracklet(
                track_id="ent:a",
                frames={0: _box(0, 0, 10, 10), 1: _box(0, 0, 10, 10)},
            )
        ]
        preds = [
            Tracklet(
                track_id=1,
                frames={
                    0: _box(5, 0, 15, 10),
                    1: _box(2.5, 2.5, 12.5, 12.5),
                },
            )
        ]
        m = evaluate(gt, preds)
        expected = (5.0 + 2.5 * 2**0.5) / 2
        assert m["mean_center_error_px"] == pytest.approx(expected, rel=1e-6)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)


class TestTrackerDriven:
    @staticmethod
    def _drive_tracker(
        gt_frames: dict[int, np.ndarray], drop_frames=(), max_age: int = 5
    ):
        """Run the default tracker frame-by-frame over the generated GT."""
        from pyrobovision.tracking.mot import Detection, MOTTracker

        tracker = MOTTracker(max_age=max_age, min_hits=3)
        for i in range(len(gt_frames)):
            if i in drop_frames:
                tracker.update([])
            else:
                tracker.update(
                    [Detection(bbox=gt_frames[i].copy(), confidence=0.9)]
                )
        preds = []
        for track in tracker.get_all_tracks():
            if len(track.detections) < 3:
                continue
            # MOTTracker frame ids are 1-based over the update() sequence
            frames = {
                frame_id - 1: np.asarray(det.bbox, np.float64)
                for frame_id, det in track.detections
            }
            preds.append(Tracklet(track_id=track.track_id, frames=frames))
        gt = [Tracklet(track_id="ent:robot", frames=dict(gt_frames))]
        return evaluate(gt, preds)

    def test_mottracker_vs_generated_gt_clean_run(self):
        """Default tracker: constant-velocity object, no churn."""
        gt_frames = {i: _box(100 + 8 * i, 50, 140 + 8 * i, 90) for i in range(15)}
        m = self._drive_tracker(gt_frames)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] >= 0.8
        assert m["id_switches"] == 0
        assert m["fragmentations"] == 0
        assert m["mostly_tracked_ratio"] == pytest.approx(1.0)

    def test_mottracker_vs_generated_gt_occlusion(self):
        """Occlusion fixture (3 dropped frames, max_age=10 like the repo's
        own occlusion tests): the tracker keeps the identity through the gap
        and re-locks at the same position."""
        gt_frames = {i: _box(100 + 2 * i, 50, 140 + 2 * i, 90) for i in range(15)}
        drop = list(range(7, 10))
        m = self._drive_tracker(gt_frames, drop_frames=drop, max_age=10)
        assert m["recall"] == pytest.approx(12 / 15)
        assert m["id_switches"] == 0
        assert m["fragmentations"] == 1


class TestByteTrack:
    def test_bytetrack_vs_generated_gt(self):
        """ByteTrack on a generated clean scene stays identity-consistent."""
        from pyrobovision.tracking.bytetrack import ByteTrackTracker
        from pyrobovision.tracking.mot import Detection

        gt_frames = {i: _box(100 + 5 * i, 20, 160 + 5 * i, 80) for i in range(12)}
        tracker = ByteTrackTracker(max_age=5, min_hits=3)
        for i in range(len(gt_frames)):
            tracker.update(
                [Detection(bbox=gt_frames[i].copy(), confidence=0.9)]
            )
        preds = []
        for track in tracker.get_all_tracks():
            if len(track.detections) < 3:
                continue
            preds.append(Tracklet(1, {f - 1: np.asarray(d.bbox, np.float64) for f, d in track.detections}))
        m = evaluate([Tracklet(track_id="ent:x", frames=dict(gt_frames))], preds)
        assert m["id_switches"] == 0
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] >= 0.8


def test_nan_boxes_mean_not_visible():
    """PyRoboFrames hands over NaN rows for 'not visible'; they must not count as FN."""
    from pyrobovision.eval.mot_metrics import Tracklet, evaluate

    nan = np.full(4, np.nan)
    box = np.array([10.0, 10.0, 20.0, 20.0])
    gt = [Tracklet("visible", {0: box, 1: box}), Tracklet("hidden", {0: nan, 1: nan})]
    pred = [Tracklet("p", {0: box, 1: box}), Tracklet("q", {0: nan})]
    m = evaluate(gt, pred)
    assert m["recall"] == 1.0 and m["precision"] == 1.0
    assert m["fn"] == 0 and m["fp"] == 0
