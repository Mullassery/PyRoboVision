"""GroundTruthDataset on the dataset layout PyRoboFrames writes."""

import json

import numpy as np
import pytest

from pyrobovision import GroundTruthDataset, MOTTracker, TracksExport
from pyrobovision.eval.mot_metrics import evaluate
from pyrobovision.eval.report import build_eval_report

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

ANCHOR = 1_767_225_600_000_000_000
PROV = {
    "schema_version": "provenance-v1",
    "scenario_id": "s1",
    "seed": 1,
    "data_origin": "simulation",
    "producer": {"repo": "pyrobosimulator", "version": "0.14.1"},
}


def _write(root, gt, n=6, entities=("ent:a", "ent.b"), clock=True):
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    info = {"fps": 10.0, "dataset_provenance_sync": PROV}
    if clock:
        info["recording_clock"] = {"epoch_anchor_ns": ANCHOR}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    fixed = lambda a, w, t: pa.FixedSizeListArray.from_arrays(pa.array(a.reshape(-1), type=t), w)  # noqa: E731
    cols = {f"annotations.gt.{k}": fixed(v, 4, pa.float32()) for k, v in gt.items()}
    cols |= {f"annotations.obj3d.{e}": fixed(np.zeros((n, 3)), 3, pa.float32()) for e in entities}
    cols["observation.timestamp_ns"] = fixed(np.arange(n) * 100_000_000, 1, pa.int64())
    cols["episode_index"] = pa.array(np.zeros(n, np.int64))
    # two files: rows must be joined in order
    table = pa.table(cols)
    pq.write_table(table.slice(0, 2), root / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(table.slice(2), root / "data" / "chunk-000" / "file-001.parquet")
    return root


def _boxes(n=6, hidden=()):
    rows = np.array([[10.0 * i, 0, 10.0 * i + 40, 40] for i in range(n)])
    rows[list(hidden)] = np.nan
    return rows


def test_dataset_to_tracker_to_report(tmp_path):
    ds = GroundTruthDataset.open(_write(tmp_path / "d", {"ent:a": _boxes(hidden=[0])}))
    assert ds.cameras == [""] and len(ds) == 6
    assert ds.wall_timestamps_ns[2] == ANCHOR + 200_000_000

    tracker, export = MOTTracker(min_hits=1), TracksExport(ds.provenance["scenario_id"], fps=ds.fps)
    for i, stamp in enumerate(ds.wall_timestamps_ns):
        tracker.update(ds.detections(i))
        export.add_frame(tracker, timestamp_ns=int(stamp))
    assert [len(f["tracks"]) for f in export.frames] == [0, 1, 1, 1, 1, 1]

    from pyrobovision.eval.mot_metrics import Tracklet

    pred = [Tracklet(t.track_id, {f - 1: d.bbox for f, d in t.detections}) for t in tracker.get_all_tracks()]
    metrics = evaluate(ds.tracklets(), pred)
    assert metrics["recall"] == metrics["precision"] == metrics["idf1"] == 1.0
    report = build_eval_report(ds.provenance, ds.scenario(), {"mot": metrics}, [])
    assert report["scenario"]["scenario_id"] == "s1"


def test_cameras_are_kept_apart(tmp_path):
    ds = GroundTruthDataset.open(
        _write(tmp_path / "d", {"robot_1.rgb.ent:a": _boxes(), "robot_2.rgb.ent.b": _boxes(hidden=range(6))})
    )
    assert ds.cameras == ["robot_1.rgb", "robot_2.rgb"]
    assert list(ds.boxes["robot_2.rgb"]) == ["ent.b"]
    assert ds.detections(0, "robot_2.rgb") == []
    with pytest.raises(ValueError, match="several cameras"):
        ds.tracklets()
    with pytest.raises(KeyError, match="no camera"):
        ds.tracklets("nope")


def test_missing_ground_truth_or_clock_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="annotations.gt"):
        GroundTruthDataset.open(_write(tmp_path / "a", {}))
    ds = GroundTruthDataset.open(_write(tmp_path / "b", {"ent:a": _boxes()}, clock=False))
    with pytest.raises(ValueError, match="epoch_anchor_ns"):
        _ = ds.wall_timestamps_ns
    with pytest.raises(FileNotFoundError):
        GroundTruthDataset.open(tmp_path / "missing")
