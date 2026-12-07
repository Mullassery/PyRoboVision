"""TracksExport writes PyRoboStudio's tracks export (schema "1")."""

import json

import numpy as np
import pytest

from pyrobovision import TracksExport
from pyrobovision.integrations.studio_tracks import track_record
from pyrobovision.tracking.mot import Detection, MOTTracker, Track

REQUIRED_TRACK_KEYS = {
    "track_id",
    "bbox",
    "class_id",
    "confidence",
    "time_since_update",
    "hit_streak",
    "is_confirmed",
}


def _run(frames=6, occlude_from=4):
    tracker = MOTTracker(max_age=3)
    export = TracksExport(clip_id="clip-1", max_age=tracker.max_age)
    for i in range(frames):
        dets = (
            []
            if i >= occlude_from
            else [
                Detection(
                    bbox=np.array([10.0 + i, 10.0, 50.0 + i, 60.0]), confidence=0.9, class_id=2
                )
            ]
        )
        tracker.update(dets)
        export.add_frame(tracker, timestamp_ns=1_000_000 * i)
    return export


def test_export_matches_studio_contract():
    data = json.loads(_run().to_json())
    assert data["schema_version"] == "1"
    assert data["clip_id"] == "clip-1" and data["max_age"] == 3
    assert [f["frame"] for f in data["frames"]] == list(range(6))
    assert data["frames"][2]["timestampNs"] == 2_000_000
    for f in data["frames"]:
        for t in f["tracks"]:
            assert set(t) == REQUIRED_TRACK_KEYS
            x1, y1, x2, y2 = t["bbox"]
            assert x1 <= x2 and y1 <= y2
            assert 0.0 <= t["confidence"] <= 1.0
            assert t["class_id"] == 2


def test_confirmation_and_occlusion_are_visible():
    frames = _run().to_dict()["frames"]
    assert frames[0]["tracks"][0]["is_confirmed"] is False
    assert frames[3]["tracks"][0]["is_confirmed"] is True
    # occluded track coasts with growing time_since_update
    assert frames[5]["tracks"][0]["time_since_update"] == 2


def test_track_without_detection_is_skipped():
    assert track_record(Track(track_id=9)) is None


def test_write(tmp_path):
    path = _run().write(tmp_path / "tracks.json")
    assert json.loads(path.read_text())["frames"]


def test_studio_reader_accepts_export(tmp_path):
    vt = pytest.importorskip("pyrobostudio_sidecar.vision_tracks")
    data = vt.load_tracks(_run().write(tmp_path / "t.json"))
    assert vt.summarize(data)["frames"] == 6
