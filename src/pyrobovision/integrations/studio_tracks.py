"""Tracks export for PyRoboStudio's track debugger (tracks export schema ``"1"``).

PyRoboStudio reads tracking results from a JSON export (contract:
PyRoboStudio ``docs/research/adapter-schemas.md`` §3, reader
``sidecar/src/pyrobostudio_sidecar/vision_tracks.py``)::

    {"schema_version": "1", "clip_id": "...", "max_age": 30,
     "frames": [{"frame": 0, "timestampNs": 0, "tracks": [
         {"track_id": 1, "bbox": [x1, y1, x2, y2], "class_id": 0,
          "confidence": 0.93, "time_since_update": 0, "hit_streak": 3,
          "is_confirmed": true}]}]}

Usage::

    tracker = MOTTracker()
    export = TracksExport(clip_id="run-42", max_age=tracker.max_age)
    for i, dets in enumerate(detections_per_frame):
        tracker.update(dets)
        export.add_frame(tracker, timestamp_ns=ts_ns[i])
    export.write("tracks.json")

Every live track is exported (confirmed or not, including tracks coasting
through an occlusion) so Studio can show staleness and confirmation state.
Pure standard library + NumPy, like the rest of the tracking core.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

__all__ = ["TRACKS_SCHEMA_VERSION", "TracksExport", "track_record"]

TRACKS_SCHEMA_VERSION = "1"


def track_record(track: Any) -> Optional[Dict[str, Any]]:
    """One ``Track`` as an export row, or None if it has no observed box yet."""
    if not getattr(track, "detections", None):
        return None  # get_bbox() would invent a placeholder 50x50 box
    _frame_id, det = track.detections[-1]
    bbox = [float(v) for v in list(det.bbox)[:4]]
    if len(bbox) != 4 or any(math.isnan(v) for v in bbox):
        return None
    x1, y1, x2, y2 = bbox
    bbox = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    confidence = float(getattr(det, "confidence", 1.0))
    return {
        "track_id": int(track.track_id),
        "bbox": bbox,
        "class_id": int(getattr(det, "class_id", 0)),
        "confidence": min(1.0, max(0.0, confidence)),
        "time_since_update": int(track.time_since_update),
        "hit_streak": int(track.hit_streak),
        "is_confirmed": bool(track.is_confirmed),
    }


class TracksExport:
    """Accumulate per-frame tracker state and write Studio's tracks export."""

    def __init__(self, clip_id: str, max_age: int = 30, fps: Optional[float] = None) -> None:
        """``fps`` times frames that are added without a ``timestamp_ns`` (frame / fps)."""
        if fps is not None and not fps > 0:
            raise ValueError("fps must be positive")
        self.fps = fps
        self.clip_id = str(clip_id)
        self.max_age = int(max_age)
        self.frames: List[Dict[str, Any]] = []

    def add_frame(
        self,
        tracks_or_tracker: Union[Any, Iterable[Any]],
        timestamp_ns: Optional[int] = None,
        frame: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Record one frame from a ``MOTTracker``/``ByteTrackTracker`` or a list of tracks.

        Passing the tracker exports all of its live tracks; passing the list
        ``update()`` returned exports only those (confirmed) tracks.

        Raises:
            ValueError: no ``timestamp_ns`` and the export has no ``fps``.
        """
        if hasattr(tracks_or_tracker, "get_all_tracks"):
            tracks = tracks_or_tracker.get_all_tracks()
        else:
            tracks = list(tracks_or_tracker)
        index = len(self.frames) if frame is None else int(frame)
        if timestamp_ns is None:
            if self.fps is None:
                raise ValueError("pass timestamp_ns, or create TracksExport with fps")
            timestamp_ns = round(index * 1_000_000_000 / self.fps)
        rows = [r for r in (track_record(t) for t in tracks) if r is not None]
        entry = {
            "frame": index,
            "timestampNs": int(timestamp_ns),
            "tracks": rows,
        }
        self.frames.append(entry)
        return entry

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": TRACKS_SCHEMA_VERSION,
            "clip_id": self.clip_id,
            "max_age": self.max_age,
            "frames": self.frames,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, sort_keys=True, indent=2)

    def write(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.write_text(self.to_json(), encoding="utf-8")
        return out
