"""Ground truth from PyRoboFrames datasets, ready for tracking and evaluation.

PyRoboFrames converts simulator recordings to LeRobot v3.0 datasets whose
``annotations.gt.*`` columns hold one 2-D box per entity (NaN = not visible)
and whose ``meta/info.json`` carries the recording's provenance and clock.
This reader needs only the files, not PyRoboFrames itself::

    gt = GroundTruthDataset.open("datasets/run-42")
    for camera in gt.cameras:
        metrics = evaluate(gt.tracklets(camera), my_tracklets[camera])
    report = build_eval_report(gt.provenance, gt.scenario(), {"mot": metrics}, [])

Requires ``pip install "pyrobovision[datasets]"`` (pyarrow).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..eval.mot_metrics import Tracklet
from ..tracking.mot import Detection

__all__ = ["GroundTruthDataset"]

_GT = "annotations.gt."
_OBJ3D = "annotations.obj3d."


@dataclass
class GroundTruthDataset:
    """Per-frame ground truth of one dataset.

    ``boxes[camera][entity]`` is an ``(N, 4)`` array of ``[x1, y1, x2, y2]``
    with NaN rows where the entity is not visible. ``camera`` is ``""`` when
    the dataset has a single view and does not name it.
    """

    path: Path
    boxes: Dict[str, Dict[str, np.ndarray]]
    timestamps_ns: np.ndarray  # simulation time
    episode_index: np.ndarray
    fps: float
    provenance: Dict[str, Any] = field(default_factory=dict)
    epoch_anchor_ns: Optional[int] = None

    @classmethod
    def open(cls, path: Union[str, Path]) -> "GroundTruthDataset":
        """Read a dataset directory.

        Raises:
            FileNotFoundError: not a LeRobot v3.0 dataset directory.
            ValueError: the dataset has no ``annotations.gt.*`` columns.
        """
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError(
                'reading datasets requires pyarrow: pip install "pyrobovision[datasets]"'
            ) from exc

        root = Path(path)
        info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
        files = sorted((root / "data").glob("*/*.parquet"))
        if not files:
            raise FileNotFoundError(f"{root}: no data/*/*.parquet files")

        names = pq.read_schema(files[0]).names
        gt_columns = [n for n in names if n.startswith(_GT)]
        if not gt_columns:
            raise ValueError(f"{root}: no {_GT}* columns (ground truth comes from simulator recordings)")
        extra = [n for n in ("observation.timestamp_ns", "timestamp", "episode_index") if n in names]
        table = pa.concat_tables([pq.read_table(f, columns=gt_columns + extra) for f in files])

        entities = sorted((n[len(_OBJ3D):] for n in names if n.startswith(_OBJ3D)), key=len, reverse=True)
        boxes: Dict[str, Dict[str, np.ndarray]] = {}
        for column in gt_columns:
            camera, entity = cls._split_key(column[len(_GT):], entities)
            rows = np.asarray(table.column(column).to_pylist(), dtype=float).reshape(-1, 4)
            boxes.setdefault(camera, {})[entity] = rows

        n = table.num_rows
        fps = float(info["fps"])
        if "observation.timestamp_ns" in extra:
            stamps = np.asarray(table.column("observation.timestamp_ns").to_pylist(), dtype=np.int64).reshape(n)
        elif "timestamp" in extra:
            seconds = np.asarray(table.column("timestamp").to_pylist(), dtype=float).reshape(n)
            stamps = np.round(seconds * 1e9).astype(np.int64)
        else:
            raise ValueError(f"{root}: no timestamp column")
        episodes = (
            np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64).reshape(n)
            if "episode_index" in extra
            else np.zeros(n, np.int64)
        )
        anchor = (info.get("recording_clock") or {}).get("epoch_anchor_ns")
        return cls(
            path=root,
            boxes=boxes,
            timestamps_ns=stamps,
            episode_index=episodes,
            fps=fps,
            provenance=info.get("dataset_provenance_sync") or {},
            epoch_anchor_ns=int(anchor) if anchor is not None else None,
        )

    @staticmethod
    def _split_key(key: str, entities: List[str]) -> "tuple[str, str]":
        """``<entity>`` or ``<camera>.<entity>``; both parts may contain dots."""
        for entity in entities:
            if key == entity:
                return "", entity
            if key.endswith("." + entity):
                return key[: -len(entity) - 1], entity
        camera, _, entity = key.rpartition(".")
        return camera, entity

    def __len__(self) -> int:
        return len(self.timestamps_ns)

    @property
    def cameras(self) -> List[str]:
        return sorted(self.boxes)

    @property
    def wall_timestamps_ns(self) -> np.ndarray:
        """Nanoseconds since the Unix epoch, the clock of the original recording."""
        if self.epoch_anchor_ns is None:
            raise ValueError(f"{self.path}: meta/info.json has no recording_clock.epoch_anchor_ns")
        return self.timestamps_ns + self.epoch_anchor_ns

    def _view(self, camera: Optional[str]) -> Dict[str, np.ndarray]:
        if camera is None:
            if len(self.boxes) != 1:
                raise ValueError(f"several cameras, name one of {self.cameras}")
            return next(iter(self.boxes.values()))
        try:
            return self.boxes[camera]
        except KeyError:
            raise KeyError(f"no camera {camera!r}; have {self.cameras}") from None

    def tracklets(self, camera: Optional[str] = None) -> List[Tracklet]:
        """One ``Tracklet`` per entity, as ``evaluate`` expects. Never mix cameras."""
        return [
            Tracklet(entity, {i: None if np.isnan(row).any() else row for i, row in enumerate(rows)})
            for entity, rows in self._view(camera).items()
        ]

    def detections(self, frame: int, camera: Optional[str] = None) -> List[Detection]:
        """The visible ground-truth boxes of a frame, as a perfect detector would report them."""
        view = self._view(camera)
        return [
            Detection(bbox=rows[frame].copy(), confidence=1.0, class_id=i)
            for i, rows in enumerate(view.values())
            if not np.isnan(rows[frame]).any()
        ]

    def scenario(self) -> Dict[str, Any]:
        """The scenario block for ``build_eval_report``."""
        return {
            "scenario_id": self.provenance.get("scenario_id"),
            "fps": self.fps,
            "frames": len(self),
            "episodes": int(len(np.unique(self.episode_index))),
            "cameras": self.cameras,
        }
