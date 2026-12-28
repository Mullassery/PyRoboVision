from enum import Enum
from dataclasses import dataclass
from typing import List
import numpy as np


class MotionPattern(Enum):
    """Single-track patterns come from ``BehaviorAnalyzer.classify_motion_pattern``.

    ``COLLISION_COURSE``, ``MERGING`` and ``DIVERGING`` describe pairs of tracks
    and are not produced by it; use ``BehaviorAnalyzer.is_collision_course``.
    """

    STOPPED = "stopped"
    TURNING = "turning"
    ACCELERATING = "accelerating"
    DECELERATING = "decelerating"
    MOVING_STRAIGHT = "moving_straight"
    COLLISION_COURSE = "collision_course"
    MERGING = "merging"
    DIVERGING = "diverging"
    UNKNOWN = "unknown"


class BehaviorPattern(Enum):
    """``ERRATIC_MOTION`` is reserved: no classifier in this package produces it."""

    STATIONARY = "stationary"
    LINEAR_MOTION = "linear_motion"
    CURVED_MOTION = "curved_motion"
    ERRATIC_MOTION = "erratic_motion"
    LANE_CHANGE = "lane_change"
    ACCELERATION_EVENT = "acceleration_event"
    BRAKING_EVENT = "braking_event"
    UNKNOWN = "unknown"


@dataclass
class MotionClassification:
    pattern: MotionPattern
    confidence: float
    duration: int
    start_frame: int
    velocity_magnitude: float
    angular_velocity: float


_EMPTY_FEATURES = {
    "velocity_magnitude": 0.0,
    "angular_velocity": 0.0,
    "acceleration_magnitude": 0.0,
    "longitudinal_acceleration": 0.0,
    "speed_variance": 0.0,
    "direction_variance": 0.0,
    "heading_change": 0.0,
    "peak_heading_deviation": 0.0,
    "lateral_offset": 0.0,
}


def extract_motion_features(positions: np.ndarray, velocities: np.ndarray, accelerations: np.ndarray) -> dict:
    """Motion features over a window of 2-D positions, velocities and accelerations.

    ``acceleration_magnitude`` is a norm, so it is never negative;
    ``longitudinal_acceleration`` is signed along the current velocity
    (negative = braking). Headings are unwrapped, so crossing +/-pi is not
    seen as a turn. ``lateral_offset`` is the signed sideways displacement
    (left positive) from the line of the window's first heading.
    """
    features = dict(_EMPTY_FEATURES)
    if len(positions) == 0:
        return features

    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    accelerations = np.asarray(accelerations, dtype=float)

    speeds = np.linalg.norm(velocities, axis=1) if len(velocities) else np.array([])
    if len(speeds):
        features["velocity_magnitude"] = float(speeds[-1])
    if len(speeds) > 1:
        features["speed_variance"] = float(np.var(speeds))

    if len(accelerations):
        features["acceleration_magnitude"] = float(np.linalg.norm(accelerations[-1]))
        if len(speeds) and speeds[-1] > 1e-6:
            features["longitudinal_acceleration"] = float(
                accelerations[-1] @ velocities[-1] / speeds[-1]
            )

    # A heading only exists while the object moves.
    moving = velocities[speeds > 1e-6] if len(speeds) else velocities
    if len(moving) > 1:
        headings = np.unwrap(np.arctan2(moving[:, 1], moving[:, 0]))
        features["angular_velocity"] = float(np.mean(np.abs(np.diff(headings))))
        features["direction_variance"] = float(np.var(headings))
        features["heading_change"] = float(abs(headings[-1] - headings[0]))
        features["peak_heading_deviation"] = float(np.max(np.abs(headings - headings[0])))
        dx, dy = positions[-1, :2] - positions[0, :2]
        features["lateral_offset"] = float(
            dy * np.cos(headings[0]) - dx * np.sin(headings[0])
        )

    return features
