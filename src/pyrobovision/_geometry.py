"""Closest-approach geometry shared by the behavior and intent modules."""

import math
from typing import Tuple

import numpy as np


def closest_approach(
    position_a: np.ndarray, velocity_a: np.ndarray, position_b: np.ndarray, velocity_b: np.ndarray
) -> Tuple[float, float]:
    """``(time, distance)`` of the closest approach of two constant-velocity points.

    ``time`` is never negative: objects that are moving apart are closest now.
    """
    rel_pos = np.asarray(position_b, dtype=float) - np.asarray(position_a, dtype=float)
    rel_vel = np.asarray(velocity_b, dtype=float) - np.asarray(velocity_a, dtype=float)
    speed_sq = float(rel_vel @ rel_vel)
    t = max(0.0, -float(rel_pos @ rel_vel) / speed_sq) if speed_sq > 1e-12 else 0.0
    return t, float(np.linalg.norm(rel_pos + rel_vel * t))


def time_to_contact(
    position_a: np.ndarray,
    velocity_a: np.ndarray,
    position_b: np.ndarray,
    velocity_b: np.ndarray,
    radius: float,
) -> float:
    """First time the two points are within ``radius``; ``inf`` if they never are."""
    rel_pos = np.asarray(position_b, dtype=float) - np.asarray(position_a, dtype=float)
    rel_vel = np.asarray(velocity_b, dtype=float) - np.asarray(velocity_a, dtype=float)
    c = float(rel_pos @ rel_pos) - radius**2
    if c <= 0:
        return 0.0
    a = float(rel_vel @ rel_vel)
    b = float(rel_pos @ rel_vel)
    disc = b * b - a * c
    if a <= 1e-12 or b >= 0 or disc < 0:
        return math.inf
    return (-b - math.sqrt(disc)) / a
