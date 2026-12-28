import numpy as np
from enum import Enum
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .._geometry import closest_approach, time_to_contact


class Intent(Enum):
    CONTINUE = "continue"
    LANE_CHANGE_LEFT = "lane_change_left"
    LANE_CHANGE_RIGHT = "lane_change_right"
    ACCELERATE = "accelerate"
    DECELERATE = "decelerate"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    STOP = "stop"
    MERGE = "merge"
    DIVERGE = "diverge"
    EVASION = "evasion"
    UNKNOWN = "unknown"


@dataclass
class IntentPrediction:
    intent: Intent
    confidence: float
    lookahead_frames: int
    predicted_position: np.ndarray
    reasoning: str


class IntentPredictor:
    def __init__(self, lookahead_frames: int = 30, confidence_threshold: float = 0.6, fps: float = 30.0):
        """``fps`` converts ``lookahead_frames`` to seconds for ``predicted_position``.

        ``confidence_threshold`` is not applied here: every prediction is
        returned with its confidence, and ``is_confident`` applies the threshold.
        """
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = fps
        self.lookahead_frames = lookahead_frames
        self.confidence_threshold = confidence_threshold

    def is_confident(self, prediction: IntentPrediction) -> bool:
        return prediction.confidence >= self.confidence_threshold

    def predict_intent(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        accelerations: np.ndarray,
        heading_changes: np.ndarray,
    ) -> IntentPrediction:
        if len(positions) < 2:
            return IntentPrediction(
                intent=Intent.UNKNOWN,
                confidence=0.0,
                lookahead_frames=self.lookahead_frames,
                predicted_position=positions[-1] if len(positions) > 0 else np.array([0, 0]),
                reasoning="Insufficient history",
            )

        velocity = velocities[-1]
        acceleration = accelerations[-1] if len(accelerations) > 0 else np.array([0, 0])
        heading_change = heading_changes[-1] if len(heading_changes) > 0 else 0

        velocity_magnitude = np.linalg.norm(velocity)

        if velocity_magnitude < 0.5:
            return self._predict_stationary(positions[-1])

        vel_direction = velocity / (velocity_magnitude + 1e-6)
        accel_along_velocity = np.dot(acceleration, vel_direction)

        if accel_along_velocity > 0.5:
            intent, confidence = Intent.ACCELERATE, min(0.9, accel_along_velocity / 1.0)
        elif accel_along_velocity < -0.5:
            intent, confidence = Intent.DECELERATE, min(0.9, abs(accel_along_velocity) / 1.0)
        elif abs(heading_change) > 0.2:
            if heading_change > 0:
                intent, confidence = Intent.TURN_LEFT, 0.8
            else:
                intent, confidence = Intent.TURN_RIGHT, 0.8
        else:
            intent, confidence = Intent.CONTINUE, 0.85

        predicted_position = positions[-1] + velocity * self.lookahead_frames / self.fps

        return IntentPrediction(
            intent=intent,
            confidence=confidence,
            lookahead_frames=self.lookahead_frames,
            predicted_position=predicted_position,
            reasoning=self._generate_reasoning(intent, velocity_magnitude, accel_along_velocity, heading_change),
        )

    def predict_multiple_intents(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        accelerations: np.ndarray,
        heading_changes: np.ndarray,
    ) -> List[Tuple[Intent, float]]:
        if len(positions) < 2:
            return [(Intent.UNKNOWN, 0.0)]

        velocity = velocities[-1]
        acceleration = accelerations[-1] if len(accelerations) > 0 else np.array([0, 0])
        heading_change = heading_changes[-1] if len(heading_changes) > 0 else 0

        velocity_magnitude = np.linalg.norm(velocity)
        accel_along_velocity = (
            float(np.dot(acceleration, velocity) / velocity_magnitude) if velocity_magnitude > 1e-6 else 0.0
        )

        intents = []

        if velocity_magnitude < 0.5:
            intents.append((Intent.STOP, 0.9))
        else:
            intents.append((Intent.CONTINUE, 0.7))

        if accel_along_velocity > 0.5:
            intents.append((Intent.ACCELERATE, min(0.9, accel_along_velocity)))
        elif accel_along_velocity < -0.5:
            intents.append((Intent.DECELERATE, min(0.9, -accel_along_velocity)))

        if heading_change > 0.2:
            intents.append((Intent.TURN_LEFT, 0.8))
        elif heading_change < -0.2:
            intents.append((Intent.TURN_RIGHT, 0.8))

        intents.sort(key=lambda x: x[1], reverse=True)

        return intents

    def _predict_stationary(self, position: np.ndarray) -> IntentPrediction:
        return IntentPrediction(
            intent=Intent.STOP,
            confidence=0.95,
            lookahead_frames=self.lookahead_frames,
            predicted_position=position.copy(),
            reasoning="Vehicle is stationary",
        )

    def _generate_reasoning(self, intent: Intent, velocity: float, acceleration: float, heading_change: float) -> str:
        parts = []

        if velocity < 0.5:
            parts.append("low velocity")
        elif velocity > 2.0:
            parts.append("high velocity")

        if acceleration > 0.5:
            parts.append("positive acceleration")
        elif acceleration < -0.5:
            parts.append("negative acceleration (braking)")

        if abs(heading_change) > 0.2:
            direction = "left" if heading_change > 0 else "right"
            parts.append(f"heading change to {direction}")

        reasoning = f"{intent.value}: " + ", ".join(parts) if parts else intent.value

        return reasoning

    def predict_collision_intent(
        self,
        ego_position: np.ndarray,
        ego_velocity: np.ndarray,
        other_position: np.ndarray,
        other_velocity: np.ndarray,
        time_to_collision_threshold: float = 3.0,
        collision_radius: float = 1.0,
    ) -> Tuple[bool, float, str]:
        """``(is_collision, confidence, reasoning)`` for two constant-velocity objects.

        A collision means they come within ``collision_radius`` before
        ``time_to_collision_threshold``. ``confidence`` belongs to the returned
        answer: it falls towards 0 as the contact time nears the threshold.
        """
        ego_position, other_position = np.asarray(ego_position, float), np.asarray(other_position, float)
        distance = float(np.linalg.norm(other_position - ego_position))
        ttc = time_to_contact(ego_position, ego_velocity, other_position, other_velocity, collision_radius)

        if not np.isfinite(ttc):
            _, miss = closest_approach(ego_position, ego_velocity, other_position, other_velocity)
            return False, 1.0, f"No contact: closest approach {miss:.2f}m, distance: {distance:.2f}m"

        is_collision = ttc < time_to_collision_threshold
        margin = min(ttc, time_to_collision_threshold) / max(ttc, time_to_collision_threshold, 1e-9)
        return is_collision, 1.0 - margin, f"TTC: {ttc:.2f}s, distance: {distance:.2f}m"

    def estimate_evasion_trajectory(
        self,
        ego_position: np.ndarray,
        ego_velocity: np.ndarray,
        obstacle_position: np.ndarray,
        obstacle_velocity: np.ndarray,
        safety_distance: float = 1.0,
    ) -> Optional[np.ndarray]:
        """A velocity that steers around the obstacle, or None if no evasion is needed.

        None means the obstacle is further than three safety distances away, or
        will pass at more than ``safety_distance`` on the current velocities.
        The result is at right angles to the line of sight, on the side the
        obstacle is already passing (left for an exact head-on approach).
        """
        ego_position, ego_velocity = np.asarray(ego_position, float), np.asarray(ego_velocity, float)
        obstacle_velocity = np.asarray(obstacle_velocity, float)
        relative_pos = np.asarray(obstacle_position, float) - ego_position
        distance = np.linalg.norm(relative_pos)

        if distance > safety_distance * 3:
            return None

        _, miss = closest_approach(ego_position, ego_velocity, obstacle_position, obstacle_velocity)
        if miss > safety_distance:
            return None

        if distance > 1e-6:
            perpendicular = np.array([-relative_pos[1], relative_pos[0]]) / distance
        else:
            perpendicular = np.array([-ego_velocity[1], ego_velocity[0]])
            perpendicular = perpendicular / (np.linalg.norm(perpendicular) + 1e-6)

        # Speed of ego relative to the obstacle across the line of sight.
        drift = float(perpendicular @ (ego_velocity - obstacle_velocity))
        side = -1.0 if drift < -1e-9 else 1.0

        # A stopped robot still has to move out of the way of a moving obstacle.
        speed = max(np.linalg.norm(ego_velocity), np.linalg.norm(obstacle_velocity))
        return perpendicular * side * speed
