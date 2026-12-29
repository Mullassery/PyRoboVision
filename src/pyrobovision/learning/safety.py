import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SafetyViolation:
    constraint_name: str
    severity: float
    message: str
    timestamp: float = 0.0

    def __str__(self) -> str:
        return f"[{self.constraint_name}] {self.message} (severity: {self.severity:.2f})"


class ConstraintChecker:
    def __init__(self):
        self.constraints: Dict[str, callable] = {}
        self.violation_history: List[SafetyViolation] = []
        self.constraint_stats: Dict[str, Dict] = {}

    def register_constraint(
        self,
        name: str,
        constraint_fn: callable,
        threshold: float = 0.5,
    ) -> None:
        self.constraints[name] = {
            "fn": constraint_fn,
            "threshold": threshold,
        }

        self.constraint_stats[name] = {
            "violations": 0,
            "avg_value": 0.0,
            "max_value": 0.0,
            "min_value": float("inf"),
        }

    def check_constraint(self, name: str, state: Dict) -> Tuple[bool, float]:
        """``(satisfied, value)``. Fails closed.

        A constraint whose function raises ``KeyError`` (the state lacks a
        measurement it needs) or gives NaN is not satisfied, with value NaN.

        Raises:
            KeyError: no constraint of that name is registered.
        """
        if name not in self.constraints:
            raise KeyError(f"unknown constraint {name!r}")

        constraint_data = self.constraints[name]
        constraint_fn = constraint_data["fn"]
        threshold = constraint_data["threshold"]

        try:
            value = constraint_fn(state)
        except KeyError:
            value = float("nan")

        if np.isnan(value):
            self.constraint_stats[name]["violations"] += 1
            return False, float("nan")

        is_satisfied = bool(value <= threshold)

        self.constraint_stats[name]["avg_value"] = (
            0.9 * self.constraint_stats[name]["avg_value"] + 0.1 * value
        )
        self.constraint_stats[name]["max_value"] = max(
            self.constraint_stats[name]["max_value"], value
        )
        self.constraint_stats[name]["min_value"] = min(
            self.constraint_stats[name]["min_value"], value
        )

        if not is_satisfied:
            self.constraint_stats[name]["violations"] += 1

        return is_satisfied, value

    def check_all_constraints(self, state: Dict) -> Tuple[bool, List[SafetyViolation]]:
        all_satisfied = True
        violations = []

        for constraint_name in self.constraints:
            is_satisfied, value = self.check_constraint(constraint_name, state)

            if not is_satisfied:
                all_satisfied = False

                threshold = self.constraints[constraint_name]["threshold"]
                if np.isnan(value):
                    severity = 1.0
                    message = f"Constraint '{constraint_name}' cannot be checked: measurement missing"
                else:
                    severity = min(1.0, (value - threshold) / (threshold + 1e-8))
                    message = f"Constraint '{constraint_name}' violated: {value:.4f} > {threshold:.4f}"

                violation = SafetyViolation(
                    constraint_name=constraint_name,
                    severity=severity,
                    message=message,
                )

                violations.append(violation)
                self.violation_history.append(violation)

        return all_satisfied, violations

    def get_statistics(self) -> Dict:
        stats = {}

        for name, data in self.constraint_stats.items():
            stats[name] = {
                "violations": data["violations"],
                "avg_value": float(data["avg_value"]),
                "max_value": float(data["max_value"]),
                "min_value": float(data["min_value"]),
            }

        return stats

    def clear_history(self) -> None:
        self.violation_history.clear()


class SafetyValidator:
    """Checks ``[acceleration, steering_angle]`` actions against fixed limits.

    ``state`` must hold ``speed`` and ``min_distance_to_obstacle``. If either
    is missing the action is reported unsafe, because it cannot be checked.
    """

    def __init__(
        self,
        max_acceleration: float = 5.0,
        max_steering: float = 45.0,
        min_distance: float = 1.0,
        max_speed: float = 30.0,
    ):
        self.max_speed = max_speed
        self.max_acceleration = max_acceleration
        self.max_steering = max_steering
        self.min_distance = min_distance

        self.constraint_checker = ConstraintChecker()
        self._register_default_constraints()

    def _register_default_constraints(self) -> None:
        self.constraint_checker.register_constraint(
            "acceleration_limit",
            lambda state: abs(state.get("acceleration", 0.0)),
            threshold=self.max_acceleration,
        )

        self.constraint_checker.register_constraint(
            "steering_limit",
            lambda state: abs(state.get("steering_angle", 0.0)),
            threshold=self.max_steering,
        )

        self.constraint_checker.register_constraint(
            "collision_risk",
            lambda state: 1.0 / max(state["min_distance_to_obstacle"], 1e-8),
            threshold=1.0 / self.min_distance,
        )

        self.constraint_checker.register_constraint(
            "speed_limit",
            lambda state: state["speed"],
            threshold=self.max_speed,
        )

    def validate_action(self, action: np.ndarray, state: Dict) -> Tuple[bool, List[SafetyViolation]]:
        """``(is_safe, violations)``; ``state`` is not modified."""
        state = dict(state)
        if len(action) >= 1:
            state["acceleration"] = action[0]

        if len(action) >= 2:
            state["steering_angle"] = action[1]

        is_safe, violations = self.constraint_checker.check_all_constraints(state)

        return is_safe, violations

    def validate_trajectory(self, trajectory: np.ndarray, states: List[Dict]) -> Tuple[bool, List[SafetyViolation]]:
        all_safe = True
        all_violations = []

        for action, state in zip(trajectory, states):
            is_safe, violations = self.validate_action(action, state)

            if not is_safe:
                all_safe = False
                all_violations.extend(violations)

        return all_safe, all_violations

    def limit_action(self, action: np.ndarray) -> np.ndarray:
        """The action clipped to the acceleration and steering limits."""
        limited = np.array(action, dtype=float)
        if len(limited) >= 1:
            limited[0] = np.clip(limited[0], -self.max_acceleration, self.max_acceleration)
        if len(limited) >= 2:
            limited[1] = np.clip(limited[1], -self.max_steering, self.max_steering)
        return limited

    def correct_action(self, action: np.ndarray, state: Dict) -> np.ndarray:
        """The nearest action this validator allows.

        Limits are clipped. Too close to an obstacle: full braking. Over the
        speed limit, or speed or distance unknown: no further acceleration.
        This reduces a violation; it does not guarantee a safe outcome.
        """
        corrected = self.limit_action(action)
        _, violations = self.validate_action(action, state)
        if len(corrected) == 0:
            return corrected

        for violation in violations:
            if violation.constraint_name == "collision_risk" and "min_distance_to_obstacle" in state:
                corrected[0] = -self.max_acceleration
            elif violation.constraint_name in ("collision_risk", "speed_limit"):
                corrected[0] = min(corrected[0], 0.0)

        return corrected

    def get_safety_metrics(self) -> Dict:
        stats = self.constraint_checker.get_statistics()

        total_violations = sum(s["violations"] for s in stats.values())

        return {
            "total_violations": total_violations,
            "constraint_statistics": stats,
            "violation_history_length": len(self.constraint_checker.violation_history),
        }
