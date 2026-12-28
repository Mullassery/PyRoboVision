import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass
import math


@dataclass
class IMUData:
    timestamp: float
    accelerometer: np.ndarray  # specific force [ax, ay, az] in m/s² (reads +g on z when level and still)
    gyroscope: np.ndarray      # [gx, gy, gz] in rad/s
    magnetometer: Optional[np.ndarray] = None  # [mx, my, mz] in Gauss


@dataclass
class GPSData:
    timestamp: float
    latitude: float
    longitude: float
    altitude: float
    speed: float
    heading: float   # degrees clockwise from north
    accuracy: float  # Horizontal accuracy in meters


@dataclass
class FusionState:
    position: np.ndarray      # [east, north, up] in meters from the origin
    velocity: np.ndarray      # [east, north, up] in m/s
    orientation: np.ndarray   # [roll, pitch, yaw] in radians
    covariance: np.ndarray    # 9x9 state covariance


class SensorFusionEngine:
    """Kalman filter over position and velocity: IMU prediction, GPS correction.

    The world frame is east-north-up, metres from the origin. Orientation is
    integrated from the gyroscope only; GPS does not correct it, so it drifts
    and its covariance only grows.
    """

    def __init__(
        self,
        origin_lat: float = 0.0,
        origin_lon: float = 0.0,
        origin_alt: float = 0.0,
        process_noise: float = 0.01,
        measurement_noise_imu: float = 0.1,
        measurement_noise_gps: float = 1.0,
        gps_speed_noise: float = 0.5,
        gravity: float = 9.80665,
    ):
        """
        Args:
            process_noise: variance added to every state per second.
            measurement_noise_imu: accelerometer/gyroscope noise (std, m/s² and rad/s).
            measurement_noise_gps: scale on each fix's reported ``accuracy``
                (position std in metres = ``measurement_noise_gps * accuracy``).
            gps_speed_noise: GPS velocity noise (std, m/s).
            gravity: removed from the accelerometer; pass 0 for sensors that
                already report gravity-free linear acceleration.
        """
        self.gps_speed_noise = gps_speed_noise
        self.gravity = gravity
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self.origin_alt = origin_alt

        self.process_noise = process_noise
        self.measurement_noise_imu = measurement_noise_imu
        self.measurement_noise_gps = measurement_noise_gps

        self.state = FusionState(
            position=np.zeros(3),
            velocity=np.zeros(3),
            orientation=np.zeros(3),
            covariance=np.eye(9) * 0.1,
        )

        self.last_timestamp = None
        self.fusion_history = []

    def _gps_to_local(self, lat: float, lon: float, alt: float) -> np.ndarray:
        earth_radius = 6371000.0

        dlat = math.radians(lat - self.origin_lat)
        dlon = math.radians(lon - self.origin_lon)

        east = earth_radius * dlon * math.cos(math.radians(self.origin_lat))
        north = earth_radius * dlat
        up = alt - self.origin_alt

        return np.array([east, north, up])

    def _rotation_matrix_from_euler(self, roll: float, pitch: float, yaw: float) -> np.ndarray:
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)

        R = np.array([
            [cy * cp, -sy * cr + cy * sp * sr, sy * sr + cy * sp * cr],
            [sy * cp, cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr],
            [-sp, cp * sr, cp * cr],
        ])

        return R

    @staticmethod
    def _rotation_from_vector(rotvec: np.ndarray) -> np.ndarray:
        angle = float(np.linalg.norm(rotvec))
        if angle < 1e-12:
            return np.eye(3)
        x, y, z = rotvec / angle
        K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)

    @staticmethod
    def _euler_from_rotation(R: np.ndarray) -> np.ndarray:
        return np.array([
            math.atan2(R[2, 1], R[2, 2]),
            math.asin(max(-1.0, min(1.0, -R[2, 0]))),
            math.atan2(R[1, 0], R[0, 0]),
        ])

    def _record(self, timestamp: float, kind: str) -> None:
        self.fusion_history.append({
            "timestamp": timestamp,
            "type": kind,
            "state": FusionState(
                position=self.state.position.copy(),
                velocity=self.state.velocity.copy(),
                orientation=self.state.orientation.copy(),
                covariance=self.state.covariance.copy(),
            ),
        })

    def update_imu(self, imu_data: IMUData) -> FusionState:
        """Predict the state forward to this sample. The first sample only starts the clock."""
        if self.last_timestamp is None:
            self.last_timestamp = imu_data.timestamp
            self._record(imu_data.timestamp, "imu")
            return self.state

        dt = imu_data.timestamp - self.last_timestamp
        if dt < 0:
            raise ValueError(
                f"IMU sample at {imu_data.timestamp} is older than the last one ({self.last_timestamp})"
            )
        self.last_timestamp = imu_data.timestamp

        R = self._rotation_matrix_from_euler(*self.state.orientation)
        acc_world = R @ np.asarray(imu_data.accelerometer, dtype=float) - np.array([0.0, 0.0, self.gravity])

        self.state.position += self.state.velocity * dt + 0.5 * acc_world * dt**2
        self.state.velocity += acc_world * dt
        # Body rates are not Euler-angle rates: compose rotations instead of adding.
        rotated = R @ self._rotation_from_vector(np.asarray(imu_data.gyroscope, dtype=float) * dt)
        self.state.orientation = self._euler_from_rotation(rotated)

        F = np.eye(9)
        F[:3, 3:6] = np.eye(3) * dt
        noise = np.full(9, self.process_noise * dt)
        noise[3:] += (self.measurement_noise_imu * dt) ** 2
        self.state.covariance = F @ self.state.covariance @ F.T + np.diag(noise)

        self._record(imu_data.timestamp, "imu")
        return self.state

    def _correct(self, first: int, measured: np.ndarray, variance: float) -> None:
        """Kalman update from a direct measurement of consecutive states."""
        H = np.zeros((len(measured), 9))
        H[:, first:first + len(measured)] = np.eye(len(measured))
        noise = variance * np.eye(len(measured))

        x = self.get_state_vector()
        P = self.state.covariance
        gain = P @ H.T @ np.linalg.inv(H @ P @ H.T + noise)
        gain[6:] = 0.0  # GPS does not observe orientation
        x = x + gain @ (measured - H @ x)
        keep = np.eye(9) - gain @ H
        self.state.position, self.state.velocity = x[:3], x[3:6]
        self.state.covariance = keep @ P @ keep.T + gain @ noise @ gain.T

    def update_gps(self, gps_data: GPSData) -> FusionState:
        """Correct position (weighted by the fix's accuracy) and horizontal velocity."""
        if not gps_data.accuracy > 0:
            raise ValueError(f"GPS accuracy must be a positive number of metres, got {gps_data.accuracy}")

        gps_position = self._gps_to_local(gps_data.latitude, gps_data.longitude, gps_data.altitude)
        self._correct(0, gps_position, (self.measurement_noise_gps * gps_data.accuracy) ** 2)

        # Heading is meaningless at a standstill, but the zero speed is not.
        heading_rad = math.radians(gps_data.heading) if gps_data.speed > 0 else 0.0
        velocity = gps_data.speed * np.array([math.sin(heading_rad), math.cos(heading_rad)])
        if np.all(np.isfinite(velocity)):
            self._correct(3, velocity, self.gps_speed_noise**2)

        self._record(gps_data.timestamp, "gps")
        return self.state

    def get_state_vector(self) -> np.ndarray:
        return np.concatenate([
            self.state.position,
            self.state.velocity,
            self.state.orientation,
        ])

    def get_covariance(self) -> np.ndarray:
        return self.state.covariance.copy()

    def reset(self) -> None:
        self.state = FusionState(
            position=np.zeros(3),
            velocity=np.zeros(3),
            orientation=np.zeros(3),
            covariance=np.eye(9) * 0.1,
        )
        self.last_timestamp = None
        self.fusion_history.clear()

    def get_statistics(self) -> Dict:
        if not self.fusion_history:
            return {}

        imu_count = sum(1 for h in self.fusion_history if h["type"] == "imu")
        gps_count = sum(1 for h in self.fusion_history if h["type"] == "gps")

        return {
            "total_updates": len(self.fusion_history),
            "imu_updates": imu_count,
            "gps_updates": gps_count,
            "position": self.state.position.tolist(),
            "velocity": self.state.velocity.tolist(),
            "orientation": self.state.orientation.tolist(),
            "position_uncertainty": float(np.sqrt(np.trace(self.state.covariance[:3, :3]))),
        }
