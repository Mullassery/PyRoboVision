from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection


@dataclass
class BBox3D:
    center: np.ndarray
    dimensions: np.ndarray
    rotation: np.ndarray
    confidence: float
    class_id: int = 0

    def volume(self) -> float:
        return float(np.prod(self.dimensions))

    def to_corners(self) -> np.ndarray:
        dx, dy, dz = self.dimensions / 2.0

        corners_local = np.array([
            [-dx, -dy, -dz],
            [dx, -dy, -dz],
            [dx, dy, -dz],
            [-dx, dy, -dz],
            [-dx, -dy, dz],
            [dx, -dy, dz],
            [dx, dy, dz],
            [-dx, dy, dz],
        ])

        corners_world = corners_local @ self.rotation.T + self.center
        return corners_world

    def get_projection_2d(self, intrinsics: np.ndarray) -> np.ndarray:
        corners_3d = self.to_corners()
        corners_homo = corners_3d @ intrinsics.T
        corners_2d = corners_homo[:, :2] / corners_homo[:, 2:3]
        return corners_2d

    def _half_spaces(self) -> np.ndarray:
        """The box as ``[normal, offset]`` rows with ``normal @ x + offset <= 0`` inside."""
        axes = np.asarray(self.rotation, dtype=float).T
        half = np.asarray(self.dimensions, dtype=float) / 2.0
        along = axes @ np.asarray(self.center, dtype=float)
        return np.vstack([
            np.hstack([axes, (-along - half)[:, None]]),
            np.hstack([-axes, (along - half)[:, None]]),
        ])

    def intersection_volume(self, other: "BBox3D") -> float:
        """Exact overlap volume of two oriented boxes."""
        if self.volume() <= 0 or other.volume() <= 0:
            return 0.0

        relative = np.asarray(self.rotation, dtype=float).T @ np.asarray(other.rotation, dtype=float)
        if np.allclose(relative, np.eye(3), atol=1e-9):
            offset = np.asarray(self.rotation, dtype=float).T @ (np.asarray(other.center) - np.asarray(self.center))
            half_a, half_b = np.asarray(self.dimensions) / 2.0, np.asarray(other.dimensions) / 2.0
            overlap = np.minimum(half_a, offset + half_b) - np.maximum(-half_a, offset - half_b)
            return float(np.prod(np.clip(overlap, 0.0, None)))

        # General case: intersect the 12 half-spaces around the largest inscribed ball.
        planes = np.vstack([self._half_spaces(), other._half_spaces()])
        ball = linprog(
            [0.0, 0.0, 0.0, -1.0],
            A_ub=np.hstack([planes[:, :3], np.ones((12, 1))]),
            b_ub=-planes[:, 3],
            bounds=[(None, None)] * 3 + [(0, None)],
            method="highs",
        )
        scale = float(min(np.min(self.dimensions), np.min(other.dimensions)))
        if not ball.success or ball.x[3] <= 1e-9 * scale:
            return 0.0  # apart, or only touching
        corners = HalfspaceIntersection(planes, ball.x[:3]).intersections
        return float(ConvexHull(corners).volume)

    def intersection_over_union(self, other: "BBox3D") -> float:
        """Volume IoU of two oriented boxes."""
        intersection = self.intersection_volume(other)
        union = self.volume() + other.volume() - intersection
        return float(min(1.0, intersection / union)) if union > 0 else 0.0


class Box3DConverter:
    def __init__(self, intrinsics: Optional[np.ndarray] = None):
        self.intrinsics = np.eye(3) if intrinsics is None else np.asarray(intrinsics, dtype=float)

    def from_2d_bbox_and_depth(
        self,
        bbox_2d: np.ndarray,
        depth_map: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        class_id: int = 0,
        confidence: float = 0.9,
        length: Optional[float] = None,
    ) -> BBox3D:
        """Lift a 2-D box to 3-D (camera frame, z forward) using the depth at its centre.

        One view cannot measure how far an object extends behind its visible
        surface. Pass ``length`` when you know it. Without it, the length is
        only the depth range of the visible surface inside the box, so it is a
        lower bound (0 for a flat, front-facing surface).

        Raises:
            ValueError: the depth at the box centre is not a positive number.
        """
        x_min, y_min, x_max, y_max = bbox_2d

        center_x_2d = (x_min + x_max) / 2
        center_y_2d = (y_min + y_max) / 2

        center_x_2d = int(np.clip(center_x_2d, 0, depth_map.shape[1] - 1))
        center_y_2d = int(np.clip(center_y_2d, 0, depth_map.shape[0] - 1))

        depth = float(depth_map[center_y_2d, center_x_2d])
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError(f"no valid depth at the box centre ({center_x_2d}, {center_y_2d}): {depth}")

        center_x_3d = (center_x_2d - cx) * depth / fx
        center_y_3d = (center_y_2d - cy) * depth / fy
        width_2d = x_max - x_min
        height_2d = y_max - y_min

        width_3d = (width_2d / fx) * depth
        height_3d = (height_2d / fy) * depth
        if length is not None:
            near, length_3d = depth, float(length)
        else:
            near, length_3d = self._visible_depth_range(
                bbox_2d, depth_map, depth, max(width_3d, height_3d)
            )
        center_z_3d = near + length_3d / 2.0

        return BBox3D(
            center=np.array([center_x_3d, center_y_3d, center_z_3d]),
            dimensions=np.array([width_3d, height_3d, length_3d]),
            rotation=np.eye(3),
            confidence=confidence,
            class_id=class_id,
        )

    @staticmethod
    def _visible_depth_range(bbox_2d, depth_map, center_depth, reach) -> tuple:
        """Nearest depth and depth range of the surface within ``reach`` of the centre depth.

        ``reach`` (the object's larger visible side) keeps background out.
        """
        rows, cols = depth_map.shape[:2]
        x0, x1 = np.clip([int(np.floor(bbox_2d[0])), int(np.ceil(bbox_2d[2]))], 0, cols)
        y0, y1 = np.clip([int(np.floor(bbox_2d[1])), int(np.ceil(bbox_2d[3]))], 0, rows)
        patch = np.asarray(depth_map[y0:y1, x0:x1], dtype=float).ravel()
        patch = patch[np.isfinite(patch) & (patch > 0)]
        patch = patch[np.abs(patch - center_depth) <= reach]
        if patch.size == 0:
            return center_depth, 0.0
        near, far = np.percentile(patch, [5, 95])
        return float(near), float(far - near)

    def from_point_cloud(
        self,
        points: np.ndarray,
        class_id: int = 0,
        confidence: float = 0.9,
    ) -> BBox3D:
        """Tightest box around the points along their principal axes.

        An empty cloud gives a zero-size box with confidence 0.
        """
        if len(points) == 0:
            return BBox3D(
                center=np.zeros(3),
                dimensions=np.zeros(3),
                rotation=np.eye(3),
                confidence=0.0,
                class_id=class_id,
            )

        points = np.asarray(points, dtype=float)
        rotation = self._compute_pca(points)
        local = points @ rotation
        low, high = local.min(axis=0), local.max(axis=0)

        return BBox3D(
            center=rotation @ ((low + high) / 2.0),
            dimensions=high - low,
            rotation=rotation,
            confidence=confidence,
            class_id=class_id,
        )

    def _compute_pca(self, points: np.ndarray) -> np.ndarray:
        """Principal axes as columns, longest first, forming a right-handed rotation."""
        if len(points) < 3:
            return np.eye(3)

        _, eigenvectors = np.linalg.eigh(np.cov(np.asarray(points, dtype=float).T))
        rotation = eigenvectors[:, ::-1].copy()
        if np.linalg.det(rotation) < 0:
            rotation[:, 2] *= -1
        return rotation

    def transform_3d_bbox(self, bbox: BBox3D, transform_matrix: np.ndarray) -> BBox3D:
        center_homo = np.append(bbox.center, 1)
        new_center = (transform_matrix @ center_homo)[:3]

        rotation_part = transform_matrix[:3, :3]
        new_rotation = rotation_part @ bbox.rotation

        return BBox3D(
            center=new_center,
            dimensions=bbox.dimensions,
            rotation=new_rotation,
            confidence=bbox.confidence,
            class_id=bbox.class_id,
        )

    def compute_iou_3d(self, bbox1: BBox3D, bbox2: BBox3D) -> float:
        return bbox1.intersection_over_union(bbox2)
