"""Expose a Chapter 2 ``Path2D`` through the Chapter 4 reference-line API."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from scipy.spatial import KDTree
except ImportError:  # pragma: no cover - exercised only without SciPy installed.
    KDTree = None


class Path2DReferenceAdapter:
    """Adapt an existing scenario path without regenerating its geometry."""

    def __init__(self, path: Any) -> None:
        self.path = path
        self._points = np.asarray(path.points, dtype=float)
        self.s_dist = np.asarray(path.arc_lengths, dtype=float)
        self.theta_ref = np.asarray(path.headings, dtype=float)

        if self._points.ndim != 2 or self._points.shape[1] != 2:
            raise ValueError("path.points must be an Nx2 sequence.")
        if self._points.shape[0] < 2:
            raise ValueError("path.points must contain at least two points.")
        if self.s_dist.shape != (self._points.shape[0],):
            raise ValueError("path.arc_lengths must match path.points.")
        if self.theta_ref.shape != (self._points.shape[0],):
            raise ValueError("path.headings must match path.points.")
        if not np.all(np.isfinite(self._points)):
            raise ValueError("path.points must be finite.")
        if not np.all(np.isfinite(self.s_dist)):
            raise ValueError("path.arc_lengths must be finite.")
        if not np.all(np.diff(self.s_dist) > 0.0):
            raise ValueError("path.arc_lengths must be strictly increasing.")
        if not np.all(np.isfinite(self.theta_ref)):
            raise ValueError("path.headings must be finite.")

        self.total_length = float(path.total_length)
        self.points = tuple(map(tuple, self._points.tolist()))
        self.x_ref = self._points[:, 0]
        self.y_ref = self._points[:, 1]
        self.kappa_ref = self._estimate_curvature()
        self._kd_tree = KDTree(self._points) if KDTree is not None else None

    def get_nearest_reference(self, ego_x: float, ego_y: float) -> dict[str, float]:
        """Return the nearest Chapter 2 path sample and its Frenet-like error."""
        min_idx = int(self._query_indices(np.asarray([ego_x]), np.asarray([ego_y]))[0])
        xr = self.x_ref[min_idx]
        yr = self.y_ref[min_idx]
        theta = self.theta_ref[min_idx]
        dx = float(ego_x) - xr
        dy = float(ego_y) - yr

        return {
            "x_ref": float(xr),
            "y_ref": float(yr),
            "theta_ref": float(theta),
            "kappa_ref": float(self.kappa_ref[min_idx]),
            "lateral_error": float(np.cos(theta) * dy - np.sin(theta) * dx),
            "s_dist": float(self.s_dist[min_idx]),
        }

    def get_nearest_reference_vectorized(
        self,
        ego_x_array: np.ndarray,
        ego_y_array: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return nearest-reference data for arrays with a shared shape."""
        ego_x = np.asarray(ego_x_array, dtype=float)
        ego_y = np.asarray(ego_y_array, dtype=float)
        if ego_x.shape != ego_y.shape:
            raise ValueError("ego_x_array and ego_y_array must have the same shape.")

        min_indices = self._query_indices(ego_x, ego_y)
        xr = self.x_ref[min_indices]
        yr = self.y_ref[min_indices]
        theta = self.theta_ref[min_indices]
        dx = ego_x - xr
        dy = ego_y - yr

        return {
            "x_ref": xr,
            "y_ref": yr,
            "theta_ref": theta,
            "kappa_ref": self.kappa_ref[min_indices],
            "lateral_error": np.cos(theta) * dy - np.sin(theta) * dx,
            "s_dist": self.s_dist[min_indices],
        }

    def sample_at_s(self, s_values: np.ndarray | float) -> dict[str, np.ndarray]:
        """Interpolate reference-line fields at path progress values."""
        raw_s = np.asarray(s_values, dtype=float)
        clipped_s = np.clip(raw_s, 0.0, self.total_length)
        unwrapped_theta = np.unwrap(self.theta_ref)
        return {
            "x_ref": np.interp(clipped_s, self.s_dist, self.x_ref),
            "y_ref": np.interp(clipped_s, self.s_dist, self.y_ref),
            "theta_ref": np.interp(clipped_s, self.s_dist, unwrapped_theta),
            "kappa_ref": np.interp(clipped_s, self.s_dist, self.kappa_ref),
            "s_dist": clipped_s,
        }

    def _query_indices(self, ego_x: np.ndarray, ego_y: np.ndarray) -> np.ndarray:
        query_shape = ego_x.shape
        query_points = np.column_stack((ego_x.ravel(), ego_y.ravel()))
        if not np.all(np.isfinite(query_points)):
            raise ValueError("query coordinates must be finite.")

        if self._kd_tree is not None:
            _, min_indices = self._kd_tree.query(query_points)
        else:
            distances_sq = np.sum(
                (query_points[:, np.newaxis, :] - self._points[np.newaxis, :, :]) ** 2,
                axis=2,
            )
            min_indices = np.argmin(distances_sq, axis=1)
        return np.asarray(min_indices, dtype=int).reshape(query_shape)

    def _estimate_curvature(self) -> np.ndarray:
        unwrapped_headings = np.unwrap(self.theta_ref)
        with np.errstate(divide="ignore", invalid="ignore"):
            curvature = np.gradient(unwrapped_headings, self.s_dist)
        return np.nan_to_num(curvature, nan=0.0, posinf=0.0, neginf=0.0)
