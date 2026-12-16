"""Belief-driven implicit VRU risk field.

This module implements the Chapter 3.5 construction:

    U_implicit(q) = B_k * U_occ(q)

where ``U_occ`` is the deterministic occlusion risk field and ``B_k`` is the
temporal hidden-VRU risk belief. The resulting field keeps the spatial
structure of the risk-relevant blind zone while scaling it by event-level
belief.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
TrajectoryPoint = tuple[float, float]


@dataclass(frozen=True)
class ImplicitVRURiskFieldConfig:
    """Configuration for implicit VRU risk aggregation.

    Attributes:
        aggregate_mode: Aggregation mode for trajectory risk. Supported values
            are ``"integral"``, ``"mean"``, ``"sum"``, and ``"max"``.
        interpolation_mode: Field query mode. Supported values are
            ``"nearest"`` and ``"bilinear"``.
        boundary_mode: Out-of-grid query behavior. Supported values are
            ``"zero"``, ``"nearest"``, and ``"error"``.
    """

    aggregate_mode: str = "integral"
    interpolation_mode: str = "bilinear"
    boundary_mode: str = "zero"

    def __post_init__(self) -> None:
        if self.aggregate_mode not in {"integral", "mean", "sum", "max"}:
            raise ValueError(
                'aggregate_mode must be "integral", "mean", "sum", or "max".'
            )
        if self.interpolation_mode not in {"nearest", "bilinear"}:
            raise ValueError('interpolation_mode must be "nearest" or "bilinear".')
        if self.boundary_mode not in {"zero", "nearest", "error"}:
            raise ValueError('boundary_mode must be "zero", "nearest", or "error".')


class ImplicitVRURiskField:
    """Construct and query the belief-driven implicit VRU risk field."""

    def __init__(self, config: ImplicitVRURiskFieldConfig | None = None) -> None:
        self.config = config or ImplicitVRURiskFieldConfig()

    def compute(self, U_occ: Any, temporal_belief: float) -> FloatArray:
        """Return ``U_implicit = B_k * U_occ`` clipped to ``[0, 1]``.

        Non-finite ``U_occ`` entries are treated as unsupported risk evidence
        and converted to zero before clipping.
        """
        u_occ: FloatArray = self._as_2d_float_array(U_occ, "U_occ")
        safe_u_occ: FloatArray = np.nan_to_num(u_occ, nan=0.0, posinf=0.0, neginf=0.0)
        safe_u_occ = np.clip(safe_u_occ, 0.0, 1.0)

        belief: float = self._clip_unit(temporal_belief)
        u_implicit: FloatArray = belief * safe_u_occ
        u_implicit = np.nan_to_num(u_implicit, nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(u_implicit, 0.0, 1.0)

    def aggregate_along_trajectory(
        self,
        trajectory_points: Sequence[TrajectoryPoint],
        U_implicit: Any,
        x_vec: Any,
        y_vec: Any,
        dt: float = 1.0,
    ) -> tuple[float, list[float]]:
        """Aggregate implicit risk values sampled along a trajectory.

        Args:
            trajectory_points: Sequence of ``(x, y)`` trajectory points.
            U_implicit: 2D implicit VRU risk field.
            x_vec: Monotonic grid x coordinates corresponding to field columns.
            y_vec: Monotonic grid y coordinates corresponding to field rows.
            dt: Sampling interval used by ``aggregate_mode="integral"``.

        Returns:
            ``(J_risk, risk_trace)`` where ``risk_trace`` stores the queried
            risk value at each trajectory point for plotting and debugging.
        """
        if not trajectory_points:
            return 0.0, []

        field: FloatArray = self._as_2d_float_array(U_implicit, "U_implicit")
        safe_field: FloatArray = np.nan_to_num(field, nan=0.0, posinf=0.0, neginf=0.0)
        safe_field = np.clip(safe_field, 0.0, 1.0)
        x_axis: FloatArray = self._as_1d_float_array(x_vec, "x_vec")
        y_axis: FloatArray = self._as_1d_float_array(y_vec, "y_vec")
        self._validate_grid_shape(safe_field, x_axis, y_axis)
        safe_dt: float = self._sanitize_dt(dt)

        risk_trace: list[float] = [
            self._query_risk(x, y, safe_field, x_axis, y_axis)
            for x, y in trajectory_points
        ]
        if not risk_trace:
            return 0.0, []

        if self.config.aggregate_mode == "sum":
            j_risk = sum(risk_trace)
        elif self.config.aggregate_mode == "max":
            j_risk = max(risk_trace)
        elif self.config.aggregate_mode == "integral":
            j_risk = sum(risk_trace) * safe_dt
        else:
            j_risk = sum(risk_trace) / len(risk_trace)

        return max(float(j_risk), 0.0), risk_trace

    def _query_risk(
        self,
        x: float,
        y: float,
        field: FloatArray,
        x_axis: FloatArray,
        y_axis: FloatArray,
    ) -> float:
        x_value: float = self._sanitize_coordinate(x)
        y_value: float = self._sanitize_coordinate(y)
        if not isfinite(x_value) or not isfinite(y_value):
            if self.config.boundary_mode == "error":
                raise ValueError("trajectory query coordinates must be finite.")
            return 0.0

        if self._is_out_of_bounds(x_value, y_value, x_axis, y_axis):
            if self.config.boundary_mode == "error":
                raise ValueError(
                    f"trajectory point ({x_value}, {y_value}) is outside the risk-field grid."
                )
            if self.config.boundary_mode == "zero":
                return 0.0

        if self.config.interpolation_mode == "bilinear":
            return self._query_bilinear(x_value, y_value, field, x_axis, y_axis)

        return self._query_nearest(x_value, y_value, field, x_axis, y_axis)

    @staticmethod
    def _is_out_of_bounds(
        x: float,
        y: float,
        x_axis: FloatArray,
        y_axis: FloatArray,
    ) -> bool:
        """Return whether ``(x, y)`` lies outside the sampled field domain."""
        return x < x_axis[0] or x > x_axis[-1] or y < y_axis[0] or y > y_axis[-1]

    @staticmethod
    def _query_nearest(
        x: float,
        y: float,
        field: FloatArray,
        x_axis: FloatArray,
        y_axis: FloatArray,
    ) -> float:
        x_index: int = int(np.argmin(np.abs(x_axis - x)))
        y_index: int = int(np.argmin(np.abs(y_axis - y)))
        return float(field[y_index, x_index])

    @staticmethod
    def _query_bilinear(
        x: float,
        y: float,
        field: FloatArray,
        x_axis: FloatArray,
        y_axis: FloatArray,
    ) -> float:
        if x <= x_axis[0] or x >= x_axis[-1] or y <= y_axis[0] or y >= y_axis[-1]:
            return ImplicitVRURiskField._query_nearest(x, y, field, x_axis, y_axis)

        x_upper: int = int(np.searchsorted(x_axis, x))
        y_upper: int = int(np.searchsorted(y_axis, y))
        x_lower: int = x_upper - 1
        y_lower: int = y_upper - 1

        x0: float = float(x_axis[x_lower])
        x1: float = float(x_axis[x_upper])
        y0: float = float(y_axis[y_lower])
        y1: float = float(y_axis[y_upper])
        if x1 == x0 or y1 == y0:
            return ImplicitVRURiskField._query_nearest(x, y, field, x_axis, y_axis)

        tx: float = (x - x0) / (x1 - x0)
        ty: float = (y - y0) / (y1 - y0)
        q00: float = float(field[y_lower, x_lower])
        q10: float = float(field[y_lower, x_upper])
        q01: float = float(field[y_upper, x_lower])
        q11: float = float(field[y_upper, x_upper])

        top: float = (1.0 - tx) * q00 + tx * q10
        bottom: float = (1.0 - tx) * q01 + tx * q11
        return max((1.0 - ty) * top + ty * bottom, 0.0)

    @staticmethod
    def _as_2d_float_array(value: Any, name: str) -> FloatArray:
        array: FloatArray = np.asarray(value, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"{name} must be a 2D array.")
        return array

    @staticmethod
    def _as_1d_float_array(value: Any, name: str) -> FloatArray:
        array: FloatArray = np.asarray(value, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"{name} must be a 1D array.")
        if array.size == 0:
            raise ValueError(f"{name} must not be empty.")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain finite coordinates.")
        if array.size > 1 and not np.all(np.diff(array) > 0.0):
            raise ValueError(f"{name} must be strictly increasing.")
        return array

    @staticmethod
    def _validate_grid_shape(field: FloatArray, x_axis: FloatArray, y_axis: FloatArray) -> None:
        expected_shape: tuple[int, int] = (y_axis.size, x_axis.size)
        if field.shape != expected_shape:
            raise ValueError(
                f"U_implicit shape must be {expected_shape} for y_vec/x_vec, got {field.shape}."
            )

    @staticmethod
    def _sanitize_coordinate(value: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")

    @staticmethod
    def _sanitize_dt(value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return 1.0
        if not isfinite(numeric_value):
            return 1.0
        return max(numeric_value, 0.0)

    @staticmethod
    def _clip_unit(value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not isfinite(numeric_value):
            return 0.0
        return min(max(numeric_value, 0.0), 1.0)
