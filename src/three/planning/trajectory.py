"""Trajectory primitives for belief-driven dual-track emergency planning."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TrajectoryPoint:
    """One time-indexed trajectory state in 2D or path coordinates."""

    t: float
    x: float
    y: float
    v: float = 0.0
    heading: float = 0.0
    a: float = 0.0
    s: float | None = None
    p_e: float = 0.0
    allow_reverse: bool = False

    def __post_init__(self) -> None:
        values: tuple[float, ...] = (
            self.t,
            self.x,
            self.y,
            self.v,
            self.heading,
            self.a,
            self.p_e,
        )
        if any(not isfinite(value) for value in values):
            raise ValueError("TrajectoryPoint values must be finite.")
        if self.s is not None and not isfinite(self.s):
            raise ValueError("TrajectoryPoint path coordinate s must be finite.")
        if self.t < 0.0:
            raise ValueError("TrajectoryPoint time t must be non-negative.")
        if self.v < 0.0 and not self.allow_reverse:
            raise ValueError("TrajectoryPoint speed v must be non-negative.")

    def xy(self) -> tuple[float, float]:
        """Return the planar position ``(x, y)``."""
        return self.x, self.y

    def path_coordinates(self) -> tuple[float, float]:
        """Return explicit longitudinal/lateral path coordinates ``(s, p_e)``."""
        if self.s is None:
            raise ValueError("path coordinate s is not available for this XY point.")
        return self.s, self.p_e


@dataclass(frozen=True)
class Trajectory:
    """A finite, strictly time-ordered 2D trajectory."""

    points: tuple[TrajectoryPoint, ...]
    name: str = ""

    def __post_init__(self) -> None:
        if not self.points:
            raise ValueError("Trajectory must contain at least one point.")

        previous_t: float | None = None
        for point in self.points:
            if not isinstance(point, TrajectoryPoint):
                raise TypeError("Trajectory points must be TrajectoryPoint instances.")
            if previous_t is not None and point.t <= previous_t:
                raise ValueError("Trajectory point times must be strictly increasing.")
            previous_t = point.t

    @classmethod
    def from_xy(
        cls,
        x_values: Sequence[float],
        y_values: Sequence[float],
        *,
        dt: float,
        speeds: Sequence[float] | None = None,
        headings: Sequence[float] | None = None,
        accelerations: Sequence[float] | None = None,
        allow_reverse: bool = False,
        name: str = "",
    ) -> "Trajectory":
        """Build a trajectory from coordinate sequences and a fixed time step."""
        if len(x_values) != len(y_values):
            raise ValueError("x_values and y_values must have the same length.")
        if len(x_values) == 0:
            raise ValueError("Trajectory must contain at least one point.")
        if len(x_values) > 1 and dt <= 0.0:
            raise ValueError("dt must be positive for multi-point trajectories.")
        if not isfinite(dt):
            raise ValueError("dt must be finite.")

        speeds = cls._expand_optional_sequence(speeds, len(x_values), 0.0, "speeds")
        headings = cls._expand_optional_sequence(headings, len(x_values), 0.0, "headings")
        accelerations = cls._expand_optional_sequence(
            accelerations,
            len(x_values),
            0.0,
            "accelerations",
        )

        points = tuple(
            TrajectoryPoint(
                t=index * dt,
                x=float(x),
                y=float(y),
                v=float(speeds[index]),
                heading=float(headings[index]),
                a=float(accelerations[index]),
                allow_reverse=allow_reverse,
            )
            for index, (x, y) in enumerate(zip(x_values, y_values))
        )
        return cls(points=points, name=name)

    @classmethod
    def from_path_coordinates(
        cls,
        s_values: Sequence[float],
        p_e_values: Sequence[float],
        *,
        dt: float,
        speeds: Sequence[float] | None = None,
        accelerations: Sequence[float] | None = None,
        allow_reverse: bool = False,
        allow_decreasing_s: bool = False,
        name: str = "",
    ) -> "Trajectory":
        """Build a trajectory in longitudinal path coordinates ``s/p_e``."""
        if len(s_values) != len(p_e_values):
            raise ValueError("s_values and p_e_values must have the same length.")
        if len(s_values) == 0:
            raise ValueError("Trajectory must contain at least one point.")
        if len(s_values) > 1 and dt <= 0.0:
            raise ValueError("dt must be positive for multi-point trajectories.")
        if not isfinite(dt):
            raise ValueError("dt must be finite.")

        s_numeric = [float(value) for value in s_values]
        if not allow_decreasing_s and any(
            current < previous for previous, current in zip(s_numeric, s_numeric[1:])
        ):
            raise ValueError("s_values must be non-decreasing.")

        speeds = cls._expand_optional_sequence(speeds, len(s_values), 0.0, "speeds")
        accelerations = cls._expand_optional_sequence(
            accelerations,
            len(s_values),
            0.0,
            "accelerations",
        )
        points = tuple(
            TrajectoryPoint(
                t=index * dt,
                x=float(s),
                y=float(p_e),
                v=float(speeds[index]),
                a=float(accelerations[index]),
                s=float(s),
                p_e=float(p_e),
                allow_reverse=allow_reverse,
            )
            for index, (s, p_e) in enumerate(zip(s_values, p_e_values))
        )
        return cls(points=points, name=name)

    def __len__(self) -> int:
        return len(self.points)

    @property
    def duration(self) -> float:
        """Return the trajectory time horizon."""
        return self.points[-1].t - self.points[0].t

    def positions(self) -> FloatArray:
        """Return an ``N x 2`` array of ``(x, y)`` positions."""
        return np.asarray([point.xy() for point in self.points], dtype=np.float64)

    def times(self) -> FloatArray:
        """Return trajectory timestamps."""
        return np.asarray([point.t for point in self.points], dtype=np.float64)

    def speeds(self) -> FloatArray:
        """Return trajectory speeds."""
        return np.asarray([point.v for point in self.points], dtype=np.float64)

    def accelerations(self) -> FloatArray:
        """Return trajectory longitudinal controls/accelerations."""
        return np.asarray([point.a for point in self.points], dtype=np.float64)

    def path_coordinates(self) -> FloatArray:
        """Return an ``N x 2`` array of explicit path coordinates ``(s, p_e)``."""
        return np.asarray(
            [point.path_coordinates() for point in self.points],
            dtype=np.float64,
        )

    def sample_nearest(self, t: float) -> TrajectoryPoint:
        """Return the point whose timestamp is nearest to ``t``."""
        if not isfinite(t):
            raise ValueError("sample time must be finite.")

        times = self.times()
        nearest_index = int(np.argmin(np.abs(times - t)))
        return self.points[nearest_index]

    @staticmethod
    def _expand_optional_sequence(
        values: Sequence[float] | None,
        expected_length: int,
        default: float,
        name: str,
    ) -> Sequence[float]:
        if values is None:
            return [default] * expected_length
        if len(values) != expected_length:
            raise ValueError(f"{name} must match the trajectory length.")
        return values


def __getattr__(name: str) -> object:
    """Compatibility shim for legacy imports from ``planning.trajectory``."""
    if name == "SafetyMarginConfig":
        from .risk_adaptive_margin import SafetyMarginConfig

        return SafetyMarginConfig
    if name in {"DualTrajectoryPlan", "TrajectoryValidationResult"}:
        from .dual_trajectory_plan import DualTrajectoryPlan, TrajectoryValidationResult

        return {
            "DualTrajectoryPlan": DualTrajectoryPlan,
            "TrajectoryValidationResult": TrajectoryValidationResult,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Trajectory", "TrajectoryPoint"]
