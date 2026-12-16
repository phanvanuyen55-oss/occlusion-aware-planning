"""Convert aligned SIND trajectory segments into Chapter 2 ``Path2D`` objects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import atan2, isfinite
from pathlib import Path
import sys
from typing import Any

import numpy as np


try:
    from scenario_builder import Path2D
except ImportError:  # pragma: no cover - root-level package import fallback.
    chapter2_root = Path(__file__).resolve().parents[1] / "two"
    chapter2_root_text = str(chapter2_root)
    if chapter2_root_text not in sys.path:
        sys.path.insert(0, chapter2_root_text)
    from scenario_builder import Path2D


def _trajectory_coordinate(trajectory: Any, name: str) -> np.ndarray:
    if isinstance(trajectory, Mapping):
        if name not in trajectory:
            raise ValueError(f"Trajectory mapping is missing {name!r} coordinates.")
        values = trajectory[name]
    elif hasattr(trajectory, name):
        values = getattr(trajectory, name)
    else:
        raise ValueError(f"Trajectory object is missing {name!r} coordinates.")

    coordinates = np.asarray(values, dtype=float)
    if coordinates.ndim != 1:
        raise ValueError(f"Trajectory {name!r} coordinates must be one-dimensional.")
    if not np.all(np.isfinite(coordinates)):
        raise ValueError(f"Trajectory {name!r} coordinates must be finite.")
    return coordinates


def _filter_close_points(
    x: np.ndarray,
    y: np.ndarray,
    min_point_distance: float,
) -> list[tuple[float, float]]:
    if len(x) != len(y):
        raise ValueError("Trajectory x and y arrays must have matching lengths.")
    if not isfinite(min_point_distance) or min_point_distance < 0.0:
        raise ValueError("min_point_distance must be a finite non-negative value.")

    points: list[tuple[float, float]] = []
    for next_x, next_y in zip(x, y):
        point = (float(next_x), float(next_y))
        if not points:
            points.append(point)
            continue
        distance = float(np.hypot(point[0] - points[-1][0], point[1] - points[-1][1]))
        if distance > max(min_point_distance, 0.0):
            points.append(point)
    return points


def _trajectory_speed_metadata(trajectory: Any) -> dict[str, float] | None:
    if isinstance(trajectory, Mapping):
        speed = trajectory.get("speed")
    else:
        speed = getattr(trajectory, "speed", None)
    if speed is None:
        return None

    speed_values = np.asarray(speed, dtype=float)
    if speed_values.ndim != 1:
        raise ValueError("Trajectory 'speed' values must be one-dimensional.")
    finite_speed = speed_values[np.isfinite(speed_values) & (speed_values >= 0.0)]
    if finite_speed.size == 0:
        return None
    return {
        "speed_mean": float(np.mean(finite_speed)),
        "speed_p85": float(np.percentile(finite_speed, 85.0)),
        "speed_p95": float(np.percentile(finite_speed, 95.0)),
    }


def sind_trajectory_to_path2d(
    trajectory: Any,
    name: str = "",
    min_point_distance: float = 0.05,
) -> Path2D:
    """Build a Chapter 2 path from an aligned object containing ``x`` and ``y``."""
    del name  # Path2D currently has no name field; keep the parameter for API stability.
    x = _trajectory_coordinate(trajectory, "x")
    y = _trajectory_coordinate(trajectory, "y")
    points = _filter_close_points(x, y, min_point_distance)
    if len(points) < 2:
        raise ValueError("A Path2D requires at least two sufficiently distinct points.")

    arc_lengths = [0.0]
    segment_headings = []
    for start, end in zip(points[:-1], points[1:]):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        distance = float(np.hypot(dx, dy))
        arc_lengths.append(arc_lengths[-1] + distance)
        segment_headings.append(float(atan2(dy, dx)))

    total_length = arc_lengths[-1]
    if total_length <= 0.0:
        raise ValueError("A Path2D requires a positive total length.")

    return Path2D(
        points=tuple(points),
        arc_lengths=tuple(arc_lengths),
        headings=tuple([*segment_headings, segment_headings[-1]]),
        total_length=total_length,
        metadata=_trajectory_speed_metadata(trajectory),
    )


def build_path2d_set_from_sind_segments(
    segments: Sequence[Any],
    max_paths: int | None = None,
) -> tuple[Path2D, ...]:
    """Convert an ordered SIND segment collection into a Chapter 2 path tuple."""
    if max_paths is not None and max_paths < 0:
        raise ValueError("max_paths must be non-negative or None.")
    selected_segments = segments if max_paths is None else segments[:max_paths]
    return tuple(
        sind_trajectory_to_path2d(segment, name=f"sind_vru_path_{index}")
        for index, segment in enumerate(selected_segments)
    )
