"""Align SIND trajectory segments with the chapter-two scene coordinate system."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from datasets.sind_ebike_loader import SINDTrajectory


_INITIAL_HEADING_SEGMENTS = 5


@dataclass(frozen=True)
class TrajectoryAlignmentConfig:
    target_start: tuple[float, float]
    target_heading: float = math.pi
    scale: float = 1.0
    preserve_shape: bool = True

    def __post_init__(self) -> None:
        if len(self.target_start) != 2 or not np.all(np.isfinite(self.target_start)):
            raise ValueError("target_start must contain two finite coordinates.")
        if not math.isfinite(self.target_heading):
            raise ValueError("target_heading must be finite.")
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("scale must be a finite positive value.")


@dataclass(frozen=True)
class SINDCoordinateTransform:
    """Configurable offline transform from SIND coordinates to scene coordinates.

    This is an offline scenario-construction transform. It should not be used to
    expose future SIND ground truth to online hidden inference.
    """

    scale: float = 1.0
    rotation: float = 0.0
    translation_x: float = 0.0
    translation_y: float = 0.0
    flip_x: bool = False
    flip_y: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.scale)) or float(self.scale) <= 0.0:
            raise ValueError("scale must be a finite positive value.")
        for field_name in ("rotation", "translation_x", "translation_y"):
            if not math.isfinite(float(getattr(self, field_name))):
                raise ValueError(f"{field_name} must be finite.")
        if not isinstance(self.flip_x, bool):
            raise ValueError("flip_x must be a bool.")
        if not isinstance(self.flip_y, bool):
            raise ValueError("flip_y must be a bool.")

    def apply(self, points_xy) -> np.ndarray:
        """Apply flip, scale, rotation, and translation to x/y points."""
        points, original_shape = _coerce_points_xy(points_xy)
        working = points.copy()
        if self.flip_x:
            working[:, 0] *= -1.0
        if self.flip_y:
            working[:, 1] *= -1.0
        working *= float(self.scale)
        transformed = _rotate_xy(working, float(self.rotation))
        transformed[:, 0] += float(self.translation_x)
        transformed[:, 1] += float(self.translation_y)
        return transformed.reshape(original_shape)

    def inverse(self, points_xy) -> np.ndarray:
        """Map scene-aligned points back into the original SIND coordinates."""
        points, original_shape = _coerce_points_xy(points_xy)
        working = points.copy()
        working[:, 0] -= float(self.translation_x)
        working[:, 1] -= float(self.translation_y)
        working = _rotate_xy(working, -float(self.rotation))
        working /= float(self.scale)
        if self.flip_y:
            working[:, 1] *= -1.0
        if self.flip_x:
            working[:, 0] *= -1.0
        return working.reshape(original_shape)

    def transform_xy(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Adapter used by SINDTrackVRUActor coordinate_transform."""
        points = np.column_stack((np.asarray(x, dtype=float), np.asarray(y, dtype=float)))
        transformed = self.apply(points)
        return transformed[:, 0], transformed[:, 1]

    def transform(self, points_xy) -> np.ndarray:
        """Scikit-style alias for callers expecting ``transform(points)``."""
        return self.apply(points_xy)

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "scale": float(self.scale),
            "rotation": float(self.rotation),
            "translation_x": float(self.translation_x),
            "translation_y": float(self.translation_y),
            "flip_x": bool(self.flip_x),
            "flip_y": bool(self.flip_y),
        }


def estimate_transform_from_start_heading(
    points_xy,
    *,
    target_start: tuple[float, float],
    target_heading: float,
    scale: float = 1.0,
    flip_x: bool = False,
    flip_y: bool = False,
) -> SINDCoordinateTransform:
    """Estimate a manual transform that maps a track start and heading to a target."""
    points, _shape = _coerce_points_xy(points_xy)
    working = points.copy()
    if flip_x:
        working[:, 0] *= -1.0
    if flip_y:
        working[:, 1] *= -1.0
    source_heading = estimate_initial_heading(working[:, 0], working[:, 1])
    rotation = float(target_heading - source_heading)
    rotated_start = _rotate_xy(working[:1] * float(scale), rotation)[0]
    translation_x = float(target_start[0] - rotated_start[0])
    translation_y = float(target_start[1] - rotated_start[1])
    return SINDCoordinateTransform(
        scale=scale,
        rotation=rotation,
        translation_x=translation_x,
        translation_y=translation_y,
        flip_x=flip_x,
        flip_y=flip_y,
    )


def _coerce_points_xy(points_xy) -> tuple[np.ndarray, tuple[int, ...]]:
    points = np.asarray(points_xy, dtype=float)
    original_shape = points.shape
    if points.shape == (2,):
        points = points.reshape(1, 2)
        original_shape = (2,)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must be an Nx2 array or one x/y pair.")
    if not np.all(np.isfinite(points)):
        raise ValueError("points_xy must contain only finite values.")
    return points, original_shape


def _rotate_xy(points_xy: np.ndarray, rotation: float) -> np.ndarray:
    cos_rotation = math.cos(rotation)
    sin_rotation = math.sin(rotation)
    return np.column_stack(
        (
            points_xy[:, 0] * cos_rotation - points_xy[:, 1] * sin_rotation,
            points_xy[:, 0] * sin_rotation + points_xy[:, 1] * cos_rotation,
        )
    )


def _validated_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.ndim != 1 or y_values.ndim != 1:
        raise ValueError("x and y arrays must be one-dimensional.")
    if len(x_values) != len(y_values):
        raise ValueError("x and y arrays must have matching lengths.")
    if len(x_values) < 2:
        raise ValueError("At least two trajectory points are required.")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("x and y arrays must contain only finite values.")
    return x_values, y_values


def estimate_initial_heading(x: np.ndarray, y: np.ndarray) -> float:
    """Estimate initial motion direction from the first few non-stationary steps."""
    x_values, y_values = _validated_xy(x, y)
    dx = np.diff(x_values)[:_INITIAL_HEADING_SEGMENTS]
    dy = np.diff(y_values)[:_INITIAL_HEADING_SEGMENTS]
    moving = np.hypot(dx, dy) > np.finfo(float).eps
    if not moving.any():
        raise ValueError("Initial trajectory points do not contain measurable motion.")
    return float(np.arctan2(np.sum(dy[moving]), np.sum(dx[moving])))


def _mirror_about_initial_direction(
    x: np.ndarray,
    y: np.ndarray,
    initial_heading: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror lateral offsets while preserving the source initial direction."""
    cos_heading = math.cos(initial_heading)
    sin_heading = math.sin(initial_heading)
    longitudinal = x * cos_heading + y * sin_heading
    lateral = -x * sin_heading + y * cos_heading
    lateral = -lateral
    return (
        longitudinal * cos_heading - lateral * sin_heading,
        longitudinal * sin_heading + lateral * cos_heading,
    )


def align_xy_to_target(
    x: np.ndarray,
    y: np.ndarray,
    config: TrajectoryAlignmentConfig,
    *,
    enable_mirror: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate, rotate, and uniformly scale a path into scene coordinates."""
    x_values, y_values = _validated_xy(x, y)
    relative_x = x_values - x_values[0]
    relative_y = y_values - y_values[0]
    initial_heading = estimate_initial_heading(relative_x, relative_y)

    if enable_mirror:
        relative_x, relative_y = _mirror_about_initial_direction(
            relative_x,
            relative_y,
            initial_heading,
        )

    rotation = config.target_heading - initial_heading
    cos_rotation = math.cos(rotation)
    sin_rotation = math.sin(rotation)
    aligned_x = config.scale * (
        relative_x * cos_rotation - relative_y * sin_rotation
    )
    aligned_y = config.scale * (
        relative_x * sin_rotation + relative_y * cos_rotation
    )
    aligned_x += config.target_start[0]
    aligned_y += config.target_start[1]
    return aligned_x, aligned_y


def _headings_from_xy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dx = np.gradient(x)
    dy = np.gradient(y)
    headings = np.arctan2(dy, dx)
    moving = np.hypot(dx, dy) > np.finfo(float).eps
    if moving.all():
        return headings
    moving_indices = np.flatnonzero(moving)
    if moving_indices.size == 0:
        return np.full_like(x, np.nan, dtype=float)
    return np.interp(np.arange(len(headings)), moving_indices, headings[moving_indices])


def transform_sind_segment_to_scene(
    segment: SINDTrajectory,
    config: TrajectoryAlignmentConfig,
    *,
    enable_mirror: bool = False,
) -> SINDTrajectory:
    """Return a scene-aligned copy of a standardized SIND trajectory segment."""
    aligned_x, aligned_y = align_xy_to_target(
        segment.x,
        segment.y,
        config,
        enable_mirror=enable_mirror,
    )
    t = np.asarray(segment.t, dtype=float)
    if t.ndim != 1 or len(t) != len(aligned_x):
        raise ValueError("Trajectory t array must be one-dimensional and match x/y length.")
    if not np.all(np.isfinite(t)):
        raise ValueError("Trajectory t array must contain only finite values.")

    speed = None
    if segment.speed is not None:
        speed = np.asarray(segment.speed, dtype=float)
        if speed.ndim != 1 or len(speed) != len(aligned_x):
            raise ValueError("Trajectory speed array must be one-dimensional and match x/y length.")
        speed = speed * config.scale

    return SINDTrajectory(
        track_id=segment.track_id,
        t=t.copy(),
        x=aligned_x,
        y=aligned_y,
        speed=speed,
        heading=_headings_from_xy(aligned_x, aligned_y),
        object_type=segment.object_type,
    )
