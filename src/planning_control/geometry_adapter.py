"""Geometry adapters that keep Chapter 2 ``Path2D`` as the source of truth."""

from __future__ import annotations

from math import cos, sin
from typing import Any, Iterable

import numpy as np
from shapely.geometry import Point


def project_xy_to_path_s_l(x: float, y: float, path: Any) -> tuple[float, float]:
    """Project a global point to path coordinates ``(s, l)``."""
    query_point = Point(float(x), float(y))
    s = _clip_path_s(path, float(path.line.project(query_point)))
    projected_point = path.line.interpolate(s)
    theta = _interpolate_heading(path, s)
    dx = float(x) - float(projected_point.x)
    dy = float(y) - float(projected_point.y)
    lateral_error = cos(theta) * dy - sin(theta) * dx
    return s, float(lateral_error)


def interpolate_path_at_s(path: Any, s: float) -> tuple[float, float, float]:
    """Interpolate global position and heading at a clipped path distance."""
    clipped_s = _clip_path_s(path, s)
    point = path.line.interpolate(clipped_s)
    heading = _interpolate_heading(path, clipped_s)
    return float(point.x), float(point.y), heading


def compute_conflict_s_ranges(
    ego_path: Any,
    collision_corridors: Iterable[Any],
) -> dict[int, tuple[float, float]]:
    """Return ego-path distance intervals occupied by non-empty corridors."""
    # TODO: This currently merges disjoint conflict sections into one range.
    # Upgrade the return value to per-path intervals before SIND multi-segment
    # paths rely on separated conflict regions.
    ranges: dict[int, tuple[float, float]] = {}
    path_line = ego_path.line

    for path_id, corridor in enumerate(collision_corridors):
        if corridor is None or corridor.is_empty:
            continue

        intersection = path_line.intersection(corridor)
        if intersection.is_empty:
            continue

        projection_values = [
            float(arc_length)
            for point, arc_length in zip(ego_path.points, ego_path.arc_lengths)
            if corridor.covers(Point(point))
        ]
        projection_values.extend(_project_intersection_coordinates(path_line, intersection))
        if not projection_values:
            continue

        s_entry = _clip_path_s(ego_path, min(projection_values))
        s_exit = _clip_path_s(ego_path, max(projection_values))
        ranges[path_id] = (s_entry, s_exit)

    return ranges


def compute_remaining_distance_to_conflict(
    ego_s: float,
    conflict_range: tuple[float, float],
) -> float:
    """Return distance to a conflict interval or ``inf`` once it is passed."""
    s_entry, s_exit = conflict_range
    if ego_s < s_entry:
        return float(s_entry - ego_s)
    if ego_s <= s_exit:
        return 0.0
    return float("inf")


def _clip_path_s(path: Any, s: float) -> float:
    return float(np.clip(float(s), 0.0, float(path.total_length)))


def _nearest_heading(path: Any, s: float) -> float:
    arc_lengths = np.asarray(path.arc_lengths, dtype=float)
    headings = np.asarray(path.headings, dtype=float)
    nearest_index = int(np.argmin(np.abs(arc_lengths - float(s))))
    return float(headings[nearest_index])


def _interpolate_heading(path: Any, s: float) -> float:
    arc_lengths = np.asarray(path.arc_lengths, dtype=float)
    headings = np.unwrap(np.asarray(path.headings, dtype=float))
    heading = float(np.interp(float(s), arc_lengths, headings))
    return float(np.arctan2(np.sin(heading), np.cos(heading)))


def _project_intersection_coordinates(path_line: Any, geometry: Any) -> list[float]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Point":
        return [float(path_line.project(geometry))]
    if geometry.geom_type in {"LineString", "LinearRing"}:
        return [
            float(path_line.project(Point(coordinate)))
            for coordinate in geometry.coords
        ]
    if hasattr(geometry, "geoms"):
        projections: list[float] = []
        for part in geometry.geoms:
            projections.extend(_project_intersection_coordinates(path_line, part))
        return projections
    return [float(path_line.project(geometry.representative_point()))]
