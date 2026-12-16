"""Convert Chapter 2 path geometry into Chapter 3 inference-grid inputs."""

from __future__ import annotations

from dataclasses import fields
from math import isfinite
from pathlib import Path
import sys
from typing import Any

import numpy as np
from shapely.geometry import Point

try:
    from shapely import covers as shapely_covers
    from shapely import distance as shapely_distance
    from shapely import points as shapely_points
except ImportError:  # pragma: no cover - compatibility with Shapely 1.x.
    shapely_covers = None
    shapely_distance = None
    shapely_points = None

REPO_ROOT = Path(__file__).resolve().parents[1]
CHAPTER3_ROOT = REPO_ROOT / "three"
if str(CHAPTER3_ROOT) not in sys.path:
    sys.path.insert(0, str(CHAPTER3_ROOT))

try:
    from belief.inference_engine import InferenceGridData
except ImportError:  # pragma: no cover - compatibility for flat layouts.
    from inference_engine import InferenceGridData


def build_path_grid_data(
    snapshot: Any,
    path_id: int,
    ego_state: Any | None = None,
    grid_resolution: float = 0.5,
) -> tuple[InferenceGridData, np.ndarray, np.ndarray]:
    """Build one path-specific Chapter 3 grid from a Chapter 2 snapshot."""
    resolution = _validate_grid_resolution(grid_resolution)
    _validate_path_id(snapshot, path_id)
    minx, miny, maxx, maxy = _resolve_map_bounds(snapshot, path_id)
    x_vec = _build_axis(minx, maxx, resolution)
    y_vec = _build_axis(miny, maxy, resolution)
    X, Y = np.meshgrid(x_vec, y_vec)
    grid_points = _build_grid_points(X, Y)

    risk_domain = snapshot.risk_support_domains[path_id]
    vru_path = snapshot.vru_path_set[path_id]
    vru_path_line = vru_path.line
    collision_corridor = snapshot.collision_corridors[path_id]
    reachable_domain = _resolve_reachable_domain(
        snapshot,
        path_id,
        collision_corridor,
        risk_domain,
    )

    risk_blind_zone_mask = _geometry_covers_grid(risk_domain, grid_points, X.shape)
    distance_to_vru_path = _geometry_distance_grid(vru_path_line, grid_points, X.shape)
    distance_to_collision_corridor = _geometry_distance_grid(
        collision_corridor,
        grid_points,
        X.shape,
    )
    reachable_conflict_mask = _geometry_covers_grid(
        reachable_domain,
        grid_points,
        X.shape,
    )

    risk_blind_zone_area = _geometry_area(risk_domain)
    reachable_conflict_area = _geometry_area(reachable_domain)
    # TODO: Have scenario_builder expose per-path reachable_support_domains
    # explicitly. Until then, the pre-occlusion corridor intersection is the
    # best available denominator and must not be smaller than its blind subset.
    reachable_conflict_area = max(reachable_conflict_area, risk_blind_zone_area, 1e-9)

    delta_t_arrival = estimate_delta_t_arrival(snapshot, path_id, ego_state, X, Y)

    grid_data = _build_inference_grid_data(
        X=X,
        Y=Y,
        risk_blind_zone_mask=risk_blind_zone_mask,
        distance_to_vru_path=distance_to_vru_path,
        distance_to_collision_corridor=distance_to_collision_corridor,
        delta_t_arrival=delta_t_arrival,
        risk_blind_zone_area=risk_blind_zone_area,
        reachable_conflict_area=reachable_conflict_area,
        reachable_conflict_mask=reachable_conflict_mask,
        cell_area=resolution**2,
        participant_evidence_contexts=None,
    )
    return grid_data, x_vec, y_vec


def estimate_delta_t_arrival(
    snapshot: Any,
    path_id: int,
    ego_state: Any,
    X: np.ndarray,
    Y: np.ndarray,
    *,
    grid_points: Any | None = None,
) -> np.ndarray:
    """Return the first-stage arrival-time placeholder for one inference grid."""
    _validate_path_id(snapshot, path_id)
    if X.shape != Y.shape:
        raise ValueError("X and Y must have matching shapes.")
    # TODO: Estimate pathwise ego/VRU arrival differences in a later stage.
    return np.zeros(X.shape, dtype=float)


def _validate_grid_resolution(grid_resolution: float) -> float:
    resolution = float(grid_resolution)
    if not isfinite(resolution) or resolution <= 0.0:
        raise ValueError("grid_resolution must be a finite positive number.")
    return resolution


def _validate_path_id(snapshot: Any, path_id: int) -> None:
    path_count = len(snapshot.vru_path_set)
    if path_id < 0 or path_id >= path_count:
        raise IndexError(f"path_id {path_id} is outside [0, {path_count}).")


def _resolve_map_bounds(snapshot: Any, path_id: int) -> tuple[float, float, float, float]:
    road_map = getattr(snapshot, "road_map", None)
    map_bounds = _coerce_bounds(getattr(road_map, "map_bounds", None))
    if map_bounds is not None:
        return map_bounds

    geometries: list[Any] = [
        getattr(snapshot, "blind_region", None),
        _get_path_value(snapshot, "risk_support_domains", path_id),
        _get_path_value(snapshot, "collision_corridors", path_id),
        getattr(_get_path_value(snapshot, "vru_path_set", path_id), "line", None),
    ]
    bounds = [
        tuple(float(value) for value in geometry.bounds)
        for geometry in geometries
        if geometry is not None and not geometry.is_empty
    ]
    if not bounds:
        raise ValueError("Cannot build inference grid without map or geometry bounds.")
    margin = 1.0
    return _validate_bounds(
        (
            min(bound[0] for bound in bounds) - margin,
            min(bound[1] for bound in bounds) - margin,
            max(bound[2] for bound in bounds) + margin,
            max(bound[3] for bound in bounds) + margin,
        )
    )


def _coerce_bounds(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    raw_bounds = getattr(value, "bounds", value)
    try:
        bounds = tuple(float(item) for item in raw_bounds)
    except (TypeError, ValueError):
        return None
    if len(bounds) != 4:
        return None
    return _validate_bounds(bounds)


def _validate_bounds(
    bounds: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bounds
    if not all(isfinite(value) for value in bounds):
        raise ValueError("Grid bounds must be finite.")
    if maxx <= minx or maxy <= miny:
        raise ValueError("Grid bounds must define a positive-area region.")
    return minx, miny, maxx, maxy


def _build_axis(lower: float, upper: float, resolution: float) -> np.ndarray:
    return np.arange(lower, upper + resolution, resolution, dtype=float)


def _get_path_value(snapshot: Any, attribute: str, path_id: int) -> Any | None:
    try:
        return getattr(snapshot, attribute)[path_id]
    except (AttributeError, IndexError, TypeError):
        return None


def _resolve_reachable_domain(
    snapshot: Any,
    path_id: int,
    collision_corridor: Any,
    risk_domain: Any,
) -> Any:
    vru_corridor = _get_path_value(snapshot, "vru_corridors", path_id)
    ego_forward_corridor = getattr(snapshot, "ego_forward_corridor", None)
    if vru_corridor is not None and ego_forward_corridor is not None:
        reachable_domain = vru_corridor.intersection(ego_forward_corridor)
        if not reachable_domain.is_empty:
            return reachable_domain
    if collision_corridor is not None and not collision_corridor.is_empty:
        return collision_corridor
    return risk_domain


def _geometry_area(geometry: Any) -> float:
    if geometry is None or geometry.is_empty:
        return 0.0
    return float(max(geometry.area, 0.0))


def _build_inference_grid_data(**values: Any) -> InferenceGridData:
    supported_fields = {field.name for field in fields(InferenceGridData)}
    return InferenceGridData(
        **{name: value for name, value in values.items() if name in supported_fields}
    )


def _build_grid_points(X: np.ndarray, Y: np.ndarray) -> Any:
    x_flat = X.ravel()
    y_flat = Y.ravel()
    if shapely_points is not None:
        return shapely_points(x_flat, y_flat)
    return [Point(float(x), float(y)) for x, y in zip(x_flat, y_flat)]


def _geometry_covers_grid(
    geometry: Any,
    grid_points: Any,
    shape: tuple[int, ...],
) -> np.ndarray:
    if geometry is None or geometry.is_empty:
        return np.zeros(shape, dtype=bool)
    if shapely_covers is not None:
        return np.asarray(shapely_covers(geometry, grid_points), dtype=bool).reshape(shape)
    return np.fromiter(
        (geometry.covers(point) for point in grid_points),
        dtype=bool,
        count=len(grid_points),
    ).reshape(shape)


def _geometry_distance_grid(
    geometry: Any,
    grid_points: Any,
    shape: tuple[int, ...],
) -> np.ndarray:
    empty_distance = 1e6
    if geometry is None or geometry.is_empty:
        return np.full(shape, empty_distance, dtype=float)
    if shapely_distance is not None:
        distances = np.asarray(shapely_distance(grid_points, geometry), dtype=float)
    else:
        distances = np.fromiter(
            (point.distance(geometry) for point in grid_points),
            dtype=float,
            count=len(grid_points),
        )
    distances = np.nan_to_num(
        distances,
        nan=empty_distance,
        posinf=empty_distance,
        neginf=empty_distance,
    )
    return np.maximum(distances, 0.0).reshape(shape)
