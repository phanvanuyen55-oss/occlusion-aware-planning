"""Build a compact, diverse path library from standardized SIND e-bike tracks."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, isfinite
from pathlib import Path
import sys
from typing import Any
from typing import Sequence

import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from datasets.coordinate_alignment import SINDCoordinateTransform
from datasets.sind_ebike_loader import SINDTrajectory, load_sind_vru_track


@dataclass(frozen=True)
class SINDPathLibraryConfig:
    dt: float = 0.2
    min_duration: float = 1.0
    max_duration: float = 6.0
    min_displacement: float = 3.0
    max_paths: int = 8
    smooth_window: int = 5
    resample_points: int = 40

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be positive.")
        if self.min_duration < 0.0:
            raise ValueError("min_duration must be non-negative.")
        if self.max_duration < self.min_duration:
            raise ValueError("max_duration must be at least min_duration.")
        if self.min_displacement < 0.0:
            raise ValueError("min_displacement must be non-negative.")
        if self.max_paths < 0:
            raise ValueError("max_paths must be non-negative.")
        if self.smooth_window < 1:
            raise ValueError("smooth_window must be at least 1.")
        if self.resample_points < 2:
            raise ValueError("resample_points must be at least 2.")


def _validated_xy_time(traj: SINDTrajectory) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(traj.x, dtype=float)
    y = np.asarray(traj.y, dtype=float)
    t = np.asarray(traj.t, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or t.ndim != 1:
        raise ValueError("Trajectory x, y, and t arrays must be one-dimensional.")
    if len(x) != len(y) or len(x) != len(t):
        raise ValueError("Trajectory x, y, and t arrays must have matching lengths.")
    if len(t) < 2:
        raise ValueError("Trajectory must contain at least two points.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or not np.all(np.isfinite(t)):
        raise ValueError("Trajectory x, y, and t arrays must contain only finite values.")
    if not np.all(np.diff(t) > 0.0):
        raise ValueError("Trajectory times must be strictly increasing.")
    return x, y, t


def resample_trajectory_xy(
    traj: SINDTrajectory,
    dt: float | None = None,
    num_points: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample trajectory positions with linear numpy interpolation."""
    x, y, t = _validated_xy_time(traj)
    if dt is not None and num_points is not None:
        raise ValueError("Specify either dt or num_points, not both.")
    if dt is None and num_points is None:
        return x.copy(), y.copy(), t.copy()

    if dt is not None:
        if dt <= 0.0:
            raise ValueError("dt must be positive.")
        target_t = np.arange(t[0], t[-1], dt, dtype=float)
        if target_t.size == 0 or not np.isclose(target_t[0], t[0]):
            target_t = np.insert(target_t, 0, t[0])
        if not np.isclose(target_t[-1], t[-1]):
            target_t = np.append(target_t, t[-1])
        else:
            target_t[-1] = t[-1]
    else:
        if num_points is None or num_points < 2:
            raise ValueError("num_points must be at least 2.")
        target_t = np.linspace(t[0], t[-1], num_points, dtype=float)

    return np.interp(target_t, t, x), np.interp(target_t, t, y), target_t


def smooth_xy(
    x: Sequence[float],
    y: Sequence[float],
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply an endpoint-preserving moving average to path coordinates."""
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.ndim != 1 or y_values.ndim != 1:
        raise ValueError("x and y arrays must be one-dimensional.")
    if len(x_values) != len(y_values):
        raise ValueError("x and y arrays must have matching lengths.")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("x and y arrays must contain only finite values.")
    if window < 1:
        raise ValueError("window must be at least 1.")
    if window == 1 or len(x_values) <= 2:
        return x_values.copy(), y_values.copy()

    effective_window = min(window, len(x_values))
    left_padding = effective_window // 2
    right_padding = effective_window - 1 - left_padding
    weights = np.full(effective_window, 1.0 / effective_window)

    def smooth(values: np.ndarray) -> np.ndarray:
        padded = np.pad(values, (left_padding, right_padding), mode="edge")
        result = np.convolve(padded, weights, mode="valid")
        result[0] = values[0]
        result[-1] = values[-1]
        return result

    return smooth(x_values), smooth(y_values)


def _segment_displacement(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.hypot(x[-1] - x[0], y[-1] - y[0]))


def _segment_path_length(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sum(np.hypot(np.diff(x), np.diff(y))))


def _wrapped_angle_difference(start: float, end: float) -> float:
    return float(np.arctan2(np.sin(end - start), np.cos(end - start)))


def _motion_heading(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dx = np.gradient(x)
    dy = np.gradient(y)
    heading = np.arctan2(dy, dx)
    stationary = np.hypot(dx, dy) <= np.finfo(float).eps
    if stationary.any():
        valid_indices = np.flatnonzero(~stationary)
        if valid_indices.size == 0:
            return np.zeros_like(x)
        heading = np.interp(np.arange(len(heading)), valid_indices, heading[valid_indices])
    return heading


def _shape_features(segment: SINDTrajectory) -> np.ndarray:
    x, y, _ = _validated_xy_time(segment)
    displacement = max(_segment_displacement(x, y), np.finfo(float).eps)
    path_length = _segment_path_length(x, y)
    heading = np.unwrap(_motion_heading(x, y))
    endpoint_direction = float(np.arctan2(y[-1] - y[0], x[-1] - x[0]))
    initial_direction = float(heading[0])
    lateral_offset = (
        -(x[-1] - x[0]) * np.sin(initial_direction)
        + (y[-1] - y[0]) * np.cos(initial_direction)
    )
    turning = float(np.sum(np.abs(np.diff(heading))))
    sinuosity = max(path_length / displacement - 1.0, 0.0)
    return np.asarray(
        [
            endpoint_direction,
            turning,
            lateral_offset / displacement,
            sinuosity,
        ],
        dtype=float,
    )


def _shape_richness(segment: SINDTrajectory) -> float:
    _, turning, normalized_lateral_offset, sinuosity = _shape_features(segment)
    return float(turning + abs(normalized_lateral_offset) + sinuosity)


def _feature_distance(first: np.ndarray, second: np.ndarray) -> float:
    direction_distance = abs(_wrapped_angle_difference(first[0], second[0])) / np.pi
    turning_distance = min(abs(first[1] - second[1]) / np.pi, 1.0)
    lateral_distance = min(abs(first[2] - second[2]), 1.0)
    sinuosity_distance = min(abs(first[3] - second[3]), 1.0)
    return float(
        direction_distance
        + 0.5 * turning_distance
        + 0.5 * lateral_distance
        + 0.25 * sinuosity_distance
    )


def rank_segments_by_diversity(
    segments: Sequence[SINDTrajectory],
) -> list[SINDTrajectory]:
    """Greedily order segments to favor varied direction and path geometry."""
    if not segments:
        return []

    features = [_shape_features(segment) for segment in segments]
    richness = [_shape_richness(segment) for segment in segments]
    remaining = list(range(len(segments)))
    first_index = max(remaining, key=lambda index: richness[index])
    selected = [first_index]
    remaining.remove(first_index)

    while remaining:
        next_index = max(
            remaining,
            key=lambda index: (
                min(
                    _feature_distance(features[index], features[selected_index])
                    for selected_index in selected
                ),
                richness[index],
            ),
        )
        selected.append(next_index)
        remaining.remove(next_index)
    return [segments[index] for index in selected]


def _has_abnormal_jump(x: np.ndarray, y: np.ndarray, t: np.ndarray) -> bool:
    step_distance = np.hypot(np.diff(x), np.diff(y))
    step_duration = np.diff(t)
    jump_speed = np.divide(
        step_distance,
        step_duration,
        out=np.full_like(step_distance, np.inf),
        where=step_duration > 0.0,
    )
    return bool(np.any(step_distance > 8.0) or np.any(jump_speed > 15.0))


def _raw_segment(
    trajectory: SINDTrajectory,
    start_index: int,
    end_index: int,
) -> SINDTrajectory:
    t = np.asarray(trajectory.t[start_index:end_index], dtype=float)
    return SINDTrajectory(
        track_id=trajectory.track_id,
        t=t - t[0],
        x=np.asarray(trajectory.x[start_index:end_index], dtype=float),
        y=np.asarray(trajectory.y[start_index:end_index], dtype=float),
        speed=None,
        heading=None,
        object_type=trajectory.object_type,
    )


def _window_slices(t: np.ndarray, max_duration: float) -> list[tuple[int, int]]:
    duration = float(t[-1] - t[0])
    if duration <= max_duration:
        return [(0, len(t))]

    slices = []
    for start_index, start_time in enumerate(t):
        if t[-1] - start_time < max_duration:
            break
        end_index = int(np.searchsorted(t, start_time + max_duration, side="right"))
        slices.append((start_index, end_index))

    tail_start = int(np.searchsorted(t, t[-1] - max_duration, side="left"))
    tail_slice = (tail_start, len(t))
    if tail_slice not in slices:
        slices.append(tail_slice)
    return slices


def _is_valid_segment(segment: SINDTrajectory, config: SINDPathLibraryConfig) -> bool:
    try:
        x, y, t = _validated_xy_time(segment)
    except ValueError:
        return False
    duration = float(t[-1] - t[0])
    if duration < config.min_duration or duration > config.max_duration + 1e-9:
        return False
    if _segment_displacement(x, y) < config.min_displacement:
        return False
    return not _has_abnormal_jump(x, y, t)


def _standardize_segment(
    segment: SINDTrajectory,
    config: SINDPathLibraryConfig,
) -> SINDTrajectory:
    regular_x, regular_y, regular_t = resample_trajectory_xy(segment, dt=config.dt)
    smooth_x, smooth_y = smooth_xy(regular_x, regular_y, window=config.smooth_window)
    smooth_segment = SINDTrajectory(
        track_id=segment.track_id,
        t=regular_t,
        x=smooth_x,
        y=smooth_y,
        speed=None,
        heading=None,
        object_type=segment.object_type,
    )
    x, y, t = resample_trajectory_xy(smooth_segment, num_points=config.resample_points)
    vx = np.gradient(x, t)
    vy = np.gradient(y, t)
    return SINDTrajectory(
        track_id=segment.track_id,
        t=t - t[0],
        x=x,
        y=y,
        speed=np.hypot(vx, vy),
        heading=np.arctan2(vy, vx),
        object_type=segment.object_type,
    )


def extract_candidate_ebike_segments(
    trajectories: list[SINDTrajectory],
    config: SINDPathLibraryConfig,
) -> list[SINDTrajectory]:
    """Extract, standardize, and diversity-rank short e-bike path segments."""
    if config.max_paths == 0:
        return []

    candidate_segments = []
    for trajectory in trajectories:
        try:
            _, _, t = _validated_xy_time(trajectory)
        except ValueError:
            continue

        windows = [
            _raw_segment(trajectory, start_index, end_index)
            for start_index, end_index in _window_slices(t, config.max_duration)
        ]
        valid_windows = [window for window in windows if _is_valid_segment(window, config)]
        if not valid_windows:
            continue

        preferred_window = max(valid_windows, key=_shape_richness)
        standardized = _standardize_segment(preferred_window, config)
        if _is_valid_segment(standardized, config):
            candidate_segments.append(standardized)

    return rank_segments_by_diversity(candidate_segments)[: config.max_paths]


def select_sind_conflict_crossing_tracks(
    csv_path: str,
    agent_type: str = "ebike",
    top_k: int = 10,
    min_duration: float = 3.0,
    min_path_length: float = 5.0,
    min_mean_speed: float = 0.5,
    max_mean_speed: float = 8.0,
) -> pd.DataFrame:
    """Rank SIND e-bike tracks for offline conflict-crossing scenario construction."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    trajectories = _load_vru_trajectories_for_selection(csv_path, agent_type)
    rows: list[dict[str, Any]] = []
    rejection_counts = {
        "duration": 0,
        "path_length": 0,
        "mean_speed": 0,
        "invalid": 0,
    }
    for trajectory in trajectories:
        try:
            row = _candidate_track_row(trajectory)
        except ValueError:
            rejection_counts["invalid"] += 1
            continue
        if row["duration"] < min_duration:
            rejection_counts["duration"] += 1
            continue
        if row["path_length"] < min_path_length:
            rejection_counts["path_length"] += 1
            continue
        if not min_mean_speed <= row["mean_speed"] <= max_mean_speed:
            rejection_counts["mean_speed"] += 1
            continue
        rows.append(row)

    if not rows:
        raise ValueError(
            "No SIND VRU tracks satisfy conflict-crossing filters. Rejections: "
            + ", ".join(f"{key}={value}" for key, value in rejection_counts.items())
        )

    candidates = pd.DataFrame(rows).sort_values(
        ["crossing_score", "path_length"],
        ascending=[False, False],
    )
    return candidates.head(top_k).reset_index(drop=True)


def score_aligned_sind_conflict_crossing_tracks(
    csv_path: str,
    candidates: pd.DataFrame,
    transform: SINDCoordinateTransform,
    *,
    agent_type: str = "ebike",
) -> pd.DataFrame:
    """Score selected candidates after applying a fixed SIND-to-scene transform.

    Full trajectories are used here only for offline scenario construction and
    alignment validation. Online hidden inference still must not read occluded
    SIND ground truth.
    """
    if candidates.empty:
        raise ValueError("candidates must contain at least one row.")
    snapshot = _build_default_scenario_snapshot()
    conflict_geometry = unary_union(list(snapshot.collision_corridors))
    occluder_path = _default_occluder_path()
    visible_region = getattr(snapshot, "visible_region", None)
    occluder = getattr(snapshot, "occluder", None)
    rows: list[dict[str, Any]] = []
    for _, candidate in candidates.iterrows():
        track_id = str(candidate["track_id"])
        track = load_sind_vru_track(
            csv_path,
            track_id=track_id,
            agent_type=agent_type,
            select_rule="conflict_crossing_score",
        )
        points = track[["x", "y"]].to_numpy(dtype=float)
        aligned_points = transform.apply(points)
        line = LineString(aligned_points)
        point_series = [Point(point) for point in aligned_points]
        conflict_hits = [_geometry_covers_point(conflict_geometry, point) for point in point_series]
        visible_hits = [
            _geometry_covers_point(visible_region, point)
            and not _geometry_covers_point(occluder, point)
            for point in point_series
        ]
        distance_to_conflict = float(line.distance(conflict_geometry))
        distance_to_occluder_path = float(line.distance(occluder_path))
        time = track["time"].to_numpy(dtype=float)
        dt = _median_dt(time)
        intersects_conflict = bool(line.intersects(conflict_geometry))
        time_in_conflict = float(dt * sum(conflict_hits))
        first_conflict_time = _first_time_from_mask(time, conflict_hits)
        first_visible_time = _first_time_from_mask(time, visible_hits)
        start_x, start_y = aligned_points[0]
        end_x, end_y = aligned_points[-1]
        speed = pd.to_numeric(track["speed"], errors="coerce").to_numpy(dtype=float)
        finite_speed = speed[np.isfinite(speed) & (speed >= 0.0)]
        aligned_mean_speed = float(np.mean(finite_speed)) if finite_speed.size else 0.0
        conflict_score = 1.0 / (1.0 + distance_to_conflict)
        visible_timing_score = (
            0.25
            if isfinite(first_visible_time)
            and isfinite(first_conflict_time)
            and first_visible_time <= first_conflict_time
            else 0.0
        )
        scenario_score = float(
            candidate["crossing_score"]
            + 2.0 * float(intersects_conflict)
            + 1.5 * conflict_score
            + 0.2 * min(float(candidate["duration"]) / 8.0, 1.0)
            + visible_timing_score
        )
        rows.append(
            {
                **candidate.to_dict(),
                "distance_to_conflict_corridor_min": distance_to_conflict,
                "intersects_conflict_corridor": intersects_conflict,
                "time_in_conflict_corridor": time_in_conflict,
                "distance_to_occluder_path_min": distance_to_occluder_path,
                "first_potential_visible_time": first_visible_time,
                "first_conflict_time": first_conflict_time,
                "crossing_direction": _crossing_direction(start_x, end_x, start_y, end_y),
                "aligned_start_x": float(start_x),
                "aligned_start_y": float(start_y),
                "aligned_end_x": float(end_x),
                "aligned_end_y": float(end_y),
                "aligned_mean_speed": aligned_mean_speed,
                "scenario_score": scenario_score,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["scenario_score", "intersects_conflict_corridor", "crossing_score"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def write_sind_selection_config_snapshot(
    output_path: str | Path,
    *,
    selected_track_id: str | int,
    transform: SINDCoordinateTransform,
    select_rule: str = "conflict_crossing_score",
    candidate_rank: int = 0,
) -> Path:
    """Write the offline selected track and transform for experiment reproducibility."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    transform_dict = transform.to_dict()
    lines = [
        "vru:",
        '  source: "sind_track"',
        "  sind:",
        f'    track_id: "{selected_track_id}"',
        f'    select_rule: "{select_rule}"',
        f"    candidate_rank: {int(candidate_rank)}",
        "    coordinate_transform:",
    ]
    lines.extend(
        f"      {key}: {_yaml_scalar(value)}" for key, value in transform_dict.items()
    )
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def plot_sind_track_alignment_overview(
    aligned_candidates: pd.DataFrame,
    *,
    csv_path: str,
    transform: SINDCoordinateTransform,
    output_path: str | Path,
    agent_type: str = "ebike",
    recommended_track_id: str | int | None = None,
) -> Path:
    """Draw map, collision corridors, occluder path, and aligned SIND candidates."""
    if aligned_candidates.empty:
        raise ValueError("aligned_candidates must contain at least one row.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as PolygonPatch

    snapshot = _build_default_scenario_snapshot()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if recommended_track_id is None:
        recommended_track_id = str(aligned_candidates.iloc[0]["track_id"])
    recommended_track_id = str(recommended_track_id)

    figure, axis = plt.subplots(figsize=(8, 8))
    _plot_geometry_boundary(axis, getattr(snapshot.road_map, "omega", None), "black", "road map")
    _plot_geometry_boundary(axis, snapshot.ego_left_turn_path.line, "tab:blue", "ego path")
    for index, corridor in enumerate(snapshot.collision_corridors):
        _plot_geometry_fill(
            axis,
            corridor,
            facecolor="tab:red",
            edgecolor="tab:red",
            alpha=0.22,
            label="collision corridor" if index == 0 else None,
            polygon_patch=PolygonPatch,
        )
    occluder_path = _default_occluder_path()
    axis.plot(
        *occluder_path.xy,
        color="tab:brown",
        linestyle="-.",
        linewidth=2.0,
        label="occluder path",
    )
    for _, row in aligned_candidates.iterrows():
        track_id = str(row["track_id"])
        track = load_sind_vru_track(
            csv_path,
            track_id=track_id,
            agent_type=agent_type,
            select_rule="conflict_crossing_score",
        )
        aligned = transform.apply(track[["x", "y"]].to_numpy(dtype=float))
        is_recommended = track_id == recommended_track_id
        axis.plot(
            aligned[:, 0],
            aligned[:, 1],
            linewidth=3.0 if is_recommended else 1.5,
            alpha=1.0 if is_recommended else 0.45,
            color="tab:green" if is_recommended else "tab:gray",
            label="recommended SIND track" if is_recommended else None,
        )
        axis.text(
            float(aligned[0, 0]),
            float(aligned[0, 1]),
            track_id,
            fontsize=8,
            color="tab:green" if is_recommended else "tab:gray",
        )

    bounds = getattr(snapshot.road_map, "map_bounds", None)
    if bounds is not None:
        axis.set_xlim(float(bounds[0]), float(bounds[2]))
        axis.set_ylim(float(bounds[1]), float(bounds[3]))
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.grid(alpha=0.3)
    _deduplicate_legend(axis)
    figure.tight_layout()
    figure.savefig(destination)
    plt.close(figure)
    return destination


def export_sind_conflict_crossing_outputs(
    *,
    csv_path: str,
    transform: SINDCoordinateTransform,
    candidate_output_path: str | Path = "outputs/tables/sind_vru_track_candidates.csv",
    aligned_output_path: str | Path = "outputs/tables/sind_vru_aligned_candidates.csv",
    figure_output_path: str | Path = "outputs/figures/sind_track_alignment_overview.png",
    config_snapshot_path: str | Path = "outputs/logs/config_snapshot.yaml",
    agent_type: str = "ebike",
    top_k: int = 10,
) -> dict[str, Any]:
    """Generate offline SIND selection tables, alignment figure, and config snapshot."""
    candidates = select_sind_conflict_crossing_tracks(
        csv_path,
        agent_type=agent_type,
        top_k=top_k,
    )
    aligned = score_aligned_sind_conflict_crossing_tracks(
        csv_path,
        candidates,
        transform,
        agent_type=agent_type,
    )
    candidate_path = Path(candidate_output_path)
    aligned_path = Path(aligned_output_path)
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    aligned_path.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(candidate_path, index=False)
    aligned.to_csv(aligned_path, index=False)
    recommended_track_id = str(aligned.iloc[0]["track_id"])
    figure_path = plot_sind_track_alignment_overview(
        aligned,
        csv_path=csv_path,
        transform=transform,
        output_path=figure_output_path,
        agent_type=agent_type,
        recommended_track_id=recommended_track_id,
    )
    snapshot_path = write_sind_selection_config_snapshot(
        config_snapshot_path,
        selected_track_id=recommended_track_id,
        transform=transform,
    )
    return {
        "candidates": candidates,
        "aligned_candidates": aligned,
        "recommended_track_id": recommended_track_id,
        "candidate_output_path": candidate_path,
        "aligned_output_path": aligned_path,
        "figure_output_path": figure_path,
        "config_snapshot_path": snapshot_path,
    }


def _load_vru_trajectories_for_selection(
    csv_path: str,
    agent_type: str,
) -> list[SINDTrajectory]:
    from datasets.sind_ebike_loader import load_sind_ebike_trajectories

    return load_sind_ebike_trajectories(
        csv_path,
        ebike_type_keywords=_agent_type_keywords_for_selection(agent_type),
        min_points=2,
    )


def _agent_type_keywords_for_selection(agent_type: str) -> tuple[str, ...]:
    normalized = str(agent_type).lower().replace("-", "").replace("_", "")
    if normalized == "vru":
        return ("bicycle", "motorcycle")
    if normalized in {"ebike", "electricbike", "electricbicycle"}:
        return ("e-bike", "ebike", "bicycle", "cyclist", "rider", "two_wheeler")
    return (agent_type,)


def _candidate_track_row(trajectory: SINDTrajectory) -> dict[str, Any]:
    x, y, t = _validated_xy_time(trajectory)
    duration = float(t[-1] - t[0])
    if duration <= 0.0:
        raise ValueError("trajectory duration must be positive.")
    path_length = _segment_path_length(x, y)
    displacement_x = float(x[-1] - x[0])
    displacement_y = float(y[-1] - y[0])
    displacement = float(np.hypot(displacement_x, displacement_y))
    speed = _speed_values_for_track(trajectory, path_length, duration)
    heading = np.unwrap(_motion_heading(x, y))
    heading_change = float(abs(_wrapped_angle_difference(float(heading[0]), float(heading[-1]))))
    cross_axis_displacement = min(abs(displacement_x), abs(displacement_y))
    major_axis_displacement = max(abs(displacement_x), abs(displacement_y), np.finfo(float).eps)
    direction_balance = cross_axis_displacement / major_axis_displacement
    displacement_score = min(displacement / 20.0, 1.0)
    path_length_score = min(path_length / 25.0, 1.0)
    speed_mean = float(np.mean(speed))
    speed_score = 1.0 - min(abs(speed_mean - 3.0) / 5.0, 1.0)
    crossing_score = float(
        1.4 * displacement_score
        + 1.0 * direction_balance
        + 0.8 * path_length_score
        + 0.5 * speed_score
        + 0.2 * min(heading_change / np.pi, 1.0)
    )
    return {
        "track_id": str(trajectory.track_id),
        "agent_type": trajectory.object_type or "",
        "duration": duration,
        "path_length": path_length,
        "mean_speed": speed_mean,
        "max_speed": float(np.max(speed)),
        "start_x": float(x[0]),
        "start_y": float(y[0]),
        "end_x": float(x[-1]),
        "end_y": float(y[-1]),
        "displacement_x": displacement_x,
        "displacement_y": displacement_y,
        "heading_change": heading_change,
        "crossing_score": crossing_score,
        "reason": "duration_length_speed_lateral_displacement",
    }


def _speed_values_for_track(
    trajectory: SINDTrajectory,
    path_length: float,
    duration: float,
) -> np.ndarray:
    if trajectory.speed is not None:
        speed = np.asarray(trajectory.speed, dtype=float)
        finite_speed = speed[np.isfinite(speed) & (speed >= 0.0)]
        if finite_speed.size:
            return finite_speed
    return np.asarray([path_length / duration], dtype=float)


def _build_default_scenario_snapshot():
    repo_root = Path(__file__).resolve().parents[1]
    chapter2_root = repo_root / "two"
    chapter2_root_text = str(chapter2_root)
    if chapter2_root_text not in sys.path:
        sys.path.insert(0, chapter2_root_text)
    from scenario_builder import build_scenario_snapshot

    return build_scenario_snapshot()


def _default_occluder_path() -> LineString:
    repo_root = Path(__file__).resolve().parents[1]
    chapter2_root = repo_root / "two"
    chapter2_root_text = str(chapter2_root)
    if chapter2_root_text not in sys.path:
        sys.path.insert(0, chapter2_root_text)
    from scenario_builder import SCENE_TRUCK_CENTER

    return LineString(
        [
            (SCENE_TRUCK_CENTER[0], SCENE_TRUCK_CENTER[1] - 7.0),
            (SCENE_TRUCK_CENTER[0], SCENE_TRUCK_CENTER[1] + 7.0),
        ]
    )


def _median_dt(time: np.ndarray) -> float:
    time_values = np.asarray(time, dtype=float)
    if time_values.size < 2:
        return 0.0
    deltas = np.diff(time_values)
    finite_positive = deltas[np.isfinite(deltas) & (deltas > 0.0)]
    if finite_positive.size == 0:
        return 0.0
    return float(np.median(finite_positive))


def _first_time_from_mask(time: np.ndarray, mask: Sequence[bool]) -> float:
    for value, active in zip(time, mask):
        if active:
            return float(value)
    return float("inf")


def _geometry_covers_point(geometry: Any, point: Point) -> bool:
    if geometry is None or getattr(geometry, "is_empty", True):
        return False
    return bool(geometry.covers(point))


def _crossing_direction(start_x: float, end_x: float, start_y: float, end_y: float) -> str:
    dx = float(end_x - start_x)
    dy = float(end_y - start_y)
    if abs(dx) >= abs(dy):
        return "left_to_right" if dx > 0.0 else "right_to_left"
    return "bottom_to_top" if dy > 0.0 else "top_to_bottom"


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{float(value):.12g}"
    return f'"{value}"'


def _plot_geometry_boundary(axis, geometry: Any, color: str, label: str | None) -> None:
    if geometry is None or getattr(geometry, "is_empty", True):
        return
    if hasattr(geometry, "geoms"):
        for index, part in enumerate(geometry.geoms):
            _plot_geometry_boundary(axis, part, color, label if index == 0 else None)
        return
    if hasattr(geometry, "exterior"):
        x, y = geometry.exterior.xy
        axis.plot(x, y, color=color, linewidth=1.0, label=label)
    elif hasattr(geometry, "xy"):
        x, y = geometry.xy
        axis.plot(x, y, color=color, linewidth=1.8, label=label)


def _plot_geometry_fill(
    axis,
    geometry: Any,
    *,
    facecolor: str,
    edgecolor: str,
    alpha: float,
    label: str | None,
    polygon_patch,
) -> None:
    if geometry is None or getattr(geometry, "is_empty", True):
        return
    if hasattr(geometry, "geoms"):
        for index, part in enumerate(geometry.geoms):
            _plot_geometry_fill(
                axis,
                part,
                facecolor=facecolor,
                edgecolor=edgecolor,
                alpha=alpha,
                label=label if index == 0 else None,
                polygon_patch=polygon_patch,
            )
        return
    if hasattr(geometry, "exterior"):
        axis.add_patch(
            polygon_patch(
                np.asarray(geometry.exterior.coords),
                closed=True,
                facecolor=facecolor,
                edgecolor=edgecolor,
                alpha=alpha,
                label=label,
            )
        )


def _deduplicate_legend(axis) -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique: dict[str, Any] = {}
    for handle, label in zip(handles, labels):
        if label and label not in unique:
            unique[label] = handle
    if unique:
        axis.legend(unique.values(), unique.keys(), loc="best")
