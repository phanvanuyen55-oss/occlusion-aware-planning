"""Load standardized e-bike trajectories from a SIND-style CSV file."""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import atan2, isfinite
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SINDColumnMapping:
    track_id: str
    frame_id: str | None
    timestamp: str | None
    x: str
    y: str
    vx: str | None = None
    vy: str | None = None
    speed: str | None = None
    object_type: str | None = None


@dataclass(frozen=True)
class SINDTrajectory:
    track_id: str
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    speed: np.ndarray | None
    heading: np.ndarray | None
    object_type: str | None = None


_COLUMN_CANDIDATES = {
    "track_id": (
        "track_id",
        "track",
        "trajectory_id",
        "traj_id",
        "object_id",
        "agent_id",
        "vehicle_id",
        "id",
    ),
    "frame_id": (
        "frame_id",
        "frame",
        "frame_index",
        "frame_number",
        "frame_num",
        "timestep",
        "step",
    ),
    "timestamp": (
        "timestamp_ms",
        "timestamp_s",
        "timestamp",
        "time_ms",
        "time_s",
        "time",
        "elapsed_time",
    ),
    "x": (
        "x",
        "position_x",
        "pos_x",
        "x_position",
        "center_x",
        "centroid_x",
        "location_x",
        "world_x",
        "x_coord",
        "coordinate_x",
    ),
    "y": (
        "y",
        "position_y",
        "pos_y",
        "y_position",
        "center_y",
        "centroid_y",
        "location_y",
        "world_y",
        "y_coord",
        "coordinate_y",
    ),
    "vx": (
        "vx",
        "v_x",
        "velocity_x",
        "x_velocity",
        "vel_x",
    ),
    "vy": (
        "vy",
        "v_y",
        "velocity_y",
        "y_velocity",
        "vel_y",
    ),
    "speed": (
        "speed",
        "scalar_speed",
        "speed_mps",
        "velocity",
        "v",
    ),
    "object_type": (
        "agent_type",
        "object_type",
        "vehicle_type",
        "agent_class",
        "object_class",
        "type",
        "class",
        "category",
        "label",
    ),
}

_HEADING_CANDIDATES = (
    "heading_rad",
    "heading",
    "yaw_rad",
    "yaw",
    "orientation_rad",
    "orientation",
    "phi",
    "theta",
)


def _normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _infer_column(columns: Iterable[object], candidates: Sequence[str]) -> str | None:
    normalized_columns: dict[str, str] = {}
    for column in columns:
        column_name = str(column)
        normalized_columns.setdefault(_normalize_name(column_name), column_name)
    for candidate in candidates:
        match = normalized_columns.get(_normalize_name(candidate))
        if match is not None:
            return match
    return None


def infer_sind_column_mapping(df: pd.DataFrame) -> SINDColumnMapping:
    """Infer SIND trajectory fields from the actual DataFrame column names."""
    inferred = {
        field: _infer_column(df.columns, candidates)
        for field, candidates in _COLUMN_CANDIDATES.items()
    }

    missing_fields = [
        field for field in ("track_id", "x", "y") if inferred[field] is None
    ]
    if inferred["frame_id"] is None and inferred["timestamp"] is None:
        missing_fields.append("frame_id or timestamp")
    if missing_fields:
        raise ValueError(
            "Could not infer required SIND column mapping fields: "
            + ", ".join(missing_fields)
            + f". Available columns: {list(df.columns)}"
        )

    return SINDColumnMapping(
        track_id=inferred["track_id"],
        frame_id=inferred["frame_id"],
        timestamp=inferred["timestamp"],
        x=inferred["x"],
        y=inferred["y"],
        vx=inferred["vx"],
        vy=inferred["vy"],
        speed=inferred["speed"],
        object_type=inferred["object_type"],
    )


def _validate_mapping(df: pd.DataFrame, mapping: SINDColumnMapping) -> None:
    mapped_columns = {
        "track_id": mapping.track_id,
        "frame_id": mapping.frame_id,
        "timestamp": mapping.timestamp,
        "x": mapping.x,
        "y": mapping.y,
        "vx": mapping.vx,
        "vy": mapping.vy,
        "speed": mapping.speed,
        "object_type": mapping.object_type,
    }
    missing_columns = [
        f"{field}={column!r}"
        for field, column in mapped_columns.items()
        if column is not None and column not in df.columns
    ]
    if missing_columns:
        raise ValueError("Mapped columns are missing from the CSV: " + ", ".join(missing_columns))
    if mapping.timestamp is None and mapping.frame_id is None:
        raise ValueError("SIND mapping requires either a frame_id or timestamp column.")


def _normalize_type_keyword(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _matches_type_keyword(value: object, normalized_keywords: tuple[str, ...]) -> bool:
    normalized_value = _normalize_type_keyword(value)
    return bool(normalized_value) and any(
        keyword in normalized_value for keyword in normalized_keywords
    )


def _timestamp_scale(column_name: str) -> float:
    normalized_name = _normalize_name(column_name)
    if "nanosecond" in normalized_name or normalized_name.endswith("ns"):
        return 1e9
    if "microsecond" in normalized_name or normalized_name.endswith("us"):
        return 1e6
    if "millisecond" in normalized_name or normalized_name.endswith("ms"):
        return 1e3
    return 1.0


def _relative_time(values: np.ndarray, timestamp_column: str | None) -> np.ndarray:
    relative = values.astype(float, copy=False) - float(values[0])
    if timestamp_column is not None:
        relative = relative / _timestamp_scale(timestamp_column)
    return relative


def _difference_heading(x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    if len(x) < 2:
        return None

    dx = np.diff(x)
    dy = np.diff(y)
    segment_heading = np.arctan2(dy, dx)
    stationary = np.hypot(dx, dy) <= np.finfo(float).eps
    if stationary.any():
        segment_heading = segment_heading.astype(float, copy=True)
        segment_heading[stationary] = np.nan
        segment_heading = (
            pd.Series(segment_heading).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
        )
    return np.concatenate((segment_heading, segment_heading[-1:]))


def _trajectory_speed(track_df: pd.DataFrame, mapping: SINDColumnMapping) -> np.ndarray | None:
    component_speed = None
    if mapping.vx is not None and mapping.vy is not None:
        vx = pd.to_numeric(track_df[mapping.vx], errors="coerce").to_numpy(dtype=float)
        vy = pd.to_numeric(track_df[mapping.vy], errors="coerce").to_numpy(dtype=float)
        component_speed = np.hypot(vx, vy)

    if mapping.speed is None:
        return component_speed

    speed = pd.to_numeric(track_df[mapping.speed], errors="coerce").to_numpy(dtype=float)
    if component_speed is not None:
        speed = np.where(np.isfinite(speed), speed, component_speed)
    return speed


def _trajectory_heading(
    track_df: pd.DataFrame,
    heading_column: str | None,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray | None:
    difference_heading = _difference_heading(x, y)
    if heading_column is None:
        return difference_heading

    heading = pd.to_numeric(track_df[heading_column], errors="coerce").to_numpy(dtype=float)
    if difference_heading is not None:
        heading = np.where(np.isfinite(heading), heading, difference_heading)
    if not np.isfinite(heading).any():
        return difference_heading
    return heading


def _first_object_type(track_df: pd.DataFrame, object_type_column: str | None) -> str | None:
    if object_type_column is None:
        return None
    values = track_df[object_type_column].dropna()
    if values.empty:
        return None
    return str(values.iloc[0])


def load_sind_ebike_trajectories(
    csv_path: str | Path,
    mapping: SINDColumnMapping | None = None,
    ebike_type_keywords: tuple[str, ...] = (
        "e-bike",
        "ebike",
        "bicycle",
        "cyclist",
        "rider",
        "two_wheeler",
    ),
    min_points: int = 10,
) -> list[SINDTrajectory]:
    """Load e-bike-like SIND tracks and convert them into standardized arrays."""
    if min_points < 1:
        raise ValueError("min_points must be at least 1.")

    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    mapping = mapping or infer_sind_column_mapping(df)
    _validate_mapping(df, mapping)

    if mapping.object_type is None:
        raise ValueError(
            "Could not infer an object type column, so e-bike trajectories cannot be filtered."
        )

    normalized_keywords = tuple(
        keyword
        for keyword in (_normalize_type_keyword(value) for value in ebike_type_keywords)
        if keyword
    )
    if not normalized_keywords:
        raise ValueError("ebike_type_keywords must contain at least one non-empty keyword.")

    type_mask = df[mapping.object_type].map(
        lambda value: _matches_type_keyword(value, normalized_keywords)
    )
    filtered_df = df.loc[type_mask].copy()
    if filtered_df.empty:
        return []

    sort_column = mapping.timestamp or mapping.frame_id
    assert sort_column is not None
    filtered_df["_sind_order"] = pd.to_numeric(filtered_df[sort_column], errors="coerce")
    filtered_df["_sind_x"] = pd.to_numeric(filtered_df[mapping.x], errors="coerce")
    filtered_df["_sind_y"] = pd.to_numeric(filtered_df[mapping.y], errors="coerce")
    filtered_df = filtered_df.dropna(
        subset=[mapping.track_id, "_sind_order", "_sind_x", "_sind_y"]
    )
    heading_column = _infer_column(df.columns, _HEADING_CANDIDATES)

    trajectories = []
    for track_id, track_df in filtered_df.groupby(mapping.track_id, sort=False):
        track_df = (
            track_df.sort_values("_sind_order")
            .drop_duplicates(subset="_sind_order", keep="first")
            .copy()
        )
        if len(track_df) < min_points:
            continue

        x = track_df["_sind_x"].to_numpy(dtype=float)
        y = track_df["_sind_y"].to_numpy(dtype=float)
        t = _relative_time(
            track_df["_sind_order"].to_numpy(dtype=float),
            mapping.timestamp,
        )
        trajectories.append(
            SINDTrajectory(
                track_id=str(track_id),
                t=t,
                x=x,
                y=y,
                speed=_trajectory_speed(track_df, mapping),
                heading=_trajectory_heading(track_df, heading_column, x, y),
                object_type=_first_object_type(track_df, mapping.object_type),
            )
        )
    return trajectories


def list_sind_vru_track_candidates(
    csv_path: str | Path,
    *,
    agent_type: str = "ebike",
    min_duration: float = 2.0,
    mapping: SINDColumnMapping | None = None,
) -> list[str]:
    """Return track ids matching ``agent_type`` and minimum duration."""
    df, mapping = _read_sind_csv_with_mapping(csv_path, mapping)
    filtered_df = _filter_agent_type(df, mapping, agent_type)
    if filtered_df.empty:
        return []

    candidates: list[str] = []
    sort_column = mapping.timestamp or mapping.frame_id
    assert sort_column is not None
    filtered_df["_sind_order"] = pd.to_numeric(filtered_df[sort_column], errors="coerce")
    filtered_df = filtered_df.dropna(subset=[mapping.track_id, "_sind_order"])
    for track_id, track_df in filtered_df.groupby(mapping.track_id, sort=False):
        order = (
            track_df.sort_values("_sind_order")
            .drop_duplicates(subset="_sind_order", keep="first")["_sind_order"]
            .to_numpy(dtype=float)
        )
        if order.size < 2:
            continue
        relative_time = _relative_time(order, mapping.timestamp)
        duration = float(relative_time[-1] - relative_time[0])
        if duration >= min_duration:
            candidates.append(str(track_id))
    return candidates


def load_sind_vru_track(
    csv_path: str | Path,
    track_id: int | str | None = None,
    agent_type: str = "ebike",
    select_rule: str = "left_turn_conflict_crossing",
) -> pd.DataFrame:
    """Load one real SIND VRU trajectory as a standardized DataFrame.

    Automatic selection for ``track_id=None`` is intentionally not implemented
    in this first integration step. Callers must specify a track id or inspect
    the candidate ids reported in the error message.
    """
    df, mapping = _read_sind_csv_with_mapping(csv_path)
    filtered_df = _filter_agent_type(df, mapping, agent_type)
    candidates = list_sind_vru_track_candidates(
        csv_path,
        agent_type=agent_type,
        mapping=mapping,
    )
    if track_id is None:
        raise ValueError(
            "Automatic SIND track selection is not implemented for "
            f"select_rule={select_rule!r}. Specify track_id manually. "
            f"Candidate track_ids for agent_type={agent_type!r}: {candidates[:20]}"
        )

    track_id_text = str(track_id)
    if filtered_df.empty:
        raise ValueError(
            f"No SIND tracks match agent_type={agent_type!r}. "
            "Check the CSV object type column."
        )
    track_mask = filtered_df[mapping.track_id].map(str) == track_id_text
    if not bool(track_mask.any()):
        raise ValueError(
            f"SIND track_id={track_id_text!r} was not found for "
            f"agent_type={agent_type!r}. Available candidate track_ids: {candidates[:20]}"
        )

    track_df = filtered_df.loc[track_mask].copy()
    standardized = _standardize_sind_track_dataframe(track_df, mapping)
    _validate_minimum_duration(standardized, min_duration=2.0)
    return standardized


def resample_sind_track(
    track_df: pd.DataFrame,
    simulation_dt: float = 0.1,
) -> pd.DataFrame:
    """Resample a standardized SIND track to a fixed simulation interval.

    Positions are linearly interpolated. Velocity, speed, and heading are
    recomputed from the resampled x/y trajectory so they stay consistent with
    the simulation time base. The output time always starts at zero.
    """
    dt = float(simulation_dt)
    if not isfinite(dt) or dt <= 0.0:
        raise ValueError("simulation_dt must be a finite positive number.")
    required = {"time", "x", "y", "track_id", "agent_type"}
    missing = required - set(track_df.columns)
    if missing:
        raise ValueError(
            "track_df is missing required standardized columns: "
            + ", ".join(sorted(missing))
        )

    source = track_df.sort_values("time").drop_duplicates(subset="time", keep="first")
    time = pd.to_numeric(source["time"], errors="coerce").to_numpy(dtype=float)
    x = pd.to_numeric(source["x"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(source["y"], errors="coerce").to_numpy(dtype=float)
    if time.ndim != 1 or len(time) < 2:
        raise ValueError("SIND track must contain at least two time samples.")
    finite_mask = np.isfinite(time) & np.isfinite(x) & np.isfinite(y)
    time = time[finite_mask]
    x = x[finite_mask]
    y = y[finite_mask]
    if len(time) < 2:
        raise ValueError("SIND track must contain at least two finite samples.")
    time = time - float(time[0])
    if not np.all(np.diff(time) > 0.0):
        raise ValueError("SIND track time must be strictly increasing after sorting.")
    _validate_minimum_duration(
        pd.DataFrame({"time": time, "x": x, "y": y}),
        min_duration=2.0,
    )

    target_time = np.arange(0.0, time[-1], dt, dtype=float)
    if target_time.size == 0:
        raise ValueError("SIND track is too short for the requested simulation_dt.")
    if not np.isclose(target_time[-1], time[-1]):
        target_time = np.append(target_time, time[-1])
    else:
        target_time[-1] = time[-1]

    resampled_x = np.interp(target_time, time, x)
    resampled_y = np.interp(target_time, time, y)
    vx, vy, speed, heading = _kinematics_from_xy_time(
        resampled_x,
        resampled_y,
        target_time,
    )
    track_id_value = source["track_id"].iloc[0]
    agent_type_value = source["agent_type"].iloc[0]
    return pd.DataFrame(
        {
            "time": target_time,
            "x": resampled_x,
            "y": resampled_y,
            "vx": vx,
            "vy": vy,
            "speed": speed,
            "heading": heading,
            "track_id": track_id_value,
            "agent_type": agent_type_value,
        }
    )


def _summary_statistics(values: np.ndarray) -> dict[str, float | int | None]:
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return {"count": 0, "mean": None, "min": None, "max": None}
    return {
        "count": int(finite_values.size),
        "mean": float(np.mean(finite_values)),
        "min": float(np.min(finite_values)),
        "max": float(np.max(finite_values)),
    }


def summarize_sind_trajectories(
    trajectories: Sequence[SINDTrajectory],
) -> dict[str, object]:
    """Summarize track lengths, point speeds, and trajectory durations."""
    lengths = np.asarray([len(trajectory.t) for trajectory in trajectories], dtype=int)
    speed_arrays = [
        trajectory.speed for trajectory in trajectories if trajectory.speed is not None
    ]
    speeds = np.concatenate(speed_arrays) if speed_arrays else np.asarray([], dtype=float)
    durations = np.asarray(
        [
            float(trajectory.t[-1] - trajectory.t[0])
            for trajectory in trajectories
            if len(trajectory.t) > 0
        ],
        dtype=float,
    )

    return {
        "trajectory_count": len(trajectories),
        "mean_length": float(np.mean(lengths)) if lengths.size else 0.0,
        "min_length": int(np.min(lengths)) if lengths.size else 0,
        "max_length": int(np.max(lengths)) if lengths.size else 0,
        "speed_statistics": _summary_statistics(speeds),
        "duration_statistics": _summary_statistics(durations),
    }


def _read_sind_csv_with_mapping(
    csv_path: str | Path,
    mapping: SINDColumnMapping | None = None,
) -> tuple[pd.DataFrame, SINDColumnMapping]:
    path = Path(csv_path)
    df = pd.read_csv(path)
    resolved_mapping = mapping or infer_sind_column_mapping(df)
    _validate_mapping(df, resolved_mapping)
    return df, resolved_mapping


def _agent_type_keywords(agent_type: str) -> tuple[str, ...]:
    normalized = _normalize_type_keyword(agent_type)
    if normalized == "vru":
        return (
            "bicycle",
            "motorcycle",
        )
    if normalized in {"ebike", "electricbike", "electricbicycle"}:
        return (
            "e-bike",
            "ebike",
            "bicycle",
            "cyclist",
            "rider",
            "two_wheeler",
        )
    return (agent_type,)


def _filter_agent_type(
    df: pd.DataFrame,
    mapping: SINDColumnMapping,
    agent_type: str,
) -> pd.DataFrame:
    if mapping.object_type is None:
        raise ValueError(
            "Could not infer an object type column, so SIND VRU tracks cannot be filtered."
        )
    normalized_keywords = tuple(
        keyword
        for keyword in (
            _normalize_type_keyword(value) for value in _agent_type_keywords(agent_type)
        )
        if keyword
    )
    type_mask = df[mapping.object_type].map(
        lambda value: _matches_type_keyword(value, normalized_keywords)
    )
    return df.loc[type_mask].copy()


def _standardize_sind_track_dataframe(
    track_df: pd.DataFrame,
    mapping: SINDColumnMapping,
) -> pd.DataFrame:
    sort_column = mapping.timestamp or mapping.frame_id
    assert sort_column is not None
    heading_column = _infer_column(track_df.columns, _HEADING_CANDIDATES)
    standard = pd.DataFrame(
        {
            "frame_id": (
                track_df[mapping.frame_id].to_numpy()
                if mapping.frame_id is not None
                else np.arange(len(track_df), dtype=int)
            ),
            "timestamp": (
                pd.to_numeric(track_df[mapping.timestamp], errors="coerce")
                if mapping.timestamp is not None
                else np.nan
            ),
            "_order": pd.to_numeric(track_df[sort_column], errors="coerce"),
            "x": pd.to_numeric(track_df[mapping.x], errors="coerce"),
            "y": pd.to_numeric(track_df[mapping.y], errors="coerce"),
            "track_id": track_df[mapping.track_id].map(str),
            "agent_type": (
                track_df[mapping.object_type].map(str)
                if mapping.object_type is not None
                else ""
            ),
        }
    )
    if mapping.vx is not None:
        standard["vx"] = pd.to_numeric(track_df[mapping.vx], errors="coerce")
    if mapping.vy is not None:
        standard["vy"] = pd.to_numeric(track_df[mapping.vy], errors="coerce")
    if mapping.speed is not None:
        standard["speed"] = pd.to_numeric(track_df[mapping.speed], errors="coerce")
    if heading_column is not None:
        standard["heading"] = pd.to_numeric(track_df[heading_column], errors="coerce")

    standard = (
        standard.dropna(subset=["_order", "x", "y", "track_id"])
        .sort_values("_order")
        .drop_duplicates(subset="_order", keep="first")
        .copy()
    )
    if len(standard) < 2:
        raise ValueError("SIND track must contain at least two valid samples.")

    time = _relative_time(
        standard["_order"].to_numpy(dtype=float),
        mapping.timestamp,
    )
    x = standard["x"].to_numpy(dtype=float)
    y = standard["y"].to_numpy(dtype=float)
    computed_vx, computed_vy, computed_speed, computed_heading = _kinematics_from_xy_time(
        x,
        y,
        time,
    )
    standard["time"] = time
    standard["vx"] = _finite_or_computed(standard.get("vx"), computed_vx)
    standard["vy"] = _finite_or_computed(standard.get("vy"), computed_vy)
    if "speed" in standard:
        standard["speed"] = _finite_or_computed(standard["speed"], computed_speed)
    else:
        standard["speed"] = np.hypot(
            standard["vx"].to_numpy(dtype=float),
            standard["vy"].to_numpy(dtype=float),
        )
    if "heading" in standard:
        standard["heading"] = _finite_or_computed(
            standard["heading"],
            computed_heading,
        )
    else:
        standard["heading"] = np.arctan2(
            standard["vy"].to_numpy(dtype=float),
            standard["vx"].to_numpy(dtype=float),
        )

    return standard[
        [
            "frame_id",
            "timestamp",
            "time",
            "x",
            "y",
            "vx",
            "vy",
            "speed",
            "heading",
            "track_id",
            "agent_type",
        ]
    ].reset_index(drop=True)


def _finite_or_computed(
    values: pd.Series | np.ndarray | None,
    computed: np.ndarray,
) -> np.ndarray:
    if values is None:
        return np.asarray(computed, dtype=float)
    raw = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if raw.shape != computed.shape:
        return np.asarray(computed, dtype=float)
    return np.where(np.isfinite(raw), raw, computed)


def _kinematics_from_xy_time(
    x: np.ndarray,
    y: np.ndarray,
    time: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    t_values = np.asarray(time, dtype=float)
    if len(t_values) < 2:
        raise ValueError("At least two time samples are required for kinematics.")
    vx = np.gradient(x_values, t_values)
    vy = np.gradient(y_values, t_values)
    speed = np.hypot(vx, vy)
    heading = np.arctan2(vy, vx)
    stationary = speed <= np.finfo(float).eps
    if stationary.any():
        heading_series = pd.Series(heading)
        heading = (
            heading_series.mask(stationary)
            .ffill()
            .bfill()
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
    heading = np.asarray(
        [atan2(np.sin(value), np.cos(value)) for value in heading],
        dtype=float,
    )
    return vx, vy, speed, heading


def _validate_minimum_duration(track_df: pd.DataFrame, min_duration: float) -> None:
    duration = float(track_df["time"].iloc[-1] - track_df["time"].iloc[0])
    if duration < min_duration:
        raise ValueError(
            f"SIND track duration {duration:.3f}s is shorter than the required "
            f"{min_duration:.3f}s."
        )
