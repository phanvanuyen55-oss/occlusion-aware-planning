from dataclasses import dataclass
from math import atan2, isfinite

import numpy as np
import pandas as pd

from datasets.sind_ebike_loader import load_sind_vru_track, resample_sind_track


def _finite_float(value, field_name: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not isfinite(numeric_value):
        raise ValueError(f"{field_name} must be a finite number.")
    return numeric_value


@dataclass(frozen=True)
class VRUActorConfig:
    path_id: int = 0
    speed: float = 1.5
    start_s: float = 0.0
    start_time: float = 0.0
    stop_at_path_end: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.path_id, bool) or not isinstance(
            self.path_id, (int, np.integer)
        ):
            raise ValueError("path_id must be a non-negative integer.")
        if self.path_id < 0:
            raise ValueError("path_id must be a non-negative integer.")

        speed = _finite_float(self.speed, "speed")
        if speed < 0.0:
            raise ValueError("speed must be a finite non-negative number.")

        object.__setattr__(self, "path_id", int(self.path_id))
        object.__setattr__(self, "speed", speed)
        object.__setattr__(self, "start_s", _finite_float(self.start_s, "start_s"))
        object.__setattr__(
            self, "start_time", _finite_float(self.start_time, "start_time")
        )


@dataclass(frozen=True)
class VRUState:
    path_id: int
    time: float
    s: float
    x: float
    y: float
    heading: float
    speed: float
    is_active: bool
    has_finished: bool


def _path_arrays(path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    points = np.asarray(path.points, dtype=float)
    arc_lengths = np.asarray(path.arc_lengths, dtype=float)
    headings = np.asarray(path.headings, dtype=float)
    total_length = _finite_float(path.total_length, "path.total_length")

    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("path.points must contain at least one finite x/y point.")
    if len(arc_lengths) != len(points) or len(headings) != len(points):
        raise ValueError("path points, arc_lengths, and headings must have equal length.")
    if (
        not np.all(np.isfinite(points))
        or not np.all(np.isfinite(arc_lengths))
        or not np.all(np.isfinite(headings))
    ):
        raise ValueError("path data must be finite.")
    if total_length < 0.0 or np.any(np.diff(arc_lengths) < 0.0):
        raise ValueError("path arc lengths must be non-negative and non-decreasing.")

    return points, arc_lengths, headings, np.unwrap(headings), total_length


def interpolate_path_at_s(path, s: float) -> tuple[float, float, float]:
    points, arc_lengths, _, unwrapped_headings, total_length = _path_arrays(path)
    clipped_s = float(np.clip(_finite_float(s, "s"), 0.0, total_length))
    x = float(np.interp(clipped_s, arc_lengths, points[:, 0]))
    y = float(np.interp(clipped_s, arc_lengths, points[:, 1]))
    heading_raw = float(np.interp(clipped_s, arc_lengths, unwrapped_headings))
    heading = float(atan2(np.sin(heading_raw), np.cos(heading_raw)))
    return x, y, heading


class DynamicVRUActor:
    def __init__(self, path, config: VRUActorConfig):
        self.path = path
        self.config = config
        _, _, _, _, total_length = _path_arrays(path)
        self.total_length = total_length
        self.start_s = float(np.clip(config.start_s, 0.0, self.total_length))

    def state_at(self, time: float) -> VRUState:
        current_time = _finite_float(time, "time")

        if current_time < self.config.start_time:
            s = self.start_s
            speed = 0.0
            is_active = False
            has_finished = False
        else:
            raw_s = self.start_s + self.config.speed * (
                current_time - self.config.start_time
            )
            if raw_s > self.total_length:
                s = self.total_length
                has_finished = True
                if self.config.stop_at_path_end:
                    speed = 0.0
                    is_active = False
                else:
                    speed = self.config.speed
                    is_active = True
            else:
                s = raw_s
                speed = self.config.speed
                is_active = True
                has_finished = False

        x, y, heading = interpolate_path_at_s(self.path, s)
        return VRUState(
            path_id=self.config.path_id,
            time=current_time,
            s=float(s),
            x=x,
            y=y,
            heading=heading,
            speed=float(speed),
            is_active=is_active,
            has_finished=has_finished,
        )


@dataclass(frozen=True)
class SINDTrackVRUConfig:
    """Configuration placeholder for real SIND-track VRU rollout."""

    source: str = "sind_track"
    csv_path: str = "data/sind/Veh_smoothed_tracks.csv"
    track_id: int | str | None = None
    agent_type: str = "ebike"
    select_rule: str = "left_turn_conflict_crossing"
    simulation_dt: float = 0.1
    align_to_map: bool = True
    use_real_speed: bool = True
    hide_until_visible: bool = True
    start_time: float = 0.0

    def __post_init__(self) -> None:
        if self.source not in {"synthetic_candidates", "sind_track"}:
            raise ValueError('source must be "synthetic_candidates" or "sind_track".')
        if not isinstance(self.agent_type, str) or not self.agent_type:
            raise ValueError("agent_type must be a non-empty string.")
        if not isinstance(self.select_rule, str) or not self.select_rule:
            raise ValueError("select_rule must be a non-empty string.")
        if not isfinite(float(self.simulation_dt)) or float(self.simulation_dt) <= 0.0:
            raise ValueError("simulation_dt must be a finite positive number.")
        if not isfinite(float(self.start_time)):
            raise ValueError("start_time must be finite.")
        if not isinstance(self.align_to_map, bool):
            raise ValueError("align_to_map must be a bool.")
        if not isinstance(self.use_real_speed, bool):
            raise ValueError("use_real_speed must be a bool.")
        if not isinstance(self.hide_until_visible, bool):
            raise ValueError("hide_until_visible must be a bool.")


class SINDTrackVRUActor:
    """VRU actor driven by a real SIND trajectory.

    It provides ground-truth VRU state for simulation and evaluation. It must
    not be directly used by hidden belief inference when the VRU is occluded.

    ``step(t)`` returns ``active=False`` outside the loaded trajectory time
    range. In that case, the returned x/y/speed/heading fields hold the first
    state before start or the last state after the trajectory ends.
    """

    def __init__(
        self,
        csv_path: str,
        track_id: int | str | None = None,
        agent_type: str = "ebike",
        select_rule: str = "left_turn_conflict_crossing",
        simulation_dt: float = 0.1,
        align_to_map: bool = True,
        coordinate_transform=None,
        start_time: float = 0.0,
    ) -> None:
        self.csv_path = str(csv_path)
        self.track_id_requested = None if track_id is None else str(track_id)
        self.agent_type_requested = str(agent_type)
        self.select_rule = str(select_rule)
        self.simulation_dt = _finite_positive_float(simulation_dt, "simulation_dt")
        self.align_to_map = bool(align_to_map)
        self.coordinate_transform = coordinate_transform
        self.start_time = _finite_float(start_time, "start_time")

        raw_track = load_sind_vru_track(
            self.csv_path,
            track_id=track_id,
            agent_type=agent_type,
            select_rule=select_rule,
        )
        self.coordinate_aligned = False
        if coordinate_transform is not None:
            raw_track = _apply_coordinate_transform(raw_track, coordinate_transform)
            self.coordinate_aligned = True
        self._trajectory = resample_sind_track(
            raw_track,
            simulation_dt=self.simulation_dt,
        )
        self._metadata = self._build_metadata(raw_track)
        self._last_state: dict | None = None

    def reset(self) -> None:
        """Reset cached actor state."""
        self._last_state = None

    def step(self, t: float) -> dict:
        """Return the real SIND VRU state at simulation time ``t``."""
        query_time = _finite_float(t, "t")
        relative_time = query_time - self.start_time
        times = self._trajectory["time"].to_numpy(dtype=float)
        if relative_time < times[0]:
            row = self._trajectory.iloc[0]
            active = False
        elif relative_time > times[-1]:
            row = self._trajectory.iloc[-1]
            active = False
        else:
            row = self._interpolate_row(relative_time)
            active = True

        state = {
            "active": bool(active),
            "source": "sind_track",
            "track_id": str(row["track_id"]),
            "time": float(query_time),
            "sind_relative_time": float(relative_time),
            "vru_track_time": float(relative_time),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "vx": float(row["vx"]),
            "vy": float(row["vy"]),
            "speed": float(row["speed"]),
            "heading": float(row["heading"]),
            "agent_type": str(row["agent_type"]),
            "visible": False,
            "used_by_hidden_inference": False,
            "used_by_explicit_risk": False,
        }
        self._last_state = state
        return state

    def get_trajectory(self) -> pd.DataFrame:
        """Return the resampled SIND trajectory as a copy."""
        return self._trajectory.copy()

    def get_track_metadata(self) -> dict:
        """Return source, selection, timing, and alignment metadata."""
        return dict(self._metadata)

    def _interpolate_row(self, relative_time: float) -> pd.Series:
        times = self._trajectory["time"].to_numpy(dtype=float)
        if np.any(np.isclose(times, relative_time)):
            index = int(np.flatnonzero(np.isclose(times, relative_time))[0])
            return self._trajectory.iloc[index]

        x = np.interp(relative_time, times, self._trajectory["x"].to_numpy(dtype=float))
        y = np.interp(relative_time, times, self._trajectory["y"].to_numpy(dtype=float))
        vx = np.interp(relative_time, times, self._trajectory["vx"].to_numpy(dtype=float))
        vy = np.interp(relative_time, times, self._trajectory["vy"].to_numpy(dtype=float))
        speed = float(np.hypot(vx, vy))
        heading = float(atan2(vy, vx)) if speed > np.finfo(float).eps else float(
            np.interp(
                relative_time,
                times,
                np.unwrap(self._trajectory["heading"].to_numpy(dtype=float)),
            )
        )
        return pd.Series(
            {
                "time": float(relative_time),
                "x": float(x),
                "y": float(y),
                "vx": float(vx),
                "vy": float(vy),
                "speed": speed,
                "heading": heading,
                "track_id": self._trajectory["track_id"].iloc[0],
                "agent_type": self._trajectory["agent_type"].iloc[0],
            }
        )

    def _build_metadata(self, raw_track: pd.DataFrame) -> dict:
        trajectory_duration = float(
            self._trajectory["time"].iloc[-1] - self._trajectory["time"].iloc[0]
        )
        return {
            "source": "sind_track",
            "csv_path": self.csv_path,
            "track_id": str(self._trajectory["track_id"].iloc[0]),
            "requested_track_id": self.track_id_requested,
            "agent_type": str(self._trajectory["agent_type"].iloc[0]),
            "requested_agent_type": self.agent_type_requested,
            "select_rule": self.select_rule,
            "simulation_dt": float(self.simulation_dt),
            "start_time": float(self.start_time),
            "align_to_map_requested": bool(self.align_to_map),
            "coordinate_aligned": bool(self.coordinate_aligned),
            "trajectory_duration": trajectory_duration,
            "sample_count": int(len(self._trajectory)),
            "raw_sample_count": int(len(raw_track)),
        }


def _finite_positive_float(value, field_name: str) -> float:
    numeric_value = _finite_float(value, field_name)
    if numeric_value <= 0.0:
        raise ValueError(f"{field_name} must be a finite positive number.")
    return numeric_value


def _apply_coordinate_transform(
    track_df: pd.DataFrame,
    coordinate_transform,
) -> pd.DataFrame:
    x = track_df["x"].to_numpy(dtype=float)
    y = track_df["y"].to_numpy(dtype=float)
    if callable(coordinate_transform):
        transformed = coordinate_transform(x, y)
    elif hasattr(coordinate_transform, "transform_xy"):
        transformed = coordinate_transform.transform_xy(x, y)
    elif hasattr(coordinate_transform, "transform"):
        transformed = coordinate_transform.transform(np.column_stack((x, y)))
    else:
        raise ValueError(
            "coordinate_transform must be callable or expose transform_xy/transform."
        )

    if isinstance(transformed, tuple) and len(transformed) == 2:
        transformed_x = np.asarray(transformed[0], dtype=float)
        transformed_y = np.asarray(transformed[1], dtype=float)
    else:
        transformed_array = np.asarray(transformed, dtype=float)
        if transformed_array.ndim != 2 or transformed_array.shape[1] != 2:
            raise ValueError("coordinate_transform must return x/y arrays or an Nx2 array.")
        transformed_x = transformed_array[:, 0]
        transformed_y = transformed_array[:, 1]
    if transformed_x.shape != x.shape or transformed_y.shape != y.shape:
        raise ValueError("coordinate_transform output must match the input shape.")
    if not np.all(np.isfinite(transformed_x)) or not np.all(np.isfinite(transformed_y)):
        raise ValueError("coordinate_transform output must be finite.")

    transformed_df = track_df.copy()
    transformed_df["x"] = transformed_x
    transformed_df["y"] = transformed_y
    return transformed_df
