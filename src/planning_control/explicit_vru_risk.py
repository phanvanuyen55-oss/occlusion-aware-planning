from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, sin
from typing import Any, Mapping

import numpy as np


def _finite_float(value: Any, field_name: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not isfinite(numeric_value):
        raise ValueError(f"{field_name} must be a finite number.")
    return numeric_value


def _get_value(source: Any, name: str) -> Any:
    if isinstance(source, Mapping):
        return source.get(name)
    return getattr(source, name, None)


@dataclass(frozen=True)
class ExplicitVRURiskConfig:
    prediction_horizon: float = 4.0
    prediction_dt: float = 0.1
    conflict_distance: float = 3.0
    hard_stop_distance: float = 1.8
    caution_distance: float = 8.0
    clear_distance: float = 10.0
    clear_predicted_distance: float = 6.0
    closing_speed_threshold: float = 0.2
    require_clearance_for_pass: bool = True
    clear_confirmation_steps: int = 2
    clear_hold_time: float = 1.8
    clear_accel_min: float = 0.8
    clear_target_speed: float = 3.0

    def __post_init__(self) -> None:
        for field_name in (
            "prediction_horizon",
            "prediction_dt",
            "conflict_distance",
            "hard_stop_distance",
            "caution_distance",
            "clear_distance",
            "clear_predicted_distance",
            "clear_hold_time",
            "clear_accel_min",
            "clear_target_speed",
        ):
            numeric_value = _finite_float(getattr(self, field_name), field_name)
            if numeric_value <= 0.0:
                raise ValueError(f"{field_name} must be a finite positive number.")
            object.__setattr__(self, field_name, numeric_value)
        closing_speed_threshold = _finite_float(
            self.closing_speed_threshold,
            "closing_speed_threshold",
        )
        if closing_speed_threshold < 0.0:
            raise ValueError("closing_speed_threshold must be finite and non-negative.")
        if not isinstance(self.require_clearance_for_pass, bool):
            raise ValueError("require_clearance_for_pass must be a bool.")
        if (
            isinstance(self.clear_confirmation_steps, bool)
            or not isinstance(self.clear_confirmation_steps, int)
            or self.clear_confirmation_steps <= 0
        ):
            raise ValueError("clear_confirmation_steps must be a positive integer.")
        object.__setattr__(self, "closing_speed_threshold", closing_speed_threshold)


@dataclass(frozen=True)
class ExplicitVRURiskAssessment:
    is_visible: bool
    predicted_conflict: bool
    hard_stop_required: bool
    caution_required: bool
    clear_to_pass: bool
    min_predicted_distance: float
    time_to_min_distance: float
    current_distance: float
    relative_closing_speed: float
    risk_level: str


def assess_explicit_vru_risk(
    ego_state,
    explicit_obs,
    config: ExplicitVRURiskConfig | None = None,
) -> ExplicitVRURiskAssessment:
    """Predict visible VRU conflict risk without using hidden-risk belief."""
    resolved_config = config or ExplicitVRURiskConfig()
    if explicit_obs is None or not bool(_get_value(explicit_obs, "is_visible")):
        return ExplicitVRURiskAssessment(
            is_visible=False,
            predicted_conflict=False,
            hard_stop_required=False,
            caution_required=False,
            clear_to_pass=False,
            min_predicted_distance=float("inf"),
            time_to_min_distance=float("inf"),
            current_distance=float("inf"),
            relative_closing_speed=0.0,
            risk_level="none",
        )

    ego_x = _finite_float(_get_value(ego_state, "x"), "ego_state.x")
    ego_y = _finite_float(_get_value(ego_state, "y"), "ego_state.y")
    ego_speed = _finite_float(_get_value(ego_state, "v"), "ego_state.v")
    ego_heading = _finite_float(_get_value(ego_state, "phi"), "ego_state.phi")
    obs_x = _finite_float(_get_value(explicit_obs, "x"), "explicit_obs.x")
    obs_y = _finite_float(_get_value(explicit_obs, "y"), "explicit_obs.y")
    obs_vx = _finite_float(_get_value(explicit_obs, "vx"), "explicit_obs.vx")
    obs_vy = _finite_float(_get_value(explicit_obs, "vy"), "explicit_obs.vy")
    current_distance = _finite_float(
        _get_value(explicit_obs, "distance_to_ego"),
        "explicit_obs.distance_to_ego",
    )
    if ego_speed < 0.0 or current_distance < 0.0:
        raise ValueError("ego_state.v and explicit_obs.distance_to_ego must be non-negative.")

    sample_times = np.arange(
        0.0,
        resolved_config.prediction_horizon + resolved_config.prediction_dt,
        resolved_config.prediction_dt,
        dtype=float,
    )
    sample_times = sample_times[sample_times <= resolved_config.prediction_horizon]
    if sample_times.size == 0 or sample_times[-1] < resolved_config.prediction_horizon:
        sample_times = np.append(sample_times, resolved_config.prediction_horizon)

    ego_x_values = ego_x + ego_speed * cos(ego_heading) * sample_times
    ego_y_values = ego_y + ego_speed * sin(ego_heading) * sample_times
    vru_x_values = obs_x + obs_vx * sample_times
    vru_y_values = obs_y + obs_vy * sample_times
    predicted_distances = np.hypot(
        ego_x_values - vru_x_values,
        ego_y_values - vru_y_values,
    )
    min_index = int(np.argmin(predicted_distances))
    min_predicted_distance = float(predicted_distances[min_index])
    time_to_min_distance = float(sample_times[min_index])
    relative_x = obs_x - ego_x
    relative_y = obs_y - ego_y
    ego_vx = ego_speed * cos(ego_heading)
    ego_vy = ego_speed * sin(ego_heading)
    relative_vx = obs_vx - ego_vx
    relative_vy = obs_vy - ego_vy
    relative_distance = max(float(np.hypot(relative_x, relative_y)), 1e-6)
    relative_closing_speed = float(
        -(relative_x * relative_vx + relative_y * relative_vy) / relative_distance
    )

    predicted_conflict = min_predicted_distance <= resolved_config.conflict_distance
    hard_stop_required = bool(
        current_distance <= resolved_config.hard_stop_distance
        or min_predicted_distance <= resolved_config.hard_stop_distance
    )
    base_caution_required = bool(
        current_distance <= resolved_config.caution_distance
        or predicted_conflict
        or relative_closing_speed > resolved_config.closing_speed_threshold
    )
    clearance_ready = bool(
        relative_closing_speed <= resolved_config.closing_speed_threshold
        and (
            current_distance >= resolved_config.clear_distance
            if resolved_config.require_clearance_for_pass
            else current_distance > resolved_config.caution_distance
        )
    )
    clear_to_pass = bool(
        not hard_stop_required
        and not predicted_conflict
        and clearance_ready
        and min_predicted_distance >= resolved_config.clear_predicted_distance
    )
    # A visible VRU is cautionary until clearance is explicitly established.
    caution_required = bool(not clear_to_pass)
    if hard_stop_required:
        risk_level = "hard_stop"
    elif predicted_conflict:
        risk_level = "conflict"
    elif caution_required:
        risk_level = "caution"
    else:
        risk_level = "clear"

    return ExplicitVRURiskAssessment(
        is_visible=True,
        predicted_conflict=bool(predicted_conflict),
        hard_stop_required=hard_stop_required,
        caution_required=caution_required,
        clear_to_pass=clear_to_pass,
        min_predicted_distance=min_predicted_distance,
        time_to_min_distance=time_to_min_distance,
        current_distance=current_distance,
        relative_closing_speed=relative_closing_speed,
        risk_level=risk_level,
    )
