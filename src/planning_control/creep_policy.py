"""Risk-aware low-speed creep policy for recoverable hidden-VRU scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from planning_control.risk_margin import clip_belief


@dataclass(frozen=True)
class CreepPolicyConfig:
    """Configuration for nominal, creep, and hard-brake longitudinal modes."""

    v_des: float = 4.0
    v_creep: float = 1.0
    high_belief_threshold: float = 0.6
    h_brake_hard_threshold: float = 0.0
    speed_tracking_gain: float = 1.5
    a_min: float = -5.0
    a_max: float = 3.0

    def __post_init__(self) -> None:
        values = (
            self.v_des,
            self.v_creep,
            self.high_belief_threshold,
            self.h_brake_hard_threshold,
            self.speed_tracking_gain,
            self.a_min,
            self.a_max,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("CreepPolicyConfig values must be finite.")
        if self.v_des <= 0.0:
            raise ValueError("v_des must be positive.")
        if self.v_creep <= 0.0:
            raise ValueError("v_creep must be positive.")
        if self.v_creep > self.v_des:
            raise ValueError("v_creep must not exceed v_des.")
        if not 0.0 <= self.high_belief_threshold <= 1.0:
            raise ValueError("high_belief_threshold must be in [0, 1].")
        if self.speed_tracking_gain <= 0.0:
            raise ValueError("speed_tracking_gain must be positive.")
        if self.a_min >= self.a_max:
            raise ValueError("a_min must be smaller than a_max.")


@dataclass(frozen=True)
class CreepModeHysteresisConfig:
    """State-machine configuration for smooth hidden-risk creep-through."""

    enter_creep_belief: float = 0.6
    exit_creep_belief: float = 0.3
    enter_explicit_conflict_distance: float = 2.5
    exit_explicit_conflict_distance: float = 4.0
    max_accel_rate: float = 3.0
    min_creep_speed: float = 0.6
    v_creep: float = 1.0
    v_des: float = 4.0
    speed_tracking_gain: float = 1.0
    a_min: float = -5.0
    a_max: float = 3.0

    def __post_init__(self) -> None:
        values = (
            self.enter_creep_belief,
            self.exit_creep_belief,
            self.enter_explicit_conflict_distance,
            self.exit_explicit_conflict_distance,
            self.max_accel_rate,
            self.min_creep_speed,
            self.v_creep,
            self.v_des,
            self.speed_tracking_gain,
            self.a_min,
            self.a_max,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("CreepModeHysteresisConfig values must be finite.")
        if not 0.0 <= self.exit_creep_belief < self.enter_creep_belief <= 1.0:
            raise ValueError("enter_creep_belief must exceed exit_creep_belief in [0, 1].")
        if self.enter_explicit_conflict_distance <= 0.0:
            raise ValueError("enter_explicit_conflict_distance must be positive.")
        if self.exit_explicit_conflict_distance <= self.enter_explicit_conflict_distance:
            raise ValueError(
                "exit_explicit_conflict_distance must exceed "
                "enter_explicit_conflict_distance."
            )
        if self.max_accel_rate <= 0.0:
            raise ValueError("max_accel_rate must be positive.")
        if self.min_creep_speed <= 0.0:
            raise ValueError("min_creep_speed must be positive.")
        if self.v_creep < self.min_creep_speed:
            raise ValueError("v_creep must be greater than or equal to min_creep_speed.")
        if self.v_des <= 0.0 or self.speed_tracking_gain <= 0.0:
            raise ValueError("v_des and speed_tracking_gain must be positive.")
        if self.a_min >= self.a_max:
            raise ValueError("a_min must be smaller than a_max.")


@dataclass(frozen=True)
class HiddenSpeedCapConfig:
    """Lightweight hidden-risk speed cap applied before explicit VRU emergence."""

    B_hidden_caution: float = 0.50
    B_hidden_creep: float = 0.60
    v_hidden_caution: float = 2.8
    v_hidden_creep: float = 1.5
    v_free: float = 4.0
    lambda_hidden_speed: float = 2.8
    v_hidden_min: float = 2.2
    hidden_caution_decel: float = -1.2
    speed_tracking_gain: float = 1.5
    v_des: float = 4.0
    a_min: float = -5.0
    a_max: float = 3.0

    def __post_init__(self) -> None:
        values = (
            self.B_hidden_caution,
            self.B_hidden_creep,
            self.v_hidden_caution,
            self.v_hidden_creep,
            self.v_free,
            self.lambda_hidden_speed,
            self.v_hidden_min,
            self.hidden_caution_decel,
            self.speed_tracking_gain,
            self.v_des,
            self.a_min,
            self.a_max,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("HiddenSpeedCapConfig values must be finite.")
        if not 0.0 <= self.B_hidden_caution < self.B_hidden_creep <= 1.0:
            raise ValueError(
                "hidden belief thresholds must satisfy 0 <= caution < creep <= 1."
            )
        if self.v_hidden_creep <= 0.0 or self.v_hidden_caution <= 0.0:
            raise ValueError("hidden speed caps must be positive.")
        if self.v_hidden_creep > self.v_hidden_caution:
            raise ValueError("v_hidden_creep must not exceed v_hidden_caution.")
        if self.v_hidden_caution > self.v_des:
            raise ValueError("v_hidden_caution must not exceed v_des.")
        if self.v_free <= 0.0:
            raise ValueError("v_free must be positive.")
        if self.lambda_hidden_speed < 0.0:
            raise ValueError("lambda_hidden_speed must be non-negative.")
        if self.v_hidden_min <= 0.0:
            raise ValueError("v_hidden_min must be positive.")
        if self.v_hidden_min > self.v_free:
            raise ValueError("v_hidden_min must not exceed v_free.")
        if self.hidden_caution_decel >= 0.0:
            raise ValueError("hidden_caution_decel must be negative.")
        if self.speed_tracking_gain <= 0.0:
            raise ValueError("speed_tracking_gain must be positive.")
        if self.a_min >= self.a_max:
            raise ValueError("a_min must be smaller than a_max.")


def summarize_pathwise_constraints(constraints: dict[int, dict]) -> dict:
    """Summarize active pathwise recoverability constraints."""
    active_constraints = [
        values for values in constraints.values() if bool(values.get("is_active", False))
    ]
    return {
        "min_h_brake": _minimum_constraint_value(active_constraints, "h_brake"),
        "min_v_safe": _minimum_constraint_value(active_constraints, "v_safe"),
        "min_remaining_distance": _minimum_constraint_value(
            active_constraints,
            "remaining_distance",
        ),
        "has_active_constraint": bool(active_constraints),
    }


def compute_creep_reference(
    ego_speed: float,
    max_belief: float,
    constraints: dict[int, dict],
    config: CreepPolicyConfig | None = None,
) -> dict:
    """Return a bounded longitudinal reference for the current risk mode."""
    resolved_config = config or CreepPolicyConfig()
    speed = float(ego_speed)
    if not isfinite(speed) or speed < 0.0:
        raise ValueError("ego_speed must be a finite non-negative number.")
    belief = clip_belief(max_belief)
    summary = summarize_pathwise_constraints(constraints)
    min_h_brake = summary["min_h_brake"]
    min_v_safe = summary["min_v_safe"]

    if min_h_brake < resolved_config.h_brake_hard_threshold:
        mode = "hard_brake"
        v_ref = 0.0
        a_ref = resolved_config.a_min
        hard_safety_active = True
    elif belief >= resolved_config.high_belief_threshold and summary["has_active_constraint"]:
        mode = "creep"
        v_ref = (
            resolved_config.v_creep
            if not isfinite(min_v_safe)
            else min(resolved_config.v_creep, min_v_safe)
        )
        v_ref = max(float(v_ref), 0.0)
        a_ref = _bounded_tracking_acceleration(speed, v_ref, resolved_config)
        hard_safety_active = False
    else:
        mode = "nominal"
        v_ref = resolved_config.v_des
        a_ref = _bounded_tracking_acceleration(speed, v_ref, resolved_config)
        hard_safety_active = False

    return {
        "mode": mode,
        "v_ref": float(v_ref),
        "a_ref": float(a_ref),
        "hard_safety_active": hard_safety_active,
        "min_h_brake": float(min_h_brake),
        "min_v_safe": float(min_v_safe),
    }


def compute_hidden_creep_reference(
    ego_speed: float,
    max_belief: float,
    constraints: dict[int, dict],
    config: CreepPolicyConfig | None = None,
) -> dict:
    """Return a hidden-risk-only creep reference that never requests hard braking."""
    resolved_config = config or CreepPolicyConfig()
    speed = float(ego_speed)
    if not isfinite(speed) or speed < 0.0:
        raise ValueError("ego_speed must be a finite non-negative number.")
    belief = clip_belief(max_belief)
    summary = summarize_pathwise_constraints(constraints)

    if belief >= resolved_config.high_belief_threshold:
        mode = "creep"
        v_ref = resolved_config.v_creep
    else:
        mode = "nominal"
        v_ref = resolved_config.v_des
    a_ref = _bounded_tracking_acceleration(speed, v_ref, resolved_config)

    return {
        "mode": mode,
        "v_ref": float(v_ref),
        "a_ref": float(a_ref),
        "hard_safety_active": False,
        "min_h_brake": float(summary["min_h_brake"]),
        "min_v_safe": float(summary["min_v_safe"]),
    }


def rate_limit_acceleration(
    a_cmd: float,
    a_prev: float,
    dt: float,
    max_accel_rate: float,
) -> float:
    """Limit acceleration command changes to a finite per-step jerk bound."""
    command = float(a_cmd)
    previous = float(a_prev)
    step_dt = float(dt)
    rate_limit = float(max_accel_rate)
    if not all(isfinite(value) for value in (command, previous, step_dt, rate_limit)):
        raise ValueError("Acceleration rate-limit inputs must be finite.")
    if step_dt <= 0.0:
        raise ValueError("dt must be positive.")
    if rate_limit <= 0.0:
        raise ValueError("max_accel_rate must be positive.")
    max_delta = rate_limit * step_dt
    return float(np.clip(command, previous - max_delta, previous + max_delta))


def compute_hidden_only_creep_command(
    ego_speed: float,
    max_belief: float,
    previous_mode: str,
    config: CreepModeHysteresisConfig | None = None,
) -> dict:
    """Compute nominal or creep command from hidden belief with hysteresis."""
    resolved_config = config or CreepModeHysteresisConfig()
    speed = float(ego_speed)
    if not isfinite(speed) or speed < 0.0:
        raise ValueError("ego_speed must be a finite non-negative number.")
    belief = clip_belief(max_belief)

    if previous_mode == "creep":
        mode = "nominal" if belief < resolved_config.exit_creep_belief else "creep"
    else:
        mode = "creep" if belief > resolved_config.enter_creep_belief else "nominal"

    v_ref = (
        max(resolved_config.min_creep_speed, resolved_config.v_creep)
        if mode == "creep"
        else resolved_config.v_des
    )
    a_cmd = float(
        np.clip(
            resolved_config.speed_tracking_gain * (v_ref - speed),
            resolved_config.a_min,
            resolved_config.a_max,
        )
    )
    return {
        "mode": mode,
        "v_ref": float(v_ref),
        "a_cmd": a_cmd,
        "a_ref": a_cmd,
        "hard_safety_active": False,
    }


def compute_hidden_belief_speed_cap(
    ego_speed: float,
    max_belief: float,
    *,
    visible_vru_exists: bool,
    has_potential_conflict: bool,
    enabled: bool = True,
    reactive_only: bool = False,
    config: HiddenSpeedCapConfig | None = None,
) -> dict:
    """Return a mild speed cap for hidden-risk caution before explicit VRU visibility."""
    resolved_config = config or HiddenSpeedCapConfig()
    speed = float(ego_speed)
    if not isfinite(speed) or speed < 0.0:
        raise ValueError("ego_speed must be a finite non-negative number.")
    belief = clip_belief(max_belief)

    if reactive_only:
        return _inactive_hidden_speed_cap(resolved_config, "reactive_only")
    if not enabled:
        return _inactive_hidden_speed_cap(resolved_config, "disabled")
    if visible_vru_exists:
        return _inactive_hidden_speed_cap(resolved_config, "visible_vru")
    if not has_potential_conflict:
        return _inactive_hidden_speed_cap(resolved_config, "no_conflict")
    if belief <= resolved_config.B_hidden_caution:
        return _inactive_hidden_speed_cap(resolved_config, "belief_below_threshold")

    target_speed = float(
        np.clip(
            resolved_config.v_free
            - resolved_config.lambda_hidden_speed * belief,
            resolved_config.v_hidden_min,
            resolved_config.v_free,
        )
    )
    reason = "hidden_speed_cap"

    if speed > target_speed:
        tracking_accel = resolved_config.speed_tracking_gain * (target_speed - speed)
        a_ref = max(resolved_config.hidden_caution_decel, tracking_accel)
    else:
        a_ref = 0.0

    return {
        "active": True,
        "target_speed": float(target_speed),
        "a_ref": float(np.clip(a_ref, resolved_config.a_min, resolved_config.a_max)),
        "reason": reason,
    }


def _inactive_hidden_speed_cap(
    config: HiddenSpeedCapConfig,
    reason: str,
) -> dict:
    return {
        "active": False,
        "target_speed": float(config.v_des),
        "a_ref": 0.0,
        "reason": reason,
    }


def _minimum_constraint_value(constraints: list[dict], field: str) -> float:
    return float(min((float(values[field]) for values in constraints), default=float("inf")))


def _bounded_tracking_acceleration(
    ego_speed: float,
    v_ref: float,
    config: CreepPolicyConfig,
) -> float:
    return float(
        np.clip(
            config.speed_tracking_gain * (v_ref - ego_speed),
            config.a_min,
            config.a_max,
        )
    )
