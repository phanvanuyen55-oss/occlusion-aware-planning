"""Longitudinal braking-recoverability constraints for pathwise VRU risk."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Any

from planning_control.risk_margin import (
    RiskMarginConfig,
    clip_belief,
    compute_dynamic_safety_margin,
)


@dataclass(frozen=True)
class RecoverabilityConfig:
    """Physical braking parameters for longitudinal recoverability checks."""

    a_brake_abs: float = 5.0
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if not isfinite(self.a_brake_abs) or self.a_brake_abs <= 0.0:
            raise ValueError("a_brake_abs must be a finite positive number.")
        if not isfinite(self.epsilon) or self.epsilon < 0.0:
            raise ValueError("epsilon must be a finite non-negative number.")


def compute_brake_margin(
    v: float,
    remaining_distance: float,
    d_safe: float,
    config: RecoverabilityConfig | None = None,
) -> float:
    """Return braking margin ``h = D - d_safe - v^2 / (2 * a_brake_abs)``."""
    resolved_config = config or RecoverabilityConfig()
    speed = _sanitize_non_negative(v)
    distance = _sanitize_distance(remaining_distance)
    safe_distance = _sanitize_d_safe(d_safe)
    if distance == float("inf"):
        return float("inf")
    margin = distance - safe_distance - speed**2 / (2.0 * resolved_config.a_brake_abs)
    return float(margin)


def compute_safe_speed_upper_bound(
    remaining_distance: float,
    d_safe: float,
    config: RecoverabilityConfig | None = None,
) -> float:
    """Return the maximum recoverable longitudinal speed for a path."""
    resolved_config = config or RecoverabilityConfig()
    distance = _sanitize_distance(remaining_distance)
    safe_distance = _sanitize_d_safe(d_safe)
    if distance == float("inf"):
        return float("inf")
    if distance <= safe_distance:
        return 0.0
    return float(
        sqrt(2.0 * resolved_config.a_brake_abs * (distance - safe_distance))
    )


def build_pathwise_recoverability_constraints(
    ego_state: Any,
    path_beliefs: dict[int, float],
    remaining_distances: dict[int, float],
    margin_config: RiskMarginConfig | None = None,
    recover_config: RecoverabilityConfig | None = None,
) -> dict[int, dict[str, float | bool]]:
    """Build recordable longitudinal constraints for every path belief."""
    resolved_margin_config = margin_config or RiskMarginConfig()
    resolved_recover_config = recover_config or RecoverabilityConfig()
    constraints: dict[int, dict[str, float | bool]] = {}
    try:
        ego_speed = getattr(ego_state, "v")
    except AttributeError as exc:
        raise ValueError("ego_state must define a v attribute.") from exc
    speed = _sanitize_non_negative(ego_speed)

    for path_id, B_eff in path_beliefs.items():
        remaining_distance = _sanitize_distance(
            remaining_distances.get(path_id, float("inf"))
        )
        is_active = isfinite(remaining_distance)
        clipped_B_eff = clip_belief(B_eff)
        d_safe = compute_dynamic_safety_margin(clipped_B_eff, resolved_margin_config)
        h_brake = compute_brake_margin(
            speed,
            remaining_distance,
            d_safe,
            resolved_recover_config,
        )
        v_safe = compute_safe_speed_upper_bound(
            remaining_distance,
            d_safe,
            resolved_recover_config,
        )
        constraints[path_id] = {
            "B_eff": clipped_B_eff,
            "d_safe": d_safe,
            "remaining_distance": remaining_distance,
            "h_brake": h_brake,
            "v_safe": v_safe,
            "is_active": is_active,
        }

    return constraints


def _sanitize_non_negative(value: float) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("v must be a finite number.") from exc
    if not isfinite(numeric_value):
        raise ValueError("v must be a finite number.")
    return max(numeric_value, 0.0)


def _sanitize_d_safe(value: float) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("d_safe must be a finite non-negative number.") from exc
    if not isfinite(numeric_value) or numeric_value < 0.0:
        raise ValueError("d_safe must be a finite non-negative number.")
    return numeric_value


def _sanitize_distance(value: float) -> float:
    numeric_value = float(value)
    if numeric_value == float("inf"):
        return numeric_value
    if not isfinite(numeric_value):
        raise ValueError("remaining_distance must be finite or positive infinity.")
    return max(numeric_value, 0.0)
