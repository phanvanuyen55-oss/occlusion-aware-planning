"""Joint planning and control integration modules."""

from .geometry_adapter import (
    compute_conflict_s_ranges,
    compute_remaining_distance_to_conflict,
    interpolate_path_at_s,
    project_xy_to_path_s_l,
)
from .recoverability import (
    RecoverabilityConfig,
    build_pathwise_recoverability_constraints,
    compute_brake_margin,
    compute_safe_speed_upper_bound,
)
from .risk_margin import RiskMarginConfig, compute_dynamic_safety_margin
from .vehicle_model import step_global_vehicle_state

__all__ = [
    "RecoverabilityConfig",
    "RiskMarginConfig",
    "build_pathwise_recoverability_constraints",
    "compute_brake_margin",
    "compute_conflict_s_ranges",
    "compute_dynamic_safety_margin",
    "compute_remaining_distance_to_conflict",
    "compute_safe_speed_upper_bound",
    "interpolate_path_at_s",
    "project_xy_to_path_s_l",
    "step_global_vehicle_state",
]
