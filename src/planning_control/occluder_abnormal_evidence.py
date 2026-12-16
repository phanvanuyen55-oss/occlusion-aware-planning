"""Convert dynamic occluder braking into hidden-risk abnormal evidence.

The produced mapping is consumed by the Chapter 3 abnormal-evidence model.
It is deliberately not an explicit VRU observation and should not be routed to
explicit-risk fields or hard-stop logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, isfinite, sin
from typing import Any, Iterable

from shapely.geometry import Point
from shapely.ops import unary_union

from planning_control.dynamic_occluder_actor import DynamicOccluderState


DEFAULT_OCCLUDER_PARTICIPANT_ID = "dynamic_occluder"


@dataclass(frozen=True)
class OccluderAbnormalEvidenceConfig:
    brake_accel_threshold: float = -2.5
    sigmoid_gain: float = 2.0
    evidence_gain: float = 0.6
    decay_tau: float = 2.0
    min_evidence: float = 0.0
    max_evidence: float = 0.8
    brake_strength_min_abs: float = 1.0
    brake_strength_full_abs: float = 3.0
    corridor_decay_scale: float = 8.0
    boundary_decay_scale: float = 5.0
    spatial_evidence_max: float = 0.55
    braking_flag_deceleration: float = 2.0

    def __post_init__(self) -> None:
        for field_name in (
            "brake_accel_threshold",
            "sigmoid_gain",
            "evidence_gain",
            "decay_tau",
            "min_evidence",
            "max_evidence",
            "brake_strength_min_abs",
            "brake_strength_full_abs",
            "corridor_decay_scale",
            "boundary_decay_scale",
            "spatial_evidence_max",
            "braking_flag_deceleration",
        ):
            _finite_float(getattr(self, field_name), field_name)
        if self.brake_accel_threshold >= 0.0:
            raise ValueError("brake_accel_threshold must be negative.")
        if self.sigmoid_gain <= 0.0:
            raise ValueError("sigmoid_gain must be positive.")
        if self.evidence_gain < 0.0:
            raise ValueError("evidence_gain must be non-negative.")
        if self.decay_tau <= 0.0:
            raise ValueError("decay_tau must be positive.")
        if self.min_evidence < 0.0:
            raise ValueError("min_evidence must be non-negative.")
        if self.max_evidence < self.min_evidence:
            raise ValueError("max_evidence must be greater than or equal to min_evidence.")
        if self.brake_strength_min_abs < 0.0:
            raise ValueError("brake_strength_min_abs must be non-negative.")
        if self.brake_strength_full_abs <= self.brake_strength_min_abs:
            raise ValueError(
                "brake_strength_full_abs must be greater than brake_strength_min_abs."
            )
        if self.corridor_decay_scale <= 0.0:
            raise ValueError("corridor_decay_scale must be positive.")
        if self.boundary_decay_scale <= 0.0:
            raise ValueError("boundary_decay_scale must be positive.")
        if self.spatial_evidence_max < self.min_evidence:
            raise ValueError(
                "spatial_evidence_max must be greater than or equal to min_evidence."
            )
        if self.braking_flag_deceleration < 0.0:
            raise ValueError("braking_flag_deceleration must be non-negative.")


def compute_occluder_brake_evidence(
    acceleration: float,
    config: OccluderAbnormalEvidenceConfig | None = None,
) -> float:
    """Map occluder longitudinal braking to support-only hidden-risk evidence."""
    resolved_config = config or OccluderAbnormalEvidenceConfig()
    accel = _finite_float(acceleration, "acceleration")
    if accel >= resolved_config.brake_accel_threshold:
        return float(resolved_config.min_evidence)

    brake_strength = max(
        0.0,
        abs(accel) - abs(resolved_config.brake_accel_threshold),
    )
    raw = 1.0 / (1.0 + exp(-resolved_config.sigmoid_gain * brake_strength))
    evidence = resolved_config.evidence_gain * raw
    return _clip(
        evidence,
        lower=resolved_config.min_evidence,
        upper=resolved_config.max_evidence,
    )


def compute_occluder_abnormal_braking_evidence(
    *,
    occluder_acceleration: float,
    occluder_is_braking: bool,
    visible_vru_exists: bool,
    has_potential_conflict: bool,
    occluder_distance_to_collision_corridor: float,
    occluder_distance_to_blind_zone_boundary: float,
    config: OccluderAbnormalEvidenceConfig | None = None,
) -> float:
    """Compute spatially gated abnormal braking evidence for a dynamic occluder.

    This is support evidence for hidden VRU belief only. It is intentionally
    disabled once the VRU is explicitly visible, and it requires a plausible
    hidden conflict region so ordinary occlusion alone does not become high risk.
    """
    resolved_config = config or OccluderAbnormalEvidenceConfig()
    acceleration = _finite_float(occluder_acceleration, "occluder_acceleration")
    corridor_distance = _non_negative_or_inf(
        occluder_distance_to_collision_corridor,
        "occluder_distance_to_collision_corridor",
    )
    boundary_distance = _non_negative_or_inf(
        occluder_distance_to_blind_zone_boundary,
        "occluder_distance_to_blind_zone_boundary",
    )

    if bool(visible_vru_exists) or not bool(has_potential_conflict):
        return float(resolved_config.min_evidence)
    actual_decelerating = acceleration < -resolved_config.brake_strength_min_abs
    if not actual_decelerating:
        return float(resolved_config.min_evidence)

    # ``occluder_is_braking`` is accepted for compatibility but the evidence
    # strength is intentionally based on the physical acceleration sign.
    _ = bool(occluder_is_braking)
    abs_deceleration = abs(acceleration)
    brake_strength = _clip(
        (
            abs_deceleration
            - resolved_config.brake_strength_min_abs
        )
        / (
            resolved_config.brake_strength_full_abs
            - resolved_config.brake_strength_min_abs
        ),
        lower=0.0,
        upper=1.0,
    )
    if brake_strength <= 0.0:
        return float(resolved_config.min_evidence)

    corridor_weight = _exp_decay_or_zero(
        corridor_distance,
        resolved_config.corridor_decay_scale,
    )
    boundary_weight = _exp_decay_or_zero(
        boundary_distance,
        resolved_config.boundary_decay_scale,
    )
    spatial_weight = max(corridor_weight, boundary_weight)
    evidence = resolved_config.evidence_gain * brake_strength * spatial_weight
    return _clip(
        evidence,
        lower=resolved_config.min_evidence,
        upper=min(resolved_config.max_evidence, resolved_config.spatial_evidence_max),
    )


class DecayedAbnormalEvidenceFilter:
    """Keep brake evidence after a short abnormal maneuver, then decay it."""

    def __init__(self, config: OccluderAbnormalEvidenceConfig | None = None):
        self.config = config or OccluderAbnormalEvidenceConfig()
        self.value = 0.0

    def reset(self) -> None:
        self.value = 0.0

    def update(self, raw_evidence: float, dt: float) -> float:
        raw = _clip(
            _finite_float(raw_evidence, "raw_evidence"),
            lower=self.config.min_evidence,
            upper=self.config.max_evidence,
        )
        delta_t = _finite_float(dt, "dt")
        if delta_t <= 0.0:
            raise ValueError("dt must be positive.")

        if raw >= self.value:
            self.value = raw
        else:
            decay = exp(-delta_t / self.config.decay_tau)
            self.value = raw + (self.value - raw) * decay
        self.value = _clip(
            self.value,
            lower=self.config.min_evidence,
            upper=self.config.max_evidence,
        )
        return self.value


def dynamic_occluder_state_to_participant_context(
    state: DynamicOccluderState,
    *,
    collision_corridors: Iterable[Any] = (),
    blind_region: Any | None = None,
    participant_id: str = DEFAULT_OCCLUDER_PARTICIPANT_ID,
    direction_consistency: float = 1.0,
) -> dict[str, Any]:
    """Build an abnormal-evidence participant for a dynamic occluding vehicle."""
    if not isinstance(state, DynamicOccluderState):
        raise ValueError("state must be a DynamicOccluderState.")
    if not isinstance(participant_id, str) or not participant_id:
        raise ValueError("participant_id must be a non-empty string.")
    direction_weight = _finite_non_negative(direction_consistency, "direction_consistency")
    point = Point(float(state.x), float(state.y))
    distance_source = state.polygon if state.polygon is not None else point
    distance_to_corridor = _distance_to_geometry(
        distance_source,
        _union_nonempty(collision_corridors),
    )
    distance_to_boundary = _distance_to_geometry(
        distance_source,
        getattr(blind_region, "boundary", None)
        if blind_region is not None and not getattr(blind_region, "is_empty", True)
        else None,
    )
    vx = state.speed * cos(state.heading)
    vy = state.speed * sin(state.heading)
    return {
        "id": participant_id,
        "track_id": participant_id,
        "participant_id": participant_id,
        "type": "occluder",
        "source": "dynamic_occluder",
        "is_explicit_vru": False,
        "x": float(state.x),
        "y": float(state.y),
        "geometry": state.polygon,
        "vx": float(vx),
        "vy": float(vy),
        "speed": float(state.speed),
        "heading": float(state.heading),
        "a": float(state.acceleration),
        "a_long": float(state.acceleration),
        "a_lat": 0.0,
        "occluder_brake_evidence": compute_occluder_brake_evidence(
            state.acceleration
        ),
        "distance_to_collision_corridor": distance_to_corridor,
        "distance_to_blind_zone_boundary": distance_to_boundary,
        "direction_consistency": min(max(direction_weight, 0.0), 1.0),
        "is_braking": bool(state.is_braking),
    }


def is_dynamic_occluder_participant(participant: Any) -> bool:
    """Return whether a participant mapping came from the dynamic occluder."""
    if participant is None:
        return False
    if isinstance(participant, dict):
        return participant.get("source") == "dynamic_occluder"
    return getattr(participant, "source", None) == "dynamic_occluder"


def _union_nonempty(geometries: Iterable[Any]) -> Any | None:
    valid_geometries = [
        geometry
        for geometry in geometries
        if geometry is not None and not getattr(geometry, "is_empty", True)
    ]
    if not valid_geometries:
        return None
    return unary_union(valid_geometries)


def _distance_to_geometry(source_geometry: Any, geometry: Any | None) -> float:
    if geometry is None or getattr(geometry, "is_empty", True):
        return float("inf")
    distance = float(source_geometry.distance(geometry))
    return distance if isfinite(distance) and distance >= 0.0 else float("inf")


def _finite_non_negative(value: Any, field_name: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not isfinite(numeric_value) or numeric_value < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative.")
    return numeric_value


def _finite_float(value: Any, field_name: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not isfinite(numeric_value):
        raise ValueError(f"{field_name} must be a finite number.")
    return numeric_value


def _non_negative_or_inf(value: Any, field_name: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number or infinity.") from exc
    if numeric_value == float("inf"):
        return float("inf")
    if not isfinite(numeric_value) or numeric_value < 0.0:
        raise ValueError(f"{field_name} must be non-negative or infinity.")
    return numeric_value


def _exp_decay_or_zero(distance: float, scale: float) -> float:
    if not isfinite(distance):
        return 0.0
    return exp(-max(distance, 0.0) / scale)


def _clip(value: float, *, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))
