"""Compress pathwise scenario risk into the existing Chapter 4 planner inputs."""

from __future__ import annotations

from math import isfinite
from typing import Any

from planning_control.risk_margin import clip_belief

try:
    from common_types_v1 import BlindZoneTopology, SimulationFrameData
except ImportError:  # pragma: no cover - package-style repository layout.
    from four.common_types_v1 import BlindZoneTopology, SimulationFrameData


def build_topology_and_frame_data(
    snapshot: Any,
    ego_state: Any,
    pathwise_output: Any,
    pathwise_constraints: dict[int, dict],
    target_vehicle_state: Any | None = None,
    belief_activation_threshold: float = 1e-6,
) -> tuple[BlindZoneTopology, SimulationFrameData]:
    """Build the global Chapter 4 view while keeping pathwise logs upstream."""
    if not isfinite(belief_activation_threshold) or belief_activation_threshold < 0.0:
        raise ValueError("belief_activation_threshold must be finite and non-negative.")

    path_beliefs = pathwise_output.path_beliefs
    p_hidden = clip_belief(max(path_beliefs.values(), default=0.0))
    active_constraints = {
        path_id: values
        for path_id, values in pathwise_constraints.items()
        if bool(values.get("is_active", False))
    }
    worst_path = _select_worst_path(path_beliefs, pathwise_constraints, active_constraints)
    p_occ_worst = _resolve_worst_point(snapshot, worst_path)
    d_los = _resolve_d_los(active_constraints)
    has_potential_conflict = bool(
        clip_belief(getattr(pathwise_output, "max_belief", 0.0))
        > belief_activation_threshold
        and active_constraints
    )

    topology = BlindZoneTopology(
        p_occ_worst=p_occ_worst,
        has_potential_conflict=has_potential_conflict,
        d_los=d_los,
    )
    frame_data = SimulationFrameData(
        ego_state=ego_state,
        target_vehicle_state=target_vehicle_state,
        p_hidden=float(p_hidden),
        hidden_abnormal_evidence=_resolve_hidden_abnormal_evidence(pathwise_output),
        explicit_obs=[],
    )
    return topology, frame_data


def _resolve_hidden_abnormal_evidence(pathwise_output: Any) -> float:
    for field_name in (
        "combined_evidence",
        "external_abnormal_evidence",
        "abnormal_evidence",
    ):
        try:
            value = float(getattr(pathwise_output, field_name))
        except (AttributeError, TypeError, ValueError):
            continue
        if isfinite(value):
            return min(max(value, 0.0), 1.0)
    return 0.0


def _select_worst_path(
    path_beliefs: dict[int, float],
    pathwise_constraints: dict[int, dict],
    active_constraints: dict[int, dict],
) -> int | None:
    finite_active_margins = {
        path_id: float(values["h_brake"])
        for path_id, values in active_constraints.items()
        if "h_brake" in values and isfinite(float(values["h_brake"]))
    }
    if finite_active_margins:
        return min(finite_active_margins, key=finite_active_margins.get)
    if active_constraints:
        return min(
            active_constraints,
            key=lambda path_id: float(active_constraints[path_id].get("h_brake", float("inf"))),
        )

    belief_candidates = {
        path_id: clip_belief(values.get("B_eff", path_beliefs.get(path_id, 0.0)))
        for path_id, values in pathwise_constraints.items()
    }
    if not belief_candidates:
        belief_candidates = {
            path_id: clip_belief(belief) for path_id, belief in path_beliefs.items()
        }
    if belief_candidates:
        return max(belief_candidates, key=belief_candidates.get)
    return None


def _resolve_worst_point(snapshot: Any, worst_path: int | None) -> tuple[float, float]:
    if worst_path is None:
        return 0.0, 0.0

    if 0 <= worst_path < len(snapshot.risk_support_domains):
        risk_domain = snapshot.risk_support_domains[worst_path]
        if not risk_domain.is_empty:
            point = risk_domain.representative_point()
            return float(point.x), float(point.y)

    if 0 <= worst_path < len(snapshot.vru_path_set):
        vru_path = snapshot.vru_path_set[worst_path]
        point = vru_path.line.interpolate(0.5, normalized=True)
        return float(point.x), float(point.y)

    return 0.0, 0.0


def _resolve_d_los(active_constraints: dict[int, dict]) -> float:
    d_los_candidates = []
    for values in active_constraints.values():
        remaining_distance = float(values["remaining_distance"])
        d_safe = float(values["d_safe"])
        candidate = remaining_distance - d_safe
        if isfinite(candidate):
            d_los_candidates.append(candidate)
    return float(min(d_los_candidates, default=50.0))
