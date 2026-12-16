"""Unified Chapter 3 inference engine for hidden VRU risk fields.

The engine composes the Chapter 3 modules:

1. geometric prior from risk-relevant blind-zone geometry,
2. deterministic occlusion risk field,
3. abnormal avoidance evidence and likelihood ratio,
4. temporal Bayesian belief update with half-life decay,
5. belief-driven implicit VRU risk field.

The implementation intentionally stays lightweight: no CARLA, ROS, SUMO,
reinforcement learning, deep learning, or geometry-library dependency is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import inf, isfinite
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from belief.abnormal_evidence import AbnormalAvoidanceEvidenceModel, AbnormalEvidenceConfig
from belief.belief_updater import TemporalBeliefConfig, TemporalBeliefUpdater
from belief.geometric_prior import GeometricPriorConfig, GeometricPriorEstimator
from risk_field.implicit_vru_risk_field import ImplicitVRURiskField, ImplicitVRURiskFieldConfig
from risk_field.occlusion_risk_field import (
    DeterministicOcclusionRiskField,
    OcclusionRiskFieldConfig,
)


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ParticipantEvidenceContext:
    """Spatial context for one explicit traffic participant's abnormal evidence."""

    distance_to_collision_corridor: float = inf
    distance_to_blind_zone_boundary: float = inf
    direction_consistency: float = 0.0


@dataclass(frozen=True)
class InferenceGridData:
    """Grid inputs for Chapter 3.2 and Chapter 3.5 risk-field construction."""

    X: Any
    Y: Any
    risk_blind_zone_mask: Any
    distance_to_vru_path: Any
    distance_to_collision_corridor: Any
    delta_t_arrival: Any
    risk_blind_zone_area: float | None = None
    reachable_conflict_area: float | None = None
    reachable_conflict_mask: Any | None = None
    cell_area: float = 1.0
    participant_evidence_contexts: Sequence[ParticipantEvidenceContext] | None = None


@dataclass(frozen=True)
class InferenceEngineConfig:
    """Configuration bundle for the unified Chapter 3 inference engine."""

    geometric_prior: GeometricPriorConfig = field(default_factory=GeometricPriorConfig)
    occlusion_risk_field: OcclusionRiskFieldConfig = field(default_factory=OcclusionRiskFieldConfig)
    abnormal_evidence: AbnormalEvidenceConfig = field(default_factory=AbnormalEvidenceConfig)
    temporal_belief: TemporalBeliefConfig = field(default_factory=TemporalBeliefConfig)
    implicit_risk_field: ImplicitVRURiskFieldConfig = field(default_factory=ImplicitVRURiskFieldConfig)
    high_risk_threshold: float = 0.75

    def __post_init__(self) -> None:
        if not 0.0 <= self.high_risk_threshold <= 1.0:
            raise ValueError("high_risk_threshold must be in [0, 1].")


@dataclass(frozen=True)
class InferenceResult:
    """Experiment-recordable output of the unified Chapter 3 inference step."""

    geometric_occlusion_ratio: float
    geometric_prior: float
    evidence_strength: float
    individual_evidence_strengths: tuple[float, ...]
    likelihood_ratio: float
    temporal_belief: float
    U_occ: FloatArray
    U_implicit: FloatArray
    is_high_risk: bool
    risk_blind_zone_area: float
    reachable_conflict_area: float
    has_effective_conflict: bool
    J_risk: float | None = None
    risk_trace: tuple[float, ...] = ()

    @property
    def R_det(self) -> FloatArray:
        """Alias for the deterministic occlusion risk field ``U_occ``."""
        return self.U_occ

    @property
    def R_imp(self) -> FloatArray:
        """Alias for the implicit VRU risk field ``U_implicit``."""
        return self.U_implicit


class InferenceEngine:
    """Unified entry point for Chapter 3 hidden VRU risk inference."""

    def __init__(self, config: InferenceEngineConfig | None = None) -> None:
        self.config = config or InferenceEngineConfig()
        self.geometric_prior_estimator = GeometricPriorEstimator(self.config.geometric_prior)
        self.occlusion_risk_field = DeterministicOcclusionRiskField(
            self.config.occlusion_risk_field
        )
        self.abnormal_evidence_model = AbnormalAvoidanceEvidenceModel(
            self.config.abnormal_evidence
        )
        self.temporal_belief_updater = TemporalBeliefUpdater(self.config.temporal_belief)
        self.implicit_risk_field = ImplicitVRURiskField(self.config.implicit_risk_field)

    def reset(self, belief: float | None = None) -> None:
        """Reset temporal belief state."""
        self.temporal_belief_updater.reset(belief)

    def step(
        self,
        ego_state: Any | None = None,
        observed_participants: Any | None = None,
        previous_observed_participants: Any | None = None,
        topology: Any | None = None,
        grid_data: InferenceGridData | Mapping[str, Any] | None = None,
        dt: float = 0.1,
        candidate_trajectory: Sequence[tuple[float, float]] | None = None,
        x_vec: Any | None = None,
        y_vec: Any | None = None,
        *,
        target_vehicle_state: Any | None = None,
        previous_target_vehicle_state: Any | None = None,
    ) -> InferenceResult:
        """Run one full Chapter 3 inference step.

        ``target_vehicle_state`` and ``previous_target_vehicle_state`` are kept
        for backward compatibility with older single-target call sites. When
        ``observed_participants`` is not provided, the target vehicle is treated
        as the sole explicit participant and simplified evidence is computed.
        """
        del ego_state  # Reserved for later planner/relative-state extensions.
        normalized_grid: InferenceGridData = self._normalize_grid_data(grid_data)
        participants: list[Any] = self._normalize_participants(
            observed_participants,
            fallback_participant=target_vehicle_state,
        )
        previous_participants: Any = (
            previous_observed_participants
            if previous_observed_participants is not None
            else previous_target_vehicle_state
        )

        risk_area: float = self.geometric_prior_estimator.compute_risk_relevant_blind_zone_area(
            self._resolve_risk_blind_zone_area(normalized_grid, topology)
        )
        reachable_area: float = self._resolve_reachable_conflict_area(
            normalized_grid,
            topology,
            risk_area,
        )
        rho_occ: float = self.geometric_prior_estimator.compute_geometric_occlusion_ratio(
            risk_blind_zone_area=risk_area,
            reachable_conflict_area=reachable_area,
        )
        p_geo: float = self.geometric_prior_estimator.compute_prior(rho_occ)

        u_occ: FloatArray = self.occlusion_risk_field.compute(
            normalized_grid.X,
            normalized_grid.Y,
            normalized_grid.risk_blind_zone_mask,
            normalized_grid.distance_to_vru_path,
            normalized_grid.distance_to_collision_corridor,
            normalized_grid.delta_t_arrival,
        )

        individual_evidences: tuple[float, ...] = tuple(
            self._compute_participant_evidence(
                participant,
                self._resolve_previous_participant(participant, previous_participants, index),
                normalized_grid,
                topology,
                index,
            )
            for index, participant in enumerate(participants)
        )
        evidence_strength: float = self.abnormal_evidence_model.fuse_evidence(
            individual_evidences
        )
        likelihood_ratio: float = self.abnormal_evidence_model.compute_likelihood_ratio(
            evidence_strength
        )
        has_effective_conflict: bool = self._resolve_has_effective_conflict(
            topology,
            reachable_area,
        )
        temporal_belief: float = self.temporal_belief_updater.update(
            geometric_prior=p_geo,
            likelihood_ratio=likelihood_ratio,
            has_effective_conflict=has_effective_conflict,
            dt=dt,
        )

        u_implicit: FloatArray = self.implicit_risk_field.compute(
            u_occ,
            temporal_belief,
        )
        j_risk, risk_trace = self._compute_optional_trajectory_risk(
            candidate_trajectory,
            u_implicit,
            x_vec,
            y_vec,
        )
        is_high_risk: bool = temporal_belief >= self.config.high_risk_threshold

        return InferenceResult(
            geometric_occlusion_ratio=rho_occ,
            geometric_prior=p_geo,
            evidence_strength=evidence_strength,
            individual_evidence_strengths=individual_evidences,
            likelihood_ratio=likelihood_ratio,
            temporal_belief=temporal_belief,
            U_occ=u_occ,
            U_implicit=u_implicit,
            is_high_risk=is_high_risk,
            risk_blind_zone_area=risk_area,
            reachable_conflict_area=reachable_area,
            has_effective_conflict=has_effective_conflict,
            J_risk=j_risk,
            risk_trace=risk_trace,
        )

    def _compute_participant_evidence(
        self,
        participant: Any,
        previous_participant: Any | None,
        grid_data: InferenceGridData,
        topology: Any | None,
        index: int,
    ) -> float:
        context: ParticipantEvidenceContext = self._resolve_participant_context(
            participant,
            grid_data,
            topology,
            index,
        )
        return self.abnormal_evidence_model.compute_individual_evidence(
            participant,
            previous_participant,
            distance_to_collision_corridor=context.distance_to_collision_corridor,
            distance_to_blind_zone_boundary=context.distance_to_blind_zone_boundary,
            direction_consistency=context.direction_consistency,
        )

    @staticmethod
    def _normalize_grid_data(grid_data: InferenceGridData | Mapping[str, Any] | None) -> InferenceGridData:
        if isinstance(grid_data, InferenceGridData):
            return grid_data
        if grid_data is None:
            raise ValueError("grid_data is required for unified Chapter 3 inference.")
        if not isinstance(grid_data, Mapping):
            return InferenceGridData(
                X=InferenceEngine._get_value(grid_data, "X"),
                Y=InferenceEngine._get_value(grid_data, "Y"),
                risk_blind_zone_mask=InferenceEngine._get_value(
                    grid_data,
                    "risk_blind_zone_mask",
                ),
                distance_to_vru_path=InferenceEngine._get_value(
                    grid_data,
                    "distance_to_vru_path",
                ),
                distance_to_collision_corridor=InferenceEngine._get_value(
                    grid_data,
                    "distance_to_collision_corridor",
                ),
                delta_t_arrival=InferenceEngine._get_value(grid_data, "delta_t_arrival"),
                risk_blind_zone_area=InferenceEngine._get_optional_float(
                    grid_data,
                    "risk_blind_zone_area",
                ),
                reachable_conflict_area=InferenceEngine._get_optional_float(
                    grid_data,
                    "reachable_conflict_area",
                ),
                reachable_conflict_mask=InferenceEngine._get_value(
                    grid_data,
                    "reachable_conflict_mask",
                    None,
                ),
                cell_area=InferenceEngine._get_float(grid_data, "cell_area", 1.0),
                participant_evidence_contexts=InferenceEngine._get_value(
                    grid_data,
                    "participant_evidence_contexts",
                    None,
                ),
            )

        return InferenceGridData(
            X=grid_data["X"],
            Y=grid_data["Y"],
            risk_blind_zone_mask=grid_data["risk_blind_zone_mask"],
            distance_to_vru_path=grid_data["distance_to_vru_path"],
            distance_to_collision_corridor=grid_data["distance_to_collision_corridor"],
            delta_t_arrival=grid_data["delta_t_arrival"],
            risk_blind_zone_area=InferenceEngine._to_optional_float(
                grid_data.get("risk_blind_zone_area")
            ),
            reachable_conflict_area=InferenceEngine._to_optional_float(
                grid_data.get("reachable_conflict_area")
            ),
            reachable_conflict_mask=grid_data.get("reachable_conflict_mask"),
            cell_area=InferenceEngine._to_float(grid_data.get("cell_area"), 1.0),
            participant_evidence_contexts=grid_data.get("participant_evidence_contexts"),
        )

    @staticmethod
    def _normalize_participants(
        observed_participants: Any | None,
        *,
        fallback_participant: Any | None,
    ) -> list[Any]:
        participants: Any | None = observed_participants
        if participants is None and fallback_participant is not None:
            participants = fallback_participant
        if participants is None:
            return []
        if isinstance(participants, (list, tuple)):
            return list(participants)
        return [participants]

    @staticmethod
    def _resolve_previous_participant(
        participant: Any,
        previous_participants: Any | None,
        index: int,
    ) -> Any | None:
        if previous_participants is None:
            return None
        if isinstance(previous_participants, (list, tuple)):
            if index < len(previous_participants):
                return previous_participants[index]
            return None
        if isinstance(previous_participants, Mapping):
            participant_id = InferenceEngine._get_value(participant, "id", None)
            if participant_id is None:
                participant_id = InferenceEngine._get_value(participant, "track_id", None)
            if participant_id in previous_participants:
                return previous_participants[participant_id]
            if InferenceEngine._looks_like_participant_state(previous_participants):
                return previous_participants
            return None
        if index == 0:
            return previous_participants
        return None

    @staticmethod
    def _resolve_risk_blind_zone_area(
        grid_data: InferenceGridData,
        topology: Any | None,
    ) -> float:
        if grid_data.risk_blind_zone_area is not None:
            return grid_data.risk_blind_zone_area

        topology_area: float | None = InferenceEngine._first_optional_float(
            topology,
            ("risk_blind_zone_area", "occluded_reachable_conflict_area"),
        )
        if topology_area is not None:
            return topology_area

        mask = np.asarray(grid_data.risk_blind_zone_mask, dtype=bool)
        return float(np.count_nonzero(mask)) * InferenceEngine._positive_cell_area(
            grid_data.cell_area
        )

    @staticmethod
    def _resolve_reachable_conflict_area(
        grid_data: InferenceGridData,
        topology: Any | None,
        risk_area: float,
    ) -> float:
        if grid_data.reachable_conflict_area is not None:
            return grid_data.reachable_conflict_area

        topology_area: float | None = InferenceEngine._first_optional_float(
            topology,
            ("reachable_conflict_area", "effective_reachable_conflict_area"),
        )
        if topology_area is not None:
            return topology_area

        if grid_data.reachable_conflict_mask is not None:
            mask = np.asarray(grid_data.reachable_conflict_mask, dtype=bool)
            return float(np.count_nonzero(mask)) * InferenceEngine._positive_cell_area(
                grid_data.cell_area
            )

        return risk_area

    @staticmethod
    def _resolve_has_effective_conflict(
        topology: Any | None,
        reachable_area: float,
    ) -> bool:
        explicit_value = InferenceEngine._get_value(topology, "has_effective_conflict", None)
        if explicit_value is None:
            explicit_value = InferenceEngine._get_value(topology, "has_potential_conflict", None)
        if explicit_value is not None:
            return bool(explicit_value)
        return reachable_area > 0.0

    @staticmethod
    def _resolve_participant_context(
        participant: Any,
        grid_data: InferenceGridData,
        topology: Any | None,
        index: int,
    ) -> ParticipantEvidenceContext:
        if grid_data.participant_evidence_contexts is not None:
            contexts = list(grid_data.participant_evidence_contexts)
            if index < len(contexts):
                context = contexts[index]
                if isinstance(context, ParticipantEvidenceContext):
                    return context
                return ParticipantEvidenceContext(
                    distance_to_collision_corridor=InferenceEngine._get_float(
                        context,
                        "distance_to_collision_corridor",
                        inf,
                    ),
                    distance_to_blind_zone_boundary=InferenceEngine._get_float(
                        context,
                        "distance_to_blind_zone_boundary",
                        inf,
                    ),
                    direction_consistency=InferenceEngine._get_float(
                        context,
                        "direction_consistency",
                        0.0,
                    ),
                )

        return ParticipantEvidenceContext(
            distance_to_collision_corridor=InferenceEngine._get_first_float(
                participant,
                topology,
                index,
                ("distance_to_collision_corridor", "d_corridor"),
                inf,
            ),
            distance_to_blind_zone_boundary=InferenceEngine._get_first_float(
                participant,
                topology,
                index,
                ("distance_to_blind_zone_boundary", "d_boundary"),
                inf,
            ),
            direction_consistency=InferenceEngine._get_first_float(
                participant,
                topology,
                index,
                ("direction_consistency", "gamma"),
                0.0,
            ),
        )

    def _compute_optional_trajectory_risk(
        self,
        candidate_trajectory: Sequence[tuple[float, float]] | None,
        u_implicit: FloatArray,
        x_vec: Any | None,
        y_vec: Any | None,
    ) -> tuple[float | None, tuple[float, ...]]:
        """Compute optional trajectory risk only when all inputs are provided."""
        if candidate_trajectory is None or x_vec is None or y_vec is None:
            return None, ()

        j_risk, risk_trace = self.implicit_risk_field.aggregate_along_trajectory(
            candidate_trajectory,
            u_implicit,
            x_vec,
            y_vec,
        )
        return j_risk, tuple(risk_trace)

    @staticmethod
    def _get_first_float(
        participant: Any,
        topology: Any | None,
        index: int,
        names: tuple[str, ...],
        default: float,
    ) -> float:
        for name in names:
            participant_value = InferenceEngine._get_optional_float(participant, name)
            if participant_value is not None:
                return participant_value

        for name in names:
            topology_value = InferenceEngine._get_indexed_optional_float(
                topology,
                name,
                index,
            )
            if topology_value is not None:
                return topology_value

        return default

    @staticmethod
    def _get_indexed_optional_float(source: Any, name: str, index: int) -> float | None:
        value = InferenceEngine._get_value(source, name, None)
        if value is None:
            return None
        if isinstance(value, (list, tuple, np.ndarray)):
            if index >= len(value):
                return None
            value = value[index]
        return InferenceEngine._to_optional_float(value)

    @staticmethod
    def _first_optional_float(source: Any, names: tuple[str, ...]) -> float | None:
        for name in names:
            value = InferenceEngine._get_optional_float(source, name)
            if value is not None:
                return value
        return None

    @staticmethod
    def _get_optional_float(source: Any, name: str) -> float | None:
        return InferenceEngine._to_optional_float(
            InferenceEngine._get_value(source, name, None)
        )

    @staticmethod
    def _get_float(source: Any, name: str, default: float) -> float:
        return InferenceEngine._to_float(
            InferenceEngine._get_value(source, name, default),
            default,
        )

    @staticmethod
    def _get_value(source: Any, name: str, default: Any = None) -> Any:
        if source is None:
            return default
        if isinstance(source, Mapping):
            return source.get(name, default)
        return getattr(source, name, default)

    @staticmethod
    def _to_optional_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return None
        if not isfinite(numeric_value):
            return None
        return numeric_value

    @staticmethod
    def _to_float(value: Any, default: float) -> float:
        numeric_value = InferenceEngine._to_optional_float(value)
        if numeric_value is None:
            return default
        return numeric_value

    @staticmethod
    def _positive_cell_area(value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return 1.0
        if not isfinite(numeric_value) or numeric_value <= 0.0:
            return 1.0
        return numeric_value

    @staticmethod
    def _looks_like_participant_state(value: Mapping[str, Any]) -> bool:
        return any(key in value for key in ("a", "a_long", "a_lat", "ax", "ay"))
