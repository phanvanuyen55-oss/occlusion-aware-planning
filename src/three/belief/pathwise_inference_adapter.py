"""Run the Chapter 3 inference engine independently for each active VRU path."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, isfinite, log
from typing import Any

from shapely.geometry import Point

from adapters.scenario_to_inference_grid import (
    build_path_grid_data,
    estimate_delta_t_arrival,
)
try:
    from belief.inference_engine import (
        InferenceEngine,
        InferenceEngineConfig,
        InferenceResult,
    )
except ImportError:  # pragma: no cover - compatibility for flat layouts.
    from inference_engine import (
        InferenceEngine,
        InferenceEngineConfig,
        InferenceResult,
    )


@dataclass(frozen=True)
class PathwiseBeliefOutput:
    """Path-level hidden-VRU beliefs and their full inference diagnostics."""

    time: float
    path_beliefs: dict[int, float]
    path_results: dict[int, InferenceResult]
    active_path_indices: tuple[int, ...]
    max_belief: float
    geometric_prior_raw_max: float = 0.0
    geometric_prior_max: float = 0.0
    abnormal_evidence: float = 0.0
    external_abnormal_evidence: float = 0.0
    combined_evidence: float = 0.0

    @property
    def B_eff(self) -> dict[int, float]:
        """Expose path beliefs with the effective-belief notation used downstream."""
        return self.path_beliefs


class PathwiseInferenceAdapter:
    """Keep one stateful ``InferenceEngine`` instance per active path."""

    def __init__(
        self,
        config: InferenceEngineConfig | None = None,
        grid_resolution: float = 0.5,
        *,
        belief_prior_scale: float = 0.45,
        belief_prior_bias: float = 0.0,
        belief_temperature: float = 1.0,
        enable_prior_desaturation: bool = False,
    ) -> None:
        resolution = float(grid_resolution)
        if not isfinite(resolution) or resolution <= 0.0:
            raise ValueError("grid_resolution must be a finite positive number.")
        prior_scale = _finite_number(belief_prior_scale, "belief_prior_scale")
        prior_bias = _finite_number(belief_prior_bias, "belief_prior_bias")
        prior_temperature = _finite_number(belief_temperature, "belief_temperature")
        if prior_scale < 0.0:
            raise ValueError("belief_prior_scale must be non-negative.")
        if prior_temperature <= 0.0:
            raise ValueError("belief_temperature must be positive.")
        if not isinstance(enable_prior_desaturation, bool):
            raise ValueError("enable_prior_desaturation must be a bool.")

        self.config = config
        self.grid_resolution = resolution
        self.belief_prior_scale = prior_scale
        self.belief_prior_bias = prior_bias
        self.belief_temperature = prior_temperature
        self.enable_prior_desaturation = enable_prior_desaturation
        self.engines: dict[int, InferenceEngine] = {}
        self._grid_cache: dict[tuple[int, int], tuple[Any, Any, Any]] = {}

    def reset(self) -> None:
        """Reset each path's temporal belief without merging engine state."""
        for engine in self.engines.values():
            engine.reset()
        self._grid_cache.clear()

    def clear_grid_cache(self) -> None:
        """Discard cached static-snapshot grid geometry."""
        self._grid_cache.clear()

    def step(
        self,
        snapshot: Any,
        ego_state: Any,
        observed_participants: Any | None = None,
        previous_observed_participants: Any | None = None,
        external_abnormal_evidence: float = 0.0,
        dt: float = 0.1,
        time: float = 0.0,
    ) -> PathwiseBeliefOutput:
        """Run independent hidden-VRU inference for all active scenario paths."""
        external_evidence = _clip_external_evidence(external_abnormal_evidence)
        active_path_indices = tuple(snapshot.active_path_indices)
        path_beliefs: dict[int, float] = {}
        path_results: dict[int, InferenceResult] = {}
        raw_geometric_priors: list[float] = []
        geometric_priors: list[float] = []
        original_evidences: list[float] = []
        combined_evidences: list[float] = []

        for path_id in active_path_indices:
            engine = self.engines.get(path_id)
            if engine is None:
                engine = InferenceEngine(self.config)
                self.engines[path_id] = engine

            # This cache is valid only for a static snapshot. Dynamic occlusion
            # or risk-support updates must call clear_grid_cache() or provide a
            # new snapshot object.
            cache_key = (id(snapshot), path_id)
            grid_bundle = self._grid_cache.get(cache_key)
            if grid_bundle is None:
                grid_bundle = build_path_grid_data(
                    snapshot,
                    path_id,
                    ego_state,
                    grid_resolution=self.grid_resolution,
                )
                self._grid_cache[cache_key] = grid_bundle
                grid_data, _x_vec, _y_vec = grid_bundle
            else:
                grid_data, _x_vec, _y_vec = grid_bundle
                grid_data = replace(
                    grid_data,
                    delta_t_arrival=estimate_delta_t_arrival(
                        snapshot,
                        path_id,
                        ego_state,
                        grid_data.X,
                        grid_data.Y,
                    ),
                )
            has_effective_conflict = not snapshot.risk_support_domains[path_id].is_empty
            path_observed_participants = _with_path_specific_participant_context(
                observed_participants,
                snapshot,
                path_id,
            )
            previous_belief = float(engine.temporal_belief_updater.b_prev)
            result = engine.step(
                ego_state=ego_state,
                observed_participants=path_observed_participants,
                previous_observed_participants=_participant_lookup_by_id(
                    previous_observed_participants
                ),
                topology={"has_effective_conflict": has_effective_conflict},
                grid_data=grid_data,
                dt=dt,
            )
            original_evidence = _clip_external_evidence(
                getattr(result, "evidence_strength", 0.0)
            )
            raw_geometric_prior = _clip_external_evidence(
                getattr(result, "geometric_prior", 0.0)
            )
            geometric_prior_used = _resolve_geometric_prior_for_belief(
                raw_geometric_prior,
                scale=self.belief_prior_scale,
                bias=self.belief_prior_bias,
                temperature=self.belief_temperature,
                enabled=self.enable_prior_desaturation,
            )
            if external_evidence > 0.0 or self.enable_prior_desaturation:
                result = _recompute_result_with_evidence_and_prior(
                    engine,
                    result,
                    previous_belief=previous_belief,
                    external_abnormal_evidence=external_evidence,
                    geometric_prior_used=geometric_prior_used,
                    has_effective_conflict=has_effective_conflict,
                    dt=dt,
                )
            combined_evidence = _clip_external_evidence(
                getattr(result, "evidence_strength", original_evidence)
            )
            try:
                temporal_belief = float(result.temporal_belief)
            except (TypeError, ValueError) as exc:
                raise ValueError("InferenceEngine returned a non-numeric temporal_belief.") from exc
            if not isfinite(temporal_belief):
                raise ValueError("InferenceEngine returned a non-finite temporal_belief.")
            temporal_belief = min(max(temporal_belief, 0.0), 1.0)
            path_results[path_id] = result
            path_beliefs[path_id] = temporal_belief
            raw_geometric_priors.append(raw_geometric_prior)
            geometric_priors.append(
                _clip_external_evidence(getattr(result, "geometric_prior", 0.0))
            )
            original_evidences.append(original_evidence)
            combined_evidences.append(combined_evidence)

        return PathwiseBeliefOutput(
            time=float(time),
            path_beliefs=path_beliefs,
            path_results=path_results,
            active_path_indices=active_path_indices,
            max_belief=max(path_beliefs.values(), default=0.0),
            geometric_prior_raw_max=max(raw_geometric_priors, default=0.0),
            geometric_prior_max=max(geometric_priors, default=0.0),
            abnormal_evidence=max(original_evidences, default=0.0),
            external_abnormal_evidence=external_evidence,
            combined_evidence=max(combined_evidences, default=0.0),
        )


def _recompute_result_with_evidence_and_prior(
    engine: InferenceEngine,
    result: InferenceResult,
    *,
    previous_belief: float,
    external_abnormal_evidence: float,
    geometric_prior_used: float,
    has_effective_conflict: bool,
    dt: float,
) -> InferenceResult:
    combined_evidence = max(
        _clip_external_evidence(getattr(result, "evidence_strength", 0.0)),
        external_abnormal_evidence,
    )
    if not has_effective_conflict:
        return replace(
            result,
            geometric_prior=geometric_prior_used,
            evidence_strength=combined_evidence,
        )
    combined_likelihood = engine.abnormal_evidence_model.compute_likelihood_ratio(
        combined_evidence
    )
    updater = engine.temporal_belief_updater
    original_belief = updater.b_prev
    updater.b_prev = previous_belief
    temporal_belief = updater.update(
        geometric_prior=geometric_prior_used,
        likelihood_ratio=combined_likelihood,
        has_effective_conflict=True,
        dt=dt,
    )
    temporal_belief = _clip_external_evidence(temporal_belief)
    updater.b_prev = temporal_belief
    try:
        u_implicit = engine.implicit_risk_field.compute(result.U_occ, temporal_belief)
    except Exception:
        updater.b_prev = original_belief
        raise
    return replace(
        result,
        geometric_prior=geometric_prior_used,
        evidence_strength=combined_evidence,
        likelihood_ratio=combined_likelihood,
        temporal_belief=temporal_belief,
        U_implicit=u_implicit,
        is_high_risk=temporal_belief >= engine.config.high_risk_threshold,
    )


def _resolve_geometric_prior_for_belief(
    raw_prior: float,
    *,
    scale: float,
    bias: float,
    temperature: float,
    enabled: bool,
) -> float:
    prior = _clip_external_evidence(raw_prior)
    if enabled:
        prior = _clip_external_evidence(bias + scale * prior)
    return _apply_probability_temperature(prior, temperature)


def _apply_probability_temperature(probability: float, temperature: float) -> float:
    bounded = _clip_external_evidence(probability)
    if temperature == 1.0 or bounded <= 0.0 or bounded >= 1.0:
        return bounded
    logit = log(bounded / (1.0 - bounded))
    return _clip_external_evidence(1.0 / (1.0 + exp(-logit / temperature)))


def _finite_number(value: Any, name: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not isfinite(numeric_value):
        raise ValueError(f"{name} must be a finite number.")
    return numeric_value


def _clip_external_evidence(value: Any) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        raise ValueError("external_abnormal_evidence must be a finite number.")
    if not isfinite(numeric_value):
        raise ValueError("external_abnormal_evidence must be a finite number.")
    return min(max(numeric_value, 0.0), 1.0)


def _with_path_specific_participant_context(
    observed_participants: Any | None,
    snapshot: Any,
    path_id: int,
) -> Any | None:
    if observed_participants is None:
        return None
    if not isinstance(observed_participants, (list, tuple)):
        return _participant_with_path_context(observed_participants, snapshot, path_id)
    return [
        _participant_with_path_context(participant, snapshot, path_id)
        for participant in observed_participants
    ]


def _participant_lookup_by_id(participants: Any | None) -> Any | None:
    if participants is None or not isinstance(participants, (list, tuple)):
        return participants
    lookup: dict[Any, Any] = {}
    for index, participant in enumerate(participants):
        participant_id = _participant_id(participant)
        lookup[index if participant_id is None else participant_id] = participant
    return lookup


def _participant_id(participant: Any) -> Any | None:
    if isinstance(participant, dict):
        return (
            participant.get("id")
            or participant.get("track_id")
            or participant.get("participant_id")
        )
    return (
        getattr(participant, "id", None)
        or getattr(participant, "track_id", None)
        or getattr(participant, "participant_id", None)
    )


def _participant_with_path_context(participant: Any, snapshot: Any, path_id: int) -> Any:
    if not _is_dynamic_occluder_participant(participant):
        return participant
    if not isinstance(participant, dict):
        return participant
    enriched = dict(participant)
    participant_geometry = _participant_geometry(enriched)
    if participant_geometry is None:
        return enriched
    risk_domains = getattr(snapshot, "risk_support_domains", ())
    risk_domain = (
        risk_domains[path_id]
        if 0 <= path_id < len(risk_domains)
        and not getattr(risk_domains[path_id], "is_empty", True)
        else None
    )
    collision_corridors = getattr(snapshot, "collision_corridors", ())
    if 0 <= path_id < len(collision_corridors):
        corridor_distance = _distance_to_geometry(
            participant_geometry,
            collision_corridors[path_id],
        )
        risk_domain_distance = _distance_to_geometry(participant_geometry, risk_domain)
        enriched["distance_to_collision_corridor"] = min(
            corridor_distance,
            risk_domain_distance,
        )
    boundary_source = None
    if risk_domain is not None:
        boundary_source = risk_domain.boundary
    else:
        blind_region = getattr(snapshot, "blind_region", None)
        if blind_region is not None and not getattr(blind_region, "is_empty", True):
            boundary_source = blind_region.boundary
    enriched["distance_to_blind_zone_boundary"] = _distance_to_geometry(
        participant_geometry,
        boundary_source,
    )
    return enriched


def _is_dynamic_occluder_participant(participant: Any) -> bool:
    if isinstance(participant, dict):
        return participant.get("source") == "dynamic_occluder"
    return getattr(participant, "source", None) == "dynamic_occluder"


def _participant_geometry(participant: dict[str, Any]) -> Any | None:
    geometry = participant.get("geometry")
    if geometry is not None and not getattr(geometry, "is_empty", True):
        return geometry
    try:
        x = float(participant["x"])
        y = float(participant["y"])
    except (KeyError, TypeError, ValueError):
        return None
    if not isfinite(x) or not isfinite(y):
        return None
    return Point(x, y)


def _distance_to_geometry(source_geometry: Any, geometry: Any | None) -> float:
    if geometry is None or getattr(geometry, "is_empty", True):
        return float("inf")
    distance = float(source_geometry.distance(geometry))
    if not isfinite(distance) or distance < 0.0:
        return float("inf")
    return distance
