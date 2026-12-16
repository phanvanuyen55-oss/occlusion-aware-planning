"""Abnormal avoidance evidence for hidden VRU risk inference.

This module implements the Chapter 3.3-style indirect evidence model that
uses explicit traffic participants' abnormal avoidance behavior to support,
but not directly decide, the hidden VRU risk event.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, isnan
from typing import Any, Iterable


@dataclass(frozen=True)
class AbnormalEvidenceConfig:
    """Configuration for abnormal avoidance evidence modeling.

    Attributes:
        brake_threshold: Longitudinal braking threshold for abnormal avoidance.
        jerk_threshold: Longitudinal jerk threshold for sudden response.
        lat_threshold: Lateral acceleration threshold for evasive motion.
        k_brake: Sigmoid sensitivity for braking score.
        k_jerk: Sigmoid sensitivity for jerk score.
        k_lat: Sigmoid sensitivity for lateral score.
        weight_brake: Weight of braking score in kinematic abnormality.
        weight_jerk: Weight of jerk score in kinematic abnormality.
        weight_lat: Weight of lateral score in kinematic abnormality.
        sigma_corridor: Decay scale for distance to collision corridor.
        sigma_boundary: Decay scale for distance to blind-zone boundary.
        delta_t: Frame interval used to estimate jerk from two states.
        k_evidence: Legacy strength field retained for config compatibility.
        k_lambda: Legacy sigmoid field retained for config compatibility.
        evidence_threshold: Legacy threshold field retained for config compatibility.
        evidence_neutral: Evidence at or below this value maps to neutral likelihood.
        evidence_strong: Evidence at or above this value maps to max likelihood.
        likelihood_ratio_min: Minimum support-only likelihood ratio.
        likelihood_ratio_max: Maximum support-only likelihood ratio.
    """

    brake_threshold: float = 2.0
    jerk_threshold: float = 3.0
    lat_threshold: float = 1.0
    k_brake: float = 2.0
    k_jerk: float = 1.5
    k_lat: float = 2.0
    weight_brake: float = 1.0
    weight_jerk: float = 1.0
    weight_lat: float = 1.0
    sigma_corridor: float = 3.0
    sigma_boundary: float = 3.0
    delta_t: float = 0.1
    k_evidence: float = 2.0
    k_lambda: float = 8.0
    evidence_threshold: float = 0.5
    evidence_neutral: float = 0.20
    evidence_strong: float = 0.70
    likelihood_ratio_min: float = 1.0
    likelihood_ratio_max: float = 3.0

    def __post_init__(self) -> None:
        numeric_fields: tuple[float, ...] = (
            self.brake_threshold,
            self.jerk_threshold,
            self.lat_threshold,
            self.k_brake,
            self.k_jerk,
            self.k_lat,
            self.weight_brake,
            self.weight_jerk,
            self.weight_lat,
            self.sigma_corridor,
            self.sigma_boundary,
            self.delta_t,
            self.k_evidence,
            self.k_lambda,
            self.evidence_threshold,
            self.evidence_neutral,
            self.evidence_strong,
            self.likelihood_ratio_min,
            self.likelihood_ratio_max,
        )
        if any(not isfinite(value) for value in numeric_fields):
            raise ValueError("Abnormal evidence configuration values must be finite.")
        if self.brake_threshold < 0.0:
            raise ValueError("brake_threshold must be non-negative.")
        if self.jerk_threshold < 0.0:
            raise ValueError("jerk_threshold must be non-negative.")
        if self.lat_threshold < 0.0:
            raise ValueError("lat_threshold must be non-negative.")
        if self.k_brake <= 0.0 or self.k_jerk <= 0.0 or self.k_lat <= 0.0:
            raise ValueError("kinematic sigmoid sensitivities must be positive.")
        if self.weight_brake < 0.0 or self.weight_jerk < 0.0 or self.weight_lat < 0.0:
            raise ValueError("kinematic abnormality weights must be non-negative.")
        if self.weight_brake + self.weight_jerk + self.weight_lat <= 0.0:
            raise ValueError("at least one kinematic abnormality weight must be positive.")
        if self.sigma_corridor <= 0.0:
            raise ValueError("sigma_corridor must be positive.")
        if self.sigma_boundary <= 0.0:
            raise ValueError("sigma_boundary must be positive.")
        if self.delta_t <= 0.0:
            raise ValueError("delta_t must be positive.")
        if self.k_evidence < 0.0:
            raise ValueError("k_evidence must be non-negative.")
        if self.k_lambda <= 0.0:
            raise ValueError("k_lambda must be positive.")
        if not 0.0 <= self.evidence_threshold <= 1.0:
            raise ValueError("evidence_threshold must be in [0, 1].")
        if not 0.0 <= self.evidence_neutral <= 1.0:
            raise ValueError("evidence_neutral must be in [0, 1].")
        if not 0.0 <= self.evidence_strong <= 1.0:
            raise ValueError("evidence_strong must be in [0, 1].")
        if self.evidence_strong <= self.evidence_neutral:
            raise ValueError("evidence_strong must be greater than evidence_neutral.")
        if self.likelihood_ratio_min < 1.0:
            raise ValueError("likelihood_ratio_min must be at least 1.0.")
        if self.likelihood_ratio_max < self.likelihood_ratio_min:
            raise ValueError(
                "likelihood_ratio_max must be greater than or equal to likelihood_ratio_min."
            )


class AbnormalAvoidanceEvidenceModel:
    """Model abnormal avoidance evidence from explicit traffic participants.

    ``E_i`` is an indirect evidence strength in ``[0, 1]``. It is not a direct
    detection result for an occluded VRU; it only supports the hidden-risk
    belief update when abnormal motion is spatially consistent with the
    risk-relevant blind zone and local collision corridor.
    """

    def __init__(self, config: AbnormalEvidenceConfig | None = None) -> None:
        self.config = config or AbnormalEvidenceConfig()

    def compute_individual_evidence(
        self,
        participant: Any,
        previous_participant: Any | None = None,
        *,
        distance_to_collision_corridor: float,
        distance_to_blind_zone_boundary: float,
        direction_consistency: float,
    ) -> float:
        """Compute the abnormal avoidance evidence strength ``E_i``.

        The participant object may expose ``a_long``/``a_lat`` attributes or
        mapping keys. For compatibility with lightweight legacy states, scalar
        ``a`` is also accepted as longitudinal acceleration.
        """
        if participant is None:
            return 0.0

        kinematic_abnormality: float = self.compute_kinematic_abnormality(
            participant,
            previous_participant,
        )
        spatial_consistency: float = self.compute_spatial_consistency(
            distance_to_collision_corridor=distance_to_collision_corridor,
            distance_to_blind_zone_boundary=distance_to_blind_zone_boundary,
            direction_consistency=direction_consistency,
        )
        model_evidence = self._clip_unit(kinematic_abnormality * spatial_consistency)
        occluder_evidence = self._get_optional_unit_component(
            participant,
            ("occluder_abnormal_evidence",),
        )
        return max(model_evidence, occluder_evidence)

    def compute_kinematic_abnormality(
        self,
        participant: Any,
        previous_participant: Any | None = None,
    ) -> float:
        """Compute kinematic abnormality ``A_i`` from braking, jerk, and lateral motion."""
        a_long: float = self._get_longitudinal_acceleration(participant)
        a_lat: float = self._get_lateral_acceleration(participant)

        braking_score: float = self._sigmoid(
            self.config.k_brake * (-a_long - self.config.brake_threshold)
        )
        jerk_score: float = self._compute_jerk_score(participant, previous_participant)
        lateral_score: float = self._sigmoid(
            self.config.k_lat * (abs(a_lat) - self.config.lat_threshold)
        )

        weight_sum: float = (
            self.config.weight_brake
            + self.config.weight_jerk
            + self.config.weight_lat
        )
        abnormality: float = (
            self.config.weight_brake * braking_score
            + self.config.weight_jerk * jerk_score
            + self.config.weight_lat * lateral_score
        ) / weight_sum
        return self._clip_unit(abnormality)

    def compute_spatial_consistency(
        self,
        *,
        distance_to_collision_corridor: float,
        distance_to_blind_zone_boundary: float,
        direction_consistency: float,
    ) -> float:
        """Compute spatial consistency ``W_i`` for abnormal avoidance evidence."""
        corridor_distance: float = self._sanitize_non_negative(
            distance_to_collision_corridor
        )
        boundary_distance: float = self._sanitize_non_negative(
            distance_to_blind_zone_boundary
        )
        direction_weight: float = self._clip_unit(direction_consistency)

        w_corridor: float = exp(-corridor_distance / self.config.sigma_corridor)
        w_boundary: float = exp(-boundary_distance / self.config.sigma_boundary)
        return self._clip_unit(w_corridor * w_boundary * direction_weight)

    def fuse_evidence(self, individual_evidences: Iterable[float]) -> float:
        """Fuse multi-participant evidence with max pooling; empty input returns 0."""
        clipped_evidences: list[float] = [
            self._clip_unit(evidence) for evidence in individual_evidences
        ]
        if not clipped_evidences:
            return 0.0
        return max(clipped_evidences)

    def compute_likelihood_ratio(self, evidence: float) -> float:
        """Map fused evidence to a support-only likelihood ratio ``Lambda``.

        The mapping is piecewise linear and support-only. Evidence at or below
        ``evidence_neutral`` is neutral, evidence at or above
        ``evidence_strong`` reaches ``likelihood_ratio_max``, and intermediate
        evidence is interpolated smoothly enough for experiment diagnostics.
        """
        bounded_evidence: float = self._clip_unit(evidence)
        strength = self._clip_unit(
            (bounded_evidence - self.config.evidence_neutral)
            / (self.config.evidence_strong - self.config.evidence_neutral)
        )
        likelihood_ratio = self.config.likelihood_ratio_min + (
            self.config.likelihood_ratio_max - self.config.likelihood_ratio_min
        ) * strength
        if not isfinite(likelihood_ratio):
            return 1.0
        return max(likelihood_ratio, 1.0)

    def _compute_jerk_score(self, participant: Any, previous_participant: Any | None) -> float:
        if previous_participant is None:
            return 0.0

        current_a_long: float = self._get_longitudinal_acceleration(participant)
        previous_a_long: float = self._get_longitudinal_acceleration(previous_participant)
        jerk: float = (current_a_long - previous_a_long) / self.config.delta_t
        if not isfinite(jerk):
            return 0.0
        # ``abs(jerk)`` is intentional: this score represents acceleration-jump
        # evidence, not only braking-jerk evidence.
        return self._sigmoid(self.config.k_jerk * (abs(jerk) - self.config.jerk_threshold))

    def _normalized_sigmoid_excess(self, evidence: float, threshold: float) -> float:
        """Return smooth excess-evidence support in ``[0, 1]``.

        The input evidence is assumed to be above ``threshold``. The excess is
        normalized so the threshold maps to 0 and unit evidence maps to 1,
        then passed through a sigmoid curve normalized to preserve those end
        points. This keeps ``Lambda(E_th) == 1`` while making ``Lambda(1)``
        approach ``1 + k_evidence``.
        """
        if threshold >= 1.0:
            return 0.0

        excess: float = (evidence - threshold) / (1.0 - threshold)
        excess = self._clip_unit(excess)

        lower: float = self._sigmoid(-0.5 * self.config.k_lambda)
        upper: float = self._sigmoid(0.5 * self.config.k_lambda)
        denominator: float = upper - lower
        if denominator <= 0.0 or not isfinite(denominator):
            return excess

        curved: float = self._sigmoid(self.config.k_lambda * (excess - 0.5))
        normalized: float = (curved - lower) / denominator
        return self._clip_unit(normalized)

    @staticmethod
    def _get_longitudinal_acceleration(participant: Any) -> float:
        return AbnormalAvoidanceEvidenceModel._get_numeric_component(
            participant,
            ("a_long", "longitudinal_acceleration", "ax", "a"),
        )

    @staticmethod
    def _get_lateral_acceleration(participant: Any) -> float:
        return AbnormalAvoidanceEvidenceModel._get_numeric_component(
            participant,
            ("a_lat", "lateral_acceleration", "ay"),
        )

    @staticmethod
    def _get_numeric_component(participant: Any, names: tuple[str, ...]) -> float:
        for name in names:
            value: Any
            if isinstance(participant, dict) and name in participant:
                value = participant[name]
            elif hasattr(participant, name):
                value = getattr(participant, name)
            else:
                continue

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                return 0.0
            if not isfinite(numeric_value):
                return 0.0
            return numeric_value

        return 0.0

    @staticmethod
    def _get_optional_unit_component(participant: Any, names: tuple[str, ...]) -> float:
        for name in names:
            if isinstance(participant, dict):
                if name not in participant:
                    continue
                value = participant[name]
            elif hasattr(participant, name):
                value = getattr(participant, name)
            else:
                continue
            return AbnormalAvoidanceEvidenceModel._clip_unit(value)
        return 0.0

    @staticmethod
    def _sanitize_non_negative(value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return float("inf")
        if not isfinite(numeric_value):
            return float("inf")
        return max(numeric_value, 0.0)

    @staticmethod
    def _clip_unit(value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return 0.0
        if isnan(numeric_value):
            return 0.0
        return min(max(numeric_value, 0.0), 1.0)

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0.0:
            negative_exp: float = exp(-value)
            return 1.0 / (1.0 + negative_exp)

        positive_exp: float = exp(value)
        return positive_exp / (1.0 + positive_exp)
