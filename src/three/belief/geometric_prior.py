"""Geometric prior model for risk-relevant blind zones.

This module implements the Chapter 3.1 formulation:

    rho_occ = |Omega_rb,k| / (|Omega_ec,k| + epsilon_area)
    P_geo = sigmoid(k_rho * rho_occ + b_rho)

The current implementation intentionally uses scalar area values instead of
geometry libraries, keeping the interface suitable for lightweight 2D
simulation and later replacement by polygon/grid area providers.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, isnan


@dataclass(frozen=True)
class GeometricPriorConfig:
    """Configuration for Chapter 3.1 geometric-prior estimation.

    Attributes:
        area_threshold: Minimum valid effective reachable conflict area
            ``|Omega_ec,k|``. Below this value, ``rho_occ`` is set to 0.
        epsilon_area: Small stabilizer added to the ratio denominator.
        k_rho: Sensitivity of the sigmoid mapping to geometric occlusion ratio.
        b_rho: Bias term of the sigmoid mapping.
        prior_min: Lower bound for the geometric prior.
        prior_max: Upper bound for the geometric prior.
    """

    area_threshold: float = 1e-6
    epsilon_area: float = 1e-9
    k_rho: float = 8.0
    b_rho: float = -4.0
    prior_min: float = 0.0
    prior_max: float = 1.0

    def __post_init__(self) -> None:
        numeric_fields: tuple[float, ...] = (
            self.area_threshold,
            self.epsilon_area,
            self.k_rho,
            self.b_rho,
            self.prior_min,
            self.prior_max,
        )
        if any(not isfinite(value) for value in numeric_fields):
            raise ValueError("Geometric prior configuration values must be finite.")
        if self.area_threshold < 0.0:
            raise ValueError("area_threshold must be non-negative.")
        if self.epsilon_area < 0.0:
            raise ValueError("epsilon_area must be non-negative.")
        if not 0.0 <= self.prior_min <= self.prior_max <= 1.0:
            raise ValueError("prior_min and prior_max must satisfy 0 <= min <= max <= 1.")


class GeometricPriorEstimator:
    """Estimate the geometric prior of the ghost-probe VRU risk event.

    The estimator follows Chapter 3.1 terminology:
    ``Omega_ec,k`` is the effective reachable conflict area, ``Omega_occ,k``
    is the occluded area, and ``Omega_rb,k`` is the risk-relevant blind zone
    induced by their intersection.
    """

    def __init__(self, config: GeometricPriorConfig | None = None) -> None:
        self.config = config or GeometricPriorConfig()

    def compute_risk_relevant_blind_zone_area(
        self,
        occluded_reachable_conflict_area: float,
    ) -> float:
        """Return the non-negative area of the risk-relevant blind zone.

        In Chapter 3.1 terms, the input is the numeric area of
        ``Omega_rb,k = Omega_ec,k intersect Omega_occ,k``. Since this module
        has no geometry dependency, callers are expected to provide that
        intersection area directly from a lightweight 2D simulator.
        """
        return self._sanitize_area(occluded_reachable_conflict_area)

    def compute_geometric_occlusion_ratio(
        self,
        risk_blind_zone_area: float,
        reachable_conflict_area: float,
    ) -> float:
        """Compute the geometric occlusion ratio ``rho_occ``.

        ``rho_occ`` measures the proportion of the effective reachable
        conflict area that is occluded. If ``|Omega_ec,k|`` is below
        ``area_threshold``, the ratio is set to 0 to avoid degenerate-area
        amplification.
        """
        if not isfinite(reachable_conflict_area):
            return 0.0
        if reachable_conflict_area < self.config.area_threshold:
            return 0.0

        safe_risk_area: float = self._sanitize_area(risk_blind_zone_area)
        denominator: float = reachable_conflict_area + self.config.epsilon_area
        if denominator <= 0.0 or not isfinite(denominator):
            return 0.0

        rho_occ: float = safe_risk_area / denominator
        return self._clip_unit(rho_occ)

    def compute_prior(self, rho_occ: float) -> float:
        """Map ``rho_occ`` to the geometric prior ``P_geo`` with a sigmoid."""
        bounded_rho: float = self._clip_unit(rho_occ)
        sigmoid_value: float = self._sigmoid(self.config.k_rho * bounded_rho + self.config.b_rho)
        bounded_prior: float = min(max(sigmoid_value, self.config.prior_min), self.config.prior_max)
        return self._clip_unit(bounded_prior)

    @staticmethod
    def _sanitize_area(value: float) -> float:
        """Return a valid non-negative physical area in square meters."""
        numeric_value: float = float(value)
        if not isfinite(numeric_value):
            return 0.0
        return max(numeric_value, 0.0)

    @staticmethod
    def _clip_unit(value: float) -> float:
        """Clip a scalar to the unit interval used by ratios and priors."""
        numeric_value: float = float(value)
        if isnan(numeric_value):
            return 0.0
        return min(max(numeric_value, 0.0), 1.0)

    @staticmethod
    def _sigmoid(value: float) -> float:
        """Numerically stable sigmoid."""
        if value >= 0.0:
            negative_exp: float = exp(-value)
            return 1.0 / (1.0 + negative_exp)

        positive_exp: float = exp(value)
        return positive_exp / (1.0 + positive_exp)
