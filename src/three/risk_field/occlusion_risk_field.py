"""Deterministic occlusion risk field for risk-relevant blind zones.

This module implements the Chapter 3.2 formulation for the
occlusion-reachability-conflict coupled deterministic risk field:

    w_reach = exp(-distance_to_vru_path / sigma_reach)
    w_conf = exp(-distance_to_collision_corridor / sigma_conf)
    w_time = exp(-(delta_t_arrival ** 2) / (2 * sigma_time ** 2))
    U_occ_raw = risk_blind_zone_mask * w_reach * w_conf * w_time
    U_occ = U_occ_raw / (max(U_occ_raw) + epsilon)

``U_occ`` is not a probability. It is a deterministic spatial risk weight
that describes where hidden VRU risk is structurally supported by occlusion,
reachability, collision-corridor proximity, and arrival-time consistency.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class OcclusionRiskFieldConfig:
    """Configuration for the Chapter 3.2 deterministic occlusion risk field.

    Attributes:
        sigma_reach: Decay scale for distance to the potential VRU path.
        sigma_conf: Decay scale for distance to the ego collision corridor.
        sigma_time: Decay scale for arrival-time consistency.
        epsilon: Stabilizer used in risk-field normalization.
    """

    sigma_reach: float = 2.0
    sigma_conf: float = 2.0
    sigma_time: float = 1.0
    epsilon: float = 1e-9

    def __post_init__(self) -> None:
        numeric_fields: tuple[float, ...] = (
            self.sigma_reach,
            self.sigma_conf,
            self.sigma_time,
            self.epsilon,
        )
        if any(not isfinite(value) for value in numeric_fields):
            raise ValueError("Occlusion risk-field configuration values must be finite.")
        if self.sigma_reach <= 0.0:
            raise ValueError("sigma_reach must be positive.")
        if self.sigma_conf <= 0.0:
            raise ValueError("sigma_conf must be positive.")
        if self.sigma_time <= 0.0:
            raise ValueError("sigma_time must be positive.")
        if self.epsilon < 0.0:
            raise ValueError("epsilon must be non-negative.")


@dataclass(frozen=True)
class OcclusionRiskFieldResult:
    """Diagnostic result for deterministic occlusion risk-field experiments.

    ``U_occ`` is a normalized spatial distribution weight, not a probability.
    ``U_occ_raw`` keeps the unnormalized field for ablation logging and
    formula-level regression checks.
    """

    U_occ_raw: FloatArray
    U_occ: FloatArray
    raw_max: float
    has_nonzero_support: bool


class DeterministicOcclusionRiskField:
    """Compute ``U_occ`` as a deterministic spatial risk weight, not a probability."""

    def __init__(self, config: OcclusionRiskFieldConfig | None = None) -> None:
        self.config = config or OcclusionRiskFieldConfig()

    def compute(
        self,
        X: Any,
        Y: Any,
        risk_blind_zone_mask: Any,
        distance_to_vru_path: Any,
        distance_to_collision_corridor: Any,
        delta_t_arrival: Any,
    ) -> FloatArray:
        """Return normalized deterministic occlusion risk field ``U_occ``.

        Args:
            X: X coordinates of the 2D grid, used only for shape consistency.
            Y: Y coordinates of the 2D grid, used only for shape consistency.
            risk_blind_zone_mask: Boolean mask for whether position ``q`` is in
                the risk-relevant blind zone.
            distance_to_vru_path: Precomputed distance from ``q`` to potential
                VRU path, supplied by an upstream geometry/kinematics module.
            distance_to_collision_corridor: Distance from ``q`` to ego's local
                collision corridor, supplied by an upstream geometry module.
            delta_t_arrival: Precomputed arrival-time difference between ego
                and potential VRU at the related conflict region.

        Returns:
            ``U_occ`` with the same shape as ``X`` and ``Y``, normalized to
            ``[0, 1]`` and free of NaN/Inf values. It is a deterministic
            spatial distribution weight, not a probability.
        """
        return self.compute_with_diagnostics(
            X,
            Y,
            risk_blind_zone_mask,
            distance_to_vru_path,
            distance_to_collision_corridor,
            delta_t_arrival,
        ).U_occ

    def compute_with_diagnostics(
        self,
        X: Any,
        Y: Any,
        risk_blind_zone_mask: Any,
        distance_to_vru_path: Any,
        distance_to_collision_corridor: Any,
        delta_t_arrival: Any,
    ) -> OcclusionRiskFieldResult:
        """Return raw and normalized deterministic occlusion risk fields.

        ``X`` and ``Y`` are used only to verify 2D grid shape consistency. The
        distance fields and arrival-time differences are assumed to be
        precomputed by upstream geometry/kinematics modules. The normalized
        ``U_occ`` is a spatial distribution weight for downstream risk-field
        construction, not a probability.
        """
        x_grid: FloatArray = self._as_float_array(X, "X")
        y_grid: FloatArray = self._as_float_array(Y, "Y")
        mask: BoolArray = np.asarray(risk_blind_zone_mask, dtype=bool)
        reach_distance: FloatArray = self._sanitize_non_negative_distance(
            distance_to_vru_path,
            "distance_to_vru_path",
        )
        corridor_distance: FloatArray = self._sanitize_non_negative_distance(
            distance_to_collision_corridor,
            "distance_to_collision_corridor",
        )
        arrival_delta: FloatArray = self._sanitize_arrival_delta(delta_t_arrival)

        self._validate_same_shape(
            x_grid,
            y_grid,
            mask,
            reach_distance,
            corridor_distance,
            arrival_delta,
        )

        w_reach: FloatArray = np.exp(-reach_distance / self.config.sigma_reach)
        w_conf: FloatArray = np.exp(-corridor_distance / self.config.sigma_conf)
        w_time: FloatArray = np.exp(
            -(arrival_delta**2) / (2.0 * self.config.sigma_time**2)
        )

        u_occ_raw: FloatArray = mask.astype(np.float64) * w_reach * w_conf * w_time
        u_occ_raw = np.nan_to_num(u_occ_raw, nan=0.0, posinf=0.0, neginf=0.0)
        u_occ_raw = np.maximum(u_occ_raw, 0.0)

        raw_max: float = float(np.max(u_occ_raw)) if u_occ_raw.size else 0.0
        denominator: float = raw_max + self.config.epsilon
        if raw_max <= 0.0 or denominator <= 0.0 or not isfinite(denominator):
            return OcclusionRiskFieldResult(
                U_occ_raw=u_occ_raw,
                U_occ=np.zeros_like(x_grid, dtype=np.float64),
                raw_max=raw_max,
                has_nonzero_support=False,
            )

        u_occ: FloatArray = u_occ_raw / denominator
        u_occ = np.nan_to_num(u_occ, nan=0.0, posinf=1.0, neginf=0.0)
        u_occ = np.clip(u_occ, 0.0, 1.0)
        return OcclusionRiskFieldResult(
            U_occ_raw=u_occ_raw,
            U_occ=u_occ,
            raw_max=raw_max,
            has_nonzero_support=True,
        )

    @staticmethod
    def _as_float_array(value: Any, name: str) -> FloatArray:
        array: FloatArray = np.asarray(value, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"{name} must be a 2D array.")
        return array

    @staticmethod
    def _sanitize_non_negative_distance(value: Any, name: str) -> FloatArray:
        array: FloatArray = DeterministicOcclusionRiskField._as_float_array(value, name)
        array = np.nan_to_num(array, nan=np.inf, posinf=np.inf, neginf=np.inf)
        return np.maximum(array, 0.0)

    @staticmethod
    def _sanitize_arrival_delta(value: Any) -> FloatArray:
        array: FloatArray = DeterministicOcclusionRiskField._as_float_array(
            value,
            "delta_t_arrival",
        )
        return np.nan_to_num(array, nan=np.inf, posinf=np.inf, neginf=-np.inf)

    @staticmethod
    def _validate_same_shape(*arrays: np.ndarray[Any, Any]) -> None:
        shapes: set[tuple[int, ...]] = {array.shape for array in arrays}
        if len(shapes) != 1:
            raise ValueError(f"All risk-field inputs must have the same shape, got {shapes}.")
