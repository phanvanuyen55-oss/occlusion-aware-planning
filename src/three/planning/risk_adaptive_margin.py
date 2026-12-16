"""Risk-adaptive safety margin utilities for Chapter 4 planning."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt


@dataclass(frozen=True)
class SafetyMarginConfig:
    """Chapter 4 safety-margin and recoverability parameters.

    ``d_safe = d_min + alpha * temporal_belief`` and
    ``v_risk_max = sqrt(2 * a_br * max(conflict_distance - d_safe, 0))``.
    """

    d_min: float = 1.0
    alpha: float = 3.0
    a_br: float = 3.0
    first_step_accel_tolerance: float = 1.0
    switch_window_steps: int = 3
    lambda_activate_threshold: float = 0.7
    lambda_release_threshold: float = 0.3

    def __post_init__(self) -> None:
        values = (
            self.d_min,
            self.alpha,
            self.a_br,
            self.first_step_accel_tolerance,
            float(self.switch_window_steps),
            self.lambda_activate_threshold,
            self.lambda_release_threshold,
        )
        if any(not isfinite(value) for value in values):
            raise ValueError("SafetyMarginConfig values must be finite.")
        if self.d_min < 0.0:
            raise ValueError("d_min must be non-negative.")
        if self.alpha < 0.0:
            raise ValueError("alpha must be non-negative.")
        if self.a_br <= 0.0:
            raise ValueError("a_br must be positive.")
        if self.first_step_accel_tolerance < 0.0:
            raise ValueError("first_step_accel_tolerance must be non-negative.")
        if self.switch_window_steps <= 0:
            raise ValueError("switch_window_steps must be positive.")
        if not 0.0 <= self.lambda_release_threshold <= self.lambda_activate_threshold <= 1.0:
            raise ValueError(
                "lambda thresholds must satisfy 0 <= release <= activate <= 1."
            )

    def compute_d_safe(self, temporal_belief: float) -> float:
        """Map effective hidden-VRU belief to safety margin ``d_safe``."""
        belief = self._clip_unit(temporal_belief)
        return self.d_min + self.alpha * belief

    def compute_v_risk_max(self, conflict_distance: float, d_safe: float) -> float:
        """Compute the belief-risk speed upper bound."""
        distance_margin = max(self._sanitize_non_negative(conflict_distance) - d_safe, 0.0)
        return sqrt(2.0 * self.a_br * distance_margin)

    def braking_recoverability_margin(
        self,
        conflict_distance: float,
        speed: float,
        d_safe: float,
    ) -> float:
        """Return ``h = D - v^2/(2*a_br) - d_safe``."""
        safe_distance = self._sanitize_non_negative(conflict_distance)
        safe_speed = self._sanitize_non_negative(speed)
        return safe_distance - safe_speed**2 / (2.0 * self.a_br) - d_safe

    def is_braking_recoverable(
        self,
        conflict_distance: float,
        speed: float,
        d_safe: float,
    ) -> bool:
        """Check terminal braking recoverability."""
        return self.braking_recoverability_margin(conflict_distance, speed, d_safe) >= 0.0

    def compute_chi_bak_from_lambda(self, lambda_bak: float, previous_chi_bak: int = 0) -> int:
        """Apply hard backup activation with hysteresis release."""
        backup_weight = self._clip_unit(lambda_bak)
        previous_active = 1 if previous_chi_bak else 0
        if previous_active:
            return 0 if backup_weight <= self.lambda_release_threshold else 1
        return 1 if backup_weight >= self.lambda_activate_threshold else 0

    def compute_chi_bak(self, lambda_bak: float, previous_chi_bak: int = 0) -> int:
        """Compatibility alias for ``compute_chi_bak_from_lambda``."""
        return self.compute_chi_bak_from_lambda(lambda_bak, previous_chi_bak)

    @staticmethod
    def _clip_unit(value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not isfinite(numeric_value):
            return 0.0
        return min(max(numeric_value, 0.0), 1.0)

    @staticmethod
    def _sanitize_non_negative(value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not isfinite(numeric_value):
            return 0.0
        return max(numeric_value, 0.0)
