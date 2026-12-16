"""Temporal belief update with Bayesian evidence and half-life decay.

This module implements the Chapter 3.4 belief recursion:

    P_inst = Lambda * P_geo / (Lambda * P_geo + 1 - P_geo + epsilon)
    equivalently, with odds:
    odds_prior = P_geo / (1 - P_geo + epsilon)
    odds_post = Lambda * odds_prior
    P_inst = odds_post / (1 + odds_post)
    decay = 2 ** (-dt / half_life)
    B_pred = baseline_prior + decay * (B_prev - baseline_prior)

The paper's mainline setting uses ``baseline_prior=0`` so the historical
belief decays toward zero. Nonzero ``baseline_prior`` is retained only as an
optional engineering extension for experiments that need a natural background
risk floor.

When an effective reachable conflict region exists, the final belief is fused
from the instantaneous Bayesian belief and the decayed historical belief. When
there is no effective conflict, the belief is handled by ``no_conflict_mode``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class TemporalBeliefConfig:
    """Configuration for Bayesian belief update and half-life decay.

    Attributes:
        half_life: Half-life used to decay historical risk belief.
        baseline_prior: Belief approached during decay. The Chapter 3.4
            paper formula defaults this to ``0.0``; nonzero values are an
            optional engineering extension.
        epsilon: Stabilizer in the instantaneous Bayesian update denominator.
        no_conflict_mode: Behavior when no effective reachable conflict exists.
            Supported values are ``"zero"`` and ``"baseline"``.
        fusion_mode: Fusion rule for active conflict updates. Supported values
            are ``"max"`` and ``"ema"``.
        ema_alpha: Weight of instantaneous belief when ``fusion_mode="ema"``.
        belief_soft_cap: Upper cap for posterior and fused temporal belief.
    """

    half_life: float = 1.0
    baseline_prior: float = 0.0
    epsilon: float = 1e-9
    no_conflict_mode: str = "zero"
    fusion_mode: str = "max"
    ema_alpha: float = 0.5
    belief_soft_cap: float = 0.85

    def __post_init__(self) -> None:
        numeric_fields: tuple[float, ...] = (
            self.half_life,
            self.baseline_prior,
            self.epsilon,
            self.ema_alpha,
            self.belief_soft_cap,
        )
        if any(not isfinite(value) for value in numeric_fields):
            raise ValueError("Temporal belief configuration values must be finite.")
        if self.half_life <= 0.0:
            raise ValueError("half_life must be positive.")
        if not 0.0 <= self.baseline_prior <= 1.0:
            raise ValueError("baseline_prior must be in [0, 1].")
        if self.epsilon < 0.0:
            raise ValueError("epsilon must be non-negative.")
        if self.no_conflict_mode not in {"zero", "baseline"}:
            raise ValueError('no_conflict_mode must be "zero" or "baseline".')
        if self.fusion_mode not in {"max", "ema"}:
            raise ValueError('fusion_mode must be "max" or "ema".')
        if not 0.0 <= self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in [0, 1].")
        if not 0.0 <= self.belief_soft_cap <= 1.0:
            raise ValueError("belief_soft_cap must be in [0, 1].")


class TemporalBeliefUpdater:
    """Stateful updater for hidden VRU risk belief ``B_k``."""

    def __init__(self, config: TemporalBeliefConfig | None = None) -> None:
        self.config = config or TemporalBeliefConfig()
        self.b_prev: float = self.config.baseline_prior

    def reset(self, belief: float | None = None) -> None:
        """Reset internal belief state to ``belief`` or ``baseline_prior``."""
        if belief is None:
            self.b_prev = self.config.baseline_prior
            return

        self.b_prev = self._clip_unit(belief)

    def update(
        self,
        geometric_prior: float,
        likelihood_ratio: float,
        has_effective_conflict: bool,
        dt: float,
    ) -> float:
        """Update and return final temporal belief ``B_k`` in ``[0, 1]``."""
        if not has_effective_conflict:
            final_belief: float = self._handle_no_effective_conflict()
            self.b_prev = final_belief
            return final_belief

        p_inst: float = self.compute_instantaneous_belief(
            geometric_prior,
            likelihood_ratio,
        )
        b_pred: float = self.compute_predicted_belief(dt)
        final_belief = self._fuse_beliefs(p_inst, b_pred)
        self.b_prev = final_belief
        return final_belief

    def compute_instantaneous_belief(
        self,
        geometric_prior: float,
        likelihood_ratio: float,
    ) -> float:
        """Compute instantaneous Bayesian belief ``P_inst``."""
        p_geo: float = self._clip_unit(geometric_prior)
        lambda_value: float = self._sanitize_likelihood_ratio(likelihood_ratio)

        odds_prior = p_geo / (1.0 - p_geo + self.config.epsilon)
        if not isfinite(odds_prior):
            return self.config.belief_soft_cap if p_geo > 0.0 else 0.0
        odds_post = lambda_value * odds_prior
        if not isfinite(odds_post):
            return self.config.belief_soft_cap if p_geo > 0.0 else 0.0
        posterior = odds_post / (1.0 + odds_post)
        return min(self._clip_unit(posterior), self.config.belief_soft_cap)

    def compute_predicted_belief(self, dt: float) -> float:
        """Compute half-life decayed historical prediction ``B_pred``."""
        safe_dt: float = self._sanitize_dt(dt)
        decay: float = 2.0 ** (-safe_dt / self.config.half_life)
        b_pred: float = self.config.baseline_prior + decay * (
            self.b_prev - self.config.baseline_prior
        )
        return self._clip_unit(b_pred)

    def _handle_no_effective_conflict(self) -> float:
        if self.config.no_conflict_mode == "baseline":
            return self.config.baseline_prior
        return 0.0

    def _fuse_beliefs(self, p_inst: float, b_pred: float) -> float:
        if self.config.fusion_mode == "ema":
            fused: float = self.config.ema_alpha * p_inst + (
                1.0 - self.config.ema_alpha
            ) * b_pred
            return min(self._clip_unit(fused), self.config.belief_soft_cap)

        return min(
            max(self._clip_unit(p_inst), self._clip_unit(b_pred)),
            self.config.belief_soft_cap,
        )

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
    def _sanitize_likelihood_ratio(value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return 1.0
        if not isfinite(numeric_value):
            return 1.0
        return max(numeric_value, 1.0)

    @staticmethod
    def _sanitize_dt(value: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not isfinite(numeric_value):
            return 0.0
        return max(numeric_value, 0.0)
