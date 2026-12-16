"""Belief-driven dynamic safety margins for pathwise VRU risk."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class RiskMarginConfig:
    """Map hidden-VRU belief to a bounded longitudinal safety margin."""

    d0: float = 2.0
    lambda_belief: float = 6.0
    d_max: float = 12.0

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.d0, self.lambda_belief, self.d_max)):
            raise ValueError("RiskMarginConfig values must be finite.")
        if self.d0 < 0.0:
            raise ValueError("d0 must be non-negative.")
        if self.lambda_belief < 0.0:
            raise ValueError("lambda_belief must be non-negative.")
        if self.d_max < self.d0:
            raise ValueError("d_max must be greater than or equal to d0.")


def compute_dynamic_safety_margin(
    B_eff: float,
    config: RiskMarginConfig | None = None,
) -> float:
    """Return ``d_safe = clip(d0 + lambda_belief * B_eff, d0, d_max)``."""
    resolved_config = config or RiskMarginConfig()
    belief = clip_belief(B_eff)
    d_safe = resolved_config.d0 + resolved_config.lambda_belief * belief
    return float(np.clip(d_safe, resolved_config.d0, resolved_config.d_max))


def clip_belief(B_eff: float) -> float:
    """Return a finite belief clipped to ``[0, 1]``."""
    if isinstance(B_eff, str):
        raise ValueError("B_eff must be a finite number.")
    try:
        numeric_value = float(B_eff)
    except (TypeError, ValueError) as exc:
        raise ValueError("B_eff must be a finite number.") from exc
    if not isfinite(numeric_value):
        raise ValueError("B_eff must be a finite number.")
    return float(np.clip(numeric_value, 0.0, 1.0))
