"""Authoritative collision predicate shared by Full and failure analysis.

The production Full experiment uses an active VRU's finite two-dimensional
centre distance and the inclusive ``<=`` operator.  Footprints and occluders
are deliberately not part of this legacy predicate.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable


@dataclass(frozen=True)
class CollisionObservation:
    """One actor observation supplied to the legacy collision predicate."""

    distance_m: float | None
    actor_active: bool
    participant_role: str = "vru"
    participates_in_collision: bool = True


def evaluate_ego_vru_collision(
    distance_m: float | None,
    *,
    collision_threshold_m: float,
    actor_active: bool,
) -> bool:
    """Return Full's exact single-VRU centre-distance collision decision."""

    if not actor_active or distance_m is None:
        return False
    try:
        distance = float(distance_m)
    except (TypeError, ValueError):
        return False
    return bool(
        isfinite(distance)
        and distance <= float(collision_threshold_m)
    )


def evaluate_any_ego_vru_collision(
    observations: Iterable[CollisionObservation],
    *,
    collision_threshold_m: float,
) -> bool:
    """Aggregate participating VRUs with ``any``; ignore other actor roles."""

    return any(
        observation.participates_in_collision
        and observation.participant_role == "vru"
        and evaluate_ego_vru_collision(
            observation.distance_m,
            collision_threshold_m=collision_threshold_m,
            actor_active=observation.actor_active,
        )
        for observation in observations
    )
