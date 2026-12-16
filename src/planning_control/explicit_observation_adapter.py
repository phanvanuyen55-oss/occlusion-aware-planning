from dataclasses import dataclass
from math import cos, hypot, isfinite, sin
from typing import Any

import numpy as np
from shapely.geometry import Point


@dataclass(frozen=True)
class ExplicitVRUObservation:
    participant_id: str
    path_id: int
    time: float
    x: float
    y: float
    vx: float
    vy: float
    speed: float
    heading: float
    distance_to_ego: float
    is_visible: bool


def _finite_float(value: Any, field_name: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not isfinite(numeric_value):
        raise ValueError(f"{field_name} must be a finite number.")
    return numeric_value


def is_point_visible(point_xy, visible_region, occluder=None) -> bool:
    """Return whether a finite x/y point is covered by the visible region."""
    try:
        coordinates = np.asarray(point_xy, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("point_xy must contain two finite coordinates.") from exc
    if coordinates.shape != (2,) or not np.all(np.isfinite(coordinates)):
        raise ValueError("point_xy must contain two finite coordinates.")
    if visible_region is None:
        return False
    if not hasattr(visible_region, "is_empty") or not hasattr(visible_region, "covers"):
        raise ValueError("visible_region must be a Shapely geometry or None.")
    if visible_region.is_empty:
        return False

    point = Point(float(coordinates[0]), float(coordinates[1]))
    if not visible_region.covers(point):
        return False
    if occluder is None:
        return True
    if not hasattr(occluder, "is_empty") or not hasattr(occluder, "covers"):
        raise ValueError("occluder must be a Shapely geometry or None.")
    return bool(occluder.is_empty or not occluder.covers(point))


def vru_state_to_explicit_observation(
    vru_state,
    ego_state,
    visible_region,
    occluder=None,
    participant_id: str = "synthetic_vru",
) -> ExplicitVRUObservation | None:
    """Convert an active visible synthetic VRU state into an explicit observation."""
    if vru_state is None or not bool(getattr(vru_state, "is_active", False)):
        return None
    if not isinstance(participant_id, str) or not participant_id:
        raise ValueError("participant_id must be a non-empty string.")
    if not hasattr(ego_state, "x") or not hasattr(ego_state, "y"):
        raise ValueError("ego_state must expose x and y fields.")

    path_id = getattr(vru_state, "path_id", None)
    if isinstance(path_id, bool) or not isinstance(path_id, (int, np.integer)):
        raise ValueError("vru_state.path_id must be a non-negative integer.")
    if path_id < 0:
        raise ValueError("vru_state.path_id must be a non-negative integer.")

    time = _finite_float(getattr(vru_state, "time", None), "vru_state.time")
    x = _finite_float(getattr(vru_state, "x", None), "vru_state.x")
    y = _finite_float(getattr(vru_state, "y", None), "vru_state.y")
    speed = _finite_float(getattr(vru_state, "speed", None), "vru_state.speed")
    heading = _finite_float(getattr(vru_state, "heading", None), "vru_state.heading")
    ego_x = _finite_float(ego_state.x, "ego_state.x")
    ego_y = _finite_float(ego_state.y, "ego_state.y")
    if speed < 0.0:
        raise ValueError("vru_state.speed must be non-negative.")
    if not is_point_visible((x, y), visible_region, occluder):
        return None

    vx = speed * cos(heading)
    vy = speed * sin(heading)
    distance_to_ego = hypot(x - ego_x, y - ego_y)
    if not all(isfinite(value) for value in (vx, vy, distance_to_ego)):
        raise ValueError("Explicit VRU observation values must be finite.")

    return ExplicitVRUObservation(
        participant_id=participant_id,
        path_id=int(path_id),
        time=time,
        x=x,
        y=y,
        vx=float(vx),
        vy=float(vy),
        speed=speed,
        heading=heading,
        distance_to_ego=float(distance_to_ego),
        is_visible=True,
    )


def explicit_observation_to_participant_context(
    obs: ExplicitVRUObservation,
) -> dict[str, Any]:
    """Build the lightweight participant mapping consumed by Chapter 3."""
    return {
        "participant_id": obs.participant_id,
        "x": obs.x,
        "y": obs.y,
        "vx": obs.vx,
        "vy": obs.vy,
        "speed": obs.speed,
        "heading": obs.heading,
        "distance_to_ego": obs.distance_to_ego,
        "type": "vru",
        "source": "dynamic_vru",
    }
