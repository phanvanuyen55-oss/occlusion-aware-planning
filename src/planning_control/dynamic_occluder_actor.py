"""Dynamic occluding vehicle actor used by the joint simulation.

The actor is intentionally simple: the occluder moves along a fixed heading,
then performs a longitudinal brake maneuver. It remains an occluding geometry
and an indirect abnormal-evidence source; it is not an explicit VRU.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, sin
from typing import Any

import numpy as np
from shapely.geometry import Polygon


@dataclass(frozen=True)
class DynamicOccluderConfig:
    initial_x: float
    initial_y: float
    heading: float
    length: float = 12.0
    width: float = 2.5
    initial_speed: float = 3.0
    normal_acceleration: float = 0.0
    brake_start_time: float = 3.0
    brake_duration: float = 1.2
    brake_deceleration: float = -4.0
    post_brake_speed: float = 0.0
    allow_reverse: bool = False

    def __post_init__(self) -> None:
        for field_name in (
            "initial_x",
            "initial_y",
            "heading",
            "length",
            "width",
            "initial_speed",
            "normal_acceleration",
            "brake_start_time",
            "brake_duration",
            "brake_deceleration",
            "post_brake_speed",
        ):
            _finite_float(getattr(self, field_name), field_name)
        if self.length <= 0.0:
            raise ValueError("length must be positive.")
        if self.width <= 0.0:
            raise ValueError("width must be positive.")
        if self.initial_speed < 0.0:
            raise ValueError("initial_speed must be non-negative.")
        if self.brake_start_time < 0.0:
            raise ValueError("brake_start_time must be non-negative.")
        if self.brake_duration < 0.0:
            raise ValueError("brake_duration must be non-negative.")
        if self.post_brake_speed < 0.0:
            raise ValueError("post_brake_speed must be non-negative.")
        if not self.allow_reverse and self.post_brake_speed < 0.0:
            raise ValueError("post_brake_speed cannot be negative without reverse motion.")


@dataclass(frozen=True)
class DynamicOccluderState:
    """State of the dynamic occluder.

    ``is_braking`` is a historical field and means the configured brake window
    is active. Use ``actual_decelerating`` when logic needs physical braking.
    """

    time: float
    x: float
    y: float
    heading: float
    speed: float
    acceleration: float
    s: float
    is_braking: bool
    polygon: Polygon

    @property
    def brake_window_active(self) -> bool:
        return bool(self.is_braking)

    @property
    def actual_decelerating(self) -> bool:
        return bool(self.acceleration < -1.0)


class DynamicOccluderActor:
    """Piecewise-constant acceleration model for a moving occluding vehicle."""

    def __init__(self, config: DynamicOccluderConfig):
        if not isinstance(config, DynamicOccluderConfig):
            raise ValueError("config must be a DynamicOccluderConfig.")
        self.config = config

    def state_at(self, time: float) -> DynamicOccluderState:
        """Return the occluder state at simulation time ``time``."""
        t = _finite_float(time, "time")
        if t < 0.0:
            raise ValueError("time must be non-negative.")

        speed, acceleration, s, is_braking = self._integrate_motion(t)
        x = self.config.initial_x + s * cos(self.config.heading)
        y = self.config.initial_y + s * sin(self.config.heading)
        polygon = _oriented_rectangle_polygon(
            center=(x, y),
            length=self.config.length,
            width=self.config.width,
            heading=self.config.heading,
        )
        return DynamicOccluderState(
            time=t,
            x=float(x),
            y=float(y),
            heading=float(self.config.heading),
            speed=float(speed),
            acceleration=float(acceleration),
            s=float(s),
            is_braking=bool(is_braking),
            polygon=polygon,
        )

    def _integrate_motion(self, t: float) -> tuple[float, float, float, bool]:
        cfg = self.config
        t_brake_start = cfg.brake_start_time
        t_brake_end = cfg.brake_start_time + cfg.brake_duration

        if t < t_brake_start:
            return _segment_state(
                t=t,
                v0=cfg.initial_speed,
                a=cfg.normal_acceleration,
                s0=0.0,
                floor_speed=0.0,
                allow_reverse=cfg.allow_reverse,
            ) + (False,)

        pre_speed, _pre_accel, pre_s = _segment_state(
            t=t_brake_start,
            v0=cfg.initial_speed,
            a=cfg.normal_acceleration,
            s0=0.0,
            floor_speed=0.0,
            allow_reverse=cfg.allow_reverse,
        )
        brake_elapsed = min(t - t_brake_start, cfg.brake_duration)
        brake_speed, brake_accel, brake_s = _segment_state(
            t=brake_elapsed,
            v0=pre_speed,
            a=cfg.brake_deceleration,
            s0=pre_s,
            floor_speed=cfg.post_brake_speed,
            allow_reverse=cfg.allow_reverse,
        )
        if t <= t_brake_end:
            return brake_speed, brake_accel, brake_s, True

        post_elapsed = t - t_brake_end
        post_speed = max(brake_speed, cfg.post_brake_speed)
        post_s = brake_s + post_speed * post_elapsed
        return post_speed, 0.0, post_s, False


def _segment_state(
    *,
    t: float,
    v0: float,
    a: float,
    s0: float,
    floor_speed: float,
    allow_reverse: bool,
) -> tuple[float, float, float]:
    """Integrate one constant-acceleration segment with optional speed floor."""
    raw_v = v0 + a * t
    if allow_reverse or raw_v >= floor_speed or a >= 0.0:
        return raw_v, a, s0 + v0 * t + 0.5 * a * t * t

    if a == 0.0:
        return floor_speed, 0.0, s0 + floor_speed * t

    time_to_floor = max((floor_speed - v0) / a, 0.0)
    time_to_floor = min(time_to_floor, t)
    s_to_floor = v0 * time_to_floor + 0.5 * a * time_to_floor * time_to_floor
    s_after_floor = floor_speed * (t - time_to_floor)
    return floor_speed, 0.0, s0 + s_to_floor + s_after_floor


def _oriented_rectangle_polygon(
    *,
    center: tuple[float, float],
    length: float,
    width: float,
    heading: float,
) -> Polygon:
    center_array = np.asarray(center, dtype=float)
    forward = np.array([cos(heading), sin(heading)], dtype=float)
    left = np.array([-sin(heading), cos(heading)], dtype=float)
    corners = [
        center_array + sf * 0.5 * length * forward + sl * 0.5 * width * left
        for sf, sl in ((1, 1), (1, -1), (-1, -1), (-1, 1))
    ]
    return Polygon([tuple(corner) for corner in corners])


def _finite_float(value: Any, field_name: str) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not isfinite(numeric_value):
        raise ValueError(f"{field_name} must be a finite number.")
    return numeric_value
