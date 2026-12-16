"""Minimal Chapter 4-compatible vehicle-state propagation."""

from __future__ import annotations

from dataclasses import replace
from math import cos, isfinite, sin
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    try:
        from common_types_v1 import GlobalVehicleState
    except ImportError:  # pragma: no cover - package-style repository layout.
        from four.common_types_v1 import GlobalVehicleState


def step_global_vehicle_state(
    state: GlobalVehicleState,
    a: float,
    omega: float,
    dt: float,
    v_limit: float,
) -> GlobalVehicleState:
    """Advance one step using the same update order as ``CasadiGameSolver``."""
    acceleration = _finite_float(a, "a")
    yaw_rate = _finite_float(omega, "omega")
    step_dt = _finite_float(dt, "dt")
    speed_limit = _finite_float(v_limit, "v_limit")
    if step_dt <= 0.0:
        raise ValueError("dt must be positive.")
    if speed_limit <= 0.0:
        raise ValueError("v_limit must be positive.")

    v_next = float(np.clip(state.v + acceleration * step_dt, 0.0, speed_limit))
    phi_next = float(state.phi + yaw_rate * step_dt)
    x_next = float(state.x + v_next * cos(phi_next) * step_dt)
    y_next = float(state.y + v_next * sin(phi_next) * step_dt)
    state_values = {
        "x": x_next,
        "y": y_next,
        "v": v_next,
        "phi": phi_next,
        "a": acceleration,
        "omega": yaw_rate,
        "p_e": state.p_e,
    }
    create_car = getattr(type(state), "create_car", None)
    if callable(create_car):
        return create_car(**state_values)
    return replace(
        state,
        **state_values,
    )


def _finite_float(value: float, name: str) -> float:
    numeric_value = float(value)
    if not isfinite(numeric_value):
        raise ValueError(f"{name} must be finite.")
    return numeric_value
