"""Convert Chapter 2 scenario states to and from Chapter 4 vehicle states."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from planning_control.geometry_adapter import project_xy_to_path_s_l

try:
    from common_types_v1 import GlobalVehicleState
except ImportError:  # pragma: no cover - package-style repository layout.
    from four.common_types_v1 import GlobalVehicleState

try:
    from scenario_builder import State2D
except ImportError:  # pragma: no cover - package-style repository layout.
    from two.scenario_builder import State2D


def state2d_to_global_vehicle_state(
    state: State2D,
    ego_path: Any,
) -> GlobalVehicleState:
    """Create a Chapter 4 state from a Chapter 2 state and path projection."""
    p_e, _ = project_xy_to_path_s_l(state.x, state.y, ego_path)
    state_values = {
        "x": float(state.x),
        "y": float(state.y),
        "v": float(state.speed),
        "phi": float(state.heading),
        "a": float(getattr(state, "a", 0.0)),
        "omega": float(getattr(state, "omega", 0.0)),
        "p_e": p_e,
    }
    create_car = getattr(GlobalVehicleState, "create_car", None)
    if callable(create_car):
        return create_car(**state_values)
    return GlobalVehicleState(**state_values)


def global_vehicle_state_to_state2d(state: GlobalVehicleState) -> State2D:
    """Create a Chapter 2 state from the kinematic subset of a Chapter 4 state."""
    return State2D(
        x=float(state.x),
        y=float(state.y),
        heading=float(state.phi),
        speed=float(state.v),
    )


def update_global_state_path_coordinate(
    state: GlobalVehicleState,
    ego_path: Any,
) -> GlobalVehicleState:
    """Return a copy of ``state`` with ``p_e`` reprojected from current ``x/y``."""
    p_e, _ = project_xy_to_path_s_l(state.x, state.y, ego_path)
    return replace(state, p_e=p_e)
