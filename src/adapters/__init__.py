"""Cross-chapter interface adapters.

Exports are loaded lazily so importing one lightweight adapter does not
prematurely import chapter modules under an alternate package name.
"""

__all__ = [
    "Path2DReferenceAdapter",
    "build_path2d_set_from_sind_segments",
    "build_topology_and_frame_data",
    "global_vehicle_state_to_state2d",
    "sind_trajectory_to_path2d",
    "state2d_to_global_vehicle_state",
    "update_global_state_path_coordinate",
]


def __getattr__(name: str) -> object:
    if name == "Path2DReferenceAdapter":
        from .path2d_reference_adapter import Path2DReferenceAdapter

        return Path2DReferenceAdapter
    if name in {
        "build_path2d_set_from_sind_segments",
        "sind_trajectory_to_path2d",
    }:
        from . import sind_to_path2d

        return getattr(sind_to_path2d, name)
    if name == "build_topology_and_frame_data":
        from .scenario_to_topology import build_topology_and_frame_data

        return build_topology_and_frame_data
    if name in {
        "global_vehicle_state_to_state2d",
        "state2d_to_global_vehicle_state",
        "update_global_state_path_coordinate",
    }:
        from . import state_adapter

        return getattr(state_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
