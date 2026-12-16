"""Dependency-free structural types for the ported upstream algorithm."""
from __future__ import annotations

from typing import Any, Protocol


class RouteLike(Protocol):
    total_length: float

    def get_route_section(self, progress: float) -> Any: ...
    def find_global_position(self, progress: float, lateral: float) -> Any: ...
    def find_nominal_lane(self, progress: float) -> Any: ...


class InformationSpaceLike(Protocol):
    object_manager: Any
    state_checker: Any

    def reset_prediction(self) -> None: ...
    def predict(self, *args: Any, **kwargs: Any) -> Any: ...

