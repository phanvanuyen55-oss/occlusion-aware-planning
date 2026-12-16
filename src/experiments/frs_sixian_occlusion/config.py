"""Separate experimental cruise targets from physical bounds.

Vehicle bounds are consumed by A_star.from_config and StateChecker.from_config.
Independent cruise tracking and physical execution are in planner/controller.
Search clocks and replanning clocks are distinct experimental parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math


@dataclass(frozen=True)
class VehicleParameters:
    length_m: float
    width_m: float
    maximum_speed_mps: float
    maximum_acceleration_mps2: float
    maximum_deceleration_mps2: float
    maximum_lateral_acceleration_mps2: float

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self,field.name)
            if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value):
                raise ValueError(f'{field.name} must be finite')
            if value < 0 or (field.name not in ('maximum_speed_mps','maximum_acceleration_mps2') and value == 0):
                raise ValueError(f'Invalid {field.name}')


@dataclass(frozen=True)
class FRSConfig:
    initial_speed_mps: float = 14.223712220973656
    reference_speed_mps: float = 13.0
    maximum_speed_mps: float = 22.0
    minimum_acceleration_mps2: float = -5.0
    maximum_acceleration_mps2: float = 3.0
    normal_jerk_limit_mps3: float = 5.0
    vehicle_length_m: float = 4.8
    vehicle_width_m: float = 1.8
    maximum_lateral_acceleration_mps2: float = 4.5
    sensor_range_m: float = 50.0
    sensing_period_s: float = 0.04
    replanning_period_s: float = 0.2
    control_step_s: float = 0.01
    duration_s: float = 20.0
    search_step_s: float = 0.5
    search_horizon_s: float = 3.0
    progress_grid_m: float = 0.25
    lateral_grid_m: float = 0.25
    velocity_grid_mps: float = 0.5

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number")
        if not 0 <= self.initial_speed_mps <= self.maximum_speed_mps:
            raise ValueError("Initial speed must lie in the physical speed domain")
        if not 0 < self.reference_speed_mps <= self.maximum_speed_mps:
            raise ValueError("Cruise reference must lie in the physical speed domain")
        if not self.minimum_acceleration_mps2 < 0 < self.maximum_acceleration_mps2:
            raise ValueError("Acceleration limits must straddle zero")
        for name in ("normal_jerk_limit_mps3", "vehicle_length_m", "vehicle_width_m", "maximum_lateral_acceleration_mps2",
                     "sensor_range_m", "sensing_period_s", "replanning_period_s",
                     "control_step_s", "duration_s", "search_step_s", "search_horizon_s",
                     "progress_grid_m", "lateral_grid_m", "velocity_grid_mps"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("sensing_period_s", "replanning_period_s", "duration_s", "search_step_s"):
            ratio = getattr(self, name) / self.control_step_s
            if abs(ratio-round(ratio)) > 1e-8:
                raise ValueError(f"{name} must be a multiple of control_step_s")
        if self.duration_s > 20.0:
            raise ValueError("Background continuation is declared only through20s")
        ratio = self.search_horizon_s/self.search_step_s
        if abs(ratio-round(ratio)) > 1e-8:
            raise ValueError('Search horizon must be a multiple of search_step_s')

    @property
    def vehicle(self):
        return VehicleParameters(self.vehicle_length_m,self.vehicle_width_m,self.maximum_speed_mps,
            self.maximum_acceleration_mps2,-self.minimum_acceleration_mps2,
            self.maximum_lateral_acceleration_mps2)

