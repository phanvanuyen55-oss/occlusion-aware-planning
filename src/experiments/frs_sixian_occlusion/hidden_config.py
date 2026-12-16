"""Engineering bicycle bounds; independent of ego and of accident future data.

8m/s exceeds the 25km/h electric-bicycle design-speed reference with a margin.
Neither the reference nor this engineering cap is a universal physical bound.
"""
from dataclasses import asdict, dataclass, fields
import math


@dataclass(frozen=True)
class BicycleBounds:
    minimum_length_m: float = 1.6
    maximum_length_m: float = 2.2
    minimum_width_m: float = .45
    maximum_width_m: float = .85
    maximum_speed_mps: float = 8.
    maximum_acceleration_mps2: float = 2.
    maximum_deceleration_mps2: float = 4.
    lateral_center_bound_m: float = .65
    measured_position_error_m: float = .25
    measured_speed_error_mps: float = .25

    def __post_init__(self):
        for f in fields(self):
            value=getattr(self,f.name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError('Invalid bicycle bound: '+f.name)
        if not 0<self.minimum_length_m<=self.maximum_length_m or not 0<self.minimum_width_m<=self.maximum_width_m:
            raise ValueError('Invalid bicycle size interval')
        if min(self.maximum_speed_mps,self.maximum_acceleration_mps2,self.maximum_deceleration_mps2)<=0:
            raise ValueError('Motion bounds must be positive')

    @property
    def body_radius_m(self):return math.hypot(self.maximum_length_m,self.maximum_width_m)/2


@dataclass(frozen=True)
class ObservedBicycleMotion:
    """Versioned engineering assumptions, NOT values established by a standard.

    Heading denotes velocity direction. Body yaw constrains that direction only
    through an explicitly bounded alignment error. Below the direction threshold
    a measurement supplies no heading constraint. History may still supply one.
    """
    measured_body_yaw_error_rad: float = math.radians(10.)
    measured_velocity_heading_error_rad: float = math.radians(10.)
    maximum_body_velocity_angle_rad: float = math.radians(15.)
    minimum_direction_speed_mps: float = 1.
    maximum_yaw_rate_rad_s: float = .6
    maximum_curvature_per_m: float = .25
    maximum_lateral_acceleration_mps2: float = 2.
    integration_step_s: float = .02
    support_directions: int = 32
    history_window_s: float = 1.

    def __post_init__(self):
        for f in fields(self):
            value=getattr(self,f.name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError('Invalid observed bicycle assumption: '+f.name)
        for name in ('measured_body_yaw_error_rad','measured_velocity_heading_error_rad','maximum_body_velocity_angle_rad'):
            if getattr(self,name)>math.pi:raise ValueError('Heading error exceeds pi: '+name)
        if not 0<self.integration_step_s<=.1 or self.history_window_s<=0:
            raise ValueError('Invalid observed prediction/history interval')
        if not isinstance(self.support_directions,int) or self.support_directions<8 or self.support_directions%4:
            raise ValueError('Support direction count must be a multiple of four, at least eight')


@dataclass(frozen=True)
class HiddenFRSConfig:
    bicycle: BicycleBounds = BicycleBounds()
    observed_motion: ObservedBicycleMotion = ObservedBicycleMotion()
    maximum_future_horizon_s: float = 5.
    visibility_cell_m: float = .5
    phase_velocity_slice_mps: float = 1.
    frs_speed_cells: int = 6
    geometry_guard_m: float = 1e-6
    occluder_maximum_speed_mps: float = 22.
    occluder_maximum_acceleration_mps2: float = 3.
    occluder_maximum_deceleration_mps2: float = 5.
    occluder_measured_speed_error_mps: float = .25
    occluder_lateral_velocity_bound_mps: float = .1
    occluder_heading_error_rad: float = 0.
    occluder_direction_speed_threshold_mps: float = .5
    occluder_support_directions: int = 64
    occluder_position_error_m: float = .2
    stale_track_age_s: float = 4.

    def __post_init__(self):
        if not isinstance(self.bicycle,BicycleBounds):raise ValueError('Expected BicycleBounds')
        if not isinstance(self.observed_motion,ObservedBicycleMotion):raise ValueError('Expected ObservedBicycleMotion')
        for f in fields(self):
            if f.name in ('bicycle','observed_motion'):continue
            value=getattr(self,f.name)
            allow_zero=f.name in ('occluder_measured_speed_error_mps','occluder_lateral_velocity_bound_mps','occluder_heading_error_rad')
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or (not allow_zero and value==0):
                raise ValueError('Invalid hidden FRS parameter: '+f.name)
        if not isinstance(self.frs_speed_cells,int):raise ValueError('frs_speed_cells must be integer')
        if not isinstance(self.occluder_support_directions,int) or self.occluder_support_directions<8 or self.occluder_support_directions%4:
            raise ValueError('Occluder support directions must be a multiple of four, at least eight')
        if self.occluder_heading_error_rad>=math.pi/2:
            raise ValueError('Occluder direction uncertainty must remain below90degrees')
        if self.geometry_guard_m>=self.visibility_cell_m/10:raise ValueError('Geometry guard is too large')

    def as_dict(self):return asdict(self)
