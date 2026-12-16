"""Independent search/execution assumptions; no Full or EM decision parameters."""
from dataclasses import asdict,dataclass
import math


@dataclass(frozen=True)
class PlanningConfig:
    occupancy_bin_s: float = .1
    trajectory_step_s: float = .01
    actor_clearance_m: float = .2
    maximum_expansions: int = 4000
    search_wall_budget_s: float = 50.
    cruise_weight: float = 1.
    acceleration_weight: float = .05
    lateral_weight: float = .5
    vehicle_position_error_m: float = .1
    vehicle_speed_error_mps: float = .25
    vehicle_lateral_growth_mps: float = .1
    vehicle_maximum_acceleration_mps2: float = 3.
    vehicle_maximum_deceleration_mps2: float = 5.
    tracker_speed_gain_per_s: float = 1.5
    tracker_minimum_lookahead_m: float = 3.
    tracker_lookahead_time_s: float = .4
    expected_state_tolerance: float = 1e-6

    def __post_init__(self):
        for name,value in asdict(self).items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError('Invalid planning assumption: '+name)
        if not isinstance(self.maximum_expansions,int):raise ValueError('Expected integer expansion bound')
        if abs(self.occupancy_bin_s/self.trajectory_step_s-round(self.occupancy_bin_s/self.trajectory_step_s))>1e-8:
            raise ValueError('Prediction bins must align with trajectory samples')

    def as_dict(self):return asdict(self)


def vehicle_model(settings):
    """Same geometry-centre bicycle physics as the existing comparison."""
    return dict(wheelbase_m=2.8,rear_axle_to_center_fraction=.5,
        maximum_speed_mps=settings.maximum_speed_mps,
        maximum_acceleration_mps2=settings.maximum_acceleration_mps2,
        minimum_acceleration_mps2=settings.minimum_acceleration_mps2,
        maximum_steering_rad=.5,maximum_steering_rate_rad_s=.6,maximum_yaw_rate_rad_s=.6,
        maximum_lateral_acceleration_mps2=settings.maximum_lateral_acceleration_mps2,
        maximum_internal_step_s=.02)
