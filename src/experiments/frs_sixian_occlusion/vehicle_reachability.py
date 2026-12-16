"""Snapshot body outer envelope of a lost fixed-heading traffic vehicle.

The motion heading is fixed during the loss interval, with an optional fixed
heading-error interval. Speed is nonnegative, acceleration/braking are bounded,
and speed saturates at the effective cap. Lateral centre drift has a separately
declared rate bound. Body yaw remains the last measured yaw. This engineering
model does NOT cover arbitrary turns/U-turns, map routes, or observation updates.

For age t, all longitudinal displacements lie in [s_min(t),s_max(t)]. For each
normal n, the exact support of the displacement sector is
max_{s,theta} s*cos(theta-angle(n)). Add the measured OBB support, the bounded
lateral drift support and the position-error disk radius. Intersecting finite
outward halfplanes encloses ALL allowed body poses, not only sampled controls.
"""
from dataclasses import asdict,dataclass
import math

from shapely.affinity import translate
from shapely.geometry import Polygon

from .bicycle_reachability import _clip_halfplane
from .occupancy import maximum_travel


@dataclass(frozen=True)
class OccluderMotionBounds:
    measurement_time_s: float
    age_s: float
    direction_rad: float
    direction_source: str
    direction_error_rad: float
    speed_lower_mps: float
    speed_upper_mps: float
    effective_speed_cap_mps: float
    cap_widened_for_measurement: bool
    minimum_progress_m: float
    maximum_progress_m: float
    lateral_drift_bound_m: float

    def as_dict(self):return asdict(self)


def occluder_motion_bounds(track,now,config):
    d=track.last_measurement;age=now-d.measurement_time_s
    if not math.isfinite(now) or age< -1e-8:raise ValueError('Future/nonfinite occluder measurement time')
    age=max(0.,age);speed=math.hypot(d.vx,d.vy)
    if not all(math.isfinite(v) for v in (d.x,d.y,d.vx,d.vy,d.body_yaw,d.length,d.width)) or min(d.length,d.width)<=0:
        raise ValueError('Invalid observed occluder state')
    # Preserve the old model's ability to enclose speeds above its nominal cap;
    # never clip an actually measured speed. The widened cap is explicitly logged.
    upper=speed+config.occluder_measured_speed_error_mps
    cap=max(config.occluder_maximum_speed_mps,upper)
    lower=max(0.,speed-config.occluder_measured_speed_error_mps)
    if speed>config.occluder_direction_speed_threshold_mps:
        heading=math.atan2(d.vy,d.vx);source='LAST_MEASURED_VELOCITY_DIRECTION'
    else:heading=d.body_yaw;source='LAST_MEASURED_BODY_YAW_LOW_SPEED'
    moving=min(age,lower/config.occluder_maximum_deceleration_mps2)
    minimum=lower*moving-.5*config.occluder_maximum_deceleration_mps2*moving*moving
    maximum=maximum_travel(upper,config.occluder_maximum_acceleration_mps2,cap,age)
    return OccluderMotionBounds(d.measurement_time_s,age,heading,source,config.occluder_heading_error_rad,
        lower,upper,cap,cap>config.occluder_maximum_speed_mps,minimum,maximum,
        config.occluder_lateral_velocity_bound_mps*age)


def directional_occluder_body(track,now,config):
    """Enclose current possible bodies from the last lawful observation only."""
    d=track.last_measurement;b=occluder_motion_bounds(track,now,config)
    margin=config.occluder_position_error_m+config.geometry_guard_m
    radius=b.maximum_progress_m+math.hypot(d.length,d.width)/2+b.lateral_drift_bound_m+margin+4*config.geometry_guard_m
    points=[(-radius,-radius),(radius,-radius),(radius,radius),(-radius,radius)]
    for i in range(config.occluder_support_directions):
        angle=2*math.pi*i/config.occluder_support_directions
        low=b.direction_rad-b.direction_error_rad-angle;high=b.direction_rad+b.direction_error_rad-angle
        cosine=max(math.cos(low),math.cos(high))
        if math.ceil(low/(2*math.pi))*2*math.pi<=high+1e-14:cosine=1.
        progress=b.maximum_progress_m if cosine>=0 else b.minimum_progress_m
        body_support=d.length/2*abs(math.cos(angle-d.body_yaw))+d.width/2*abs(math.sin(angle-d.body_yaw))
        drift=b.lateral_drift_bound_m*abs(math.sin(angle-b.direction_rad))
        upper=progress*cosine+body_support+drift+margin
        points=_clip_halfplane(points,math.cos(angle),math.sin(angle),upper)
        if len(points)<3:raise ArithmeticError('Empty lost-vehicle support intersection')
    geometry=Polygon(points)
    if geometry.is_empty or not geometry.is_valid:
        raise ArithmeticError('Invalid lost-vehicle outer envelope; shrinking repair is prohibited')
    return translate(geometry,xoff=d.x,yoff=d.y)
