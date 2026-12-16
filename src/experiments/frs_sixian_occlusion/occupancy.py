"""Continuous hidden-bicycle FRS and enclosing body occupancies.

Anonymous centres follow declared crossing corridors, with separate directions.
Observed bicycles use bounded-turn unicycle outer supports, independently of
the artificial guides. No actor truth, repaired polygon, or Full belief is used.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from shapely.affinity import translate
from shapely.geometry import GeometryCollection, LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from .frs_math import double_integrator_reachable_tube
from .bicycle_reachability import MotionModelViolation,initial_motion_state,centre_envelope

PORT_STATUS='PATH_CONSTRAINED_HIDDEN_FRS_READY'


class ModelBoundaryViolation(ValueError):pass


def checked(geometry):
    if not geometry.is_valid:raise ArithmeticError('Invalid enclosing geometry; shrinking repair is prohibited')
    return geometry


def union(geometries):
    values=[q for q in geometries if not q.is_empty]
    return checked(unary_union(values)) if values else GeometryCollection()


def components(geometry):
    if geometry.is_empty:return []
    return list(geometry.geoms) if hasattr(geometry,'geoms') else [geometry]


def vertices(geometry):
    return list(geometry.exterior.coords) if geometry.geom_type=='Polygon' else list(geometry.coords)


def outer_disk(x,y,radius):
    """Circumscribed polygon contains the disk, also between its vertices."""
    if radius==0:return Point(x,y)
    return Point(x,y).buffer(radius/math.cos(math.pi/64),quad_segs=16)


def maximum_travel(speed,acceleration,limit,time):
    if not all(math.isfinite(q) for q in (speed,acceleration,limit,time)) or not 0<=speed<=limit or min(acceleration,time)<0:
        raise ValueError('Invalid saturated travel request')
    if acceleration==0:return speed*time
    moving=min(time,(limit-speed)/acceleration)
    return speed*moving+acceleration*moving*moving/2+limit*(time-moving)


@lru_cache(maxsize=8192)
def _relative_tube(v0,v1,start,end,a,d,vmax,n):
    return double_integrator_reachable_tube(v0,v1,start,end,a,d,0.,vmax,n=n)


def propagate_phase(phase,start_s,end_s,config):
    """Outer propagation of a centre (s,v) set through the whole time interval.

    Velocity slabs enclose each initial connected component by its bounds.
    Analytic FRS envelopes plus initial-position segments enclose each slab.
    Position stays continuous; visibility cells never snap the moving state.
    """
    if not 0<=start_s<=end_s or not math.isfinite(start_s+end_s):raise ValueError('Invalid propagation interval')
    if phase.is_empty or end_s==0:return phase
    b=config.bicycle;pieces=[]
    if phase.bounds[1]<-1e-8 or phase.bounds[3]>b.maximum_speed_mps+1e-8:
        raise ModelBoundaryViolation('Initial phase speed exceeds the declared domain')
    for bottom in np.arange(0,b.maximum_speed_mps,config.phase_velocity_slice_mps):
        top=min(b.maximum_speed_mps,bottom+config.phase_velocity_slice_mps)
        section=phase.intersection(box(phase.bounds[0]-1,bottom,phase.bounds[2]+1,top))
        for part in components(section):
            lo,v0,hi,v1=part.bounds
            relative=_relative_tube(max(0.,v0),min(b.maximum_speed_mps,v1),start_s,end_s,
                b.maximum_acceleration_mps2,b.maximum_deceleration_mps2,b.maximum_speed_mps,config.frs_speed_cells)
            points=vertices(relative)
            pieces.append(MultiPoint([(x+offset,v) for x,v in points for offset in (lo,hi)]).convex_hull)
    return union(pieces)


@dataclass(frozen=True)
class CrossingDomain:
    path_id: str
    origin: tuple
    direction: tuple
    lower_s: float
    upper_s: float
    conflict_lower_s: float
    conflict_upper_s: float
    original_length_m: float
    lateral_center_bound_m: float

    def point(self,s):return (self.origin[0]+s*self.direction[0],self.origin[1]+s*self.direction[1])

    def rectangle(self,lo,hi,half_width):
        u=np.asarray(self.direction);normal=np.array([-u[1],u[0]]);a=np.asarray(self.point(lo));b=np.asarray(self.point(hi))
        return Polygon([a-half_width*normal,b-half_width*normal,b+half_width*normal,a+half_width*normal])


def crossing_domain(hypothesis,conflict_region,config):
    points=np.asarray(hypothesis.points,float)
    if points.shape!=(2,2) or not np.isfinite(points).all():raise ValueError('Expected a straight crossing guide')
    delta=points[-1]-points[0];length=float(np.linalg.norm(delta))
    if length<=0:raise ValueError('Degenerate crossing guide')
    direction=delta/length;b=config.bicycle;extent=b.body_radius_m+b.lateral_center_bound_m
    overlap=LineString(points).intersection(conflict_region.buffer(extent))
    if overlap.is_empty:raise ValueError('Declared crossing does not meet the conflict region')
    coords=[]
    for part in components(overlap):coords.extend(vertices(part))
    projection=(np.asarray(coords)-points[0])@direction;low=float(projection.min());high=float(projection.max())
    # Extend upstream beyond the original 42m guide by H*vmax plus body margin.
    # Outside-map pieces are retained as UNKNOWN, never certified as free.
    lower=min(0.,low-b.maximum_speed_mps*config.maximum_future_horizon_s-extent-1.)
    upper=max(length,high+extent+1.)
    return CrossingDomain(hypothesis.path_id,tuple(points[0]),tuple(direction),lower,upper,low,high,length,b.lateral_center_bound_m)


@dataclass(frozen=True)
class HiddenBelief:
    path: CrossingDomain
    phase: object
    belief_time_s: float
    cause_counts: tuple


@dataclass(frozen=True)
class OccupancyPrediction:
    identity: str
    target_kind: str
    status: str
    geometry: object
    phase: object | None
    belief_time_s: float
    request_time_s: float
    interval_start_s: float
    interval_end_s: float
    propagation_start_s: float
    propagation_end_s: float
    intersects_conflict: bool
    motion_model: str = 'PATH_CONSTRAINED_DOUBLE_INTEGRATOR'


def hidden_occupancy(belief,now,start,end,config,conflict_region):
    if not belief.belief_time_s<=now<=start<=end or end-now>config.maximum_future_horizon_s+1e-8:
        raise ValueError('Prediction exceeds ordered future coverage; it is not truncated')
    lo=start-belief.belief_time_s;hi=end-belief.belief_time_s
    phase=propagate_phase(belief.phase,lo,hi,config);geometries=[];b=config.bicycle
    for part in components(phase):
        s0,_,s1,_=part.bounds
        radius=b.body_radius_m+b.lateral_center_bound_m+config.geometry_guard_m
        center=LineString([belief.path.point(s0),belief.path.point(s1)]) if s1>s0 else Point(belief.path.point(s0))
        geometries.append(center.buffer(radius/math.cos(math.pi/64),quad_segs=16))
    geometry=union(geometries)
    return OccupancyPrediction(belief.path.path_id,'ANONYMOUS_BICYCLE','UNKNOWN',geometry,phase,
        belief.belief_time_s,now,start,end,lo,hi,not geometry.disjoint(conflict_region))


def observed_occupancy(track,now,start,end,config,conflict_region,source_frame,*,history=()):
    if not now<=start<=end or end-now>config.maximum_future_horizon_s+1e-8:raise ValueError('Unsupported future interval')
    d=track.last_measurement;b=config.bicycle
    if d.agent_type!='bicycle':raise ValueError('No frozen FRS model for this target class')
    speed=math.hypot(d.vx,d.vy)
    if speed>b.maximum_speed_mps+b.measured_speed_error_mps or d.length>b.maximum_length_m or d.width>b.maximum_width_m:
        raise ModelBoundaryViolation('Observed bicycle exceeds frozen bounds; version the model before a main run')
    lo=start-d.measurement_time_s;hi=end-d.measurement_time_s
    if lo<0:raise ValueError('Future measurement')
    try:
        seed=initial_motion_state(d,b,config.observed_motion,history)
        margin=b.measured_position_error_m+b.body_radius_m
        center=centre_envelope(seed,lo,hi,b,config.observed_motion,config.geometry_guard_m,radial_margin=margin)
    except MotionModelViolation as error:raise ModelBoundaryViolation(str(error)) from error
    tube=translate(center,xoff=d.x,yoff=d.y)
    # Both factors are independently enclosing sets. Their intersection keeps
    # the old universal path-length bound, not a map/intent-based clipping rule.
    radius=(maximum_travel(seed.speed_upper_mps,b.maximum_acceleration_mps2,b.maximum_speed_mps,hi)+
        margin+config.geometry_guard_m)
    geometry=checked(tube.intersection(outer_disk(d.x,d.y,radius)));age=now-d.measurement_time_s
    if geometry.is_empty:raise ArithmeticError('Observed bicycle enclosing sets have an empty intersection')
    status=('OBSERVED_CURRENT_SENSOR_FRAME' if d.source_frame==source_frame else
            'TEMPORARILY_LOST' if age<=config.stale_track_age_s else 'STALE_RETAINED')
    return OccupancyPrediction(':'.join(d.key),'OBSERVED_BICYCLE',status,geometry,None,
        d.measurement_time_s,now,start,end,lo,hi,not geometry.disjoint(conflict_region),
        'BOUNDED_TURN_UNICYCLE_OUTER_SUPPORT_V2')


def predict_occupancies(snapshot,start_s,end_s=None):
    """Absolute-time request: interval sweeps, anonymous and retained known VRUs."""
    end_s=start_s if end_s is None else end_s
    if not math.isfinite(start_s+end_s) or not snapshot.time_s<=start_s<=end_s or end_s-snapshot.time_s>snapshot.config.maximum_future_horizon_s+1e-8:
        raise ValueError('Unsupported future request, including empty belief scenes')
    values=[hidden_occupancy(b,snapshot.time_s,start_s,end_s,snapshot.config,snapshot.conflict_region)
            for b in snapshot.beliefs if not b.phase.is_empty]
    values.extend(observed_occupancy(t,snapshot.time_s,start_s,end_s,snapshot.config,
        snapshot.conflict_region,snapshot.source_frame,history=snapshot.bicycle_history) for t in snapshot.bicycle_tracks)
    return tuple(values)


def predict_spatial_envelopes(snapshot,start_s,end_s):
    """Conservative position projection for repeated collision queries.

    Each initial phase component is enclosed by its (s,v) bounds. For v>=0,
    minimum displacement over [a,b] is maximum braking from v_min until a;
    maximum is maximum acceleration from v_max until b, with saturation.
    This encloses the full phase-tube projection without constructing unused
    terminal-velocity cells. It never conditions on future visibility.
    """
    if not all(math.isfinite(q) for q in (start_s,end_s)) or not snapshot.time_s<=start_s<=end_s or end_s-snapshot.time_s>snapshot.config.maximum_future_horizon_s+1e-8:
        raise ValueError('Spatial request exceeds frozen future coverage')
    b=snapshot.config.bicycle;guard=snapshot.config.geometry_guard_m;geometries=[]
    for belief in snapshot.beliefs:
        start=start_s-belief.belief_time_s;end=end_s-belief.belief_time_s
        for part in components(belief.phase):
            s0,v0,s1,v1=part.bounds
            stopping=min(start,max(0.,v0)/b.maximum_deceleration_mps2)
            lower=max(0.,v0)*stopping-b.maximum_deceleration_mps2*stopping**2/2
            upper=maximum_travel(min(b.maximum_speed_mps,v1),b.maximum_acceleration_mps2,b.maximum_speed_mps,end)
            lo=s0+lower-guard;hi=s1+upper+guard
            center=LineString([belief.path.point(lo),belief.path.point(hi)])
            radius=b.body_radius_m+b.lateral_center_bound_m+guard
            geometries.append(center.buffer(radius/math.cos(math.pi/64),quad_segs=16))
    geometries.extend(observed_occupancy(t,snapshot.time_s,start_s,end_s,snapshot.config,
        snapshot.conflict_region,snapshot.source_frame,history=snapshot.bicycle_history).geometry for t in snapshot.bicycle_tracks)
    return tuple(geometries)
