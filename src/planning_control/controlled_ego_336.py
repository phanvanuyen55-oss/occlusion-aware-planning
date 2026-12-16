"""Controller-side types: spatial route, causal observations and bounded motion.

This module has no scenario reader, background-truth or event-time interface.
The controller receives only its ego state, clock and visible measurements /
past-measurement estimates. An offline spatial route is explicitly permitted.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from types import SimpleNamespace

import numpy as np
from shapely.geometry import LineString, Point

from adapters.path2d_reference_adapter import Path2DReferenceAdapter
from planning_control.vehicle_model import step_global_vehicle_state
from planning_control.free_space_observation import FreeSpaceObservation,parse_free_space


def wrap(angle):
    return math.atan2(math.sin(angle),math.cos(angle))


@dataclass(frozen=True)
class EgoState:
    x: float
    y: float
    v: float
    phi: float
    a: float = 0.
    omega: float = 0.
    p_e: float = 0.
    steering: float = 0.
    slip_angle: float = 0.
    length: float = 4.8
    width: float = 1.8

    @property
    def velocity(self):
        return (self.v*math.cos(self.phi+self.slip_angle), self.v*math.sin(self.phi+self.slip_angle))


@dataclass(frozen=True)
class Detection:
    scene_uid: str
    namespace: str
    original_id: str
    agent_type: str
    measurement_time_s: float
    source_frame: int
    x: float
    y: float
    vx: float
    vy: float
    body_yaw: float
    length: float
    width: float

    @property
    def key(self):return self.namespace,self.original_id


@dataclass(frozen=True)
class TrackEstimate:
    last_measurement: Detection
    history_count: int
    age_s: float
    status: str
    predicted_x: float | None
    predicted_y: float | None


@dataclass(frozen=True)
class ControllerInput:
    """Current measurements, optional current depth-free region and causal tracks."""
    scene_uid: str
    ego: EgoState
    source_time_s: float
    sim_time_s: float
    source_left_frame: int
    current_measurements: tuple[Detection,...]
    tracks: tuple[TrackEstimate,...]
    free_space: FreeSpaceObservation | None = None


class ObservationMemory:
    def __init__(self,prediction_horizon_s):
        self.horizon=float(prediction_horizon_s)
        self.history:dict[tuple[str,str],list[Detection]]={}
        self.free_space=None

    def update(self,measurements,*,free_space=None):
        for d in measurements:
            history=self.history.setdefault(d.key,[])
            if history and d.measurement_time_s<=history[-1].measurement_time_s:
                raise ValueError('Observation history must be strictly causal and unique.')
            history.append(d)
        if free_space is not None:self.free_space=free_space

    def estimates(self,time_s):
        results=[]
        for key,history in sorted(self.history.items()):
            last=history[-1];age=float(time_s-last.measurement_time_s)
            if age < -1e-7:raise ValueError('A future measurement entered controller memory.')
            age=max(0.,age)
            stale=age>self.horizon
            results.append(TrackEstimate(last,len(history),age,
                'STALE_HISTORY_ONLY' if stale else 'MEASURED_NOW' if age<1e-7 else 'CAUSAL_CV_PREDICTION',
                None if stale else last.x+last.vx*age,None if stale else last.y+last.vy*age))
        return tuple(results)

    def packet(self,*,scene_uid,ego,source_time_s,sim_time_s,source_left_frame,measurements):
        if any(d.measurement_time_s>source_time_s+1e-7 for d in measurements):raise ValueError('Future sensor information.')
        evidence=self.free_space if self.free_space is not None and abs(self.free_space.measurement_time_s-source_time_s)<1e-8 else None
        evidence=parse_free_space(evidence,scene_uid=scene_uid,time_s=source_time_s,frame=source_left_frame,ego=ego)
        return ControllerInput(scene_uid,ego,float(source_time_s),float(sim_time_s),int(source_left_frame),
                               tuple(measurements),self.estimates(source_time_s),evidence)


class SpatialRoute:
    """Only ordered XY geometry, without source timestamps or source speeds."""
    def __init__(self,xy,duplicate_distance_m=.001,arc_resample_spacing_m=.2):
        raw=np.asarray(xy,dtype=float)
        if raw.ndim!=2 or raw.shape[1]!=2 or len(raw)<2 or not np.isfinite(raw).all():
            raise ValueError('A finite ordered spatial path is required.')
        kept=[0]
        for i in range(1,len(raw)):
            if np.linalg.norm(raw[i]-raw[kept[-1]])>duplicate_distance_m:kept.append(i)
        if np.linalg.norm(raw[-1]-raw[kept[-1]])>1e-10:kept.append(len(raw)-1)
        if len(kept)<2:raise ValueError('All route points are coincident.')
        points=raw[kept];ds=np.linalg.norm(np.diff(points,axis=0),axis=1)
        if np.any(ds<=0):raise ValueError('Duplicate route points remain.')
        arc=np.r_[0.,np.cumsum(ds)]
        # Uniform spatial sampling discards the source recording's sampling
        # density as a timing cue. Linear arc interpolation is not smoothing.
        uniform=np.r_[np.arange(0.,arc[-1],arc_resample_spacing_m),arc[-1]]
        points=np.column_stack((np.interp(uniform,arc,points[:,0]),np.interp(uniform,arc,points[:,1])))
        ds=np.linalg.norm(np.diff(points,axis=0),axis=1)
        arc=np.r_[0.,np.cumsum(ds)]
        segments=np.unwrap(np.arctan2(np.diff(points[:,1]),np.diff(points[:,0])))
        headings=np.r_[segments[0],(segments[:-1]+segments[1:])/2,segments[-1]]
        headings=np.unwrap(headings)
        path=SimpleNamespace(points=tuple(map(tuple,points)),arc_lengths=tuple(map(float,arc)),
                             headings=tuple(map(float,headings)),total_length=float(arc[-1]))
        self.reference=Path2DReferenceAdapter(path)
        self.line=LineString(points)
        self.points=path.points;self.arc=path.arc_lengths;self.headings=path.headings
        self.length=path.total_length
        self.diagnostics=dict(input_points=len(raw),deduplicated_points=len(kept),removed_points=len(raw)-len(kept),
            spatial_samples=len(points),arc_resample_spacing_m=arc_resample_spacing_m,
            smoothing='none; duplicate removal followed by uniform linear arc sampling, preserve final endpoint',
            maximum_source_point_to_polyline_error_m=max(self.line.distance(Point(p)) for p in raw),
            maximum_adapter_sample_curvature_per_m=float(np.max(np.abs(self.reference.kappa_ref))),
            heading_unwrap_applied=True,geometry_has_source_times_or_speeds=False)

    def project(self,x,y,previous=0.):
        raw=float(self.line.project(Point(x,y)))
        return min(self.length,max(float(previous),raw))

    def point(self,s):
        sample=self.reference.sample_at_s(float(s))
        return float(sample['x_ref']),float(sample['y_ref'])

    def error(self,state):return float(self.line.distance(Point(state.x,state.y)))


def initialize_ego(x,y,vx,vy,body_yaw,length,width,route,vehicle):
    speed=math.hypot(vx,vy)
    beta=wrap(math.atan2(vy,vx)-body_yaw) if speed>1e-8 else 0.
    ratio=vehicle['rear_axle_to_center_fraction']
    steering=math.atan(math.tan(beta)/ratio)
    if abs(steering)>vehicle['maximum_steering_rad']+1e-7:
        raise ValueError('Measured startup slip cannot initialize the configured kinematic bicycle without changing its state.')
    return EgoState(float(x),float(y),speed,float(body_yaw),p_e=route.project(x,y),
                    steering=steering,slip_angle=beta,length=float(length),width=float(width))


@dataclass(frozen=True)
class Control:
    acceleration: float
    steering: float
    requested_target_speed: float
    feasible_target_speed: float
    scheduled_slowdown: bool
    goal_braking: bool
    remaining_m: float
    lookahead_s: float


class DemoSpeedPathController:
    """Interface demonstration only; no risk or right-of-way claim.

    Deliberately independent of traffic decisions: current/past observations are
    delivered through ControllerInput for later algorithms, while this minimal
    controller exercises only route/speed/scheduled slowdown/endpoint handling.
    """
    def __init__(self,route,vehicle,path_config,demo):
        self.route=route;self.vehicle=dict(vehicle);self.path_config=dict(path_config);self.demo=dict(demo)

    def command(self,packet:ControllerInput,dt):
        state=packet.ego;v=self.vehicle;p=self.path_config;demo=self.demo
        remaining=max(0.,self.route.length-state.p_e)
        scheduled=('slowdown_at_sim_time_s' in demo and demo['slowdown_at_sim_time_s']<=packet.sim_time_s<demo['resume_at_sim_time_s'])
        requested=demo['slowdown_target_mps'] if scheduled else demo['target_speed_mps']
        lookahead=p['lookahead_base_m']+p['lookahead_speed_gain_s']*state.v
        target_s=min(self.route.length,state.p_e+lookahead)
        tx,ty=self.route.point(target_s);dx,dy=tx-state.x,ty-state.y
        distance=max(math.hypot(dx,dy),.05)
        alpha=wrap(math.atan2(dy,dx)-(state.phi+state.slip_angle))
        curvature=2*math.sin(alpha)/distance
        desired_delta=math.atan(v['wheelbase_m']*curvature)
        kmax=abs(math.sin(math.atan(v['rear_axle_to_center_fraction']*math.tan(desired_delta))))/(v['wheelbase_m']*v['rear_axle_to_center_fraction'])
        feasible=min(requested,v['maximum_speed_mps'],
            math.sqrt(v['maximum_lateral_acceleration_mps2']/max(kmax,1e-9)),
            v['maximum_yaw_rate_rad_s']/max(kmax,1e-9),
            math.sqrt(2*p['goal_deceleration_mps2']*max(0.,remaining-p['goal_stop_margin_m'])))
        a=float(np.clip(v['speed_gain_per_s']*(feasible-state.v),v['minimum_acceleration_mps2'],v['maximum_acceleration_mps2']))
        goal_braking=state.v**2/(2*p['goal_deceleration_mps2'])+state.v*.5>=max(0.,remaining-p['goal_stop_margin_m'])
        if goal_braking and state.v>0:
            a=min(a,-state.v**2/(2*max(remaining-p['goal_stop_margin_m'],.001)))
            a=max(a,v['minimum_acceleration_mps2'])
        # Physical curvature limits and a steering slew bound apply to the
        # ACTUAL next velocity, not just a requested nominal target.
        next_speed=max(0.,min(v['maximum_speed_mps'],state.v+a*dt))
        lr=v['wheelbase_m']*v['rear_axle_to_center_fraction']
        maximum_sin_beta=min(1.,v['maximum_yaw_rate_rad_s']*lr/max(next_speed,1e-8),
                            v['maximum_lateral_acceleration_mps2']*lr/max(next_speed**2,1e-8))
        beta_bound=math.asin(maximum_sin_beta)
        physical_delta=min(v['maximum_steering_rad'],math.atan(math.tan(beta_bound)/v['rear_axle_to_center_fraction']))
        slew=v['maximum_steering_rate_rad_s']*dt
        lo=max(-physical_delta,state.steering-slew);hi=min(physical_delta,state.steering+slew)
        if lo>hi+1e-10:raise ValueError('Steering slew and dynamic constraints are jointly infeasible; not silently overridden.')
        steering=float(np.clip(desired_delta,lo,hi))
        return Control(a,steering,float(requested),float(feasible),scheduled,goal_braking,remaining,target_s)

    def terminal(self,state):
        px,py=self.route.points[-1];p=self.path_config
        return (self.route.length-state.p_e<=p['goal_remaining_m'] and
                math.hypot(state.x-px,state.y-py)<=p['goal_radius_m'] and state.v<=p['goal_speed_mps'])


def propagate(state,command,dt,vehicle,route):
    if not 0<dt<=vehicle['maximum_internal_step_s']+1e-10:raise ValueError('Invalid internal step.')
    if not vehicle['minimum_acceleration_mps2']-1e-9<=command.acceleration<=vehicle['maximum_acceleration_mps2']+1e-9:raise ValueError('Acceleration outside configured bounds.')
    if abs(command.steering)>vehicle['maximum_steering_rad']+1e-9:raise ValueError('Steering outside configured bounds.')
    if abs(command.steering-state.steering)>vehicle['maximum_steering_rate_rad_s']*dt+1e-8:raise ValueError('Steering slew outside bounds.')
    lr=vehicle['wheelbase_m']*vehicle['rear_axle_to_center_fraction']
    beta=math.atan(vehicle['rear_axle_to_center_fraction']*math.tan(command.steering))
    next_speed=float(np.clip(state.v+command.acceleration*dt,0.,vehicle['maximum_speed_mps']))
    body_rate=next_speed/lr*math.sin(beta)
    if abs(body_rate)>vehicle['maximum_yaw_rate_rad_s']+1e-8 or abs(next_speed*body_rate)>vehicle['maximum_lateral_acceleration_mps2']+1e-8:
        raise ValueError('Yaw/lateral dynamics outside configured bounds.')
    motion_state=replace(state,phi=state.phi+state.slip_angle)
    motion_rate=body_rate+(beta-state.slip_angle)/dt
    moved=step_global_vehicle_state(motion_state,command.acceleration,motion_rate,dt,vehicle['maximum_speed_mps'])
    moved=replace(moved,phi=moved.phi-beta,omega=body_rate,steering=command.steering,slip_angle=beta)
    return replace(moved,p_e=route.project(moved.x,moved.y,state.p_e))
