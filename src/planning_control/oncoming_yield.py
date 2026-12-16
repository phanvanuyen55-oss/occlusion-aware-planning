"""Opt-in oncoming priority: lawful CV direction + static route, no scene oracle.

The long-range ray is a declared conservative yielding corridor, not a new
trajectory predictor or a prediction of the time an actor will actually pass.
"""
from __future__ import annotations
import math
import numpy as np
from shapely.geometry import Polygon
from planning_control.independent_obb import vertices

MODE='ONCOMING_YIELD_NLP_V1'
DEFAULT=dict(mode=MODE,minimum_direction_speed_mps=.2,opposition_cosine=-.5,
    direction_ray_length_m=50.,route_spacing_m=.2,holding_clearance_m=.5,
    release_clear_cycles=3,residual_tolerance=1e-6)


def resolve(value):
    if value is None:return None
    if not isinstance(value,dict) or set(value)!=set(DEFAULT):raise ValueError('Invalid oncoming-yield fields')
    if value['mode']!=MODE:raise ValueError('Unsupported oncoming-yield mode')
    for k in ('minimum_direction_speed_mps','direction_ray_length_m','route_spacing_m','holding_clearance_m','residual_tolerance'):
        if isinstance(value[k],bool) or not math.isfinite(value[k]) or value[k]<=0:raise ValueError('Invalid '+k)
    if not -1<=value['opposition_cosine']<0:raise ValueError('Invalid opposition cosine')
    if type(value['release_clear_cycles']) is not int or value['release_clear_cycles']<1:raise ValueError('Invalid release count')
    return dict(value)


class OncomingYield:
    def __init__(self,route,config):
        self.route=route;self.cfg=resolve(config);self.wall=None;self.clear_count=0

    def pose(self,s):
        a=self.route.point(max(0.,s-.05));b=self.route.point(min(self.route.length,s+.05))
        return self.route.point(s),math.atan2(b[1]-a[1],b[0]-a[0])

    def poses(self,stations):
        # The permitted route is static. Sample all three finite-difference
        # stations together, preserving the original tangent and spacing. This
        # avoids hundreds of complete heading-unwrapping/interpolation calls.
        reference=getattr(self.route,'reference',None)
        if reference is None:return [self.pose(float(s)) for s in stations]
        positions=np.asarray(stations,dtype=float)
        samples=reference.sample_at_s(np.r_[np.maximum(0.,positions-.05),
            np.minimum(self.route.length,positions+.05),positions])
        xy=np.column_stack((samples['x_ref'],samples['y_ref']))
        before,after,centres=np.split(xy,3)
        # Keep math.atan2, rather than a different heading construction.
        return [(tuple(centre),math.atan2(b[1]-a[1],b[0]-a[0]))
            for a,b,centre in zip(before,after,centres)]

    def _filter_conflicts(self,conflicts):
        # Identity in the original mode. The opt-in schedule subclasses only
        # this boundary policy, never the legal predictions used for OBBs.
        return conflicts

    def _station_allowed(self,station,prediction):
        return True

    def update(self,state,predictions):
        c=self.cfg;progress=self.route.project(state.x,state.y);conflicts=[]
        stations=np.r_[np.arange(progress,min(self.route.length,progress+c['direction_ray_length_m']),c['route_spacing_m']),
                       min(self.route.length,progress+c['direction_ray_length_m'])]
        poses=self.poses(stations)
        footprints=[Polygon(vertices(xy,yaw,state.length,state.width)) for xy,yaw in poses]
        for p in predictions:
            if p['agent_type'] not in ('car','bus','truck'):continue
            speed=math.hypot(p['vx'],p['vy'])
            if speed<c['minimum_direction_speed_mps']:continue
            direction=np.array([p['vx'],p['vy']])/speed
            start=np.array([p['x'],p['y']]);end=start+c['direction_ray_length_m']*direction
            first=Polygon(vertices(start,p['body_yaw'],p['length'],p['width']))
            last=Polygon(vertices(end,p['body_yaw'],p['length'],p['width']))
            swept=first.union(last).convex_hull
            for station,(xy,yaw),footprint in zip(stations,poses,footprints):
                if not self._station_allowed(float(station),p):continue
                tangent=np.array([math.cos(yaw),math.sin(yaw)])
                if float(tangent@direction)>c['opposition_cosine']:continue
                if swept.intersection(footprint).area<=1e-6:continue
                # Only approaching direction matters. A departing actor's forward
                # ray cannot create an unobserved backward occupancy corridor.
                conflicts.append(dict(original_id=p['original_id'],namespace=p['namespace'],
                    first_conflict_station_m=float(station),stop_station_m=float(station-c['holding_clearance_m']),
                    speed_mps=speed,last_measurement_time_s=p['last_measurement_time_s'],
                    estimate_status=p['estimate_status']))
                break
        conflicts=self._filter_conflicts(conflicts)
        previous=self.wall
        if conflicts:
            self.clear_count=0
            nearest=min(conflicts,key=lambda q:q['stop_station_m'])
            if self.wall is None:
                station=max(0.,nearest['stop_station_m']);xy,yaw=self.pose(station)
                normal=np.array([math.cos(yaw),math.sin(yaw)])
                self.wall=dict(normal_xy=normal.tolist(),offset_m=float(normal@xy+state.length/2),
                    centre_xy=list(xy),body_yaw_rad=yaw,stop_station_m=station,
                    activation_actor_ids=sorted({p['original_id'] for p in conflicts}))
        else:
            self.clear_count+=1
            if self.clear_count>=c['release_clear_cycles']:self.wall=None
        active=self.wall is not None
        wall=self.wall
        current_residual=0.
        if active:
            current_residual=float(np.max(vertices((state.x,state.y),state.phi,state.length,state.width)
                                 @np.array(wall['normal_xy'])-wall['offset_m']))
        return dict(mode=MODE,active=active,wall=wall,conflicts=conflicts,clear_cycles=self.clear_count,
            release_clear_cycles=c['release_clear_cycles'],current_footprint_wall_residual_m=max(0.,current_residual),
            activation='NEW_LAWFUL_APPROACHING_GEOMETRIC_CONFLICT' if active and previous is None else
                       'HOLD_LATCHED_BOUNDARY' if active else 'NO_ACTIVE_YIELD_BOUNDARY',
            information='CURRENT_LAWFUL_CV_AND_STATIC_ROUTE_ONLY_NO_ABSOLUTE_TIME_OR_ID_GATE',
            long_range_geometry='FORWARD_CV_DIRECTION_RAY_TO_SENSOR_RANGE; CONSERVATIVE_PRIORITY_NOT_TIMED_FUTURE_TRUTH',
            configuration=dict(c),safety_claim='FINITE_MODEL_AND_EXECUTION_CHECKS_ONLY')


def bind_constraint_bounds(lower,upper,groups,vehicle,context):
    """Restore all stop bounds every call; scheduled OFF also frees the wall."""
    lower=lower.copy();upper=upper.copy();active=context['active']
    scheduled=context.get('wait_boundary_schedule') is not None
    for i,group in enumerate(groups):
        if scheduled and group=='ONCOMING_YIELD_WALL':
            lower[i]=-math.inf;upper[i]=0. if active else math.inf
        elif group=='ONCOMING_YIELD_TERMINAL_SPEED':
            lower[i]=0.;upper[i]=0. if active else vehicle['maximum_speed_mps']
        elif group=='ONCOMING_YIELD_TERMINAL_ACCELERATION':
            lower[i]=0. if active else vehicle['minimum_acceleration_mps2']
            upper[i]=0. if active else vehicle['maximum_acceleration_mps2']
    return lower,upper


def wall_residual(states,length,width,context):
    if context is None or not context['active']:return 0.
    wall=context['wall'];normal=np.array(wall['normal_xy'])
    # states are physical bicycle x,y,v,body_yaw,..., not motion-yaw.
    return max(0.,max(float(np.max(vertices((s[0],s[1]),s[3],length,width)@normal-wall['offset_m'])) for s in states))


def check_candidate(candidate,check,initial,context,raw_group_residuals,tolerance):
    if context is None or not context['active']:return
    trajectory=candidate.get('bicycle_trajectory')
    if trajectory is None:return  # Existing failed/emergency candidates stay invalid by original checks.
    states=np.asarray(trajectory['states'])
    residual=wall_residual(states,initial.length,initial.width,context)
    raw=max((v for k,v in (raw_group_residuals or {}).items() if k.startswith('ONCOMING_YIELD')),default=0.)
    check['oncoming_yield']=dict(maximum_wall_residual_m=residual,raw_constraint_residual=raw,
        terminal_speed_mps=float(states[-1,2]),terminal_acceleration_mps2=float(states[-1,6]))
    if residual>tolerance or raw>tolerance:
        check['reasons'].append('ONCOMING_YIELD_CONSTRAINT_VIOLATION')
        if check['check_complete']:check['validity']='INVALID'
