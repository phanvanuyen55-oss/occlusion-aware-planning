"""Static-only Sixian map/R0 bridge; actor records remain on the evaluator side.

The complete XML is streamed for lanelets only. Dynamic-obstacle subtrees are
discarded and never exposed through this context. CSVs and prior run traces are
not opened. Candidate crossings are timeless map hypotheses, not VRU tracks.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon, mapping, shape

from .config import FRSConfig
PORT_STATUS = 'STATIC_SCENE_AND_CAUSAL_INPUT_READY'
DEFAULT_CONFIG = 'scene_geometry/config_full_map_0_20s_full_r0_reference13mps_visibility_20261120.json'


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class StaticLanelet:
    lanelet_id: int
    left: tuple
    right: tuple
    center: tuple
    polygon: object
    centerline: object
    predecessor: tuple
    successor: tuple


@dataclass(frozen=True)
class StaticMap:
    benchmark_id: str
    source_dt_s: float
    lanelets: object


def read_static_lanelets(path):
    """Extract only lanelet geometry/topology from a possibly mixed scene XML."""
    stack=[];lanes={};identifier=None;step=None
    for event,node in ET.iterparse(path,events=('start','end')):
        if event == 'start':
            stack.append(node.tag)
            if len(stack) == 1:
                if node.tag != 'commonRoad':raise ValueError('Expected CommonRoad XML')
                identifier=node.get('benchmarkID');step=float(node.get('timeStepSize'))
            continue
        if len(stack) == 2 and node.tag == 'lanelet':
            key=int(node.get('id'))
            def points(name):
                result=np.asarray([[float(p.findtext('x')),float(p.findtext('y'))]
                    for p in node.findall(name+'/point')],float)
                if result.ndim != 2 or result.shape[1] != 2 or len(result)<2 or not np.isfinite(result).all():
                    raise ValueError('Invalid static lanelet boundary')
                return result
            left,right=points('leftBound'),points('rightBound')
            if len(left) != len(right):raise ValueError('Unvalidated unequal boundary sampling')
            center=(left+right)/2
            polygon=Polygon(np.vstack((left,right[::-1])))
            if key in lanes or not polygon.is_valid or polygon.area <= 0:
                raise ValueError('Duplicate/invalid static lanelet')
            lanes[key]=StaticLanelet(key,tuple(map(tuple,left)),tuple(map(tuple,right)),tuple(map(tuple,center)),
                polygon,LineString(center),tuple(int(n.get('ref')) for n in node.findall('predecessor')),
                tuple(int(n.get('ref')) for n in node.findall('successor')))
        # Retain lanelet children only until their static parent is extracted.
        # Every other top-level subtree, including all actor states, is cleared.
        if len(stack) == 2 or (len(stack)>2 and stack[1] != 'lanelet'):
            node.clear()
        stack.pop()
    if not lanes or not identifier or not math.isfinite(step) or step <= 0:
        raise ValueError('Missing static map metadata')
    for lane in lanes.values():
        if any(key not in lanes for key in lane.predecessor+lane.successor):
            raise ValueError('Broken static lanelet topology')
    return StaticMap(identifier,step,MappingProxyType(lanes))


@dataclass(frozen=True)
class FrenetCoordinate:
    station_m: float
    lateral_m: float
    heading_rad: float
    reconstruction_error_m: float


@dataclass(frozen=True)
class RoutePose:
    x: float
    y: float
    heading_rad: float
    station_m: float
    lateral_m: float

    @property
    def location(self):
        return SimpleNamespace(x=self.x,y=self.y,z=0.)


class StaticRoute:
    """Unchanged R0 XY course; lateral offset is positive to the RIGHT.

    Normal coordinates use the existing SpatialRoute's interpolated heading.
    The inverse solves the normal equation on that same chart, rather than
    mixing a nearest-segment tangent with the interpolated reference heading.
    """
    def __init__(self,points,corridor,vehicle,lanelets,route_ids,*,maximum_offset_m=4.):
        from planning_control.controlled_ego_336 import SpatialRoute
        self._spatial=SpatialRoute(points)
        if not self._spatial.line.is_simple:raise ValueError('R0 must be simple')
        self.total_length=self.length=self._spatial.length
        self.line=self._spatial.line
        self.arc=self._spatial.arc;self.points=self._spatial.points
        self.reference=self._spatial.reference
        self._headings=np.unwrap(np.asarray(self.reference.theta_ref,float))
        self.diagnostics=deepcopy(self._spatial.diagnostics)
        self.corridor=corridor;self.vehicle=vehicle
        self._lanelets=lanelets;self.route_ids=tuple(route_ids)
        self.maximum_offset_m=float(maximum_offset_m)
        self._xy=np.asarray(self.points);self._xy.setflags(write=False)
        angles=np.asarray(self._spatial.headings)
        self._tangents=np.column_stack((np.cos(angles),np.sin(angles)))

    def _sample(self,s):
        if not math.isfinite(s) or not -1e-9 <= s <= self.length+1e-9:
            raise ValueError('Station outside finite R0; extrapolation is prohibited')
        station=min(self.length,max(0.,float(s)))
        return dict(x_ref=np.interp(station,self.arc,self._xy[:,0]),
            y_ref=np.interp(station,self.arc,self._xy[:,1]),
            theta_ref=np.interp(station,self.arc,self._headings),
            kappa_ref=np.interp(station,self.arc,self.reference.kappa_ref))

    def point(self,s):
        q=self._sample(s);return float(q['x_ref']),float(q['y_ref'])

    def from_frenet(self,s,l=0.):
        if not math.isfinite(l):raise ValueError('Lateral offset must be finite')
        q=self._sample(s);h=float(q['theta_ref'])
        return RoutePose(float(q['x_ref'])+l*math.sin(h),float(q['y_ref'])-l*math.cos(h),h,float(s),float(l))

    def to_frenet(self,x,y):
        if not math.isfinite(x) or not math.isfinite(y):raise ValueError('Position must be finite')
        target=np.array([x,y]);values=np.sum((target-self._xy)*self._tangents,axis=1)
        # Endpoint normals can have tiny signed floating-point residuals. Keep
        # these roots so the inverse cannot jump to a distant bend's normal.
        values[np.abs(values)<1e-10]=0.
        brackets=np.flatnonzero(values[:-1]*values[1:] <= 0)
        candidates=[]
        def normal_equation(s):
            q=self._sample(s);h=float(q['theta_ref'])
            return (x-float(q['x_ref']))*math.cos(h)+(y-float(q['y_ref']))*math.sin(h)
        for index in brackets:
            left,right=float(self.arc[index]),float(self.arc[index+1]);fl=float(values[index]);fr=float(values[index+1])
            if abs(fl)<1e-12:s=left
            elif abs(values[index+1])<1e-12:s=right
            else:
                for iteration in range(42):
                    middle=(left*fr-right*fl)/(fr-fl) if fr!=fl and iteration%4!=3 else (left+right)/2
                    if not left<middle<right:middle=(left+right)/2
                    fm=normal_equation(middle)
                    if abs(fm)<1e-11:
                        left=right=middle;break
                    if fl*fm <= 0:right=middle;fr=fm
                    else:left=middle;fl=fm
                s=(left+right)/2
            q=self._sample(s);h=float(q['theta_ref'])
            l=(x-float(q['x_ref']))*math.sin(h)-(y-float(q['y_ref']))*math.cos(h)
            pose=self.from_frenet(s,l)
            error=math.hypot(x-pose.x,y-pose.y)
            if error <= 1e-7:candidates.append(FrenetCoordinate(s,l,h,error))
        if not candidates:raise ValueError('Point lies outside the finite R0 normal-coordinate chart')
        nearest=float(self.line.project(Point(x,y)))
        return min(candidates,key=lambda q:(abs(q.lateral_m),abs(q.station_m-nearest)))

    def project(self,x,y,previous=None):
        station=self.to_frenet(x,y).station_m
        return station if previous is None else min(self.length,max(float(previous),station))

    def find_global_position(self,p,l):return self.from_frenet(p,l)

    def find_nominal_lane(self,p):
        point=Point(self.point(p))
        lane=min((self._lanelets[key] for key in self.route_ids),
            key=lambda item:(item.polygon.distance(point),item.centerline.distance(point)))
        return lane.lanelet_id,float(lane.centerline.project(point))

    @lru_cache(maxsize=8192)
    def get_route_section(self,p):
        pose=self.from_frenet(p);base=footprint(pose,self.vehicle)
        lane,_=self.find_nominal_lane(p)
        if base.difference(self.corridor).area > 1e-6:
            return SimpleNamespace(l_left=(1.,),l_right=(-1.,),nominal_lanelet_id=lane,
                basis='NO_WHOLE_BODY_CORRIDOR_AT_REFERENCE_POSE')
        coords=np.asarray(base.exterior.coords)[:-1]
        normal=np.array([math.sin(pose.heading_rad),-math.cos(pose.heading_rad)])
        def sweep_inside(offset):
            swept=MultiPoint(np.vstack((coords,coords+offset*normal))).convex_hull
            return swept.difference(self.corridor).area <= 1e-6
        def bound(sign):
            low,high=0.,self.maximum_offset_m
            if sweep_inside(sign*high):return sign*high
            for _ in range(16):
                middle=(low+high)/2
                if sweep_inside(sign*middle):low=middle
                else:high=middle
            return sign*low
        return SimpleNamespace(l_left=(bound(-1),),l_right=(bound(1),),nominal_lanelet_id=lane,
            basis='CONNECTED_TRANSLATION_SWEEP_OF_WHOLE_OBB_AT_FIXED_REFERENCE_HEADING')


def footprint(pose,vehicle):
    x,y=float(pose.x),float(pose.y)
    yaw=float(pose.phi if hasattr(pose,'phi') else pose.heading_rad)
    if not all(math.isfinite(v) for v in (x,y,yaw)):raise ValueError('Pose must be finite')
    for name,wanted in (('length',vehicle.length_m),('width',vehicle.width_m)):
        if hasattr(pose,name) and (not math.isfinite(getattr(pose,name)) or abs(getattr(pose,name)-wanted)>1e-9):
            raise ValueError('Pose vehicle dimensions differ from declared geometry')
    c,s=math.cos(yaw),math.sin(yaw)
    return Polygon([(x+c*a-s*b,y+s*a+c*b) for a,b in (
        (-vehicle.length_m/2,-vehicle.width_m/2),(vehicle.length_m/2,-vehicle.width_m/2),
        (vehicle.length_m/2,vehicle.width_m/2),(-vehicle.length_m/2,vehicle.width_m/2))])


@dataclass(frozen=True)
class CrossingHypothesis:
    path_id: str
    guide_station_m: float
    points: tuple
    direction_rad: float
    provenance: str = 'ARTIFICIAL_TRANSVERSE_STATIC_GUIDE_HYPOTHESIS_NOT_VRU_TRUTH'

    def as_dict(self):
        return dict(path_id=self.path_id,guide_station_m=self.guide_station_m,
            points=[list(p) for p in self.points],direction_rad=self.direction_rad,provenance=self.provenance)


def build_crossings(route,lanes,geometry):
    lower=float(route.line.project(Point(lanes[1101].center[0])))-6.
    upper=float(route.line.project(Point(lanes[1201].center[0])))+6.
    result=[]
    for i,station in enumerate(np.arange(geometry['first_station_m'],route.length,geometry['station_spacing_m'])):
        if not lower <= station <= upper:continue
        a,b=np.asarray(route.point(max(0.,station-.5))),np.asarray(route.point(min(route.length,station+.5)))
        tangent=(b-a)/np.linalg.norm(b-a);normal=np.array([-tangent[1],tangent[0]])
        center=np.asarray(route.point(station));half=geometry['crossing_half_length_m']
        ends=[center-half*normal,center+half*normal]
        for sign in (1,-1):
            points=ends if sign == 1 else ends[::-1]
            result.append(CrossingHypothesis(f'HYP{i:02d}_{"plus" if sign == 1 else "minus"}',float(station),
                tuple(tuple(map(float,p)) for p in points),math.atan2(sign*normal[1],sign*normal[0])))
    if not result:raise ValueError('No map-derived crossing hypotheses')
    return tuple(result)


@dataclass(frozen=True)
class StaticSceneContext:
    static_map: StaticMap
    route: StaticRoute
    corridor: object
    junction: object
    interaction_region: object
    conflict_region: object
    hypotheses: tuple
    goal: object
    settings: FRSConfig
    _visibility: dict
    input_sha256: object
    crossing_geometry: object

    @property
    def visibility_config(self):return deepcopy(self._visibility)

    def ego_footprint(self,state):return footprint(state,self.settings.vehicle)

    def check_pose(self,state):
        outside=float(self.ego_footprint(state).difference(self.corridor).area)
        return dict(passed=outside<=1e-6,outside_area_m2=outside,scope='WHOLE_BODY_POSE_CONTAINMENT')

    def check_trajectory(self,states,times_s):
        states=list(states);times=np.asarray(times_s,float)
        if len(states)<2 or times.ndim!=1 or len(times)!=len(states) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
            raise ValueError('Provide two or more poses with strictly increasing finite timestamps')
        checks=[self.check_pose(state) for state in states]
        step=float(np.max(np.diff(times)))
        sampled=step<=self.settings.control_step_s+1e-9
        return dict(passed=sampled and all(q['passed'] for q in checks),samples=len(checks),
            maximum_outside_area_m2=max(q['outside_area_m2'] for q in checks),
            maximum_sample_step_s=step,sampling_sufficient=sampled,
            scope='SAMPLED_WHOLE_OBB_ROAD_CONTAINMENT_ONLY',continuous_time_proof=False,
            dynamic_collision_check=False)

    def evaluate_goal(self,state):
        from experiments.sixian_pass_through import evaluate_goal
        return evaluate_goal(state,self.ego_footprint(state),self.goal,self.interaction_region,.1)

    def observation_adapter(self,*,scene_uid=None,history_max_age_s=4.):
        from .observations import CausalObservationAdapter
        return CausalObservationAdapter(self.settings,scene_uid=scene_uid,history_max_age_s=history_max_age_s)

    def as_static_dict(self):
        return dict(schema='SIXIAN_FRS_STATIC_CONTEXT_V1',benchmark_id=self.static_map.benchmark_id,
            source_dt_s=self.static_map.source_dt_s,lateral_sign='RIGHT_POSITIVE',
            lanelets=[dict(id=q.lanelet_id,left=q.left,right=q.right,center=q.center,
                predecessor=q.predecessor,successor=q.successor) for q in self.static_map.lanelets.values()],
            route_points_xy_m=self.route.points,corridor=mapping(self.corridor),junction=mapping(self.junction),
            interaction_region=mapping(self.interaction_region),conflict_region=mapping(self.conflict_region),
            hypotheses=[q.as_dict() for q in self.hypotheses],goal=dict(self.goal),
            visibility_config=self.visibility_config,input_sha256=dict(self.input_sha256),
            dynamic_actor_states_included=False,source_csv_opened=False)


def build_scene_context(config_path=None,*,root=None,planner_config=None):
    root=Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
    assets=root/'scene_geometry';path=Path(config_path) if config_path is not None else root/DEFAULT_CONFIG
    config=_read(path);settings=planner_config or FRSConfig();fingerprints={str(path.resolve()):_sha(path)}
    for key,wanted in (('reference_speed_mps',settings.reference_speed_mps),('ego_speed_domain_mps',settings.maximum_speed_mps),
                       ('source_dt_s',settings.sensing_period_s),('planning_period_s',settings.replanning_period_s),
                       ('control_step_s',settings.control_step_s)):
        if abs(float(config[key])-wanted)>1e-10:raise ValueError('Scene/planner parameter mismatch: '+key)
    if config['intersection_task_mode'] != 'B04_PASS_THROUGH_V1':raise ValueError('Expected B04 pass-through task')
    def checked(value,wanted):
        p=Path(value);p=(assets/p).resolve() if not p.is_absolute() else p.resolve()
        if not any(p.is_relative_to(base) for base in (assets.resolve(),Path(config['scene_root']).resolve())) or _sha(p)!=wanted:raise ValueError('Static input path/hash mismatch: '+str(p))
        fingerprints[str(p)]=wanted;return p
    xml=checked(config['xml'],config['expected_sha256']['xml'])
    static_map=read_static_lanelets(xml)
    if len(static_map.lanelets)!=config['expected_lanelet_count'] or abs(static_map.source_dt_s-settings.sensing_period_s)>1e-12:
        raise ValueError('Static map lane count/time step mismatch')
    hard=config['hard_corridor'];soft=config['soft_reference_route']
    if hard['mode']!='CAD_JUNCTION_AND_CONFIRMED_ARMS_V1' or soft['mode']!='FROZEN_XY_REFERENCE_V1':
        raise ValueError('Unsupported static scene specification')
    hard_paths={k:checked(hard[k],hard['expected_sha256'][k]) for k in ('geometry','junction','provenance')}
    soft_paths={k:checked(soft[k],soft['expected_sha256'][k]) for k in ('geometry','provenance')}
    hard_provenance=_read(hard_paths['provenance'])
    if hard_provenance['no_R0_or_VRU_trajectory_read'] is not True:raise ValueError('Hard corridor lacks static provenance')
    for value,wanted in hard_provenance['static_source_sha256'].items():checked(value,wanted)
    soft_provenance=_read(soft_paths['provenance'])
    if (soft_provenance['VRU_used_for_construction'] is not False or soft_provenance['source_times_or_speeds_in_route'] is not False
            or soft_provenance['source_xml_sha256']!=fingerprints[str(xml)]
            or soft_provenance['source_csv_sha256']!=config['expected_sha256']['csv']):
        raise ValueError('R0 spatial provenance mismatch')
    geometry=_read(soft_paths['geometry'])
    if set(geometry)!={'schema_version','coordinate_reference','points_xy_m'} or geometry['schema_version']!='SIXIAN_SOFT_REFERENCE_XY_V1' or geometry['coordinate_reference']!='EXISTING_LOCAL_METRE_COORDINATES':
        raise ValueError('R0 must contain spatial XY only')
    corridor=shape(_read(hard_paths['geometry'])['features'][0]['geometry'])
    junction=shape(_read(hard_paths['junction'])['features'][0]['geometry'])
    if not corridor.is_valid or not junction.is_valid or corridor.is_empty or junction.is_empty:
        raise ValueError('Invalid static hard geometry')
    route_ids=tuple(config['route_lanelet_ids']);lanes=static_map.lanelets
    for a,b in zip(route_ids,route_ids[1:]):
        if b not in lanes[a].successor or np.linalg.norm(np.asarray(lanes[a].center[-1])-lanes[b].center[0])>1e-5:
            raise ValueError('Disconnected static route')
    route=StaticRoute(geometry['points_xy_m'],corridor,settings.vehicle,lanes,route_ids)
    template=(root/config['template']/'frozen_config.json').resolve()
    if not template.is_relative_to(root):raise ValueError('Template outside workspace')
    frozen=_read(template);fingerprints[str(template)]=_sha(template)
    visibility=deepcopy(frozen['visibility_config'])
    if abs(visibility['sensor_range_m']-settings.sensor_range_m)>1e-10:raise ValueError('Sensor range mismatch')
    spatial_keys=('first_station_m','station_spacing_m','crossing_half_length_m','vru_corridor_radius_m')
    crossing_geometry={k:float(frozen['risk_inference_config']['geometry'][k]) for k in spatial_keys}
    if not all(math.isfinite(v) and v>0 for v in crossing_geometry.values()):raise ValueError('Invalid spatial crossing parameters')
    hypotheses=build_crossings(route,lanes,crossing_geometry)
    exit_line=lanes[1201].centerline;station=float(config['goal_distance_into_exit_m'])
    if not 3 < station < exit_line.length-3 or abs(station-15.)>1e-10:
        raise ValueError('This frozen experiment uses the B04 section 15m into the exit')
    p=exit_line.interpolate(station);a=exit_line.interpolate(station-.5);b=exit_line.interpolate(station+.5)
    if abs(config['goal_max_arrival_speed_mps']-settings.maximum_speed_mps)>1e-10:raise ValueError('Unexpected terminal speed cap')
    goal=dict(center_x_m=p.x,center_y_m=p.y,heading_rad=math.atan2(b.y-a.y,b.x-a.x),radius_m=1.,
        heading_tolerance_rad=math.radians(20),minimum_arrival_speed_mps=.5,
        maximum_arrival_speed_mps=settings.maximum_speed_mps,reference_point='MODEL_GEOMETRY_CENTER',
        source='STATIC_B04_LANELET_1201_15M_INSIDE_EXIT_NOT_ACCIDENT_ENDPOINT',evaluation_mode='B04_PASS_THROUGH_V1',
        position_rule='CENTRE_CROSSES_B04_SECTION_WITHIN_LATERAL_TOLERANCE',
        speed_rule='FORWARD_MOTION_WITHIN_PHYSICAL_DOMAIN; no terminal slowdown')
    return StaticSceneContext(static_map,route,corridor,junction,lanes[1101].polygon,
        junction.intersection(corridor),hypotheses,MappingProxyType(goal),settings,visibility,
        MappingProxyType(fingerprints),MappingProxyType(crossing_geometry))
