"""Exact-time JH adapter for the shared 336 geometry/observation interfaces.

JH has no raw frame ID or measured dimensions/body yaw. Those absences remain
explicit; serialization indices, template footprints and heading proxies never
become source facts. Only stdlib CSV is needed in the accepted IO environment.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import math
import json
from pathlib import Path

import numpy as np

from datasets.occlusion_screening import Track
from datasets.sind_controlled_scene import TruthAgent
from datasets.visibility_2d import Body, VisibilityConfig, analyse_pair
from planning_control.controlled_ego_336 import Detection


CLASS_MAP = {'Car':'car', 'Van':'car', 'Bus':'bus', 'Light Truck':'truck',
             'Motorcycle':'motorcycle', 'Tuk-Tuk':'tricycle', 'Bicycle':'bicycle',
             'Pedestrian':'pedestrian'}


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float('nan')


def wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def checked_step(time, origin, dt, tolerance=1e-6):
    step = round((time-origin)/dt)
    if step < 0 or abs(origin+step*dt-time) > tolerance:
        raise ValueError(f'Non-grid JH timestamp {time}, origin={origin}, dt={dt}; no resampling allowed')
    return int(step)


def split_steps(steps):
    return [ii.tolist() for ii in np.split(np.arange(len(steps)), np.flatnonzero(np.diff(steps)!=1)+1) if len(ii)]


def orientation(row, previous, config):
    """Causal orientation proxy; never pretend motion course is body yaw."""
    vx,vy = number(row['speed_x']),number(row['speed_y'])
    if math.isfinite(vx) and math.isfinite(vy) and math.hypot(vx,vy)>=config['minimum_velocity_speed']:
        return math.atan2(vy,vx), 'velocity_course_proxy'
    if previous is not None:
        delta = number(row['frame_time'])-number(previous['frame_time'])
        dx,dy = number(row['world_x'])-number(previous['world_x']), number(row['world_y'])-number(previous['world_y'])
        if (0<delta<=config['maximum_position_difference_gap_s'] and math.isfinite(dx+dy) and
                math.hypot(dx,dy)>=config['minimum_position_displacement']):
            return math.atan2(dy,dx), 'causal_position_difference_course_proxy'
    angle = number(row['Angle'])
    return (wrap(angle),'raw_Angle_course_proxy') if math.isfinite(angle) else (None,'orientation_unavailable')


def scan_source(path, config):
    """One identity/time audit pass, then a complete-context selection pass."""
    video=config['video_id']; life={}; times=set(); count=0; classes=Counter(); invalid=Counter()
    angle_errors=[]; degree_errors=[]; row_counts=Counter(); angle_range=[]
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); header=reader.fieldnames
        required={'video_id','vehicle_id','frame_time','vehicle_type','world_x','world_y','speed_x','speed_y','Angle'}
        if not required<=set(header or []):raise ValueError('JH columns missing: '+str(required-set(header or [])))
        for row in reader:
            if row['video_id'].strip()!=video:continue
            oid=row['vehicle_id'].strip(); t=number(row['frame_time']); count+=1
            if not oid or not math.isfinite(t):raise ValueError('Invalid JH source identity/time')
            times.add(t); kind=row['vehicle_type'].strip(); classes[kind]+=1;row_counts[oid]+=1
            value=life.setdefault(oid,dict(first_time_s=t,last_time_s=t,classes=set(),raw_classes=set()))
            value['first_time_s']=min(t,value['first_time_s']);value['last_time_s']=max(t,value['last_time_s'])
            value['classes'].add(kind);value['raw_classes'].add(row['vehicle_type'])
            for key in ('world_x','world_y','speed_x','speed_y','Angle'):
                if not math.isfinite(number(row[key])):invalid[key]+=1
            vx,vy,a=number(row['speed_x']),number(row['speed_y']),number(row['Angle'])
            if math.isfinite(a):angle_range.append(a)
            if math.isfinite(vx+vy+a) and math.hypot(vx,vy)>=.5:
                h=math.atan2(vy,vx);angle_errors.append(abs(wrap(a-h)));degree_errors.append(abs(wrap(math.radians(a)-h)))
    ordered=sorted(times);dt=config['time']['nominal_dt_s']; result=[]
    for group in config['groups']:
        selected=[group['observer'],group['designated_occluder'],*group['targets']]
        missing=set(selected)-set(life)
        if missing:raise ValueError(f'{group["group_id"]}: IDs absent in exact video {video}: {missing}')
        for oid in selected:
            if len(life[oid]['classes'])!=1:raise ValueError('Conflicting original class for '+oid)
        lo=max(ordered[0],min(life[v]['first_time_s'] for v in selected)-config['context_padding_s'])
        hi=min(ordered[-1],max(life[v]['last_time_s'] for v in selected)+config['context_padding_s'])
        # Decimal source ticks are retained; float rounding only removes arithmetic noise.
        lo,hi=round(lo,8),round(hi,8)
        result.append(dict(**group,start_time_s=lo,end_time_s=hi,rows=[],times=[t for t in ordered if lo-1e-8<=t<=hi+1e-8]))
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for line,row in enumerate(csv.DictReader(f),2):
            if row['video_id'].strip()!=video:continue
            t=number(row['frame_time'])
            for group in result:
                if group['start_time_s']-1e-8<=t<=group['end_time_s']+1e-8:
                    group['rows'].append(dict(row,source_csv_line=line))
    for oid,item in life.items():
        item['classes']=sorted(item['classes']);item['raw_classes']=sorted(item['raw_classes']);item['source_sample_count']=row_counts[oid]
    audit=dict(video_id=video,source_rows=count,source_participants=len(life),source_first_time_s=ordered[0],
        source_last_time_s=ordered[-1],timestamp_interval_counts=dict(Counter(str(round(v,8)) for v in np.diff(ordered))),
        nominal_dt_s=dt,nonfinite_field_counts=dict(invalid),original_columns=header,
        raw_frame_id_present=False,measured_size_columns_present=False,angle_min=min(angle_range),angle_max=max(angle_range),
        angle_radian_course_abs_error_deg_percentiles=dict(zip(['p50','p90','p99','max'],np.percentile(np.rad2deg(angle_errors),[50,90,99,100]).tolist())),
        alternative_degrees_course_error_median_deg=float(np.median(np.rad2deg(degree_errors))),
        angle_is_not_independent_body_yaw=True,unit_status=config['coordinates']['unit_status'])
    return result,life,audit


@dataclass
class JHScene:
    uid: str
    group: dict
    config: dict
    lifetimes: dict
    samples: list
    invalid_rows: list
    raw_rows: list
    times: dict
    frames: dict
    ids: dict
    tracks: dict
    visibility_config: VisibilityConfig
    dt: float
    unit_contract: object | None = None
    geometry_policy: object | None = None

    @classmethod
    def from_package(cls,directory):
        """Reload exact source sidecars; restore segment IDs without raw CSV scan."""
        directory=Path(directory);actual=json.loads((directory.parent/'actual_config.json').read_text(encoding='utf-8'))
        metadata=json.loads((directory/'scene_config.json').read_text(encoding='utf-8'))
        life=json.loads((directory.parent/'source_lifetimes.json').read_text(encoding='utf-8'))
        with (directory/'source_observations.csv').open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
        with (directory/'model_samples.csv').open(encoding='utf-8-sig',newline='') as f:model=list(csv.DictReader(f))
        group=dict(metadata['group'],rows=raw,times=sorted({number(r['frame_time']) for r in raw}))
        scene=cls.from_group(group,life,actual['config'],VisibilityConfig.from_dict(actual['visibility']))
        if scene.uid!=metadata['scene_uid']:raise ValueError('Package source identity changed')
        lookup={(r['original_id'],int(r['analysis_sample_index'])):r for r in model}
        if len(lookup)!=len(scene.samples):raise ValueError('Package model/source sample mismatch')
        for r in scene.samples:
            other=lookup[r['original_id'],r['analysis_sample_index']]
            if max(abs(r['x']-number(other['x'])),abs(r['y']-number(other['y'])),abs(wrap(r['yaw_proxy_rad']-number(other['yaw_proxy_rad']))))>1e-8:
                raise ValueError('Package source pose disagrees with checked model')
            r['commonroad_id']=int(other['commonroad_id'])
        return scene

    @classmethod
    def from_group(cls, group, lifetimes, config, visibility_config, *, unit_contract=None,geometry_policy=None,quality_config=None):
        from datasets.jh_geometry_contract import GeometryPolicy,causal_hold_heading
        policy=geometry_policy or GeometryPolicy()
        if unit_contract is not None and unit_contract.time_factor!=1.0:
            raise ValueError('JH frame_time is declared seconds; rescaling its verified timeline is not supported')
        if config['coordinates'].get('position_scale',1.)!=1. or config['coordinates'].get('velocity_scale',1.)!=1.:
            raise ValueError('Use canonical legacy factors=1 and one coherent UnitContract; independent position/velocity scale settings are not accepted')
        quality=quality_config or dict(causal_heading_window_s=.4,minimum_causal_displacement=.2)
        uid=f"OnSiteVRU__JH__{config['video_id']}__{group['group_id']}__t{group['start_time_s']:.2f}_{group['end_time_s']:.2f}"
        dt=config['time']['nominal_dt_s']; origin=group['start_time_s']; times={}
        for t in group['times']:
            step=checked_step(t,origin,dt,config['time']['grid_tolerance_s'])
            if step in times:raise ValueError('Conflicting same-video timestamp')
            times[step]=t
        ordered=sorted(group['rows'],key=lambda r:(r['vehicle_id'].strip(),number(r['frame_time'])))
        ids={oid:i+1 for i,oid in enumerate(sorted({r['vehicle_id'].strip() for r in ordered},key=lambda v:(not v.isdecimal(),int(v) if v.isdecimal() else v)))}
        samples=[];invalid=[];frames=defaultdict(dict); previous={}; seen=set();tracks_by_id=defaultdict(list);past=defaultdict(list);held={}
        for raw in ordered:
            oid=raw['vehicle_id'].strip(); t=number(raw['frame_time']); key=(oid,t)
            if key in seen:raise ValueError(f'Duplicate exact JH identity/time {key}')
            seen.add(key); kind=raw['vehicle_type'].strip();model=dict(raw)
            if unit_contract is not None:
                for keys,power in [(('world_x','world_y'),0),(('speed_x','speed_y'),1),(('acc_x','acc_y'),2),(('Jerk_x','Jerk_y'),3)]:
                    for field in keys:
                        if field in raw:model[field]=str(float(unit_contract.convert(number(raw[field]),power)))
            if oid in previous and abs(t-number(previous[oid]['frame_time'])-dt)>config['time']['grid_tolerance_s']:
                past[oid]=[];held.pop(oid,None)
            xy=[number(model['world_x']),number(model['world_y'])]
            if policy.orientation_mode=='raw_angle':
                angle=number(model['Angle']);yaw=wrap(angle) if math.isfinite(angle) else None;heading_source='raw_Angle_course_proxy'
            elif policy.orientation_mode=='causal_hold':
                yaw,heading_source,reliable=causal_hold_heading(model,past[oid],quality,held.get(oid))
                if reliable:held[oid]=yaw
            else:yaw,heading_source=orientation(model,previous.get(oid),config['orientation'])
            previous[oid]=model;past[oid].append(model)
            past[oid]=[r for r in past[oid] if t-number(r['frame_time'])<=quality['causal_heading_window_s']+1e-8]
            if yaw is not None and oid==group['observer']:yaw=wrap(yaw+policy.observer_yaw_offset_rad)
            reason=[]
            if kind not in CLASS_MAP or kind not in config['dimensions']['templates']:reason.append('unmapped_original_class')
            if not np.isfinite(xy).all():reason.append('missing_position')
            if yaw is None:reason.append('missing_orientation_proxy')
            step=checked_step(t,origin,dt,config['time']['grid_tolerance_s'])
            if reason:
                invalid.append(dict(raw,invalid_geometry_reasons=reason,analysis_sample_index=step));continue
            length,width=[v*policy.size_multiplier for v in config['dimensions']['templates'][kind]];canonical=CLASS_MAP[kind]
            measured_xy=list(xy)
            if oid==group['observer']:
                xy=(np.asarray(xy)+policy.observer_centre_bias*np.array([math.cos(yaw),math.sin(yaw)])).tolist()
            vx,vy=number(model['speed_x']),number(model['speed_y'])
            sample=dict(raw,scene_uid=uid,original_id=oid,analysis_sample_index=step,cr_time_step=step,
                original_time_s=t,original_frame_id=None,canonical_class=canonical,original_class=kind,
                source_namespace='pedestrian' if canonical=='pedestrian' else 'vehicle',simulation_actor_id=ids[oid],
                x=xy[0],y=xy[1],vx=vx,vy=vy,yaw_proxy_rad=yaw,orientation_source=heading_source,
                length=length,width=width,dimensions_source='class_template_not_measured',
                angle_course_difference_deg=math.degrees(wrap(number(raw['Angle'])-math.atan2(vy,vx))) if math.isfinite(vx+vy+number(raw['Angle'])) and math.hypot(vx,vy)>=.5 else None)
            if unit_contract is not None:
                sample.update(unit_status=unit_contract.status,length_unit=unit_contract.length_unit,
                    measurement_center_x=measured_xy[0],measurement_center_y=measured_xy[1],
                    model_center_bias=policy.observer_centre_bias if oid==group['observer'] else 0.,
                    ax=number(model.get('acc_x')),ay=number(model.get('acc_y')),jerk_x=number(model.get('Jerk_x')),jerk_y=number(model.get('Jerk_y')),
                    dynamic_reference='geometry_center_assumption_not_measured_CG',
                    velocity_acceleration_reference='projected_detection_box_center',
                    footprint_bias_is_geometry_only=bool(oid==group['observer'] and policy.observer_centre_bias))
            samples.append(sample);tracks_by_id[oid].append(sample);frames[step][oid]=sample
        tracks={}
        for oid,rr in tracks_by_id.items():
            ns=rr[0]['source_namespace']; metadata=dict(lifetimes[oid],orientation='motion_course_proxy',dimensions='class_template')
            track=Track(ns,oid,np.array([r['analysis_sample_index'] for r in rr]),np.array([r['original_time_s'] for r in rr]),
                np.array([[r['x'],r['y']] for r in rr]),np.array([[r['vx'],r['vy']] for r in rr]),np.array([r['yaw_proxy_rad'] for r in rr]),
                np.array([r['length'] for r in rr]),np.array([r['width'] for r in rr]),sorted({r['canonical_class'] for r in rr}),metadata,
                ['template_dimensions','orientation_proxy']+(['source_track_has_gaps'] if np.any(np.diff([r['analysis_sample_index'] for r in rr])!=1) else []))
            tracks[oid]=track
        return cls(uid,group,config,lifetimes,samples,invalid,group['rows'],times,dict(frames),ids,tracks,visibility_config,dt,unit_contract,policy)

    def bodies(self, step):
        return {r.get('commonroad_id',self.ids[oid]):Body.rectangle(r.get('commonroad_id',self.ids[oid]),(r['x'],r['y']),r['yaw_proxy_rad'],r['length'],r['width'],
            self.visibility_config,original_id=oid,namespace=r['source_namespace'],agent_type=r['canonical_class'])
            for oid,r in self.frames.get(step,{}).items()}

    def background(self, step, exclude_original_ids=()):
        """Same TruthAgent interface as 336, with explicit ego exclusion, no magic ID."""
        return {oid:TruthAgent(body,**{k:self.frames[step][body.original_id][k] for k in ('vx','vy')},
                    ax=self.frames[step][body.original_id].get('ax',0.),ay=self.frames[step][body.original_id].get('ay',0.))
                for oid,body in self.bodies(step).items() if body.original_id not in exclude_original_ids}

    def presence(self, oid, step):
        t=self.times[step]; life=self.lifetimes[oid]
        if oid in self.frames.get(step,{}):return 'observed'
        if t<life['first_time_s']-1e-8:return 'not_yet_entered'
        if t>life['last_time_s']+1e-8:return 'source_trajectory_ended'
        return 'missing_observation_or_invalid_geometry'

    def controller_detections(self, observer, background, step):
        """Visibility-gated frozen Detection packets; no scene/future object crosses."""
        bodies={key:value.body for key,value in background.items()}
        if observer.commonroad_id in bodies:raise ValueError('Controlled observer duplicated in JH background')
        all_bodies={**bodies,observer.commonroad_id:observer};detections=[]
        for oid,agent in background.items():
            pair=analyse_pair(observer,agent.body,all_bodies,self.visibility_config)
            if not pair['visible_samples']:continue
            b=agent.body
            if not math.isfinite(agent.vx+agent.vy):continue
            detections.append(Detection(self.uid,'OnSiteVRU_JH_'+b.namespace,b.original_id,b.agent_type,
                self.times[step],step,float(b.center[0]),float(b.center[1]),agent.vx,agent.vy,b.yaw,b.length,b.width))
        return detections


def export_pb(scene, output):
    """Public native IO; empty road network explicitly means unregistered map."""
    if scene.unit_contract is not None:scene.unit_contract.require_metric('CommonRoad SI export')
    from commonroad.common.file_reader import CommonRoadFileReader
    from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
    from commonroad.common.util import FileFormat
    from commonroad.geometry.obstacle_shapes.rect_obstacle_shape import RectObstacleShape
    from commonroad.planning.planning_problem import PlanningProblemSet
    from commonroad.prediction.prediction import TrajectoryPrediction
    from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
    from commonroad.scenario.scenario import Scenario, ScenarioID, Tag
    from commonroad.scenario.state import InitialState, CustomState
    from commonroad.scenario.trajectory import Trajectory
    from commonroad.common.common_scenario import FileInformation

    scenario=Scenario(scene.dt,ScenarioID(country_id='CHN',map_name='JH'+scene.group['group_id'],map_id=1,configuration_id=1),
        tags={Tag.URBAN},file_information=FileInformation(author='JH original-scene adapter',source=scene.uid+'; NO VALIDATED ROAD MAP'))
    output=Path(output);output.mkdir(parents=True,exist_ok=True);mapping=[];refs=[]
    next_segment_id=max(scene.ids.values())+1
    for oid,track in scene.tracks.items():
        source={r['analysis_sample_index']:r for r in scene.samples if r['original_id']==oid}
        for segment_index,ii in enumerate(split_steps(track.frames)):
            states=[]
            for i in ii:
                r=source[int(track.frames[i])];speed=math.hypot(r['vx'],r['vy'])
                if not math.isfinite(speed):speed=0.0 # Explicit IO-only placeholder; never a new source measurement.
                states.append(dict(time_step=int(track.frames[i]),position=track.xy[i],orientation=wrap(track.yaw[i]),
                    velocity=speed,slip_angle=wrap(math.atan2(r['vy'],r['vx'])-track.yaw[i]) if math.isfinite(r['vx']+r['vy']) and speed>0 else 0.,acceleration=0.,yaw_rate=0.))
            shape=RectObstacleShape(length=float(track.length[ii[0]]),width=float(track.width[ii[0]]))
            initial=InitialState(**states[0]); following=[CustomState(**s) for s in states[1:]]
            prediction=TrajectoryPrediction(Trajectory(following[0].time_step,following),shape) if following else None
            sim_id=scene.ids[oid] if segment_index==0 else next_segment_id
            if segment_index:next_segment_id+=1
            kind=track.classes[0]
            obstacle_type=ObstacleType(kind) if kind in {v.value for v in ObstacleType} else ObstacleType.UNKNOWN
            obstacle=DynamicObstacle(sim_id,obstacle_type,shape,initial,prediction);scenario.add_objects(obstacle)
            m=dict(scene_uid=scene.uid,recording='OnSiteVRU JH '+scene.config['video_id'],source_namespace=track.namespace,
                original_id=oid,simulation_actor_id=scene.ids[oid],commonroad_id=sim_id,segment_index=segment_index,
                original_agent_type=kind,original_class=scene.lifetimes[oid]['classes'][0],commonroad_type=obstacle_type.value,
                commonroad_type_reduced=obstacle_type.value!=kind,
                initial_time_step=states[0]['time_step'],final_time_step=states[-1]['time_step'],sample_count=len(ii),
                first_time_s=float(track.times[ii[0]]),last_time_s=float(track.times[ii[-1]]),length=shape.length,width=shape.width,
                dimensions_source='class_template_not_measured',orientation_source='explicit_per_sample_course_proxy',
                acceleration_yaw_rate_semantics='IO placeholders zero; raw measured accelerations remain in samples CSV',
                missing_velocity_placeholder_count=sum(not math.isfinite(source[int(track.frames[i])]['vx']+source[int(track.frames[i])]['vy']) for i in ii))
            mapping.append(m);refs.extend((sim_id,states[j],source[int(track.frames[i])]) for j,i in enumerate(ii))
            for i in ii:source[int(track.frames[i])]['commonroad_id']=sim_id
    writer=CommonRoadFileWriter(scenario,PlanningProblemSet(),file_format=FileFormat.PROTOBUF)
    mp=output/'unregistered_empty_map.pb';dp=output/'original_dynamic.pb'
    if mp.exists() or dp.exists():raise FileExistsError('Refusing to overwrite JH package PB')
    writer.write_map_to_file(str(mp),overwrite_existing_file=OverwriteExistingFile.SKIP)
    writer.write_dynamic_to_file(str(dp),overwrite_existing_file=OverwriteExistingFile.SKIP)
    loaded=CommonRoadFileReader(filename_map=str(mp),filename_dynamic=str(dp)).open_map_dynamic()
    checked=0;max_error=0.;lookup={o.obstacle_id:o for o in loaded.dynamic_obstacles}
    if len(lookup)!=len(mapping) or abs(loaded.dt-scene.dt)>1e-12:raise ValueError('PB roundtrip identity/dt changed')
    for oid,state,r in refs:
        obj=lookup[oid];other=obj.state_at_time(state['time_step']);occ=obj.occupancy_at_time(state['time_step'])
        if other is None or occ is None:raise ValueError('PB source state disappeared')
        err=max(float(np.max(np.abs(other.position-state['position']))),abs(wrap(other.orientation-state['orientation'])),abs(other.velocity-state['velocity']))
        polygon=Body.rectangle(oid,(r['x'],r['y']),r['yaw_proxy_rad'],r['length'],r['width'],scene.visibility_config).polygon
        err=max(err,polygon.hausdorff_distance(occ.shapely_object));max_error=max(max_error,err);checked+=1
        if err>1e-7:raise ValueError('PB pose/geometry differs from JH sample')
    for m in mapping:
        o=lookup[m['commonroad_id']]
        if o.state_at_time(m['initial_time_step']-1) is not None or o.state_at_time(m['final_time_step']+1) is not None:
            raise ValueError('PB extended actual lifetime')
    return mapping,dict(native_pb_reread_passed=True,checked_source_observations=checked,maximum_pose_geometry_error=max_error,
        participant_count=len(scene.tracks),dynamic_segment_count=len(mapping),lanelet_count=len(loaded.lanelet_network.lanelets),
        map_status='EMPTY UNREGISTERED ROAD NETWORK; no validated JH map asserted',dt_s=loaded.dt,raw_frame_id_present=False)
