"""Evaluator-side CSV replay and sensing. Never passed to the controller.

Original ego is read only at t=0. Background reconstruction is interpolated
through9.12s, followed by the already declared last-state CV continuation to20s.
"""
from dataclasses import asdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def line(stream,value):stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')


class ReplayEvaluator:
    def __init__(self,scene,config_path=None):
        from .scene_adapter import DEFAULT_CONFIG
        from planning_control.controlled_ego_336 import initialize_ego
        from datasets.visibility_2d import VisibilityConfig
        self.root=Path(__file__).resolve().parents[2];self.static=scene
        config_path=Path(config_path) if config_path else self.root/DEFAULT_CONFIG
        self.source=json.loads(config_path.read_text(encoding='utf-8-sig'))
        source_csv=Path(self.source['csv'])
        if not source_csv.is_absolute():source_csv=Path(self.source['scene_root'])/source_csv
        self.csv_path=source_csv
        if hashlib.sha256(source_csv.read_bytes()).hexdigest()!=self.source['expected_sha256']['csv']:
            raise ValueError('Evaluator source CSV hash mismatch')
        xml=Path(self.source['xml'])
        if not xml.is_absolute():xml=self.root/'scene_geometry'/xml
        self.shapes={}
        for node in ET.parse(xml).getroot().findall('dynamicObstacle'):
            self.shapes[int(node.get('id'))]=(float(node.findtext('shape/rectangle/length')),
                float(node.findtext('shape/rectangle/width')),node.findtext('type'))
        tracks={key:[] for key in (5002,5003,5004)};initial=None
        with source_csv.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                key=int(row['obstacle_id']);t=float(row['time_s'])
                if key==5001:
                    if abs(t)<1e-10:initial=[float(row[k]) for k in ('x_m','y_m','vx_mps','vy_mps','orientation_rad')]
                    continue
                if key in tracks:tracks[key].append([t]+[float(row[k]) for k in ('x_m','y_m','vx_mps','vy_mps','orientation_rad')])
        self.tracks={key:np.asarray(sorted(values),float) for key,values in tracks.items()}
        if initial is None:raise ValueError('Missing initial ego state')
        for values in self.tracks.values():
            values[:,5]=np.unwrap(values[:,5])
            if abs(values[-1,0]-9.12)>1e-8 or not np.allclose(np.diff(values[:,0]),.04,atol=1e-9):
                raise ValueError('Unexpected reconstruction time support')
        self.visibility=VisibilityConfig.from_dict(scene.visibility_config)
        # The latest common Full/EM runner uses sensed_detections directly:
        # at least one eligible unblocked contour sample yields a measurement.
        self.measurement_rule=self.source.get('measurement_rule','any_contour')
        from .planning_config import vehicle_model
        self.vehicle=vehicle_model(scene.settings)
        length,width,_=self.shapes[5001]
        self.initial=initialize_ego(*initial,length,width,scene.route,self.vehicle)
        self.scene_uid='CHN_SixianFullMap-1__FRS_INDEPENDENT_CLOSED_LOOP'

    def background(self,time_s):
        from datasets.visibility_2d import Body
        if not 0<=time_s<=20.+1e-8:raise ValueError('Evaluator replay support exceeded')
        result={}
        for key,values in self.tracks.items():
            if time_s<=values[-1,0]+1e-8:
                x,y,vx,vy,yaw=[float(np.interp(time_s,values[:,0],values[:,column])) for column in range(1,6)]
            else:
                t,x,y,vx,vy,yaw=values[-1];x+=vx*(time_s-t);y+=vy*(time_s-t)
            length,width,kind=self.shapes[key]
            body=Body.rectangle(key,(x,y),yaw,length,width,self.visibility,original_id=str(key),namespace='vehicle',agent_type=kind)
            result[key]=SimpleNamespace(body=body,vx=float(vx),vy=float(vy))
        return result

    def ego_body(self,state):
        from datasets.visibility_2d import Body
        return Body.rectangle(6001,(state.x,state.y),state.phi,state.length,state.width,self.visibility,
            original_id='5001',namespace='controlled_ego',agent_type='car')

    def sense(self,state,now):
        from datasets.jh_closed_loop_scene import sensed_detections
        diagnostics={};free_space={}
        detections,_=sensed_detections(self.ego_body(state),self.background(now),self.visibility,
            self.scene_uid,round(now/.04),now,'5002',namespace_prefix='Sixian_',diagnostics=diagnostics,free_space_output=free_space)
        if self.measurement_rule=='center_los':
            detections=tuple(d for d in detections if diagnostics[d.original_id]['center_in_range'] and
                diagnostics[d.original_id]['center_in_fov'] and not diagnostics[d.original_id]['center_los_blocked'])
        elif self.measurement_rule!='any_contour':raise ValueError('Unsupported sensing rule')
        self.last_free_space=free_space['observation'] if self.measurement_rule=='any_contour' else None
        return detections,diagnostics

    def evaluate(self,state,now):
        body=self.ego_body(state).polygon;background=self.background(now)
        hits=[key for key,value in background.items() if body.intersection(value.body.polygon).area>1e-6]
        gap=min(body.distance(value.body.polygon) for value in background.values())
        goal=self.static.evaluate_goal(state);road=self.static.check_pose(state)
        return dict(time_s=now,**asdict(state),collision_ids=hits,minimum_gap_m=gap,
            outside_area_m2=road['outside_area_m2'],task_completed=goal['task_completed'])


def run_closed_loop(output,*,duration_s=2.,config_path=None,planner_config=None,hidden_config=None,planning_config=None):
    from .scene_adapter import build_scene_context
    from .controller import FRSController
    from planning_control.controlled_ego_336 import ObservationMemory,propagate
    if not math.isfinite(duration_s) or not 0<duration_s<=20 or abs(duration_s/.01-round(duration_s/.01))>1e-7:
        raise ValueError('Duration must align with0.01s and stay within20s')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    static=build_scene_context(config_path,planner_config=planner_config);evaluator=ReplayEvaluator(static,config_path)
    controller=FRSController(static,hidden_config=hidden_config,planning_config=planning_config)
    memory=ObservationMemory(controller.world.config.stale_track_age_s);state=evaluator.initial
    write(output/'initialization.json',dict(initial_ego=asdict(state),goal=dict(static.goal),
        ego_settings=asdict(static.settings),planning_config=controller.config.as_dict(),
        hidden_config=controller.world.config.as_dict(),sensing_config=static.visibility_config,
        measurement_rule=evaluator.measurement_rule,
        free_space_sensor_model='IDEAL_CONTINUOUS_DEPTH_SHARED_OPACITY_V1' if evaluator.measurement_rule=='any_contour' else None,
        shared_sensor_source_sha256={name:hashlib.sha256((evaluator.root/name).read_bytes()).hexdigest() for name in
            ('datasets/depth_free_space.py','datasets/jh_closed_loop_scene.py',
             'planning_control/free_space_observation.py','planning_control/controlled_ego_336.py')},
        controller_source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).resolve().parent.glob('*.py')},
        source_csv_evaluator_only=str(evaluator.csv_path),
        background_support='Reconstructed0-9.12s; declared last-state CV9.12-20s',
        no_future_observation_conditioning=True,computation_mode='OFFLINE_PAUSED_SIMULATION',
        experiment_scope='Independent FRS integration validation; no common-prefix Full/EM comparison'))
    rows=[evaluator.evaluate(state,0.)];controls=[];stop_reason='DURATION_LIMIT';first_seen={}
    with gzip.open(output/'inputs.jsonl.gz','wt',encoding='utf-8') as input_stream,gzip.open(output/'visibility.jsonl.gz','wt',encoding='utf-8') as visible_stream:
        for index in range(round(duration_s/.01)):
            now=round(index*.01,10);measurements=()
            if index%4==0:
                measurements,diagnostics=evaluator.sense(state,now);memory.update(measurements,free_space=evaluator.last_free_space)
                line(visible_stream,dict(time_s=now,pairs=diagnostics))
                for d in measurements:first_seen.setdefault(d.original_id,now)
            packet=memory.packet(scene_uid=evaluator.scene_uid,ego=state,source_time_s=now,
                sim_time_s=now,source_left_frame=index//4,measurements=measurements)
            line(input_stream,asdict(packet));input_stream.flush()
            write(output/'progress.json',dict(stage='CONTROL_REQUEST',source_time_s=now,
                requested_duration_s=duration_s,executed_steps=len(rows)-1,planning_requests=len(controller.plans)))
            decision=controller.command(packet)
            write(output/'plans.json',controller.plans)
            if not decision.certified:
                stop_reason='NO_CERTIFIED_ACTION';controls.append(dict(time_s=now,executed=False,
                    mode=decision.mode,reason=decision.reason));break
            after=propagate(state,decision.control,.01,evaluator.vehicle,static.route)
            controls.append(dict(time_s=now,executed=True,mode=decision.mode,certified=decision.certified,
                observation_cutoff_s=decision.observation_cutoff_s,snapshot_sha256=decision.snapshot_sha256,
                control=asdict(decision.control),before=asdict(state),after=asdict(after)))
            state=after;row=evaluator.evaluate(state,round(now+.01,10));rows.append(row)
            if index%20==0:
                write(output/'states.json',rows);write(output/'controls.json',controls)
            if row['collision_ids']:stop_reason='COLLISION';break
            if row['outside_area_m2']>1e-6:stop_reason='ROAD_DEPARTURE';break
            if row['task_completed']:stop_reason='B04_PASSED';break
            if index%20==0:print('FRS_STEP',index,'t',now,'mode',decision.mode,flush=True)
    write(output/'states.json',rows);write(output/'controls.json',controls);write(output/'plans.json',controller.plans)
    summary=dict(end_time_s=rows[-1]['time_s'],stop_reason=stop_reason,task_completed=rows[-1]['task_completed'],
        executed_control_steps=sum(c['executed'] for c in controls),planning_requests=len(controller.plans),
        accepted_independent_plans=sum(p['normal_plan_accepted'] for p in controller.plans),
        certified_braking_requests=sum(p['mode']=='CERTIFIED_BRAKE' for p in controller.plans),
        uncertified_actions_executed=0,forbidden_future_observation_calls=sum(p['forbidden_future_observation_calls'] for p in controller.plans),
        collision_steps=sum(bool(r['collision_ids']) for r in rows),
        maximum_outside_area_m2=max(r['outside_area_m2'] for r in rows),minimum_gap_m=min(r['minimum_gap_m'] for r in rows),
        maximum_abs_jerk_mps3=max((abs(b['a']-a['a'])/.01 for a,b in zip(rows,rows[1:])),default=0),
        initial_speed_mps=rows[0]['v'],reference_speed_mps=static.settings.reference_speed_mps,
        first_detection_times_s=first_seen,offline_simulation=True,compute_delay_applied=False)
    write(output/'summary.json',summary)
    write(output/'progress.json',dict(stage='FINISHED',source_time_s=rows[-1]['time_s'],requested_duration_s=duration_s,
        stop_reason=stop_reason,executed_steps=summary['executed_control_steps'],planning_requests=len(controller.plans)))
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary
