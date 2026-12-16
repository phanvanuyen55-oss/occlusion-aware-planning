"""Headless, fixed-protocol first JH01 ego-closed-loop module comparison."""
from __future__ import annotations
import argparse
from collections import defaultdict
from copy import deepcopy
import csv
from dataclasses import asdict,replace
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from shapely import wkt
from shapely.ops import unary_union
from shapely.geometry import Point
from datasets.jh_geometry_contract import GeometryPolicy,verify_publisher_units
from datasets.jh_scene import JHScene
from datasets.jh_closed_loop_scene import ReplayEnvironment,sensed_detections,visibility_row,terminal_event
from datasets.jh_original_audit import overlap_rows
from datasets.sind_case_visibility import full_occlusion_intervals
from datasets.sind_native_commonroad import sha256,environment_inventory
from four.dynamic_hocbf import constraint_residual
from planning_control.controlled_ego_336 import (SpatialRoute,ObservationMemory,
    initialize_ego,propagate,DemoSpeedPathController,EgoState)
from planning_control.jh_closed_loop import RiskSpeedPlanner,execution_command,dynamic_rows,QPWorker
from scripts.audit_jh_original_scenes import save_json,save_csv,protected_inventory

METHODS=[('without_hocbf','风险感知控制模块验证：无HOCBF'),('with_hocbf','风险感知控制模块验证：有HOCBF')]


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def make_scene(cfg,*,case_options=None):
    package=ROOT/cfg['source_package'];original=load(package.parent/'actual_config.json')
    source=original['source'] if case_options is None else case_options['source_csv']
    source_hash=original['source_sha256'] if case_options is None else case_options['source_sha256']
    if sha256(Path(source))!=source_hash:raise ValueError('Raw JH CSV hash changed')
    if source_hash!=original['source_sha256']:raise ValueError('Source CSV does not match the scene package')
    unit_cfg=load(ROOT/cfg['unit_evidence_config']) if case_options is None else case_options['unit_evidence']
    units,evidence=verify_publisher_units(unit_cfg,source_hash)
    baseline=JHScene.from_package(package)
    group,scene_config,visibility,policy=baseline.group,baseline.config,baseline.visibility_config,GeometryPolicy()
    if case_options is not None:
        from planning_control.four_method_case import configure_package
        group,scene_config,visibility,policy=configure_package(baseline,case_options)
    scene=JHScene.from_group(group,baseline.lifetimes,scene_config,visibility,
        unit_contract=units,geometry_policy=policy,quality_config=unit_cfg['quality'])
    if case_options is None and (scene.config['video_id'],scene.group['observer'],scene.group['designated_occluder'],scene.group['targets'])!=('C00021','276','257',['266']):
        raise ValueError('Wrong JH scene/roles, no ID or recording substitution')
    vehicle_cfg=load(ROOT/cfg['vehicle_and_path_config']) if case_options is None else case_options['vehicle_and_path']
    ego='276' if case_options is None else case_options['roles']['ego_id']
    track=scene.tracks[ego];route=SpatialRoute(track.xy,**{k:vehicle_cfg['path'][k] for k in ('duplicate_distance_m','arc_resample_spacing_m')})
    return scene,route,vehicle_cfg,evidence,source


def initialize(scene,route,vehicle,cfg,*,ego_id='276'):
    start=cfg['takeover']['source_time_s'];matches=[s for s,t in scene.times.items() if abs(t-start)<1e-7]
    if len(matches)!=1:raise ValueError('Fixed takeover time not an exact source timestamp')
    step=matches[0];row=scene.frames[step][ego_id]
    state=initialize_ego(row['x'],row['y'],row['vx'],row['vy'],row['yaw_proxy_rad'],row['length'],row['width'],route,vehicle)
    return step,state


def warmup(scene,env,route,vehicle,cfg,start_step,*,ego_id='276',target_id='266',history_start_s=None,relation=None):
    memory=ObservationMemory(cfg['takeover']['memory_horizon_s']);measurements=[];visibility=[]
    start=scene.times[start_step]
    for step in sorted(s for s in scene.times if s<start_step and ego_id in scene.frames.get(s,{}) and (history_start_s is None or scene.times[s]>=history_start_s-1e-8)):
        row=scene.frames[step][ego_id]
        # Historical sensor pose is the raw proxy, not a dynamics initialization.
        state=EgoState(row['x'],row['y'],math.hypot(row['vx'],row['vy']),row['yaw_proxy_rad'],length=row['length'],width=row['width'])
        observed,pair=sensed_detections(env.ego_body(state),env.background(step),scene.visibility_config,scene.uid,step,scene.times[step],target_id,
            namespace_prefix=getattr(scene,'sensor_namespace_prefix','OnSiteVRU_JH_'))
        memory.update(observed);measurements.extend(asdict(d) for d in observed)
        visibility.append(visibility_row(scene,step,state,pair,target_id,'shared_history','history',start,relation=relation))
    target_history=[d for history in memory.history.values() for d in history if d.original_id==target_id]
    summary=dict(start_analysis_sample_index=start_step,start_original_time_s=start,
        original_frame_id_present=hasattr(scene,'original_frame_id'),history_source_times_s=[r['original_time_s'] for r in visibility],
        effective_history_frames=len(visibility),history_span_s=visibility[-1]['original_time_s']-visibility[0]['original_time_s'] if visibility else 0.,
        history_lead_to_takeover_s=start-visibility[0]['original_time_s'] if visibility else None,
        target_measurement_count=len(target_history),target_last_visible_time_s=target_history[-1].measurement_time_s if target_history else None,
        two_second_history_condition_met=bool(visibility and start-visibility[0]['original_time_s']>=2.),
        target_history_initialized_legally=True,pre_occlusion_target_history_available=bool(target_history),
        occlusion_left_truncated_by_original_ego_entry=True,
        limitation='Original ego first exists at 147.32; do not fabricate earlier sensor poses or hidden target observations. Original 148.92 reveal is reference only.')
    if relation is not None:
        summary.update(configured_ego_original_id=ego_id,configured_target_original_id=target_id,
            history_requested_start_s=history_start_s,
            limitation=f'Use only raw existing poses of ego {ego_id} and legal target {target_id} measurements. Available ego begins at {float(scene.tracks[ego_id].times[0])}; no fabricated earlier history or observation switch.')
    return memory,measurements,visibility,summary


def state_row(method,state,source_time,start,left_step,**extra):
    return dict(method=method,original_time_s=float(source_time),simulation_time_s=float(source_time-start),
        source_left_analysis_sample_index=left_step,original_frame_id=None,
        x_m=state.x,y_m=state.y,speed_mps=state.v,body_yaw_model_rad=state.phi,
        steering_rad=state.steering,slip_angle_rad=state.slip_angle,
        longitudinal_acceleration_mps2=state.a,yaw_rate_radps=state.omega,
        path_progress_m=state.p_e,**extra)


def statistics(values):
    a=np.asarray(values,dtype=float)
    return dict(mean_ms=float(np.mean(a)*1000),p95_ms=float(np.percentile(a,95)*1000),max_ms=float(np.max(a)*1000),samples=len(a)) if len(a) else dict(mean_ms=None,p95_ms=None,max_ms=None,samples=0)


def public_visibility(rows):
    return [{k:v for k,v in r.items() if k not in ('source_frame_id','global_time_s','target_source_first_frame')} for r in rows]


def public_events(events):
    def translate(value):
        if isinstance(value,list):return [translate(v) for v in value]
        if isinstance(value,dict):return {k.replace('source_frame','analysis_sample_index'):translate(v) for k,v in value.items()}
        return value
    return [translate(e) for e in events]


def run_method(method,label,scene,route,env,cfg,vehicle_cfg,start_step,initial,memory,history,region,output):
    directory=output/method;directory.mkdir()
    vehicle=vehicle_cfg['vehicle'];path=vehicle_cfg['path'];start=scene.times[start_step]
    planner=RiskSpeedPlanner(route,vehicle,path,cfg['risk'])
    terminal=DemoSpeedPathController(route,vehicle,path,dict(target_speed_mps=cfg['risk']['free_speed_mps']))
    worker=QPWorker(ROOT,cfg['hocbf'],vehicle,directory/'qp_worker_stderr.txt') if method=='with_hocbf' else None
    worker_info=worker.info if worker else None;state=initial
    states=[state_row(method,state,start,start,start_step,initial_state=True)]
    controls=[];visibility=[];measurements=[];constraints=[];collisions=[];coverage=[];perceptions=[]
    closest=None;termination=None;region_entered=False;region_exited=None;perception_cost=0.
    previous_measurements={};background_checked=0;maximum_bg_error=0.;max_steps=math.ceil(cfg['task']['maximum_duration_s']/.005)
    source_steps=[s for s in sorted(scene.times) if s>=start_step]
    packet_log=(directory/'controller_inputs.jsonl').open('w',encoding='utf-8')
    control_index=0
    def evaluate(now):
        nonlocal closest,region_entered,region_exited
        nearest,hits=env.evaluate(state,now,cfg['task']['collision_area_tolerance_m2'])
        if nearest and (closest is None or nearest['distance_m']<closest['distance_m']):
            closest=dict(nearest,original_time_s=now,simulation_time_s=now-start)
        occupied=env.ego_body(state).polygon.intersection(region).area>cfg['task']['collision_area_tolerance_m2'] if not region.is_empty else False
        if occupied:region_entered=True
        if region_entered and not occupied and region_exited is None:region_exited=now
        if hits:
            collisions.extend(dict(method=method,original_time_s=now,simulation_time_s=now-start,**h) for h in hits)
        return terminal_event(now,start,hits,terminal.terminal(state),
            region_entered and region_exited is not None and not occupied,cfg['task']['maximum_duration_s'])
    try:
        termination=evaluate(start)
        for ordinal,step in enumerate(source_steps):
            if termination:break
            now=scene.times[step]
            if now-start>cfg['task']['maximum_duration_s']+1e-8:break
            # This is evaluation truth; it never becomes a controller argument.
            background=env.background(step)
            expected={oid:r for oid,r in scene.frames[step].items() if oid!='276'}
            if {a.body.original_id for a in background.values()}!=set(expected):raise ValueError('Background identities changed')
            for agent in background.values():
                r=expected[agent.body.original_id]
                error=max(abs(agent.body.center[0]-r['x']),abs(agent.body.center[1]-r['y']),abs(agent.vx-r['vx']),abs(agent.vy-r['vy']))
                maximum_bg_error=max(maximum_bg_error,error);background_checked+=1
            begin=time.perf_counter()
            detections,pair=sensed_detections(env.ego_body(state),background,scene.visibility_config,scene.uid,step,now,'266')
            memory.update(detections);perception_cost=time.perf_counter()-begin
            perceptions.append(dict(method=method,original_time_s=now,perception_s=perception_cost,
                detection_count=len(detections),background_count=len(background)))
            measurements.extend(dict(method=method,**asdict(d)) for d in detections)
            visibility.append(visibility_row(scene,step,state,pair,'266',method,'closed_loop',start))
            for d in detections:
                old=previous_measurements.get(d.key)
                coverage.append(dict(method=method,original_time_s=now,original_id=d.original_id,
                    estimate_reset_on_allowed_measurement=True,
                    causal_CV_innovation_m=math.hypot(d.x-(old.x+old.vx*(d.measurement_time_s-old.measurement_time_s)),
                        d.y-(old.y+old.vy*(d.measurement_time_s-old.measurement_time_s))) if old else None,
                    initial_track=old is None))
                previous_measurements[d.key]=d
            if ordinal%125==0:print(f'{method}: source {now:.2f}s, progress {state.p_e:.2f}/{route.length:.2f}m',flush=True)
            if ordinal+1==len(source_steps):
                termination=dict(reason='SOURCE_CONTEXT_ENDED',task_completed=False,original_time_s=now,simulation_time_s=now-start,objects=[]);break
            right=source_steps[ordinal+1];right_time=min(scene.times[right],start+cfg['task']['maximum_duration_s'])
            interval=right_time-now
            if right!=step+1 or abs(scene.times[right]-now-scene.dt)>1e-6:
                termination=dict(reason='NECESSARY_SOURCE_TIME_GAP',task_completed=False,original_time_s=now,simulation_time_s=now-start,objects=[]);break
            if interval<=1e-9:break
            n=max(cfg['time']['background_collision_substeps_per_source_interval'],
                math.ceil(interval/min(vehicle['maximum_internal_step_s'],cfg['time']['control_and_integration_max_step_s'])-1e-9))
            dt=interval/n
            for substep in range(n):
                anchor=now+substep*dt;after_time=now+(substep+1)*dt
                packet=memory.packet(scene_uid=scene.uid,ego=state,source_time_s=anchor,
                    sim_time_s=anchor-start,source_left_frame=step,measurements=detections if substep==0 else ())
                begin=time.perf_counter();nominal,plan=planner.command(packet,dt);planning_s=time.perf_counter()-begin
                begin=time.perf_counter();rows=dynamic_rows(packet,nominal.steering,dt,vehicle,planner.margin,cfg['hocbf']);build_s=time.perf_counter()-begin
                lower=max(vehicle['minimum_acceleration_mps2'],-state.v/dt)
                upper=min(vehicle['maximum_acceleration_mps2'],(vehicle['maximum_speed_mps']-state.v)/dt)
                if worker:qp=worker.solve(nominal.acceleration,rows,lower,upper)
                else:qp=dict(acceleration=nominal.acceleration,slack=None,status='not_applied',success=None,
                    fallback=False,failure_reason='',solve_wall_s=0.,round_trip_s=0.,iterations=None,deadline_exceeded=False)
                begin=time.perf_counter();executed,limits=execution_command(state,nominal,qp['acceleration'],dt,vehicle)
                actual_rows=dynamic_rows(packet,executed.steering,dt,vehicle,planner.margin,cfg['hocbf'])
                moved=propagate(state,executed,dt,vehicle,route);effective_a=(moved.v-state.v)/dt
                actuator_s=time.perf_counter()-begin
                if abs(effective_a-executed.acceleration)>1e-7:raise ValueError('Unrecorded dynamics speed clamp')
                residuals=[];soft_residuals=[];active=0
                for before,actual in zip(rows,actual_rows):
                    res=constraint_residual(actual,effective_a);residuals.append(res)
                    soft=constraint_residual(actual,effective_a,qp['slack']) if qp['slack'] is not None else None
                    if soft is not None:soft_residuals.append(soft)
                    is_active=soft is not None and abs(soft)<=cfg['hocbf']['constraint_tolerance'];active+=is_active
                    constraints.append(dict(method=method,control_index=control_index,original_time_s=anchor,
                        simulation_time_s=anchor-start,**actual,
                        qp_A_before_actuator=before['A'],qp_b_before_actuator=before['b'],
                        nominal_residual=constraint_residual(before,nominal.acceleration),
                        qp_raw_residual=constraint_residual(before,qp['acceleration']),
                        actual_raw_residual=res,actual_soft_residual=soft,slack=qp['slack'],
                        constraint_active=is_active,filter_applied=worker is not None,
                        initial_h_violation=actual['h_m']<0,initial_psi1_violation=actual['psi1_mps']<0))
                correction=executed.acceleration-nominal.acceleration
                row=dict(method=method,control_index=control_index,original_time_s=anchor,simulation_time_s=anchor-start,
                    dt_s=dt,source_left_analysis_sample_index=step,source_right_analysis_sample_index=right,
                    previous_executed_acceleration_mps2=state.a,previous_executed_steering_rad=state.steering,
                    before_x_m=state.x,before_y_m=state.y,before_speed_mps=state.v,before_phi_rad=state.phi,
                    nominal_acceleration_mps2=nominal.acceleration,nominal_steering_rad=nominal.steering,
                    qp_acceleration_mps2=qp['acceleration'],actual_acceleration_mps2=effective_a,
                    actual_steering_rad=executed.steering,actual_steering_rate_radps=(executed.steering-state.steering)/dt,
                    control_correction_mps2=correction,hocbf_intervened=bool(worker and abs(correction)>cfg['hocbf']['intervention_tolerance_mps2']),
                    qp_status=qp['status'],qp_success=qp['success'],qp_slack=qp['slack'],qp_fallback=qp['fallback'],
                    qp_failure_reason=qp['failure_reason'],qp_deadline_exceeded=qp['deadline_exceeded'],qp_iterations=qp['iterations'],
                    physical_acceleration_clipped=limits['acceleration_clipped'],physical_steering_clipped=limits['steering_clipped'],
                    active_constraints=active,constraint_count=len(rows),minimum_actual_raw_residual=min(residuals) if residuals else None,
                    minimum_actual_soft_residual=min(soft_residuals) if soft_residuals else None,
                    planning_s=planning_s,constraint_build_s=build_s,qp_solve_s=qp['solve_wall_s'],qp_round_trip_s=qp['round_trip_s'],
                    actuator_s=actuator_s,control_compute_s=planning_s+build_s+qp['round_trip_s']+actuator_s,
                    perception_s=perception_cost if substep==0 else 0.,
                    target_last_measurement_time_s=next((t.last_measurement.measurement_time_s for t in packet.tracks if t.last_measurement.original_id=='266'),None),
                    target_estimate_age_s=next((t.age_s for t in packet.tracks if t.last_measurement.original_id=='266'),None),
                    **{k:v for k,v in plan.items() if k!='explicit_assessments'},explicit_assessments=plan['explicit_assessments'],
                    after_x_m=moved.x,after_y_m=moved.y,after_speed_mps=moved.v,after_phi_rad=moved.phi)
                controls.append(row)
                packet_log.write(json.dumps(dict(control_index=control_index,**asdict(packet)),ensure_ascii=False,allow_nan=False)+'\n')
                state=moved;states.append(state_row(method,state,after_time,start,step,initial_state=False))
                termination=evaluate(after_time);control_index+=1
                if control_index>max_steps:raise ValueError('Time scheduler failed to make progress')
                if termination:break
            if termination:break
        if termination is None:
            termination=dict(reason='SOURCE_CONTEXT_OR_TASK_LIMIT',task_completed=False,original_time_s=states[-1]['original_time_s'],simulation_time_s=states[-1]['simulation_time_s'],objects=[])
    finally:
        packet_log.close()
        if worker:worker.close()
    events=full_occlusion_intervals([*deepcopy(history),*visibility],scene.dt,scene.uid+'__'+method,cfg['task']['visible_confirmation_frames'])
    min_distance=closest['distance_m'] if closest else None
    first=collisions[0] if collisions else None
    timings={k:statistics([r[k] for r in controls]) for k in ('planning_s','constraint_build_s','qp_solve_s','qp_round_trip_s','actuator_s','control_compute_s')}
    timings['perception_s']=statistics([r['perception_s'] for r in perceptions])
    qp_rows=[r for r in controls if method=='with_hocbf' and r['constraint_count']]
    for row in controls:row['control_plus_source_perception_s']=row['control_compute_s']+row['perception_s']
    timings['control_plus_source_perception_s']=statistics([r['control_plus_source_perception_s'] for r in controls])
    earliest=lambda key:min((e[key] for e in events if e.get(key) is not None),default=None)
    summary=dict(method=method,method_name=label,risk_input_type=cfg['risk']['input_type'],
        task_completed=termination['task_completed'],termination_reason=termination['reason'],
        terminal_original_time_s=termination['original_time_s'],terminal_simulation_time_s=termination['simulation_time_s'],
        first_collision_original_id=first['original_id'] if first else None,
        first_collision_original_time_s=first['original_time_s'] if first else None,
        first_collision_simulation_time_s=first['simulation_time_s'] if first else None,
        minimum_all_background_obb_gap_m=min_distance,
        minimum_gap_object_original_id=closest['original_id'] if closest else None,
        passage_time_s=termination['simulation_time_s'] if termination['task_completed'] else None,
        observed_intersection_exit_original_time_s=region_exited,
        final_path_progress_m=state.p_e,reference_route_length_m=route.length,
        maximum_longitudinal_deceleration_mps2=max(0.,-min((r['actual_acceleration_mps2'] for r in controls),default=0.)),
        hocbf_intervention_steps=sum(r['hocbf_intervened'] for r in controls),
        hocbf_intervention_duration_s=sum(r['dt_s'] for r in controls if r['hocbf_intervened']),
        maximum_control_correction_mps2=max((abs(r['control_correction_mps2']) for r in controls),default=0.),
        qp_calls=len(qp_rows),qp_failures=sum(r['qp_fallback'] for r in qp_rows),
        qp_timeouts=sum(r['qp_deadline_exceeded'] or r['qp_status']=='WORKER_TRANSPORT_TIMEOUT' for r in qp_rows),
        actual_hard_constraint_violation_steps=sum(r['minimum_actual_raw_residual'] is not None and r['minimum_actual_raw_residual'] < -cfg['hocbf']['constraint_tolerance'] for r in controls),
        actual_soft_constraint_violation_steps=sum(r['minimum_actual_soft_residual'] is not None and r['minimum_actual_soft_residual'] < -cfg['hocbf']['constraint_tolerance'] for r in controls),
        positive_slack_steps=sum(r['qp_slack'] is not None and r['qp_slack']>cfg['hocbf']['constraint_tolerance'] for r in controls),
        maximum_slack=max((r['qp_slack'] for r in controls if r['qp_slack'] is not None),default=None),
        physical_limit_steps=sum(r['physical_acceleration_clipped'] or r['physical_steering_clipped'] for r in controls),
        source_perception_frames=len(visibility),control_steps=len(controls),
        first_partial_visible_after_hidden_s=earliest('first_partial_visible_time_s'),
        first_any_visible_after_hidden_s=earliest('raw_first_visible_time_s'),
        first_all_contour_visible_after_hidden_s=earliest('first_fully_visible_time_s'),
        stable_any_visible_confirmation_s=earliest('stable_visible_confirmation_time_s'),
        first_braking_original_time_s=next((r['original_time_s'] for r in controls if r['actual_acceleration_mps2']<-.001),None),
        background_source_observations_checked=background_checked,maximum_background_state_error=maximum_bg_error,
        timing=timings)
    flat={k:v for k,v in summary.items() if k!='timing'}
    for name,values in timings.items():
        for stat,value in values.items():flat[name+'_'+stat]=value
    save_json(directory/'summary.json',summary);save_json(directory/'termination.json',termination)
    save_json(directory/'qp_worker_environment.json',worker_info)
    for name,rr in [('states',states),('control_steps',controls),('constraints',constraints),('measurements',measurements),
        ('visibility_frames',public_visibility(visibility)),('full_occlusion_events',public_events(events)),
        ('first_collision',collisions),('measurement_update_jumps',coverage),('perception_timing',perceptions)]:
        save_csv(directory/(name+'.csv'),rr,rename=False)
    save_json(directory/'full_occlusion_events.json',public_events(events))
    return dict(summary=summary,flat=flat,states=states,controls=controls,visibility=visibility,events=events,collisions=collisions)


def plots(output,scene,route,env,region,runs,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Patch
    from matplotlib import font_manager
    if any(f.name=='Microsoft YaHei' for f in font_manager.fontManager.ttflist):plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    colors={'without_hocbf':'#187ba6','with_hocbf':'#b33a68'};start=cfg['takeover']['source_time_s']
    figs=output/'figures';figs.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,8),constrained_layout=True)
    for oid,track in scene.tracks.items():
        if oid not in ('276','257','266'):ax.plot(*track.xy.T,color='.78',lw=.5,alpha=.4,zorder=0)
    ax.plot(*scene.tracks['276'].xy.T,'k--',lw=1.5,label='原276参考轨迹（不参与碰撞）')
    for oid,color in [('257','#e49a30'),('266','#d63032')]:
        xy=scene.tracks[oid].xy;ax.plot(*xy.T,color=color,lw=1.5,label=f'{oid} 原始轨迹');ax.text(*xy[-1],oid,color=color)
    parts=list(region.geoms) if hasattr(region,'geoms') else [region]
    for i,p in enumerate(parts):
        if p.geom_type=='Polygon':ax.add_patch(Patch(np.array(p.exterior.coords),fc='#dfcb64',ec='#af9a25',alpha=.35,label='原轨迹扫掠交汇区域（离线）' if i==0 else None))
    for run in runs:
        method=run['summary']['method'];rr=run['states'];xy=np.array([[r['x_m'],r['y_m']] for r in rr]);color=colors[method]
        ax.plot(*xy.T,c=color,lw=2,label=run['summary']['method_name'])
        if run['collisions']:
            c=run['collisions'][0];ax.scatter(c['intersection_centroid_x_m'],c['intersection_centroid_y_m'],marker='X',s=110,color=color,zorder=8)
            ax.annotate(f"首次OBB重叠：{c['original_id']}，t={c['original_time_s']:.2f}s",
                (c['intersection_centroid_x_m'],c['intersection_centroid_y_m']),
                xytext=(45,77 if method=='without_hocbf' else 73.5),textcoords='data',
                arrowprops=dict(arrowstyle='->',color=color,lw=1),color=color,fontsize=9,
                bbox=dict(boxstyle='round,pad=.2',fc='white',alpha=.85,ec='none'))
        else:ax.text(.02,.97-(.05 if method=='with_hocbf' else 0),f"{method}：未观测自车OBB重叠",transform=ax.transAxes,va='top',color=color)
        anchor=run['summary']['terminal_original_time_s']
        last=rr[-1];e=EgoState(last['x_m'],last['y_m'],last['speed_mps'],last['body_yaw_model_rad'])
        body=env.ego_body(e);ax.add_patch(Patch(np.array(body.polygon.exterior.coords),fill=False,ec=color,lw=1.7))
        for oid,poly,_ in env.collision_background(anchor):
            if oid in ('257','266') or body.polygon.distance(poly)<12:
                ax.add_patch(Patch(np.array(poly.exterior.coords),fc='.7',ec='.5',alpha=.35))
                ax.text(poly.centroid.x,poly.centroid.y,oid,fontsize=7)
    chosen=np.vstack([scene.tracks[o].xy for o in ('276','257','266')]);lo=chosen.min(axis=0)-8;hi=chosen.max(axis=0)+8
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='原始世界坐标 x / m',ylabel='原始世界坐标 y / m',title='JH / C00021：276—257—266\n空路网；模板OBB与方向代理；灰线为交通上下文')
    ax.set_aspect('equal');ax.legend(fontsize=8,loc='upper right');ax.grid(alpha=.2)
    inset=ax.inset_axes([.03,.59,.35,.35])
    for run in runs:
        method=run['summary']['method'];rr=run['states'];color=colors[method]
        inset.plot([r['x_m'] for r in rr],[r['y_m'] for r in rr],c=color,lw=1.5)
        last=rr[-1];body=env.ego_body(EgoState(last['x_m'],last['y_m'],last['speed_mps'],last['body_yaw_model_rad']))
        inset.add_patch(Patch(np.array(body.polygon.exterior.coords),fill=False,ec=color,lw=1.5))
        for oid,poly,_ in env.collision_background(run['summary']['terminal_original_time_s']):
            if oid==run['summary']['first_collision_original_id']:
                inset.add_patch(Patch(np.array(poly.exterior.coords),fc='.7',ec=color,alpha=.45))
                inset.text(poly.centroid.x,poly.centroid.y,oid,fontsize=7,color=color)
    if any(r['collisions'] for r in runs):
        xx=[r['x_m'] for run in runs for r in run['states']];yy=[r['y_m'] for run in runs for r in run['states']]
        inset.set(xlim=(min(xx)-4,max(xx)+4),ylim=(min(yy)-3,max(yy)+3),title='首次重叠局部（两种方法各自时刻）')
        inset.set_aspect('equal');inset.grid(alpha=.2);inset.tick_params(labelsize=7)
    fig.savefig(figs/'figure_1_trajectories_and_first_overlap.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(11,9),sharex=True,constrained_layout=True)
    for run in runs:
        method=run['summary']['method'];color=colors[method];rr=run['states'];cc=run['controls'];vv=run['visibility']
        axs[0].plot([r['original_time_s'] for r in rr],[r['speed_mps'] for r in rr],color=color,label=run['summary']['method_name'])
        axs[1].plot([r['original_time_s'] for r in cc],[r['preset_risk'] for r in cc],color=color,label=method+' 预设输入（非推断概率）',alpha=.8)
        decision=[float(r['decision']=='causal_CV_conflict_stop') for r in cc]
        axs[1].plot([r['original_time_s'] for r in cc],decision,':',color=color,label=method+' 合法观测CV冲突指示')
        axs[2].plot([r['original_time_s'] for r in vv],[r['visible_sample_fraction'] if r['visible_sample_fraction'] is not None else np.nan for r in vv],color=color,label=method+' 可见边界采样比例')
        clipped=[r for r in vv if r['range_clipped'] or r['fov_clipped']]
        if clipped:axs[2].scatter([r['original_time_s'] for r in clipped],[r['visible_sample_fraction'] if r['visible_sample_fraction'] is not None else 0 for r in clipped],marker='x',s=12,color='#a87516',label=method+' 视场/量程裁切')
        for key,style in [('first_any_visible_after_hidden_s','--'),('stable_any_visible_confirmation_s',':'),('first_braking_original_time_s','-.'),('first_all_contour_visible_after_hidden_s',(0,(5,2,1,2)))]:
            t=run['summary'][key]
            if t is not None:
                for ax in axs:ax.axvline(t,color=color,ls=style,alpha=.6,lw=1)
    for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=7,loc='upper right')
    axs[0].set(ylabel='速度 / m/s',title='速度、预设风险输入及关键事件\n虚线=遮挡后任一点可见；点线=3帧确认；点划线=制动；长短线=全采样可见')
    axs[1].set(ylabel='模块输入 / 指示量',ylim=(-.05,1.1));axs[2].set(ylabel='可见采样比例',xlabel='原始 frame_time / s（仿真时间=该值−147.36）',ylim=(-.05,1.05))
    fig.savefig(figs/'figure_2_speed_risk_visibility.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(11,10),sharex=True,constrained_layout=True)
    for run in runs:
        m=run['summary']['method'];color=colors[m];rr=run['controls'];tt=[r['original_time_s'] for r in rr]
        axs[0].plot(tt,[r['nominal_acceleration_mps2'] for r in rr],ls='--',c=color,alpha=.6,label=m+' 名义')
        axs[0].plot(tt,[r['actual_acceleration_mps2'] for r in rr],c=color,label=m+' 实际执行')
        axs[1].plot(tt,[r['nominal_steering_rad'] for r in rr],'--',c=color,alpha=.6,label=m+' 名义转角')
        axs[1].plot(tt,[r['actual_steering_rad'] for r in rr],c=color,label=m+' 执行转角')
        if m=='with_hocbf':
            for field,style,label in [('minimum_actual_raw_residual','-','执行后最小原始残差'),('minimum_actual_soft_residual',':','执行后含松弛残差')]:
                axs[2].plot(tt,[r[field] if r[field] is not None else np.nan for r in rr],style,c=color,label=label)
            for r in rr:
                if r['hocbf_intervened']:axs[0].axvspan(r['original_time_s'],r['original_time_s']+r['dt_s'],color=color,alpha=.08,lw=0)
            failed=[r for r in rr if r['qp_fallback']];limited=[r for r in rr if r['physical_acceleration_clipped'] or r['physical_steering_clipped']]
            if failed:axs[0].scatter([r['original_time_s'] for r in failed],[r['actual_acceleration_mps2'] for r in failed],marker='x',c='red',s=16,label='QP失败/超时回退')
            if limited:axs[1].scatter([r['original_time_s'] for r in limited],[r['actual_steering_rad'] for r in limited],marker='|',c='black',s=25,label='执行限幅')
    axs[2].axhline(0,color='k',lw=.8);axs[2].set_yscale('symlog',linthresh=.01)
    axs[0].set(ylabel='纵向加速度 / m/s²',title='控制输入与动态间距HOCBF约束\n阴影=有HOCBF方法的实际控制修正；残差≥0为满足该局部模型约束')
    axs[1].set(ylabel='转角 / rad');axs[2].set(ylabel='最小约束残差 / m/s²',xlabel='原始 frame_time / s')
    for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=7,loc='upper right')
    fig.savefig(figs/'figure_3_controls_and_constraints.png',dpi=160);plt.close(fig)


def write_report(output,cfg,scene,route,history,runs,checks):
    lines=['# JH01首次完整闭环对照：风险感知控制模块验证','',
        f'场景：OnSiteVRU / JH / C00021；受控276、小汽车257、目标摩托车266。原276仅为空间参考，来源场景{len(scene.tracks)}名参与者中的其余{len(scene.tracks)-1}名均保留真实进出，场景内不同时间的实际数量变化。','',
        '**本轮不是Proposed full，也不是在线隐藏风险推断验收。**固定模块输入0.25不是推断概率；另使用可见及历史允许的CV状态作显式风险判断。未接入第三章盲区几何先验、异常证据、贝叶斯更新和第四章双轨迹博弈NLP。','',
        '## 调用链与公式来源','',
        'JHScene精确时间/单位适配 → Truth侧Shapely可见性门控 → Detection/ObservationMemory白名单 → RiskSpeedPlanner（固定输入与既有显式CV风险） → 既有336路径/速度跟踪 → A直接执行，B动态间距HOCBF软QP → 相同物理限幅 → 既有propagate/step_global_vehicle_state。每条闭环独立重规划，下一时刻读取上步实际a/steering。','',
        '现有four/safety_shield_v4_osqp.py只实现静态墙 h=d−buffer 的二阶级联；没有可直接复用的动态VRU论文屏障实现。因此明确增加动态间距适配，不将其冒充原论文安全证明：','',
        '`r=p_ego−p_target, w=v_ego−v_target, n=r/||r||, h=||r||−R(t)`；',
        '`hdot=n·w−Rdot`；',
        '`hddot=(w·w−(n·w)^2)/||r|| + n·(a_ego−a_target) − Rddot`；',
        '`a_ego=a*e(chi)+v*(v/lr*sin(beta)+beta_prime*delta_dot)*n(chi)`；',
        '`hddot+(p1+p2)*hdot+p1*p2*h >= -slack`。','',
        'QP变量为纵向中心速度加速度a及共享非负松弛量；转角和转角变化率来自路径跟踪，显式进入导数。没有将横向加速度或yaw rate直接当转角。R为两OBB外接圆半径之和加固定风险裕度；本轮Rdot=Rddot=0，因为预设风险与模板固定。运动目标的相对速度、CV零加速度假设和自车转弯项均保留。测量更新会重置CV轨迹，记录创新及初始h/psi1违反，不能跨跳变声称前向不变。','',
        '导数对应连续的几何中心自行车及分段保持转角变化率；既有propagate采用更新后的速度/转角作半隐式积分，是该模型的离散近似。执行后残差用实际a和实际转角变化率重算，仍是当前时刻局部连续模型残差，不是整个步长内的安全证明。独立验证另存discrete_barrier_model_checks.csv，比较实际离散下一步h与局部二阶展开，不能将误差样本当成经证明的余项界。','',
        '复用旧CBFConfig、QP代价/松弛架构及OSQP接口，动态矩阵更新系数；旧静态解算器固定A=1，不能直接传动态系数。将整个QP目标除以w_slack作数值归一化，不改变最优解或相对权重；松弛变量仍是m/s²。该修复在合成测试中确定，先于真实场景运行。求解在已有Anaconda独立进程，3.12环境继续读取场景及运行几何。没有安装或升级依赖。','',
        '## 初始化、时序和终止','',
        f"启动原始时间{history['start_original_time_s']:.2f}s，派生采样索引{history['start_analysis_sample_index']}，没有原始frame_id。历史{history['effective_history_frames']}帧，距启动{history['history_lead_to_takeover_s']}s；266历史测量{history['target_measurement_count']}条。两秒预热条件未满足，原遮挡左截断。原148.92s显现仅参考，不作观测开关。",'',
        f"任务路线{route.length:.3f}m，无平滑、无外推；截止启动后35s或场景必要数据结束。目标155.16s轨迹结束不作为任务结束。先碰撞、再检查既有终点低速条件及交汇区通过，再检查时限。未完成时通过时间为空。",'',
        '感知按实际frame_time，所用源间隔0.04s（25Hz）；每个间隔4个内部步骤（约100Hz模拟调度），预测/规划/过滤/积分每内部步更新，控制在该步保持。这是离线时间推进，不代表墙钟100Hz实时：含感知的单周期耗时可超过0.01s。碰撞采用既有state_at相邻有效观测内线性XY/最短角插值，仅Truth侧使用、不跨缺帧、不延长寿命；检查间隔≤0.01s，不宣称连续精确接触。背景之间重叠单独记录。','',
        '## 实际对照','',
        '|方法|完成|终止|终止原始秒|首次重叠对象|最小OBB间距m|最大纵向减速度|HOCBF修正步数|QP失败|原始约束违反步数|含松弛违反步数|最大松弛|',
        '|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for run in runs:
        s=run['summary'];lines.append(f"|{s['method_name']}|{s['task_completed']}|{s['termination_reason']}|{s['terminal_original_time_s']:.2f}|{s['first_collision_original_id']}|{s['minimum_all_background_obb_gap_m']:.4f}|{s['maximum_longitudinal_deceleration_mps2']:.4f}|{s['hocbf_intervention_steps']}|{s['qp_failures']}|{s['actual_hard_constraint_violation_steps']}|{s['actual_soft_constraint_violation_steps']}|{s['maximum_slack']}|")
    intervention=[]
    for run in runs:
        method=run['summary']['method'];cc=csv_rows(output/method/'control_steps.csv')
        selected=[r for r in cc if r['hocbf_intervened']=='True'];first=selected[0] if selected else None
        detail=dict(method=method,positive_correction_steps=sum(float(r['control_correction_mps2'])>.001 for r in selected),
            negative_correction_steps=sum(float(r['control_correction_mps2'])<-.001 for r in selected),
            first_intervention_original_time_s=float(first['original_time_s']) if first else None,
            first_nominal_acceleration_mps2=float(first['nominal_acceleration_mps2']) if first else None,
            first_actual_acceleration_mps2=float(first['actual_acceleration_mps2']) if first else None)
        if first:
            rows=[r for r in csv_rows(output/method/'constraints.csv') if r['control_index']==first['control_index']]
            worst=min(rows,key=lambda r:float(r['nominal_residual']))
            detail.update(first_most_violated_nominal_constraint_id=worst['original_id'],
                first_constraint_h_m=float(worst['h_m']),first_constraint_psi1_mps=float(worst['psi1_mps']),
                first_actual_raw_residual=float(worst['actual_raw_residual']),first_slack=float(worst['slack']))
        intervention.append(detail)
    save_json(output/'hocbf_intervention_diagnostics.json',intervention)
    lines+=['','所有正面积重叠是模板OBB/方向代理模型判定，不等同实车碰撞。圆形约束代理与OBB评价不同；原始残差、含松弛残差和实执行后残差分别保存。初始约束违反、正松弛或回退期间不提供安全保证。A的残差为离线同公式诊断，未施加HOCBF。','',
        f"HOCBF控制修正不是仅减速。逐项正/负修正、首次修正及其最受限对象见hocbf_intervention_diagnostics.json。软QP求解成功、含松弛残差通过不等于原始硬约束满足；本轮有HOCBF方法保留{next(r['summary']['actual_hard_constraint_violation_steps'] for r in runs if r['summary']['method']=='with_hocbf')}步原始约束违反及正松弛，不改阈值掩盖。",'',
        '## 计算耗时（毫秒）','',
        '实际wall-clock，不含绘图/文件写入/离线OBB评价。planning含风险速度计划和路径跟踪；constraint_build另列；qp_solve是worker本体更新+求解，qp_round_trip含序列化和进程传输；control_compute包含planning、约束构建、完整filter往返、限幅及动力学。perception单列真实感知更新，control_plus_source_perception按实际发生周期相加。它们是所列函数耗时之和，不含逐约束日志整理/离线残差汇总，不是整个Python循环的端到端实时测量。没有将墙钟计算耗时作为传感或执行延迟注入模拟，不是硬实时最坏时限保证。','',
        '|方法|部分|均值|P95|最大|','|---|---|---:|---:|---:|']
    for run in runs:
        for name,t in run['summary']['timing'].items():
            if t['mean_ms'] is not None:lines.append(f"|{run['summary']['method']}|{name}|{t['mean_ms']:.3f}|{t['p95_ms']:.3f}|{t['max_ms']:.3f}|")
    lines+=['','## 显现及观测隔离','',
        'Sensor为理想ID关联：目标至少1个边界采样在视距/视场内且通畅，即提供整个状态；不声称图像能精确恢复遮挡目标状态。目标完整采样比例不是面积比例。完全遮挡仅指全轮廓在覆盖内且固定采样全部受阻；裁切、缺席、缺帧与视场外分开。稳定显现=连续3个完整覆盖、至少1点可见的源采样，确认时刻为第3帧；不回填。','']
    for run in runs:
        s=run['summary'];lines.append(f"- {s['method']}：遮挡后任一点可见={s['first_any_visible_after_hidden_s']}；首次部分可见={s['first_partial_visible_after_hidden_s']}；全采样可见={s['first_all_contour_visible_after_hidden_s']}；连续确认={s['stable_any_visible_confirmation_s']}。完整子区间及历史不足标志见事件表。")
    lines+=['','各项最早时刻可能来自不同完全遮挡子区间，不将它们拼成一次连续显现。事件表逐段保存；初始左截断、显现后再次完全遮挡及视场裁切均保留，不能称为目标从未被见过的首次出现。','',
        '控制器只接收ControllerInput及过去观测记忆。隐藏期间真值可供环境/可见性/碰撞离线评价，不进入控制器、QP或风险。所有测量、预测重置、输入白名单和控制都有日志。背景消失不删除历史，超过4s只留历史而停止当前CV估计。','',
        '## 验收与限制','',f"自动验收记录：{json.dumps(checks,ensure_ascii=False)}",'',
        '名义单位依据为官方发布包；尺度精度、尺寸、body yaw、动力学中心与真实CG仍未独立标定。没有注册道路网络，不编造Lanelet、边界或通行权；信号与通行权UNKNOWN。背景只按录制回放，不响应自车。本轮是单个名义配置，既有11组敏感性尚未执行本轮闭环，860及其旧结果保持原状。','',
        '运行及独立验证（输出目录必须新建）：','',
        '```powershell','& .\\.venv-sind-commonroad\\Scripts\\python.exe scripts/run_jh01_closed_loop_comparison.py --output-dir outputs/jh01_closed_loop_comparison_reproduction',
        '& .\\.venv-sind-commonroad\\Scripts\\python.exe scripts/validate_jh01_closed_loop_comparison.py --output-dir outputs/jh01_closed_loop_comparison_reproduction','```','']
    diagnostic=output/'collision_diagnostics.json'
    if diagnostic.exists():
        lines+=['## 首次失败对象核查','']
        for d in load(diagnostic):
            lines.append(f"- {d['method']}：对象{d['offending_original_id']}，类别{d['original_class']}，接触前合法测量{d['measurement_count_before_contact']}条，最后合法测量{d['last_measurement_time_s']}，最后控制周期是否包含其约束={d['constraint_present_at_last_control']}。离线复核的最后源采样可见性={d.get('last_sensor_occlusion_class')}，中心相对视角={d.get('last_sensor_center_relative_angle_deg')}°。")
        lines+=['','这些记录说明实际覆盖范围或模型限制，不证明驾驶行为因果；不删除284或扩大传感器视场来改善本轮结果。','']
    independent=output/'independent_validation.json'
    if independent.exists():lines+=['## 独立重算验收','',json.dumps(load(independent),ensure_ascii=False,indent=2),'']
    tests=output/'test_results.json'
    if tests.exists():lines+=['## 测试执行记录','',json.dumps(load(tests),ensure_ascii=False,indent=2),'']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/jh01_closed_loop_comparison.json');p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/jh01_closed_loop_comparison');args=p.parse_args()
    output=args.output_dir.resolve()
    if not output.is_relative_to(ROOT/'outputs'):raise ValueError('Output must be a new project outputs subdirectory')
    if output.exists() and any(output.iterdir()):raise FileExistsError('Refuse to overwrite any previous outputs')
    output.mkdir(parents=True,exist_ok=True);cfg=load(args.config)
    scene,route,vehicle_cfg,evidence,source=make_scene(cfg)
    before=protected_inventory(output,Path(source));save_json(output/'protected_inputs_before.json',before)
    save_json(output/'actual_config.json',dict(config=cfg,vehicle_and_path=vehicle_cfg,scene_uid=scene.uid,
        source=source,source_sha256=sha256(Path(source)),unit_evidence=evidence,
        jh_geometry_sources=dict(dimensions=scene.config['dimensions'],orientation=scene.config['orientation'],
            vehicle_config_scope='Only vehicle/path engineering parameters reused. Historical measured-336 dimension notes in the copied config do not apply to JH templates.'),
        road_network='EMPTY_UNREGISTERED_REFERENCE_ROUTE_ONLY',
        source_scene_scope_s=[min(scene.times.values()),max(scene.times.values())],
        participant_count=len(scene.tracks),environment=environment_inventory(),
        controller_input_whitelist='ControllerInput; no scene/truth/future object or original event schedule'))
    env=ReplayEnvironment(scene,'276');start_step,initial=initialize(scene,route,vehicle_cfg['vehicle'],cfg)
    memory,history_measurements,history,history_summary=warmup(scene,env,route,vehicle_cfg['vehicle'],cfg,start_step)
    save_json(output/'initialization.json',dict(**history_summary,initial_state=asdict(initial)))
    save_csv(output/'history_measurements.csv',history_measurements,rename=False);save_csv(output/'history_visibility.csv',public_visibility(history),rename=False)
    regions=csv_rows(ROOT/cfg['source_package']/'interaction_regions.csv');region=unary_union([wkt.loads(r['geometry_wkt']) for r in regions])
    save_json(output/'offline_intersection_region.json',dict(wkt=region.wkt,use='Offline evaluation/figure only, never controller input',source='Accepted original finite OBB sweep intersection'))
    save_csv(output/'spatial_reference_path.csv',[dict(s_m=s,x_m=xy[0],y_m=xy[1],heading_rad=h) for s,xy,h in zip(route.arc,route.points,route.headings)],rename=False)
    save_json(output/'reference_route_diagnostics.json',route.diagnostics)
    save_json(output/'module_audit.json',dict(
        experiment_names=[label for _,label in METHODS],risk_input_type=cfg['risk']['input_type'],
        online_hidden_risk_connected=False,oracle_input_used=False,
        module_chain=['JHScene + verified UnitContract','ReplayEnvironment/sensed_detections (truth side)',
            'Detection -> ObservationMemory -> frozen ControllerInput','RiskSpeedPlanner + assess_explicit_vru_risk + fixed risk margin',
            'DemoSpeedPathController','B only: dynamic_rows -> QPWorker -> existing Anaconda OSQP',
            'execution_command -> propagate -> step_global_vehicle_state'],
        unconnected=cfg['risk']['unconnected'],
        original_hocbf='Static-wall longitudinal clearance h=d-buffer only; original solver fixes A=1',
        adaptation='Dynamic relative radial clearance, moving-radius derivatives and bicycle steering-rate term. All non-stale observed tracks receive separate rows.',
        qp_variables=['centre-speed longitudinal acceleration m/s^2','shared nonnegative slack m/s^2'],
        objective='0.5*(a-a_nom)^2+0.5*w_slack*slack^2; entire objective divided by w_slack, same minimizer',
        physical_mapping='QP acceleration enters actual bicycle acceleration after shared speed/actuator limits; actual steering/rate independently logged and residuals recalculated',
        safety_claim='No claim of original-paper proof, continuous-time contact accuracy or forward invariance across detector jumps/soft slack/discrete integration'))
    mapping=[dict(scene_uid=scene.uid,original_id=oid,original_class=scene.lifetimes[oid]['classes'],source_simulation_id=scene.ids[oid],
        simulation_id=env.ego_sim_id if oid=='276' else scene.ids[oid],role='controlled_ego_original_reference_only' if oid=='276' else 'recorded_background',
        reference_original_is_active_obstacle=False if oid=='276' else True) for oid in sorted(scene.tracks)]
    save_csv(output/'participant_role_mapping.csv',mapping,rename=False)
    runs=[]
    for method,label in METHODS:
        runs.append(run_method(method,label,scene,route,env,cfg,vehicle_cfg,start_step,initial,deepcopy(memory),history,region,output))
    save_csv(output/'comparison.csv',[r['flat'] for r in runs],rename=False);save_json(output/'comparison.json',[r['summary'] for r in runs])
    bg_overlaps=[]
    end=max(r['summary']['terminal_original_time_s'] for r in runs)
    for step,t in sorted(scene.times.items()):
        if cfg['takeover']['source_time_s']<=t<=end:
            bg_overlaps.extend(overlap_rows({k:a.body for k,a in env.background(step).items()},dict(original_time_s=t,analysis_sample_index=step),
                '276',cfg['task']['collision_area_tolerance_m2']))
    save_csv(output/'background_background_overlaps.csv',bg_overlaps,rename=False)
    plots(output,scene,route,env,region,runs,cfg)
    changed=[p for p,h in before.items() if not Path(p).is_file() or sha256(Path(p))!=h]
    checks=dict(two_methods_run=True,same_initial_state=True,unique_controlled_ego=True,
        controlled_ego_id=env.ego_sim_id,original_276_excluded=True,
        protected_files_checked=len(before),changed_protected_files=changed,
        all_background_states_equal=all(r['summary']['maximum_background_state_error']==0 for r in runs),
        fixed_nominal_only=True,online_hidden_inference_connected=False,
        dynamic_safety_guarantee=False,independent_validation='Run validation entry point; execution success alone is not acceptance')
    save_json(output/'run_checks.json',checks);write_report(output,cfg,scene,route,history_summary,runs,checks)
    files=['configs/jh01_closed_loop_comparison.json','four/dynamic_hocbf.py','planning_control/jh_closed_loop.py','datasets/jh_closed_loop_scene.py',
        'scripts/jh01_qp_worker.py','scripts/run_jh01_closed_loop_comparison.py','scripts/validate_jh01_closed_loop_comparison.py','tests/test_jh_closed_loop.py']
    save_json(output/'implementation_manifest.json',dict(files={name:sha256(ROOT/name) for name in files if (ROOT/name).exists()}))
    if changed:raise RuntimeError('Protected inputs changed')
    print(json.dumps([r['flat'] for r in runs],ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
