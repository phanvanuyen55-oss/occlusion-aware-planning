"""Fresh shared normal approach and causal Full/EM/FRS branches, same clock.

Evaluator owns truth. Controllers receive only static geometry and lawful
packets. Saved prefix is generated in this invocation, never read from an old
EM result. Offline simulation pauses during both planners' computation.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import csv
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import shapely
from shapely import wkt

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scene_geometry'),str(ROOT)]
import run_integration as integration
from datasets.jh_closed_loop_scene import sensed_detections
from experiments.sixian_pass_through import evaluate_goal,task_mode,PASS_THROUGH_MODE
from planning_control.controlled_ego_336 import propagate
from planning_control.jh_legacy_planner import LegacyStrategyTracker,legal_predictions,explicit_assessments
from planning_control.jh_checked_recovery import CheckedRecoveryCoordinator,VERSION as RECOVERY_VERSION
from planning_control.jh_original_hocbf import OriginalHOCBFExecution
from planning_control.jh_bicycle_planner import rollout_bicycle
from scripts.run_jh01_legacy_planner_integration import PlannerWorker
from experiments.em_sixian_occlusion.controller import Worker,EMController,road_bounds,rectangle
from experiments.em_sixian_occlusion.scene import Scene as EMStaticSource
from experiments.sixian_common_approach import CommonApproach
from experiments.sixian_intersection_protocol import map_entry_policy,entry_reason,state_signature,plan_within_budget
from experiments.sixian_three_method_protocol import extend_entry_policy,frs_entry_gate,select_entry,digest
from experiments.frs_sixian_occlusion.scene_adapter import build_scene_context
from experiments.frs_sixian_occlusion.controller import FRSController


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n',encoding='utf-8')


def line(stream,value):
    stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'),
        default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n')
    stream.flush()


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def sense(b,state,step,memory,engine,visibility,previous=None):
    now=step*.01;source=step//4
    diagnostics={};free_space={}
    ds,pair=sensed_detections(b['env'].ego_body(state),b['env'].background(source),
        b['scene'].visibility_config,b['scene'].uid,source,now,'5002',
        namespace_prefix=b['scene'].sensor_namespace_prefix,diagnostics=diagnostics,free_space_output=free_space)
    memory.update(ds,free_space=free_space['observation'])
    packet=memory.packet(scene_uid=b['scene'].uid,ego=state,source_time_s=now,
        sim_time_s=now,source_left_frame=source,measurements=ds)
    engine.update(packet,previous)
    for oid,d in diagnostics.items():
        visibility.append(dict(time_s=now,id=str(oid),measurement_received=any(m.original_id==str(oid) for m in ds),
            **{k:d[k] for k in ['occlusion_class','visible_samples','center_los_blocked','center_in_range']}))
    return ds


def packet_at(b,memory,state,step,ds):
    return memory.packet(scene_uid=b['scene'].uid,ego=state,source_time_s=step*.01,
        sim_time_s=step*.01,source_left_frame=step//4,measurements=ds if step%4==0 else ())


def evaluate(b,state,step,phase,recovery=False):
    now=step*.01;body=b['env'].ego_body(state).polygon
    nearest,hits=b['env'].evaluate(state,now,1e-6)
    bg=b['env'].collision_background(now)
    gaps={str(oid):float(body.distance(poly)) for oid,poly,_ in bg}
    outside=float(body.difference(b['corridor']).area)
    status=evaluate_goal(state,body,b['task']['goal'],wkt.loads(b['task']['offline_interaction_region_wkt']),.1)
    row=dict(time_s=now,**asdict(state),phase=phase,recovery_active=recovery,
        minimum_gap_m=min(gaps.values()),vru_gap_m=gaps['5002'],outside_area_m2=outside,
        collision_ids=';'.join(str(h['original_id']) for h in hits),
        goal_distance_m=status['goal_distance_m'],task_completed=bool(status['task_completed']),
        **{'gap_'+k+'_m':v for k,v in gaps.items()})
    if 'signed_goal_progress_m' in status:
        row.update(goal_signed_progress_m=status['signed_goal_progress_m'],
            goal_lateral_error_m=status['goal_lateral_error_m'],
            goal_heading_error_rad=status['goal_heading_error_rad'],
            whole_obb_past_interaction=status['whole_obb_past_interaction'])
    reason='COLLISION' if hits else 'ROAD_DEPARTURE' if outside>1e-6 else 'GOAL' if row['task_completed'] else None
    return row,reason


def check_online_segment(controller,state,packet,b,now,horizon=.2):
    """Common prefix action check uses current-lawful CV only, no truth query."""
    current=state;predictions=legal_predictions(packet);minimum=float('inf')
    for k in range(round(horizon/.01)):
        command,fallback=controller.command(current,now+k*.01,.01,b['route'])
        if fallback:raise ValueError('Common approach has no valid online EM plan')
        current=propagate(current,command,.01,b['vehicle'],b['route'])
        body=rectangle(current.x,current.y,current.phi,current.length,current.width)
        if body.difference(b['corridor']).area>1e-6:raise ValueError('Common approach road check failed')
        for p in predictions:
            t=(k+1)*.01
            obstacle=rectangle(p['x']+p['vx']*t,p['y']+p['vy']*t,p['body_yaw'],p['length'],p['width'])
            minimum=min(minimum,float(body.distance(obstacle)))
            if body.intersection(obstacle).area>1e-6:raise ValueError('Common approach lawful-CV overlap')
    return None if not np.isfinite(minimum) else minimum


def advance_checked(state,command,b):
    after=propagate(state,command,.01,b['vehicle'],b['route'])
    numeric=rollout_bicycle(state,[[after.a,after.steering]],.01,.01,b['vehicle'])['states'][-1]
    actual=np.array([after.x,after.y,after.v,after.phi,after.steering,after.slip_angle,after.a])
    residual=float(np.max(abs(np.asarray(numeric)-actual)))
    if residual>1e-6:raise AssertionError('Independent bicycle propagation mismatch')
    return after,residual


def summary(rows,plans,controls,visibility,engine,start):
    attempts=[p for p in plans if p['phase']=='INDEPENDENT']
    vru=[v for v in visibility if v['id']=='5002']
    diffs=[abs(r['a']-q['a'])/.01 for q,r in zip(rows,rows[1:])]
    return dict(task_completed=rows[-1]['task_completed'],end_time_s=rows[-1]['time_s'],
        final_speed_mps=rows[-1]['v'],final_goal_distance_m=rows[-1]['goal_distance_m'],
        minimum_vru_gap_m=min(r['vru_gap_m'] for r in rows),minimum_all_gap_m=min(r['minimum_gap_m'] for r in rows),
        minimum_gap_per_actor_m={oid:min(r['gap_'+oid+'_m'] for r in rows) for oid in ['5002','5003','5004']},
        maximum_outside_area_m2=max(r['outside_area_m2'] for r in rows),
        collision_steps=sum(bool(r['collision_ids']) for r in rows),
        independent_planning_attempts=len(attempts),successful_plans=sum(p['ok'] for p in attempts),
        failed_plans=sum(not p['ok'] for p in attempts),
        recovery_duration_s=.01*sum(c['recovery_active'] for c in controls),
        maximum_abs_acceleration_mps2=max(abs(r['a']) for r in rows),maximum_abs_jerk_mps3=max(diffs,default=0.),
        maximum_abs_yaw_rate_rad_s=max(abs(r['omega']) for r in rows),
        maximum_lateral_acceleration_mps2=max(abs(r['v']*r['omega']) for r in rows),
        first_vru_measured_s=next((r['time_s'] for r in vru if r['measurement_received']),None),
        first_positive_risk_s=next((r['source_time_s'] for r in engine.records if r['final_belief']>0),None),
        request_wall_s=dict(mean=float(np.mean([p['wall_s'] for p in attempts])) if attempts else None,
            p95=float(np.percentile([p['wall_s'] for p in attempts],95)) if attempts else None,
            maximum=max((p['wall_s'] for p in attempts),default=None)),
        offline_simulation=True,compute_delay_applied=False,wall_elapsed_s=time.perf_counter()-start)


def run(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    config=integration.read_json(args.config)
    b=integration.construct(config)
    frs_scene=build_scene_context(args.config)
    if not np.array_equal(b['route'].points,frs_scene.route.points):raise ValueError('Full/FRS R0 mismatch')
    if b['corridor'].symmetric_difference(frs_scene.corridor).area>1e-10:raise ValueError('Hard road mismatch')
    if b['task']['goal']!=dict(frs_scene.goal):raise ValueError('B04 task mismatch')
    frs=FRSController(frs_scene)
    for key,value in frs.tracker.vehicle.items():
        if isinstance(value,(int,float)) and abs(value-b['vehicle'][key])>1e-10:raise ValueError('FRS vehicle mismatch '+key)
    # Frozen after the 0-5s numerical pilot (max Full request 7.81s):
    # rounded-up 2x headroom, identical admission limit for both planners.
    request_budget=args.request_budget_s
    b['cfg']['computation_mode']=dict(mode='OFFLINE_PAUSED_SIMULATION_V1',reference_budget_s=1.,request_budget_s=request_budget)
    reserve=float(config.get('reference_verification_reserve_s',.015))
    if not np.isfinite(reserve) or not 0<reserve<1.:
        raise ValueError('reference_verification_reserve_s must be within the 1s reference stage')
    b['cfg']['reference_numerics']=dict(mode='EXPLICIT_PREVIEW_PERSISTENT_QP_VERIFIED_INCUMBENT_V8',verification_reserve_s=reserve)
    reference_speed=float(config['reference_speed_mps'])
    pass_through=task_mode(config)==PASS_THROUGH_MODE
    custom_reference=abs(reference_speed-20.)>1e-10
    if custom_reference:b['cfg']['reference_numerics']['reference_is_soft']=True
    b['cfg']['checked_recovery']=dict(version=RECOVERY_VERSION)
    b['cfg']['planning_wall_time_budget_s']=request_budget
    b['wi']['config']=b['cfg']
    memory,_,_,engine,paths=integration.warm_history(b,config)
    policy=map_entry_policy(b['route'],paths,b['vehicle'],reference_speed=reference_speed)
    policy=extend_entry_policy(policy,b['route'],frs_scene.settings)
    save(out/'protocol.json',dict(entry_policy=policy,initial_state=asdict(b['initial']),
        duration_s=args.duration,computation_mode=b['cfg']['computation_mode'],
        reference_speed_mps=reference_speed,reference_speed_kmh=reference_speed*3.6,
        recovery_version=RECOVERY_VERSION,method_names=['CommonApproach + Full','CommonApproach + EM','CommonApproach + FRS'],
        planning_request_budget_s=request_budget,frs_search_budget_s=frs.config.search_wall_budget_s,
        planning_admission_scope='Causal method-update costs accumulated since previous plan + planning/validation/backup return. Execution-check costs recorded separately. Offline sim clock pauses.',
        frs_failure_policy='Stop before an uncertified action; keep failed/censored outcome, never label it a collision or a success.',
        common_approach=CommonApproach.protocol,measurement_rule='any_contour',
        free_space_sensor_model='IDEAL_CONTINUOUS_DEPTH_SHARED_OPACITY_V1',
        free_space_availability='Same public current-frame channel for Full/EM/FRS; each algorithm chooses how to use it.',
        termination=('Same B04 exit-section crossing, heading, forward motion, physical speed domain and whole-body-clear conditions'
            if pass_through else 'Same B04 geometry, heading, speed, whole-body-clear conditions'),
        intersection_task_mode=task_mode(config),terminal_slowdown_requested=not pass_through,
        EM_terminal_speed_cap_mps=None if pass_through else 5.,
        background_continuation=b['scene'].continuation_manifest,
        input_information='Static map/R0 + current lawful measurements/history and current depth-free region; no future background'))
    save(out/'full_initialization.json',b['wi']);save(out/'hypothetical_paths.json',paths)
    save(out/'frozen_task.json',b['task'])
    source=EMStaticSource(ROOT,pass_through=pass_through)
    old_reference=source.reference.copy()
    sample_arc=np.arange(0.,frs_scene.route.length-3.,.5)
    source.reference=np.column_stack((np.interp(sample_arc,frs_scene.route.arc,np.asarray(frs_scene.route.points)[:,0]),
        np.interp(sample_arc,frs_scene.route.arc,np.asarray(frs_scene.route.points)[:,1])))
    save(out/'native_reference_geometry.json',dict(source='NEW_R0_CANONICAL_POLYLINE_RESAMPLED_0P5M_WITH_3M_FINITE_MAP_END_MARGIN',
        old_prepared_to_new_hausdorff_m=shapely.LineString(old_reference).hausdorff_distance(shapely.LineString(source.reference)),
        canonical_source_sha256=dict(frs_scene.input_sha256),points_xy_m=source.reference))
    if not b['corridor'].equals(source.corridor):raise AssertionError('Common road domain mismatch')
    for key,value in b['vehicle'].items():
        if isinstance(value,(int,float)) and key in source.vehicle and source.vehicle[key]!=value:
            raise AssertionError('Common vehicle mismatch: '+key)
    fingerprints=integration.source_manifest(b)
    fingerprints.update(dict(frs_scene.input_sha256))
    for p in (ROOT/'experiments/frs_sixian_occlusion').glob('*.json'):
        fingerprints[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    native_binary=ROOT/'.em-validation-deps/build-em'/('online_em_worker_configurable.exe' if custom_reference else 'online_em_worker.exe')
    for p in source.input_paths+[native_binary,Path(args.config).resolve(),
            ROOT/'EM-Planner-master/EM-Planner-master/emplanner/src/online_em.cpp',
            ROOT/'datasets/jh_online_task.py',ROOT/'datasets/depth_free_space.py',ROOT/'datasets/jh_closed_loop_scene.py']:
        fingerprints[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    for folder in ['experiments','planning_control']:
        for p in (ROOT/folder).rglob('*.py'):fingerprints[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    save(out/'source_and_input_sha256.json',fingerprints)
    common_dir=out/'common';common_dir.mkdir()
    save(common_dir/'static_reference.json',dict(points_xy_m=source.reference,
        source='Existing prepared R0 spatial geometry only; no route extrapolation',
        pass_through_downstream_preview=pass_through))
    full_dir=out/'full';full_dir.mkdir()
    em_dir=out/'em';em_dir.mkdir()
    frs_dir=out/'frs';frs_dir.mkdir()
    full=PlannerWorker(b['cfg'],full_dir,b['wi']);native=None
    try:
        save(full_dir/'worker_identity.json',full.identity)
        for op in ['initialize_hocbf','initialize_hocbf_forecast']:
            save(full_dir/(op+'.json'),full.request(dict(op=op,parameters=b['hocbf_request']['parameters'])))
        native=Worker(native_binary,source.reference,
            road_bounds(source.reference,b['corridor']),common_dir/'worker_stderr.log',
            **(dict(reference_speed_mps=reference_speed,maximum_speed_mps=b['vehicle']['maximum_speed_mps']) if custom_reference else {}))
        save(common_dir/'native_worker_identity.json',native.identity)
        common=CommonApproach(native,b['corridor'],b['vehicle'],float(b['route'].line.project(
            shapely.Point(b['task']['goal']['center_x_m'],b['task']['goal']['center_y_m']))),
            goal_speed_mps=None if pass_through else 5.)
        # Native stations refer to the 0.5m static path, so use that path's goal projection.
        common.goal_station=float(shapely.LineString(source.reference).project(
            shapely.Point(b['task']['goal']['center_x_m'],b['task']['goal']['center_y_m'])))
        common.memory=memory
        tracker=LegacyStrategyTracker(b['vehicle'],b['cfg'],b['legacy_policy'])
        state=b['initial'];rows=[];controls=[];visibility=[];plans=[];priming=[];ds=();last_recovery=False
        prefix_packets=[];entry_checks=[];last_frs_check=None
        with gzip.open(common_dir/'online_plans.jsonl.gz','wt',encoding='utf-8') as cp, \
             gzip.open(common_dir/'inputs.jsonl.gz','wt',encoding='utf-8') as inputs:
            for step in range(round(args.duration/.01)+1):
                now=step*.01
                row,reason=evaluate(b,state,step,'COMMON_APPROACH',last_recovery);rows.append(row)
                if reason:raise ValueError('Common approach terminated before entry: '+reason)
                if step%4==0:ds=sense(b,state,step,memory,engine,visibility)
                packet=packet_at(b,memory,state,step,ds);context=engine.planner_context()
                snapshot=frs.observe(packet)
                assessments=explicit_assessments(packet,legal_predictions(packet),tracker.explicit)
                if step%20==0:
                    audit=common.plan(state,now,min(6.,args.duration-now));line(cp,audit)
                    ok=bool(audit.get('speed_ok')) and plan_within_budget(audit,request_budget)
                    if not ok:raise ValueError('Common approach online planner failed: '+audit['error'])
                    plans.append(dict(time_s=now,phase='COMMON_APPROACH',ok=True,wall_s=audit['wall_time_s']))
                    priming.append(full.request(dict(op='prime_speed_reference',packet=asdict(packet),risk_context=context)))
                    print(f'COMMON t={now:.2f} v={state.v:.3f}',flush=True)
                if step%4==0:
                    last_frs_check=frs_entry_gate(common,state,packet,b,frs,snapshot)
                    entry_checks.append(last_frs_check)
                    save(common_dir/'frs_entry_checks.json',entry_checks)
                reasons=select_entry(state,b['route'].project(state.x,state.y),context,assessments,policy,last_frs_check)
                if reasons:
                    gate='|'.join(reasons);entry_step=step;break
                line(inputs,asdict(packet));prefix_packets.append(asdict(packet))
                gap=check_online_segment(common,state,packet,b,now)
                command,fallback=common.command(state,now,.01,b['route'])
                moved,residual=advance_checked(state,command,b)
                controls.append(dict(time_s=now,phase='COMMON_APPROACH',before=asdict(state),after=asdict(moved),
                    command=asdict(command),recovery_active=False,lawful_cv_verified_gap_m=gap,
                    independent_dynamics_residual=residual))
                state=moved
            else:raise ValueError('No entry reached within the requested experiment')
        prefix=dict(state=state,rows=rows,controls=controls,visibility=visibility,plans=plans,
            memory=deepcopy(memory),engine=deepcopy(engine),ds=ds,step=entry_step)
        save(out/'handover.json',dict(time_s=entry_step*.01,reason=gate,state=asdict(state),
            state_sha256=state_signature(state),station_m=b['route'].project(state.x,state.y),
            risk_context=engine.planner_context(),history_measurements=sum(len(v) for v in memory.history.values()),
            actual_state_reset=False,future_background_used=False,
            entry_packet=asdict(packet),entry_packet_sha256=digest(asdict(packet)),
            strict_past_packets_sha256=digest(prefix_packets),strict_past_packet_count=len(prefix_packets),
            handover_observation_history_sha256=digest([t for t in asdict(packet)['tracks']]),
            previous_two_method_entry_s=4.68,entry_not_selected_from_previous_results=True))
        write_csv(common_dir/'states.csv',rows);write_csv(common_dir/'controls.csv',[
            dict(time_s=c['time_s'],acceleration=c['command']['acceleration'],steering=c['command']['steering']) for c in controls])
        save(common_dir/'speed_priming.json',priming)
        print('ENTRY '+str(entry_step*.01)+' '+gate,flush=True)
        summaries={}
        for method,directory in [('full',full_dir),('em',em_dir),('frs',frs_dir)]:
            save(out/'status.json',dict(status='RUNNING',active_method=method,entry_time_s=entry_step*.01))
            state=prefix['state'];memory=deepcopy(prefix['memory']);engine=deepcopy(prefix['engine'])
            rows=deepcopy(prefix['rows'][:-1]);controls=deepcopy(prefix['controls']);visibility=deepcopy(prefix['visibility'])
            plans=deepcopy(prefix['plans']);ds=prefix['ds'];active=None;last_plan_time=None;last_recovery=False
            if method=='full':
                bridge=OriginalHOCBFExecution(full,b['vehicle'],b['hocbf_request'])
                coordinator=CheckedRecoveryCoordinator(LegacyStrategyTracker(b['vehicle'],b['cfg'],b['legacy_policy']),
                    b['vehicle'],b['route'],b['corridor'],b['cfg'],proposal_filter=bridge)
            else:
                common.memory=memory;coordinator=None
            started=time.perf_counter();errors=[];termination='TIME_LIMIT'
            update_wall=0.;frs_plan_count=0
            save(directory/'handover_state.json',dict(state=asdict(state),state_sha256=state_signature(state),
                source_time_s=entry_step*.01,entry_packet_sha256=digest(asdict(packet_at(b,memory,state,entry_step,ds))),
                history_tracks_sha256=digest([asdict(t) for t in memory.estimates(entry_step*.01)])))
            with gzip.open(directory/'plans.jsonl.gz','wt',encoding='utf-8') as pf, \
                 gzip.open(directory/'inputs.jsonl.gz','wt',encoding='utf-8') as inputs, \
                 gzip.open(directory/'controls.jsonl.gz','wt',encoding='utf-8') as cf:
                for c in controls:line(cf,c)
                for step in range(entry_step,round(args.duration/.01)+1):
                    now=step*.01
                    if step%20==0 or step==entry_step:
                        save(directory/'progress.json',dict(time_s=now,method=method,planning_attempts=len(plans),phase='INDEPENDENT'))
                    row,reason=evaluate(b,state,step,'INDEPENDENT',last_recovery);rows.append(row)
                    if reason:termination=reason;break
                    if step==round(args.duration/.01):break
                    update_start=time.perf_counter()
                    if step!=entry_step and step%4==0:
                        if method=='full':ds=sense(b,state,step,memory,engine,visibility,active)
                        else:
                            diagnostics={};free_space={}
                            ds,_=sensed_detections(b['env'].ego_body(state),b['env'].background(step//4),
                                b['scene'].visibility_config,b['scene'].uid,step//4,now,'5002',
                                namespace_prefix=b['scene'].sensor_namespace_prefix,diagnostics=diagnostics,free_space_output=free_space)
                            memory.update(ds,free_space=free_space['observation'])
                            for oid,d in diagnostics.items():visibility.append(dict(time_s=now,id=str(oid),
                                measurement_received=any(m.original_id==str(oid) for m in ds),
                                **{k:d[k] for k in ['occlusion_class','visible_samples','center_los_blocked','center_in_range']}))
                    packet=packet_at(b,memory,state,step,ds);context=engine.planner_context();line(inputs,asdict(packet))
                    if method=='frs':frs.observe(packet)
                    update_wall+=time.perf_counter()-update_start
                    if method=='frs':
                        begin=time.perf_counter();decision=frs.command(packet);elapsed=time.perf_counter()-begin
                        new_records=frs.plans[frs_plan_count:]
                        execution_wall=max(0.,elapsed-sum(p['wall_s'] for p in new_records))
                        planning_budget_ok=True
                        if len(frs.plans)>frs_plan_count:
                            admitted_wall=update_wall+elapsed;planning_budget_ok=admitted_wall<=request_budget
                            for record in frs.plans[frs_plan_count:]:
                                line(pf,record);plans.append(dict(time_s=now,phase='INDEPENDENT',
                                    ok=record['normal_plan_accepted'] and planning_budget_ok,
                                    wall_s=admitted_wall,mode=record['mode'],failure=record['failure']))
                            frs_plan_count=len(frs.plans);update_wall=0.
                            print(f'FRS t={now:.2f} v={state.v:.3f} mode={decision.mode}',flush=True)
                        if not decision.certified or not planning_budget_ok:
                            errors.append(dict(time_s=now,error=decision.reason,mode=decision.mode,wall_s=elapsed))
                            termination='FRS_NO_CERTIFIED_ACTION' if not decision.certified else 'FRS_REQUEST_BUDGET_REJECTED'
                            break
                        command=decision.control;recovery=decision.mode!='INDEPENDENT_PLAN'
                        moved,residual=advance_checked(state,command,b)
                        control=dict(time_s=now,phase='INDEPENDENT',before=asdict(state),after=asdict(moved),
                            command=asdict(command),recovery_active=recovery,
                            trace=dict(mode=decision.mode,certified=decision.certified,
                                observation_cutoff_s=decision.observation_cutoff_s,snapshot_sha256=decision.snapshot_sha256,
                                hidden_risk_used_for_control=True,full_risk_belief_used_for_control=False),
                            independent_dynamics_residual=residual,execution_check_wall_s=execution_wall)
                        controls.append(control);line(cf,control);state=moved;last_recovery=recovery
                        continue
                    if last_plan_time is None or now-last_plan_time>=.2-1e-8:
                        begin=time.perf_counter()
                        if method=='full':
                            try:
                                active=full.request(dict(op='plan',packet=asdict(packet),risk_context=context))
                                if update_wall+time.perf_counter()-begin>request_budget:raise TimeoutError('OFFLINE_REQUEST_ACCEPTANCE_BUDGET')
                                ok=bool(active['solver_success']) and not active.get('candidate_validation_failure',False)
                                line(pf,active)
                            except Exception as exc:
                                error=dict(time_s=now,error=str(exc),failure_kind=getattr(exc,'failure_kind',type(exc).__name__),
                                    reference_diagnostics=getattr(exc,'reference_diagnostics',None))
                                errors.append(error)
                                active=dict(plan_index=-len(errors),source_time_s=now,solver_success=False,
                                    candidate_validation_failure=True,planning_error=error['error'])
                                ok=False;line(pf,error)
                        else:
                            active=common.plan(state,now,max(.2,min(6.,args.duration-now)))
                            ok=bool(active.get('speed_ok')) and update_wall+time.perf_counter()-begin<=request_budget
                            if not ok:
                                common.last_plan=None;common.plan_time=None
                                errors.append(dict(time_s=now,error=active.get('error','REQUEST_BUDGET'),failure_kind='EM_PLAN_FAILURE'))
                            line(pf,active)
                        wall=update_wall+time.perf_counter()-begin;update_wall=0.
                        plans.append(dict(time_s=now,phase='INDEPENDENT',ok=ok,wall_s=wall))
                        last_plan_time=now
                        print(f'{method.upper()} t={now:.2f} v={state.v:.3f} ok={ok} wall={wall:.3f}',flush=True)
                    execution_started=time.perf_counter()
                    if method=='full':
                        command,trace=coordinator.prepare(packet,active,now-last_plan_time,.01,context)
                        coordinator.ensure_unchanged(state,command,.01)
                        recovery=trace['recovery_active']
                    else:
                        command,recovery=common.command(state,now,.01,b['route']);trace=dict(
                            recovery_active=recovery,recovery_kind='EM_JERK_BRAKE' if recovery else None,
                            hocbf_called=False,hidden_risk_used_for_control=False)
                    moved,residual=advance_checked(state,command,b)
                    if method=='full':coordinator.record_applied(state,command,moved,.01,trace)
                    control=dict(time_s=now,phase='INDEPENDENT',before=asdict(state),after=asdict(moved),
                        command=asdict(command),recovery_active=recovery,trace=trace,independent_dynamics_residual=residual)
                    control['execution_check_wall_s']=time.perf_counter()-execution_started
                    controls.append(control);line(cf,control)
                    state=moved;last_recovery=recovery
            result=summary(rows,plans,controls,visibility,engine,started);result['termination_reason']=termination
            result['method']='CommonApproach + '+method.upper()
            result['entry_time_s']=entry_step*.01;result['entry_state_sha256']=state_signature(prefix['state'])
            result['entry_packet_sha256']=digest(asdict(packet_at(b,prefix['memory'],prefix['state'],entry_step,prefix['ds'])))
            if method=='frs':
                from experiments.frs_sixian_occlusion.vehicle_belief import geometry_diagnostics
                save(directory/'geometry_diagnostics.json',geometry_diagnostics())
                result['first_positive_risk_s']=None
                result.update(method='CommonApproach + FRS',frs_internal_plans=len(frs.plans),
                    frs_normal_plans=sum(p['normal_plan_accepted'] for p in frs.plans),
                    forbidden_future_observation_calls=sum(p['forbidden_future_observation_calls'] for p in frs.plans),
                    full_risk_used_for_frs_control=False,uncertified_actions_executed=0)
            elif method=='em':
                result['first_positive_risk_s']=None
                result['full_risk_used_for_em_control']=False
            if method=='full':
                result['hocbf_actual_calls']=sum(e['purpose']=='ACTUAL_CONTROL_PROPOSAL' and e['applied'] and e['trigger'] for e in bridge.events)
                result['hocbf_executed_changes']=sum(e['purpose']=='ACTUAL_CONTROL_PROPOSAL' and e['applied'] and bool(e['executed_acceleration_changed']) for e in bridge.events)
                with gzip.open(directory/'execution_checks.jsonl.gz','wt',encoding='utf-8') as f:
                    for event in coordinator.events:line(f,event)
                with gzip.open(directory/'hocbf_events.jsonl.gz','wt',encoding='utf-8') as f:
                    for event in bridge.events:line(f,event)
            write_csv(directory/'states.csv',rows);write_csv(directory/'visibility.csv',visibility)
            write_csv(directory/'planning_events.csv',plans)
            write_csv(directory/'risk.csv',[{k:r[k] for k in ['source_time_s','final_belief','evidence_max','valid_path_count']} for r in engine.records])
            save(directory/'planning_errors.json',errors);save(directory/'summary.json',result)
            summaries[method]=result
        save(out/'comparison.json',summaries)
        save(out/'status.json',dict(status='COMPLETE',common_prefix_generated_online=True,
            same_entry_state=True,same_handover_packet=True,methods=['full','em','frs'],
            original_ego_future_not_replayed=True,entry_time_s=entry_step*.01))
        print('COMPLETE '+str(out),flush=True)
    finally:
        if native is not None:native.close()
        full.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'scene_geometry/config_full_map_0_20s_full_r0_reference13mps_visibility_20261120.json')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--duration',type=float,default=20.)
    parser.add_argument('--request-budget-s',type=float,default=60.,
        help='Explicit offline planning admission budget, identical for all three methods; not a realtime claim')
    args=parser.parse_args()
    if not 0<args.duration<=20:raise ValueError('Duration outside declared background record')
    if not np.isfinite(args.request_budget_s) or not 1.<=args.request_budget_s<120.:
        raise ValueError('Request budget must cover the reference stage and stay below transport timeout')
    run(args)


if __name__=='__main__':main()
