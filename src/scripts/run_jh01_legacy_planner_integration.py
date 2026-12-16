"""One JH01 nominal run: original planning chain, fixed risk, no HOCBF."""
from __future__ import annotations
import argparse
from copy import deepcopy
import csv
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from shapely import wkt
from shapely.geometry import Point
from planning_control.controlled_ego_336 import SpatialRoute,propagate
from planning_control.jh_legacy_planner import LegacyStrategyTracker,ForbiddenCallGuard
from datasets.jh_closed_loop_scene import ReplayEnvironment,sensed_detections,visibility_row
from datasets.jh_online_task import goal_status
from datasets.sind_case_visibility import full_occlusion_intervals
from datasets.sind_native_commonroad import sha256,environment_inventory
from scripts.run_jh01_closed_loop_comparison import (
    load,make_scene,initialize,warmup,state_row,statistics,public_visibility,public_events)
from scripts.audit_jh_original_scenes import save_json,save_csv,clean


NEW_FILES=[
 'configs/jh01_legacy_planner_integration.json','planning_control/jh_legacy_planner.py',
 'scripts/jh_legacy_planner_worker.py','scripts/run_jh01_legacy_planner_integration.py',
 'scripts/validate_jh01_legacy_planner_integration.py','datasets/jh_legacy_planner_rendering.py',
 'tests/test_jh_legacy_planner.py','docs/jh01_legacy_planner_integration.md',
 'configs/jh01_legacy_planner_optimization.json','planning_control/jh_legacy_geometry.py',
 'datasets/jh_legacy_performance.py','scripts/run_jh01_legacy_planner_optimization.py',
 'scripts/validate_jh01_legacy_planner_optimization.py','tests/test_jh_legacy_optimization.py',
 'docs/jh01_legacy_planner_optimization.md',
 'planning_control/jh_nearest_objects.py','configs/jh01_nearest8.json',
 'scripts/run_jh01_nearest8.py','scripts/validate_jh01_nearest8.py',
 'tests/test_jh_nearest8.py','docs/jh01_nearest8.md',
 'datasets/jh_background_ablation.py','configs/jh01_nearest8_remove284.json',
 'scripts/run_jh01_nearest8_remove284.py','scripts/validate_jh01_nearest8_remove284.py',
 'tests/test_jh_background_ablation.py','docs/jh01_nearest8_remove284.md']


def dump_line(stream,row):
    stream.write(json.dumps(clean(row),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')


class PlannerWorker:
    def __init__(self,cfg,out,initialization):
        self.stderr=(out/'planner_worker_stderr.txt').open('w',encoding='utf-8')
        self.process=subprocess.Popen([cfg['worker_python'],'-X','utf8',str(ROOT/cfg.get('worker_script','scripts/jh_legacy_planner_worker.py'))],
            cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,encoding='utf-8',bufsize=1)
        self.q=queue.Queue();self.timeout=cfg['worker_transport_timeout_s']
        def read():
            for line in self.process.stdout:self.q.put(line)
            self.q.put(None)
        self.thread=threading.Thread(target=read,daemon=True);self.thread.start()
        self.identity=self.request(dict(op='initialize',data=initialization))

    def request(self,message):
        begin=time.perf_counter()
        self.process.stdin.write(json.dumps(clean(message),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        self.process.stdin.flush()
        try:line=self.q.get(timeout=self.timeout)
        except queue.Empty:raise TimeoutError('Planner transport timeout; not HOCBF recovery')
        if line is None:raise RuntimeError('Planner process ended; see stderr')
        try:answer=json.loads(line)
        except ValueError:raise RuntimeError('Unexpected planner stdout: '+line[:300])
        if not answer['ok']:
            error=RuntimeError(answer['error'])
            error.reference_diagnostics=answer.get('reference_diagnostics')
            error.failure_kind=answer.get('failure_kind','WORKER_ERROR')
            error.transport_wall_s=time.perf_counter()-begin
            raise error
        result=answer['result']
        result['transport_wall_s']=time.perf_counter()-begin
        return result

    def close(self):
        try:
            if self.process.poll() is None:self.request(dict(op='close'))
            self.process.wait(timeout=10)
        finally:
            if self.process.poll() is None:self.process.terminate();self.process.wait(timeout=10)
            self.stderr.close()


def protected_inputs(cfg,source):
    paths={Path(source).resolve()}
    for n in ('configs/jh01_online_trajectory_planning.json','configs/jh01_closed_loop_comparison.json',
              'configs/sind_controlled_ego_336.json','configs/jh_units_geometry_audit.json'):
        paths.add(ROOT/n)
    for folder in ('outputs/sind_398_four_method_reproduction','outputs/jh_original_scene_audit/JH01',
                   'outputs/jh01_online_trajectory_planning','outputs/jh01_failure_attribution','outputs/jh01_closed_loop_comparison'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and 'pytest_tmp' not in p.parts:
                paths.add(p)
    for previous in (ROOT/'outputs').glob('jh01_legacy_planner_integration*'):
        for p in previous.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and 'pytest_tmp' not in p.parts:paths.add(p)
    for n in ('datasets/jh_scene.py','datasets/jh_closed_loop_scene.py','datasets/jh_geometry_contract.py',
              'datasets/jh_online_task.py','datasets/visibility_2d.py','datasets/sind_interaction_audit.py',
              'planning_control/controlled_ego_336.py','planning_control/joint_simulator.py',
              'planning_control/jh_online_planner.py','planning_control/jh_closed_loop.py',
              'planning_control/creep_policy.py','planning_control/explicit_vru_risk.py',
              'four/game_theoretic_planner_v8.py','four/casadi_game_solver.py','four/common_types_v1.py'):
        paths.add(ROOT/n)
    return {str(p.resolve()):sha256(p) for p in sorted(paths)}


def fresh_output(requested):
    requested=requested.resolve()
    if not requested.is_relative_to(ROOT/'outputs'):raise ValueError('Use project outputs')
    p=requested;n=2
    while p.exists():p=requested.with_name(requested.name+f'_{n:02d}');n+=1
    p.mkdir(parents=True)
    return p


def run(scene,route,env,base,jh,cfg,vehicle,task,initial,start_step,memory,history,out,worker,legacy_policy,risk_engine=None,execution_filter=None,*,case_context=None):
    loop_begin=time.perf_counter()
    ego_id='276' if case_context is None else case_context['ego_id']
    target_id='266' if case_context is None else case_context['target_id']
    relation=None if case_context is None else (ego_id,case_context['occluder_id'],target_id)
    run_label='legacy_original_hocbf' if cfg.get('enable_hocbf',False) else 'legacy_planner_no_hocbf'
    excluded=set(getattr(env,'excluded_original_ids',()))
    corridor=wkt.loads(task['assumed_corridor']['wkt']);region=wkt.loads(task['offline_interaction_region_wkt'])
    start=task['start_time_s'];state=initial;tracker=LegacyStrategyTracker(vehicle,cfg,legacy_policy)
    execution_coordinator=None;recovery_enabled=cfg.get('failure_recovery',{}).get('enabled',False)
    if cfg.get('execution_validation',{}).get('enabled'):
        from planning_control.jh_execution_validation import ExecutionCoordinator,NoVerifiedExecutionAction
        if bool(cfg.get('enable_hocbf'))!=(execution_filter is not None):raise ValueError('Enabled HOCBF requires the original execution bridge')
        coordinator_class=ExecutionCoordinator
        if recovery_enabled:
            from planning_control.jh_failure_recovery import RecoveryExecutionCoordinator,PhysicalRecoveryUnavailable
            coordinator_class=RecoveryExecutionCoordinator
        execution_coordinator=coordinator_class(tracker,vehicle,route,corridor,cfg,proposal_filter=execution_filter)
    controls=[];states=[];plans=[];visibility=[];measurements=[];perceptions=[];contacts=[];background_checks=[];planning_errors=[]
    parent_cycles=[];parent_cycle=None
    def close_parent_cycle(wall_end,source_end):
        if parent_cycle is None:return
        parent_cycle.update(end_source_time_s=float(source_end),wall_elapsed_s=wall_end-parent_cycle['start_perf_counter_s'])
        parent_cycle['over_budget']=parent_cycle['wall_elapsed_s']>parent_cycle['budget_s']
    goal=task['goal'];termination=None;active=None;last_plan=None;closest=None;target_min=None;guard=ForbiddenCallGuard()
    source=[(s,scene.times[s]) for s in sorted(scene.times) if s>=start_step]
    def evaluate(now,left):
        nonlocal closest,target_min
        nearest,hits=env.evaluate(state,now,jh['task']['collision_area_tolerance_m2'])
        if nearest and (closest is None or nearest['distance_m']<closest['distance_m']):closest=dict(nearest,original_time_s=now)
        target=next((poly for oid,poly,_ in env.collision_background(float(now)) if oid==target_id),None)
        body=env.ego_body(state).polygon
        target_gap=body.distance(target) if target is not None else None
        if target_gap is not None:target_min=target_gap if target_min is None else min(target_min,target_gap)
        outside=float(body.difference(corridor).area)
        gs=goal_status(state,body,goal,region,jh['goal']['minimum_obb_clearance_from_intersection_m'])
        states.append(state_row(run_label,state,now,start,left,
            scene_uid=scene.uid,minimum_all_background_obb_gap_m=nearest['distance_m'] if nearest else None,
            nearest_original_id=nearest['original_id'] if nearest else None,target266_obb_gap_m=target_gap if target_id=='266' else None,
            corridor_outside_area_m2=outside,**gs))
        if hasattr(scene,'original_frame_id'):
            states[-1]['original_frame_id']=scene.original_frame_id(left)
        contacts.extend(dict(scene_uid=scene.uid,original_time_s=now,simulation_time_s=now-start,**h) for h in hits)
        if hits:reason='FIRST_EGO_BACKGROUND_TEMPLATE_OBB_OVERLAP'
        elif outside>jh['corridor']['containment_tolerance_m2'] and not recovery_enabled:reason='ASSUMED_CORRIDOR_EXIT'
        elif gs['task_completed']:reason='GOAL_REGION_HEADING_SPEED_AND_WHOLE_BODY_CLEAR'
        elif now-start>=jh['task']['maximum_duration_s']-1e-7:reason='TASK_TIME_LIMIT'
        else:return None
        return dict(reason=reason,task_completed=bool(gs['task_completed'] and not hits and outside<=jh['corridor']['containment_tolerance_m2']),
            original_time_s=now,simulation_time_s=now-start,objects=[h['original_id'] for h in hits],goal_status=gs,
            **(dict(actual_overlap_speed_mps=state.v,actual_overlap_body_yaw_rad=state.phi) if recovery_enabled and hits else {}))
    termination=evaluate(start,start_step)
    with gzip.open(out/'planning_cycles.jsonl.gz','wt',encoding='utf-8') as pf, \
         gzip.open(out/'controller_inputs.jsonl.gz','wt',encoding='utf-8') as inf, \
         gzip.open(out/'execution_steps.jsonl.gz','wt',encoding='utf-8') as ef:
        for ordinal,(step,now) in enumerate(source):
            if termination:break
            begin=time.perf_counter();bg=env.background(step)
            active_ids={a.body.original_id for a in bg.values()}
            if active_ids!=set(scene.frames[step])-{ego_id}-excluded:raise ValueError('Background mismatch')
            maximum_error=0.
            for a in bg.values():
                row=scene.frames[step][a.body.original_id]
                maximum_error=max(maximum_error,abs(a.body.center[0]-row['x']),abs(a.body.center[1]-row['y']),
                                  abs(a.vx-row['vx']),abs(a.vy-row['vy']))
            background_checks.append(dict(analysis_sample_index=step,original_time_s=now,participants=len(bg),
                original276_removed='276' not in active_ids,participant284_present='284' in active_ids,
                participant284_in_source_record='284' in scene.frames[step],
                active_original_ids_json=json.dumps(sorted(active_ids)),maximum_state_error=maximum_error))
            sensor,pair=sensed_detections(env.ego_body(state),bg,scene.visibility_config,scene.uid,step,now,target_id,
                namespace_prefix=getattr(scene,'sensor_namespace_prefix','OnSiteVRU_JH_'))
            memory.update(sensor);elapsed_sensor=time.perf_counter()-begin
            if risk_engine is not None:
                risk_engine.update(memory.packet(scene_uid=scene.uid,ego=state,source_time_s=now,sim_time_s=now-start,
                    source_left_frame=step,measurements=sensor),active)
            measurements.extend(asdict(d) for d in sensor)
            visibility.append(visibility_row(scene,step,state,pair,target_id,run_label,'runtime',start,relation=relation))
            perceptions.append(dict(original_time_s=now,perception_and_background_s=elapsed_sensor,detected=len(sensor)))
            if ordinal%100==0:print(f'JH01 source={now:.2f}, speed={state.v:.3f}, plans={len(plans)}',flush=True)
            if ordinal+1==len(source):
                termination=dict(reason='NECESSARY_SOURCE_CONTEXT_ENDED',task_completed=False,original_time_s=now,simulation_time_s=now-start,objects=[]);break
            right,right_time=source[ordinal+1]
            gap_tolerance=1e-6 if case_context is None else case_context['source_gap_tolerance_s']
            if right!=step+1 or abs(right_time-now-scene.dt)>gap_tolerance:
                termination=dict(reason='NECESSARY_SOURCE_TIME_GAP',task_completed=False,original_time_s=now,simulation_time_s=now-start,objects=[]);break
            right_time=min(right_time,task['task_deadline_original_time_s'])
            n=math.ceil((right_time-now)/jh['task']['control_step_s']-1e-7)
            if n<=0:break
            dt=(right_time-now)/n
            for k in range(n):
                anchor=now+k*dt;end=now+(k+1)*dt
                packet=memory.packet(scene_uid=scene.uid,ego=state,source_time_s=anchor,sim_time_s=anchor-start,
                    source_left_frame=step,measurements=sensor if k==0 else ())
                if active is None or anchor-last_plan>=cfg['planning_period_s']-1e-7:
                    request=dict(op='plan',packet=asdict(packet))
                    if risk_engine is not None:request['risk_context']=risk_engine.planner_context()
                    request_begin=time.perf_counter()
                    close_parent_cycle(request_begin,anchor)
                    parent_cycle=dict(cycle_index=len(parent_cycles),source_time_s=float(anchor),start_perf_counter_s=request_begin,
                        budget_s=min(cfg['planning_period_s'],cfg['planning_wall_time_budget_s']),
                        clock_scope='request start to next request start or loop exit; includes applied controls, interleaved perception/evaluation and loop logging',
                        controls=0,recovery_controls=0,normal_controls=0)
                    parent_cycles.append(parent_cycle)
                    try:active=worker.request(request)
                    except Exception as exc:
                        if not recovery_enabled:
                            termination=dict(reason='NECESSARY_PLANNER_DATA_OR_TRANSPORT_FAILURE',error=repr(exc),task_completed=False,
                                original_time_s=anchor,simulation_time_s=anchor-start,objects=[]);break
                        planning_errors.append(dict(source_time_s=anchor,error=repr(exc),rejected_action_applied=False,
                            failure_kind=getattr(exc,'failure_kind',type(exc).__name__),
                            request_total_wall_s=time.perf_counter()-request_begin,
                            transport_wall_s=getattr(exc,'transport_wall_s',None),
                            reference_diagnostics=getattr(exc,'reference_diagnostics',None),
                            disposition='recompute physical recovery from actual state; retry on the unchanged planning clock'))
                        active=dict(plan_index=-len(planning_errors),source_time_s=anchor,solver_success=False,
                            candidate_validation_failure=True,selected_candidate_id=None,selected_branch='planning_transport_failure',
                            planning_error=repr(exc))
                        parent_cycle.update(request_outcome='WORKER_EXCEPTION',failure_kind=getattr(exc,'failure_kind',type(exc).__name__),
                            request_wall_s=planning_errors[-1]['request_total_wall_s'])
                    else:
                        dump_line(pf,dict(scene_uid=scene.uid,**active));plans.append(active)
                        parent_cycle.update(request_outcome='SAVED_PLAN',failure_kind=None,request_wall_s=active['transport_wall_s'])
                    parent_cycle['plan_index']=active['plan_index']
                    last_plan=anchor
                begin=time.perf_counter()
                risk_context=risk_engine.planner_context() if risk_engine is not None else None
                if execution_coordinator is not None:
                    try:
                        with guard:command,trace=execution_coordinator.prepare(packet,active,anchor-last_plan,dt,risk_context)
                    except NoVerifiedExecutionAction as exc:
                        termination=dict(reason='NO_VERIFIED_EXECUTION_ACTION',task_completed=False,original_time_s=anchor,
                            simulation_time_s=anchor-start,objects=[],predicted_objects=sorted({r['original_id'] for r in exc.event['overlaps']}),
                            execution_check_id=exc.event['check_id'],check_status=exc.event['status'],reasons=exc.event['reasons'],
                            no_control_applied=True,not_a_task_or_avoidance_success=True)
                        break
                    except Exception as exc:
                        if not recovery_enabled or not isinstance(exc,PhysicalRecoveryUnavailable):raise
                        termination=dict(reason='PHYSICAL_RECOVERY_UNAVAILABLE',task_completed=False,original_time_s=anchor,
                            simulation_time_s=anchor-start,objects=[],execution_check_id=exc.event['check_id'],
                            reasons=exc.event['reasons'],error=exc.event.get('preparation_error'),no_control_applied=True)
                        break
                    execution_coordinator.ensure_unchanged(state,command,dt)
                else:
                    with guard:command,trace=tracker.command(packet,active,anchor-last_plan,dt,risk_context)
                    if execution_filter is not None:
                        command,trace=execution_filter(packet,command,trace,dt)
                control_s=time.perf_counter()-begin
                begin=time.perf_counter();moved=propagate(state,command,dt,vehicle,route);integration_s=time.perf_counter()-begin
                if execution_coordinator is not None:execution_coordinator.record_applied(state,command,moved,dt,trace)
                row=dict(scene_uid=scene.uid,control_index=len(controls),source_time_s=anchor,
                    original_frame_id=scene.original_frame_id(step) if hasattr(scene,'original_frame_id') else None,source_left_analysis_sample_index=step,source_right_analysis_sample_index=right,
                    simulation_time_s=anchor-start,dt_s=dt,before_state=asdict(state),after_state=asdict(moved),
                    **trace,control_s=control_s,integration_s=integration_s)
                if active.get('candidate_validation',{}).get('enabled'):
                    row.update(planning_cycle_id=active['plan_index'],selected_candidate_id=active['selected_candidate_id'],
                        selected_branch=active['selected_branch'],candidate_selection_reason=active['selection_reason'],
                        candidate_validation_failure=active['candidate_validation_failure'],
                        selected_candidate_validated=not active['candidate_validation_failure'],
                        execution_modifications_revalidated=execution_coordinator is not None and not trace.get('recovery_active',False))
                controls.append(row);dump_line(ef,row);dump_line(inf,dict(control_index=row['control_index'],**asdict(packet)))
                if parent_cycle is not None:
                    parent_cycle['controls']+=1
                    parent_cycle['recovery_controls' if row.get('recovery_active') else 'normal_controls']+=1
                state=moved;termination=evaluate(end,step)
                if termination:break
            if termination:break
    if termination is None:termination=dict(reason='TASK_OR_SOURCE_LIMIT',task_completed=False,original_time_s=states[-1]['original_time_s'],simulation_time_s=states[-1]['simulation_time_s'],objects=[])
    close_parent_cycle(time.perf_counter(),termination['original_time_s'])
    save_json(out/'parent_cycles.json',parent_cycles)
    save_csv(out/'parent_cycles.csv',parent_cycles,rename=False)
    events=full_occlusion_intervals([*deepcopy(history),*visibility],scene.dt,scene.uid+'__'+run_label,jh['task']['visible_confirmation_frames'])
    first=contacts[0] if contacts else None
    summary=dict(name=cfg['name'],scene_uid=scene.uid,task_completed=termination['task_completed'],termination_reason=termination['reason'],
        terminal_original_time_s=termination['original_time_s'],terminal_simulation_time_s=termination['simulation_time_s'],
        first_contact_original_id=first['original_id'] if first else None,
        first_contact_original_time_s=first['original_time_s'] if first else None,
        first_contact_simulation_time_s=first['simulation_time_s'] if first else None,
        target266_minimum_obb_gap_m=target_min if target_id=='266' else None,minimum_all_background_obb_gap_m=closest['distance_m'] if closest else None,
        nearest_all_background_original_id=closest['original_id'] if closest else None,
        passage_time_s=termination['simulation_time_s'] if termination['task_completed'] else None,
        planning_cycles=len(plans),control_steps=len(controls),perception_cycles=len(visibility),
        solver_failure_cycles=sum(not p['solver_success'] for p in plans),
        planner_deadline_misses=sum(p['deadline_exceeded'] for p in plans),
        selected_candidate_diagnostic_infeasible_cycles=(None if any(p['candidates'][0]['feasible_diagnostic'] is None for p in plans)
            else sum(p['candidates'][0]['feasible_diagnostic'] is False for p in plans)),
        candidate_geometry_mode=cfg.get('performance',{}).get('candidate_geometry_mode','online'),
        candidate_geometry_deferred_cycles=sum(p['candidates'][0]['feasible_diagnostic'] is None for p in plans),
        policy_override_steps=sum(r['policy_overrode_tracker'] for r in controls),
        acceleration_rate_limited_steps=sum(r['acceleration_rate_limited'] for r in controls),
        actuator_limited_steps=sum(r['acceleration_limited'] or r['motion_rate_limited'] for r in controls),
        maximum_deceleration_mps2=max([0.]+[-r['actual_acceleration_mps2'] for r in controls]),
        fixed_hidden_risk=.25 if risk_engine is None else None,
        risk_inference_calls=0 if risk_engine is None else len(risk_engine.records),
        risk_input_type='FIXED_0.25_PLUS_LAWFUL_CV' if risk_engine is None else 'PAPER_CH3_ONLINE_PLUS_LAWFUL_CV',
        hocbf_calls=sum(bool(r['hocbf_called']) for r in controls),hocbf_recovery_calls=0,forbidden_calls=guard.calls,
        background_unchanged=all(r['maximum_state_error']==0 for r in background_checks),
        all_background_participants_retained=len(scene.tracks)-1-len(excluded),
        source_background_participant_count=len(scene.tracks)-1,
        excluded_background_original_ids=sorted(excluded),synthetic_background_ablation=bool(excluded),
        total_loop_wall_s=time.perf_counter()-loop_begin,
        simulate_computation_delay=False,timing=dict(planning=statistics([p['solve_s'] for p in plans]),
            planner_transport=statistics([p['transport_wall_s'] for p in plans]),
            original_nlp=statistics([p['original_solve_time_ms']/1000 for p in plans]),
            strategy_and_physical_mapping=statistics([r['control_s'] for r in controls]),
            integration=statistics([r['integration_s'] for r in controls]),
            perception_and_background=statistics([r['perception_and_background_s'] for r in perceptions])))
    if risk_engine is not None:
        summary['timing']['risk_inference']=statistics([r['inference_wall_s'] for r in risk_engine.records if r['phase']=='runtime'])
        risk_engine.save(out)
        if cfg.get('reactive_only'):
            summary.update(risk_input_type='REACTIVE_NEUTRAL_CLOCK_PLUS_LAWFUL_CV',risk_inference_calls=0,
                neutral_risk_clock_updates=len(risk_engine.records),reactive_definition='REACTIVE_NORMAL_ONLY_V2',
                hidden_backup_enabled=False,extra_visible_threshold_policy_enabled=False,
                common_candidate_and_execution_validation_retained=True)
    summary.update(parent_cycle_count=len(parent_cycles),parent_cycle_over_budget_count=sum(c['over_budget'] for c in parent_cycles),
        parent_cycle_clock_scope='Planning request start to next planning request start; first perception startup excluded; final cycle ends at loop exit',
        before_first_parent_cycle_wall_s=None if not parent_cycles else parent_cycles[0]['start_perf_counter_s']-loop_begin)
    summary['timing']['parent_cycle_wall']=statistics([c['wall_elapsed_s'] for c in parent_cycles])
    if cfg.get('candidate_validation',{}).get('enabled'):
        summary.update(candidate_validation_failure_cycles=sum(p['candidate_validation_failure'] for p in plans),
            selected_backup_cycles=sum(p['selected_branch']=='backup' for p in plans),
            validation_original_emergency_cycles=sum(p['selected_branch']=='original_validation_failure_emergency' for p in plans),
            execution_modifications_revalidated=False)
        for stage,key in [('candidate_road','road_s'),('candidate_dynamic','dynamic_s'),('candidate_motion','motion_s'),
                          ('candidate_selection','selection_s'),('refined_occupancy','refined_occupancy_build_s')]:
            summary['timing'][stage]=statistics([p['candidate_validation'][key] for p in plans])
        summary['timing']['prediction_package']=statistics([p['prediction_occupancy_package']['build_timing_s']['total_build_s'] for p in plans])
    if execution_coordinator is not None:
        checks=execution_coordinator.events
        with gzip.open(out/'execution_checks.jsonl.gz','wt',encoding='utf-8') as f:
            for event in checks:dump_line(f,event)
        save_csv(out/'execution_check_summary.csv',[{k:v for k,v in e.items() if k not in ('projected_states','projected_controls','projected_traces','occupancy','overlaps','road_violations')} for e in checks],rename=False)
        summary.update(final_execution_check_enabled=True,execution_check_attempts=len(checks),
            execution_check_verified=sum(e['status']=='VERIFIED_FINITE_HORIZON' for e in checks),
            no_verified_execution_action=sum(e['no_verified_execution_action'] for e in checks),
            final_execution_failure_terminates_without_applying_control=True,execution_modifications_revalidated=True,
            jerk_semantics=cfg['execution_validation']['jerk_semantics'])
        for key in ('total_s','preparation_s','occupancy_s','road_s','dynamic_s'):
            summary['timing']['execution_check_'+key]=statistics([e[key] for e in checks])
        if recovery_enabled:
            summary.update(failure_recovery_version=cfg['failure_recovery']['version'],
                final_execution_failure_terminates_without_applying_control=False,
                execution_modifications_revalidated='NORMAL_ACTIONS_ONLY_RECOVERY_EXPLICITLY_UNVERIFIED',
                normal_jerk_semantics=cfg['execution_validation']['jerk_semantics'],
                recovery_jerk_semantics=cfg['failure_recovery']['comfort_jerk'],
                rejected_normal_proposal_count=sum(e['status'] in ('REJECTED','INCOMPLETE') for e in checks),
                recovery_applied_steps=sum(r.get('recovery_active',False) for r in controls),
                recovery_applied_time_s=sum(r['dt_s'] for r in controls if r.get('recovery_active',False)),
                recovery_comfort_jerk_exceeding_steps=sum(r.get('recovery_active',False) and r.get('comfort_jerk_exceeded',False) for r in controls),
                recovery_maximum_abs_command_jerk_mps3=max([0.]+[abs(r['command_jerk_mps3']) for r in controls if r.get('recovery_active',False)]),
                actual_corridor_exit_diagnostic_only=True,
                actual_corridor_exit_steps=sum(r['corridor_outside_area_m2']>jh['corridor']['containment_tolerance_m2'] for r in states),
                planning_transport_errors=len(planning_errors))
            save_json(out/'planning_errors.json',planning_errors)
    if case_context is not None:
        summary.update(configured_ego_original_id=ego_id,configured_target_original_id=target_id,
            target_minimum_obb_gap_m=target_min,source_case_id=case_context['case_id'])
    for name,rows in [('states',states),('execution_steps',controls),('visibility_frames',public_visibility(visibility)),
        ('measurements',measurements),('background_consistency',background_checks),('first_contacts',contacts),
        ('occlusion_events',public_events(events)),('perception_timing',perceptions)]:save_csv(out/(name+'.csv'),rows,rename=False)
    save_csv(out/'planning_summary.csv',[{k:v for k,v in p.items() if k not in (
        'candidates','allowed_predictions','explicit_assessments','nlp_selected_predictions','nlp_prediction_payload')} for p in plans],rename=False)
    save_json(out/'summary.json',summary);save_json(out/'termination.json',termination)
    save_json(out/'occlusion_events.json',public_events(events))
    flat={k:v for k,v in summary.items() if k not in ('timing','forbidden_calls')}
    for stage,stats in summary['timing'].items():flat.update({stage+'_'+k:v for k,v in stats.items()})
    save_csv(out/'result_table.csv',[flat],rename=False)
    return dict(summary=summary,states=states,controls=controls,plans=plans,contacts=contacts,visibility=visibility)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/jh01_legacy_planner_integration.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/jh01_legacy_planner_integration')
    args=parser.parse_args(argv);cfg=load(args.config)
    if cfg['fixed_hidden_risk']!=.25 or any(cfg[k] for k in ('enable_hocbf','enable_hocbf_recovery','enable_risk_inference')):
        raise ValueError('Step2 requires fixed .25, inference/HOCBF/recovery disabled')
    out=fresh_output(args.output_dir);print('OUTPUT_DIR='+str(out),flush=True)
    jh=load(ROOT/cfg['jh_config']);base=load(ROOT/jh['baseline_config'])
    scene,route,vehicle_cfg,evidence,source=make_scene(base);vehicle=vehicle_cfg['vehicle']
    from datasets.jh_background_ablation import excluded_ids,FixedIdAblationEnvironment
    excluded=excluded_ids(cfg,scene)
    if excluded:
        env=FixedIdAblationEnvironment(scene,'276',excluded)
    elif cfg.get('performance',{}).get('batch_replay_obb',False):
        from datasets.jh_legacy_performance import VectorizedReplayEnvironment
        env=VectorizedReplayEnvironment(scene,'276')
    else:env=ReplayEnvironment(scene,'276')
    task=load(ROOT/cfg['accepted_task'])
    start_step,initial=initialize(scene,route,vehicle,base)
    if task['initial_state']!=asdict(initial) or task['start_time_s']!=scene.times[start_step]:raise ValueError('Accepted initial state mismatch')
    if task['assumed_corridor']['half_width_m']!=4.5:raise ValueError('The frozen 9m assumed corridor must be kept')
    before=protected_inputs(cfg,source);save_json(out/'protected_inputs_before.json',before)
    save_json(out/'frozen_task.json',task)
    # Only truncate the static soft guide at the existing goal projection.
    s_goal=float(route.line.project(Point(task['goal']['center_x_m'],task['goal']['center_y_m'])))
    guide_points=[p for p,s in zip(route.points,route.arc) if s<s_goal-1e-9]+[route.point(s_goal)]
    guide=SpatialRoute(guide_points)
    old=load(ROOT/cfg['legacy_parameters']);legacy=load(ROOT/cfg['legacy_frozen_config'])['resolved_method_configs']['full']
    pc=dict(old['planner'],**cfg['legacy_planner_overrides'])
    policy_names=['v_creep','high_belief_threshold','exit_creep_belief','v_free','v_des']
    policy={k:v for k,v in legacy.items() if k in policy_names or k.startswith('explicit_')}
    # Same JH nominal reference, no legacy398 source speed/clock/trajectory data.
    policy['v_des']=base['risk']['free_speed_mps'];policy['v_free']=base['risk']['free_speed_mps']
    explicit={n:policy['explicit_'+n] for n in __import__('planning_control.explicit_vru_risk',fromlist=['ExplicitVRURiskConfig']).ExplicitVRURiskConfig.__dataclass_fields__ if 'explicit_'+n in policy}
    worker_cfg={k:cfg[k] for k in ('fixed_hidden_risk','planning_wall_time_budget_s','cv_adapter','topology_prior','strategy')}
    if 'nlp_actor_selection' in cfg:worker_cfg['nlp_actor_selection']=cfg['nlp_actor_selection']
    if 'performance' in cfg:
        worker_cfg['performance']={k:cfg['performance'][k] for k in (
            'nlp_capacity_bins','prebuild_nlp_cache','nlp_prebuild_capacities','candidate_geometry_mode')
            if k in cfg['performance']}
    initialization=dict(route_points=guide.points,corridor_wkt=task['assumed_corridor']['wkt'],vehicle=vehicle,
        planner_parameters=pc,explicit_parameters=explicit,config=worker_cfg)
    save_json(out/'frozen_config.json',dict(request=cfg,jh_config=jh,baseline=base,vehicle=vehicle,
        legacy_policy=policy,planner=pc,worker_initialization=initialization,
        raw_source_path=str(source),raw_source_sha256=sha256(Path(source)),unit_evidence=evidence,
        task_sha256=sha256(out/'frozen_task.json'),legacy_parameter_sha256=sha256(ROOT/cfg['legacy_parameters']),
        runtime=environment_inventory(),scene_uid=scene.uid,guide_diagnostics=guide.diagnostics,
        reference_guide_goal_projection_m=s_goal))
    save_json(out/'implementation_before_run.json',{n:sha256(ROOT/n) for n in NEW_FILES if (ROOT/n).exists()})
    save_csv(out/'static_soft_guide.csv',[dict(x_m=x,y_m=y,s_m=s) for (x,y),s in zip(guide.points,guide.arc)],rename=False)
    save_csv(out/'participant_roles.csv',[dict(scene_uid=scene.uid,original_id=oid,source_sim_id=scene.ids[oid],
        active_sim_id=None if oid in excluded else env.ego_sim_id if oid=='276' else scene.ids[oid],
        role=('EXCLUDED_FIXED_ID_SYNTHETIC_ABLATION' if oid in excluded else
              'UNIQUE_CONTROLLED_EGO_ORIGINAL_REFERENCE_ONLY' if oid=='276' else 'UNCHANGED_BACKGROUND_REPLAY'),
        raw_class=scene.lifetimes[oid]['classes']) for oid in scene.tracks],rename=False)
    memory,measurements,history,init=warmup(scene,env,route,vehicle,base,start_step)
    save_json(out/'initialization.json',init);save_csv(out/'history_measurements.csv',measurements,rename=False)
    save_csv(out/'history_visibility.csv',public_visibility(history),rename=False)
    from datasets.jh_online_rendering import task_figure
    task_figure(out,scene,task,initial,env)
    worker=PlannerWorker(cfg,out,initialization)
    save_json(out/'planner_worker_identity.json',worker.identity)
    try:result=run(scene,route,env,base,jh,cfg,vehicle,task,initial,start_step,memory,history,out,worker,policy)
    finally:worker.close()
    from datasets.jh_legacy_planner_rendering import render
    render(out,scene,task,result,env=env)
    changes=[p for p,h in before.items() if not Path(p).is_file() or sha256(Path(p))!=h]
    save_json(out/'run_checks.json',dict(protected_files_checked=len(before),changed_files=changes,
        only_one_nominal_run=True,no_gui_changes=True,no_other_cases_or_sensitivity=True,
        original_398_and_jh_algorithms_changed=False))
    if changes:raise RuntimeError('Protected source/output changed')
    print(json.dumps(clean(result['summary']),ensure_ascii=False,indent=2),flush=True)
    return out


if __name__=='__main__':main()
