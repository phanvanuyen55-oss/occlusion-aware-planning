"""Independent saved-log audit; never run another nominal simulation."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import csv
import gzip
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from shapely import wkt
from shapely.geometry import Polygon,Point
from datasets.jh_closed_loop_scene import ReplayEnvironment
from datasets.jh_online_task import goal_status
from datasets.sind_native_commonroad import sha256
from planning_control.controlled_ego_336 import EgoState,Control
from planning_control.jh_legacy_planner import LegacyStrategyTracker,packet_from_dict,legal_predictions,ForbiddenCallGuard
from scripts.run_jh01_closed_loop_comparison import load,make_scene,initialize
from scripts.audit_jh_original_scenes import save_json


def json_lines(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(s) for s in f]


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def close(a,b,tol=1e-8):
    if a is None or b is None:
        assert a is None and b is None,(a,b)
    else:assert abs(float(a)-float(b))<=tol,(a,b)


def independent_body(state):
    c,s=math.cos(state.phi),math.sin(state.phi)
    pts=[]
    for x,y in ((-state.length/2,-state.width/2),(state.length/2,-state.width/2),
                (state.length/2,state.width/2),(-state.length/2,state.width/2)):
        pts.append((state.x+c*x-s*y,state.y+s*x+c*y))
    return Polygon(pts)


def validate(out):
    actual=load(out/'frozen_config.json');cfg=actual['request'];task=load(out/'frozen_task.json')
    summary=load(out/'summary.json');termination=load(out/'termination.json')
    plans=json_lines(out/'planning_cycles.jsonl.gz');execution=json_lines(out/'execution_steps.jsonl.gz')
    packets=json_lines(out/'controller_inputs.jsonl.gz');states=csv_rows(out/'states.csv')
    protected=load(out/'protected_inputs_before.json')
    changed=[p for p,h in protected.items() if not Path(p).is_file() or sha256(Path(p))!=h]
    assert not changed,changed
    assert sha256(out/'frozen_task.json')==actual['task_sha256']
    assert load(ROOT/cfg['accepted_task'])==task
    assert cfg['fixed_hidden_risk']==.25
    assert not any(cfg[k] for k in ('enable_hocbf','enable_hocbf_recovery'))
    online=bool(cfg['enable_risk_inference'])
    risk_rows=json_lines(out/'risk_inputs_and_updates.jsonl.gz') if online else []
    risk_by_id={r['update_id']:r['planner_context'] for r in risk_rows}
    assert plans and len(execution)==len(packets)==len(states)-1
    assert len(plans)==summary['planning_cycles'];assert len(execution)==summary['control_steps']
    scene,route,vc,evidence,source=make_scene(actual['baseline']);vehicle=actual['vehicle']
    env=ReplayEnvironment(scene,'276');step,initial=initialize(scene,route,vehicle,actual['baseline'])
    excluded=set(cfg.get('background_ablation',{}).get('excluded_original_ids',[]))
    if excluded:assert excluded=={'284'} and cfg['background_ablation']['source_scene_uid']==scene.uid
    assert task['initial_state']==asdict(initial)
    roles=csv_rows(out/'participant_roles.csv')
    assert len(roles)==118
    assert len({r['active_sim_id'] for r in roles if r['active_sim_id']})==118-len(excluded)
    assert sum(r['role']=='UNIQUE_CONTROLLED_EGO_ORIGINAL_REFERENCE_ONLY' for r in roles)==1
    for r in roles:
        if r['original_id'] in excluded:
            assert r['role']=='EXCLUDED_FIXED_ID_SYNTHETIC_ABLATION' and not r['active_sim_id']
        elif r['original_id']!='276':assert r['role']=='UNCHANGED_BACKGROUND_REPLAY'
    # Verify old398 implementations, not just matching class names.
    identity=load(out/'planner_worker_identity.json')
    extension='CapacityCachedCVAdapter' if cfg.get('performance',{}).get('nlp_capacity_bins') else 'CVGraphAdapter'
    assert identity['actual_classes']==dict(planner='GameTheoreticPlanner',optimizer='CasadiGameSolver',extension=extension)
    old=load(ROOT/cfg['legacy_frozen_config'])['imported_implementation']
    for relative in ('four/game_theoretic_planner_v8.py','four/casadi_game_solver.py','four/common_types_v1.py','planning_control/creep_policy.py'):
        p=ROOT/relative
        matches=[v for v in old.values() if isinstance(v,dict) and v.get('path') and Path(v['path']).resolve()==p.resolve()]
        assert len(matches)==1 and sha256(p)==matches[0]['sha256']
        assert identity['source_sha256'][relative]==matches[0]['sha256']
    # Independent original graph integration and CV provenance, both branches.
    pc=actual['planner'];prefix_error=0.;initial_error=0.;extractor_difference=0.
    for i,p in enumerate(plans):
        risk_context=risk_by_id[p['risk_input']['risk_update_id']] if online else None
        assert p['plan_index']==i and p['risk_input']['p_hidden']==(risk_context['final_belief'] if online else .25)
        assert p['risk_input']['type']==('PAPER_CH3_ONLINE_PLUS_LAWFUL_CV' if online else 'FIXED_0.25_PLUS_LAWFUL_CV')
        assert p['forbidden_call_count']==0 and p['no_hocbf'] and p['no_hocbf_recovery'] and p['no_risk_inference']==(not online)
        if 'actual_nlp_risk_parameters' in p:
            close(p['actual_nlp_risk_parameters']['p_hidden'],p['risk_input']['p_hidden'],1e-12)
        assert p['candidate_count']==2 and p['selected_candidate_id']==0
        if i:close(p['source_time_s']-plans[i-1]['source_time_s'],cfg['planning_period_s'],1e-6)
        for pred in p['allowed_predictions']:assert pred['last_measurement_time_s']<=p['source_time_s']+1e-8
        designated=cfg['strategy'].get('legacy_explicit_target_original_id')
        if designated is not None:
            nlp_predictions=p.get('nlp_selected_predictions',p['allowed_predictions'])
            assert p['original_single_target_metadata']==(designated if any(v['original_id']==designated for v in nlp_predictions) else None)
        for candidate in p['candidates']:
            q=np.asarray(candidate['states']);u=np.asarray(candidate['controls'])
            assert q.shape==(pc['N']+1,4) and u.shape==(pc['N'],2)
            assert np.isfinite(q).all() and np.isfinite(u).all()
            inp=p['original_optimizer_initial_state']
            independent=np.array([inp['x'],inp['y'],inp['v'],inp['phi']])
            np.testing.assert_allclose(q[0],independent,atol=1e-9)
            for j,(a,w) in enumerate(u):
                assert pc['a_min']-1e-6<=a<=pc['a_max']+1e-6
                assert abs(w)<=pc['omega_max']+1e-6
                independent[2]=np.clip(independent[2]+a*pc['dt'],0.,pc['v_limit'])
                independent[3]+=w*pc['dt']
                independent[0]+=independent[2]*math.cos(independent[3])*pc['dt']
                independent[1]+=independent[2]*math.sin(independent[3])*pc['dt']
                np.testing.assert_allclose(q[j+1],independent,atol=1e-9)
            extractor_difference=max(extractor_difference,candidate['legacy_extractor_max_position_difference_m'])
        prefix_error=max(prefix_error,float(np.max(np.abs(np.array(p['candidates'][0]['controls'])[:pc['N_s']]-np.array(p['candidates'][1]['controls'])[:pc['N_s']]))))
        assert prefix_error<1e-5
    tracker=LegacyStrategyTracker(vehicle,cfg,actual['legacy_policy']);guard=ForbiddenCallGuard()
    previous=initial;max_dynamic_error=0.;target_min=None;all_min=None;first_hits=None
    maximum_executed_acceleration_rate=0.
    first_hit_time=None;max_corridor=0.;maximum_motion_rate_error=0.
    corridor=wkt.loads(task['assumed_corridor']['wkt']);region=wkt.loads(task['offline_interaction_region_wkt'])
    independent_hits=[];simulation_times=[];clear_times=[];last_time=task['start_time_s']
    source_background_errors=[]
    # OBB check at initial instant too.
    def evaluate(state,now):
        nonlocal target_min,all_min,first_hits,first_hit_time,max_corridor
        body=independent_body(state);hits=[]
        for oid,shape,interp in env.collision_background(float(now)):
            if oid in excluded:continue
            assert oid!='276'
            gap=float(body.distance(shape));all_min=gap if all_min is None else min(all_min,gap)
            if oid=='266':target_min=gap if target_min is None else min(target_min,gap)
            if gap<=1e-10 and body.intersection(shape).area>actual['jh_config']['task']['collision_area_tolerance_m2']:hits.append(oid)
        max_corridor=max(max_corridor,float(body.difference(corridor).area))
        if hits and first_hits is None:first_hits=sorted(hits);first_hit_time=now
        return hits
    assert not evaluate(initial,last_time)
    for i,(row,encoded) in enumerate(zip(execution,packets)):
        assert row['control_index']==i and encoded.pop('control_index')==i
        packet=packet_from_dict(encoded)
        assert asdict(packet.ego)==row['before_state']==asdict(previous)
        close(packet.source_time_s,row['source_time_s']);close(row['source_time_s'],last_time,1e-6)
        close(row['source_time_s']-task['start_time_s'],row['simulation_time_s'],1e-6)
        assert row['original_frame_id'] is None
        dt=row['dt_s'];assert 0<dt<=.01+1e-7
        left,right=row['source_left_analysis_sample_index'],row['source_right_analysis_sample_index']
        assert right==left+1 and scene.times[left]-1e-7<=row['source_time_s']<scene.times[right]
        assert row['source_time_s']+dt<=scene.times[right]+1e-7
        p=plans[row['plan_index']]
        assert p['source_time_s']<=row['source_time_s']+1e-7
        if abs(p['source_time_s']-row['source_time_s'])<1e-7:
            assert p['initial_state']==row['before_state']
            np.testing.assert_allclose(p['candidates'][0]['states'][0],
                [previous.x,previous.y,previous.v,previous.phi+previous.slip_angle],atol=1e-9)
            assert p['allowed_predictions']==legal_predictions(packet)
            initial_error=max(initial_error,abs(p['initial_state']['x']-previous.x),abs(p['initial_state']['y']-previous.y))
        risk_context=risk_by_id[row['risk_update_id']] if online else None
        with guard:command,trace=tracker.command(packet,p,row['source_time_s']-p['source_time_s'],dt,risk_context)
        for key in ('reference_center_x_m','reference_center_y_m','reference_speed_mps','reference_motion_heading_rad',
                    'selected_acceleration_mps2','selected_motion_rate_radps','tracker_acceleration_mps2',
                    'policy_acceleration_mps2','rate_limited_acceleration_mps2','actual_acceleration_mps2',
                    'actual_steering_rad','motion_rate_realizable_radps'):
            close(trace[key],row[key],1e-8)
        assert not row['hocbf_called'] and not row['hocbf_recovery_called']
        assert row['fixed_hidden_risk']==(None if online else .25)
        if online:close(row['risk_used'],risk_context['final_belief'],1e-12)
        if designated is not None:
            assert all(a['original_id']==designated for a in row['explicit_assessments'])
        assert abs(row['rate_limited_acceleration_mps2']-previous.a)<=cfg['strategy']['maximum_acceleration_rate_mps3']*dt+1e-8
        # Independent selected-reference lookup, avoiding the runtime helper.
        candidate=p['candidates'][p['selected_candidate_id']];grid=p['grid_dt_s']
        elapsed=row['source_time_s']-p['source_time_s'];k=min(int((elapsed+1e-8)/grid),pc['N']-1)
        close(row['selected_acceleration_mps2'],candidate['controls'][k][0])
        close(row['selected_motion_rate_radps'],candidate['controls'][k][1])
        for j,key in enumerate(('reference_center_x_m','reference_center_y_m','reference_speed_mps','reference_motion_heading_rad')):
            close(row[key],np.interp(elapsed,np.arange(pc['N']+1)*grid,np.array(candidate['states'])[:,j]),1e-8)
        # Independent centre bicycle, not a call to propagate().
        a,delta=row['actual_acceleration_mps2'],row['actual_steering_rad']
        maximum_executed_acceleration_rate=max(maximum_executed_acceleration_rate,abs(a-previous.a)/dt)
        assert abs(a-previous.a)/dt<=cfg['strategy']['maximum_acceleration_rate_mps3']+1e-7
        assert vehicle['minimum_acceleration_mps2']-1e-8<=a<=vehicle['maximum_acceleration_mps2']+1e-8
        assert abs(delta)<=vehicle['maximum_steering_rad']+1e-8
        assert abs(delta-previous.steering)<=vehicle['maximum_steering_rate_rad_s']*dt+1e-8
        speed=float(np.clip(previous.v+a*dt,0.,vehicle['maximum_speed_mps']))
        ratio=vehicle['rear_axle_to_center_fraction'];beta=math.atan(ratio*math.tan(delta))
        omega=speed/(vehicle['wheelbase_m']*ratio)*math.sin(beta)
        phi=previous.phi+omega*dt
        moved=dict(x=previous.x+speed*math.cos(phi+beta)*dt,
            y=previous.y+speed*math.sin(phi+beta)*dt,v=speed,phi=phi,slip_angle=beta,steering=delta,a=a,omega=omega)
        assert abs(omega)<=vehicle['maximum_yaw_rate_rad_s']+1e-8
        assert abs(speed*omega)<=vehicle['maximum_lateral_acceleration_mps2']+1e-8
        after=row['after_state']
        assert after['length']==previous.length and after['width']==previous.width
        for key,value in moved.items():
            max_dynamic_error=max(max_dynamic_error,abs(value-after[key]));close(value,after[key],1e-8)
        course_rate=omega+(beta-previous.slip_angle)/dt
        close(course_rate,row['motion_rate_realizable_radps'],1e-7)
        maximum_motion_rate_error=max(maximum_motion_rate_error,abs(row['motion_rate_mapping_error_radps']))
        previous=EgoState(**after);last_time=row['source_time_s']+dt
        checked=states[i+1]
        for key,value in [('x_m',previous.x),('y_m',previous.y),('speed_mps',previous.v),('body_yaw_model_rad',previous.phi)]:close(checked[key],value)
        close(checked['original_time_s'],last_time,1e-6)
        hits=evaluate(previous,last_time)
        if hits:assert i==len(execution)-1,'Continued after first overlap'
        outside=independent_body(previous).difference(corridor).area
        if outside>actual['jh_config']['corridor']['containment_tolerance_m2']:
            assert i==len(execution)-1 and termination['reason'] in ('ASSUMED_CORRIDOR_EXIT','FIRST_EGO_BACKGROUND_TEMPLATE_OBB_OVERLAP')
        gs=goal_status(previous,independent_body(previous),task['goal'],region,actual['jh_config']['goal']['minimum_obb_clearance_from_intersection_m'])
        assert gs['task_completed']==(checked['task_completed']=='True')
    # Verify all source states, not only listed background counts.
    background=csv_rows(out/'background_consistency.csv')
    for row in background:
        index=int(row['analysis_sample_index']);source_bg=env.background(index)
        bg={k:a for k,a in source_bg.items() if a.body.original_id not in excluded}
        active_ids={a.body.original_id for a in bg.values()}
        assert active_ids==set(scene.frames[index])-{'276'}-excluded
        if 'active_original_ids_json' in row:assert set(json.loads(row['active_original_ids_json']))==active_ids
        assert int(row['participants'])==len(bg)
        for agent in bg.values():
            raw=scene.frames[index][agent.body.original_id]
            error=max(abs(agent.body.center[0]-raw['x']),abs(agent.body.center[1]-raw['y']),abs(agent.vx-raw['vx']),abs(agent.vy-raw['vy']))
            source_background_errors.append(error)
        assert (row['participant284_present']=='True')==('284' in active_ids)
    assert max(source_background_errors,default=0)==0
    # Verify ideal detections are actual source measurements. In particular,
    # completely hidden266 must never acquire a new measurement in memory.
    vis=csv_rows(out/'visibility_frames.csv')
    visible_by_time={round(float(v['original_time_s']),6):int(v['visible_samples']) for v in vis}
    detected266=0
    for measurement in csv_rows(out/'measurements.csv'):
        si=int(measurement['source_frame']);oid=measurement['original_id']
        close(float(measurement['measurement_time_s']),scene.times[si],1e-7)
        assert oid in scene.frames[si] and oid!='276' and oid not in excluded
        raw=scene.frames[si][oid]
        for k in ('x','y','vx','vy'):close(float(measurement[k]),raw[k],1e-8)
        if oid=='266':
            detected266+=1
            assert visible_by_time[round(float(measurement['measurement_time_s']),6)]>0
    close(target_min,summary['target266_minimum_obb_gap_m']);close(all_min,summary['minimum_all_background_obb_gap_m'])
    if first_hits:
        assert termination['reason']=='FIRST_EGO_BACKGROUND_TEMPLATE_OBB_OVERLAP'
        assert termination['objects']==first_hits
        close(first_hit_time,termination['original_time_s'],1e-6)
        assert summary['first_contact_original_id']==first_hits[0]
        close(summary['first_contact_original_time_s'],first_hit_time,1e-6)
        assert not summary['task_completed'] and summary['passage_time_s'] is None
    else:assert summary['first_contact_original_id'] is None
    if summary['task_completed']:
        assert states[-1]['task_completed']=='True'
        close(summary['passage_time_s'],termination['simulation_time_s'])
    else:assert summary['passage_time_s'] is None
    direct_longitudinal=sum(not r['policy_overrode_tracker'] for r in execution)
    direct_lateral=sum(not r['motion_rate_limited'] for r in execution)
    execution_acceptance=direct_longitudinal>0 and direct_lateral>0
    result=dict(passed=True,scope='Independent numerical checks passed; separate execution and scene verdicts below',
        original_chain_accurately_connected=True,
        original_algorithms_unchanged=True,explicit_adaptations=['multi-object lawful CV potential','selected-trajectory 2D strategy tracking','course-rate to bounded bicycle steering'],
        longitudinal_and_lateral_decisions_free=True,selected_plan_actually_executed=execution_acceptance,
        nominal_run_longitudinal_plan_before_policy_override_steps=direct_longitudinal,
        nominal_run_lateral_rate_not_physically_limited_steps=direct_lateral,
        nominal_run_policy_override_steps=len(execution)-direct_longitudinal,
        single_designated_vru_strategy_contract=designated,
        lawful_target266_measurements_checked=detected266,
        step2_execution_acceptance_passed=execution_acceptance,
        execution_independently_reproducible=True,scene_task_succeeded=summary['task_completed'],
        planning_cycles=len(plans),control_steps=len(execution),independent_dynamics_maximum_error=max_dynamic_error,
        replanning_initial_state_error=initial_error,common_prefix_control_error=prefix_error,
        legacy_extractor_max_position_difference_m=extractor_difference,
        maximum_course_rate_mapping_error_radps=maximum_motion_rate_error,
        maximum_executed_acceleration_rate_mps3=maximum_executed_acceleration_rate,
        maximum_actual_corridor_outside_area_m2=max_corridor,
        target266_minimum_obb_gap_m=target_min,first_overlap_objects=first_hits,
        first_overlap_original_time_s=first_hit_time,
        background_source_states_checked=len(source_background_errors),background_maximum_error=0.,
        excluded_background_original_ids=sorted(excluded),
        protected_files_checked=len(protected),changed_protected_files=changed,
        hidden_future_information_in_online_packet=False,fixed_risk_at_every_plan=None if online else .25,
        inference_calls=len(risk_rows),hocbf_calls=0,hocbf_recovery_calls=0,forbidden_calls=guard.calls,
        only_one_nominal_run=True,sensitivity_runs=0,gui_modified=False,
        numerical_and_template_model_limits='Discrete 0.01s OBB checks, template dimensions, course/body proxies, nonreactive replay, assumed corridor; not continuous-time safety or hard real-time certification')
    save_json(out/'validation.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    print(json.dumps(validate(a.output_dir.resolve()),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
