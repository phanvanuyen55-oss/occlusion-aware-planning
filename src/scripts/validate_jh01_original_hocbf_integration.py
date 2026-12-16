"""Saved original398 HOCBF execution audit; no new nominal solve or simulation."""
from __future__ import annotations
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from planning_control.jh_legacy_planner import LegacyStrategyTracker,packet_from_dict
from planning_control.jh_original_hocbf import OriginalHOCBFExecution
from datasets.jh_293_chain_audit import independent_execution_step
from datasets.sind_native_commonroad import sha256


def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def lines(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:
        for s in f:yield json.loads(s)
def near(a,b,tol=1e-8):
    assert abs(a-b)<=tol,(a,b,tol)


def disabled_replay(source,out):
    actual=load(source/'frozen_config.json');cfg=actual['request']
    risk={r['update_id']:r['planner_context'] for r in lines(source/'risk_inputs_and_updates.jsonl.gz')}
    plans={r['plan_index']:r for r in lines(source/'planning_cycles.jsonl.gz')}
    tracker=LegacyStrategyTracker(actual['vehicle'],cfg,actual['legacy_policy'])
    class Never:
        def request(self,m):raise AssertionError('Disabled original HOCBF called')
    bridge=OriginalHOCBFExecution(Never(),actual['vehicle'],dict(designated_original_id='266'),enabled=False)
    maximum=0.;state_error=0.;count=0;previous=None
    for row,raw in zip(lines(source/'execution_steps.jsonl.gz'),lines(source/'controller_inputs.jsonl.gz'),strict=True):
        packet=packet_from_dict({k:v for k,v in raw.items() if k!='control_index'})
        if previous:
            for k in ('x','y','v','phi','a','steering','slip_angle'):near(packet.ego.__dict__[k],previous[k])
        command,trace=tracker.command(packet,plans[row['plan_index']],row['elapsed_since_plan_s'],row['dt_s'],risk[row['risk_update_id']])
        command,trace=bridge(packet,command,trace,row['dt_s'])
        maximum=max(maximum,abs(command.acceleration-row['actual_acceleration_mps2']),abs(command.steering-row['actual_steering_rad']))
        state_error=max(state_error,independent_execution_step(row,actual['vehicle']));count+=1;previous=row['after_state']
    assert maximum<=1e-9,maximum
    result=dict(passed=True,execution_steps=count,maximum_control_difference=maximum,maximum_independent_state_error=state_error,
        hocbf_calls=0,full_nlp_closed_loop_rerun=False,basis='All saved lawful packets and selected plans replayed through current original strategy + disabled bridge; no baseline output modified')
    save(out/'disabled_baseline_replay.json',result);return result


def independent_physical(state,acceleration,requested_motion,dt,v):
    clip=lambda x,l,h:max(l,min(h,x))
    ratio=v['rear_axle_to_center_fraction'];lr=v['wheelbase_m']*ratio
    amin=max(v['minimum_acceleration_mps2'],-state['v']/dt)
    amax=min(v['maximum_acceleration_mps2'],(v['maximum_speed_mps']-state['v'])/dt)
    low=max(-v['maximum_steering_rad'],state['steering']-v['maximum_steering_rate_rad_s']*dt)
    high=min(v['maximum_steering_rad'],state['steering']+v['maximum_steering_rate_rad_s']*dt)
    closest=clip(0.,low,high);smin=abs(math.sin(math.atan(ratio*math.tan(closest))))
    cap=min(v['maximum_speed_mps'],v['maximum_yaw_rate_rad_s']*lr/max(smin,1e-12),math.sqrt(v['maximum_lateral_acceleration_mps2']*lr/max(smin,1e-12)))
    amax=min(amax,(cap-state['v'])/dt);assert amax>=amin-1e-8
    a=clip(acceleration,amin,amax);speed=state['v']+a*dt
    sb=min(1.,v['maximum_yaw_rate_rad_s']*lr/max(speed,1e-12),v['maximum_lateral_acceleration_mps2']*lr/max(speed*speed,1e-12))
    bound=min(v['maximum_steering_rad'],math.atan(math.tan(math.asin(sb))/ratio))
    low=max(low,-bound);high=min(high,bound)
    blo=math.atan(ratio*math.tan(low));bhi=math.atan(ratio*math.tan(high))
    target=state['slip_angle']+clip(requested_motion,-v['maximum_yaw_rate_rad_s'],v['maximum_yaw_rate_rad_s'])*dt
    residual=lambda beta:beta+dt*speed/lr*math.sin(beta)-target
    if residual(blo)>=0:beta=blo
    elif residual(bhi)<=0:beta=bhi
    else:
        for _ in range(65):
            mid=(blo+bhi)/2
            if residual(mid)>0:bhi=mid
            else:blo=mid
        beta=(blo+bhi)/2
    return a,math.atan(math.tan(beta)/ratio)


def validate(out):
    out=Path(out).resolve();frozen=load(out/'frozen_config.json');source=Path(frozen['baseline_source'])
    actual=load(out/'with_hocbf/frozen_config.json');destination=out/'with_hocbf'
    request=frozen['hocbf_request'];par=request['parameters'];vehicle=actual['vehicle']
    base=load(source/'frozen_config.json')
    for key in ('vehicle','planner','legacy_policy','baseline','jh_config','worker_initialization','risk_inference_config','visibility_config'):
        assert actual[key]==base[key],key
    expected_request=dict(base['request']);expected_request.update(name=frozen['request']['name'],enable_hocbf=True,worker_script=frozen['request']['worker_script'])
    assert actual['request']==expected_request
    assert sha256(destination/'frozen_task.json')==sha256(source/'frozen_task.json')
    assert (destination/'participant_roles.csv').read_bytes()==(source/'participant_roles.csv').read_bytes()
    original=load(ROOT/frozen['request']['original_frozen_config'])
    for name,key in [('four/safety_shield_v4_osqp.py','safety_shield_v4_osqp'),('four/hocbf_constraint_core.py','hocbf_constraint_core')]:
        assert sha256(ROOT/name)==original['imported_implementation'][key]['sha256']
    identity=load(destination/'original_hocbf_identity.json')
    assert identity['parameters']==par and identity['actual_class']=='four.safety_shield_v4_osqp.HOCBFSafetyFilter'
    assert load(out/'disabled_baseline_replay.json')['passed']
    risks={r['update_id']:r['planner_context'] for r in lines(destination/'risk_inputs_and_updates.jsonl.gz')}
    plans={r['plan_index']:r for r in lines(destination/'planning_cycles.jsonl.gz')}
    tracker=LegacyStrategyTracker(vehicle,actual['request'],actual['legacy_policy'])
    errors=dict(nominal=0.,actual_control=0.,state=0.,residual=0.,replanning=0.)
    counts=dict(steps=0,filter_calls=0,filter_output_changed=0,executed_acceleration_changed=0,qp_failures=0,transport_failures=0,
        raw_filter_violations=0,soft_qp_violations=0,raw_actual_violations=0,h_negative=0,psi1_negative=0)
    actual_objects=set();previous=None;first_state_by_plan={}
    for row,raw,event in zip(lines(destination/'execution_steps.jsonl.gz'),lines(destination/'controller_inputs.jsonl.gz'),lines(destination/'hocbf_events.jsonl.gz'),strict=True):
        assert row['hocbf']==event
        packet=packet_from_dict({k:v for k,v in raw.items() if k!='control_index'})
        if previous:
            for key in ('x','y','v','phi','a','steering','slip_angle'):near(row['before_state'][key],previous[key])
        command,trace=tracker.command(packet,plans[row['plan_index']],row['elapsed_since_plan_s'],row['dt_s'],risks[row['risk_update_id']])
        errors['nominal']=max(errors['nominal'],abs(command.acceleration-row['unfiltered_actual_acceleration_mps2']),abs(command.steering-row['unfiltered_actual_steering_rad']))
        near(trace['policy_acceleration_mps2'],event['nominal_acceleration_mps2'])
        near(trace['motion_rate_requested_radps'],event['nominal_requested_motion_rate_radps'])
        near(event['previous_executed_acceleration_mps2'],row['before_state']['a'])
        filtered=event['filter_output_mps2'];trigger=bool(trace['explicit_assessments'] and any(r['hard_stop_required'] or r['predicted_conflict'] for r in trace['explicit_assessments']))
        assert trigger==event['trigger']==row['hocbf_called']
        assert not row['hocbf_recovery_called']
        if trigger:
            assert event['actual_constraint_ids']==['266'];actual_objects.add('266');counts['filter_calls']+=1
            d=event['target_current_cv_state'];age=packet.source_time_s-d['last_measurement_time_s'];assert age>=-1e-7
            near(age,event['target_estimate_age_s'])
            near(math.hypot(d['x']-packet.ego.x,d['y']-packet.ego.y)-request['hard_stop_distance_m'],event['raw_d_min_m'])
            clearance=max(event['raw_d_min_m'],0.);h=clearance-par['d_buffer']
            b=-(par['p1']+par['p2'])*packet.ego.v+par['p1']*par['p2']*h
            near(event['A'],1.);near(event['b'],b);near(event['h_m'],h);near(event['psi1_mps'],-packet.ego.v+par['p1']*h)
            raw_filter=b-filtered;raw_actual=b-row['actual_acceleration_mps2']
            near(raw_filter,event['raw_residual_filter_mps2']);near(raw_actual,event['raw_residual_actual_mps2'])
            counts['raw_filter_violations']+=raw_filter<-par['epsilon'];counts['raw_actual_violations']+=raw_actual<-par['epsilon']
            counts['h_negative']+=h<0;counts['psi1_negative']+=event['psi1_mps']<0
            qp=event['qp'];counts['qp_failures']+=event['original_failure_handling'];counts['transport_failures']+=event['transport_failure_handling']
            if qp and not event['original_failure_handling']:
                a,s=qp['solution'][:2];near(event['qp_solution_acceleration_mps2'],a);near(event['qp_slack_mps2'],s)
                near(event['qp_with_slack_residual_mps2'],b-a+s)
                counts['soft_qp_violations']+=b-a+s<-par['epsilon']
                near(filtered,max(par['a_min'],min(par['a_max'],a)))
            else:
                near(filtered,par['a_min']);assert event['qp_slack_mps2'] is None
        else:
            near(filtered,event['nominal_acceleration_mps2'])
            assert event['actual_constraint_ids']==[] and event['qp'] is None and event['qp_slack_mps2'] is None
            assert event['raw_residual_actual_mps2'] is None
        if any(p['original_id']=='293' for p in event['legal_objects_not_constrained']):
            assert next(p for p in event['legal_objects_not_constrained'] if p['original_id']=='293')['reason']=='NOT_DESIGNATED_398_SINGLE_EXPLICIT_VRU'
        dt=row['dt_s'];old_a=row['before_state']['a'];jerk=request['maximum_acceleration_rate_mps3']
        rate=max(old_a-jerk*dt,min(old_a+jerk*dt,filtered));near(event['rate_limited_after_filter_mps2'],rate)
        expected_a,expected_steer=independent_physical(row['before_state'],rate,event['nominal_requested_motion_rate_radps'],dt,vehicle)
        errors['actual_control']=max(errors['actual_control'],abs(expected_a-row['actual_acceleration_mps2']),abs(expected_steer-row['actual_steering_rad']))
        errors['state']=max(errors['state'],independent_execution_step(row,vehicle))
        counts['filter_output_changed']+=event['filter_output_changed'];counts['executed_acceleration_changed']+=event['executed_acceleration_changed'];counts['steps']+=1
        first_state_by_plan.setdefault(row['plan_index'],row['before_state']);previous=row['after_state']
    assert max(errors.values())<1e-8,errors
    for i,p in plans.items():assert p['initial_state']==first_state_by_plan[i]
    with (destination/'background_consistency.csv').open(encoding='utf-8-sig',newline='') as f:
        background=list(csv.DictReader(f))
    assert all(float(r['maximum_state_error'])==0 and r['original276_removed']=='True' and r['participant284_present']=='False' for r in background)
    protected=load(out/'protected_inputs_before.json');changed=[p for p,h in protected.items() if not Path(p).is_file() or sha256(Path(p))!=h]
    assert not changed,changed
    summary=load(destination/'summary.json');assert counts['filter_calls']==summary['hocbf_calls'] and counts['steps']==summary['control_steps']
    # A result comparison is separate from interface acceptance: differences
    # are allowed and are not a failed interface check.
    maximum_baseline_control_difference=0.;maximum_baseline_state_difference=0.;maximum_baseline_risk_difference=0.;paired=0
    for current,reference in zip(lines(destination/'execution_steps.jsonl.gz'),lines(source/'execution_steps.jsonl.gz')):
        if abs(current['source_time_s']-reference['source_time_s'])>1e-7:break
        maximum_baseline_control_difference=max(maximum_baseline_control_difference,
            abs(current['actual_acceleration_mps2']-reference['actual_acceleration_mps2']),
            abs(current['actual_steering_rad']-reference['actual_steering_rad']))
        maximum_baseline_state_difference=max(maximum_baseline_state_difference,
            *(abs(current['after_state'][k]-reference['after_state'][k]) for k in ('x','y','v','phi')))
        maximum_baseline_risk_difference=max(maximum_baseline_risk_difference,abs(current['risk_used']-reference['risk_used']))
        paired+=1
    small_case=None
    if (out/'active_small_case.json').is_file():
        case=load(out/'active_small_case.json');e=case['hocbf_event'];s=case['before_state'];dt=e['dt_s']
        b=-(par['p1']+par['p2'])*s['v']+par['p1']*par['p2']*(max(e['raw_d_min_m'],0.)-par['d_buffer'])
        rate=max(s['a']-3*dt,min(s['a']+3*dt,e['filter_output_mps2']))
        a,delta=independent_physical(s,rate,e['nominal_requested_motion_rate_radps'],dt,case['vehicle'])
        near(a,case['actual_control']['acceleration']);near(delta,case['actual_control']['steering'])
        near(b-a,e['raw_residual_actual_mps2'])
        small_error=independent_execution_step(dict(before_state=s,after_state=case['after_state'],dt_s=dt,
            actual_acceleration_mps2=a,actual_steering_rad=delta),case['vehicle'])
        assert abs(a-case['original_unfiltered_control']['acceleration'])>1e-6
        small_case=dict(passed=True,synthetic_unit_case_only=True,filter_output_mps2=e['filter_output_mps2'],
            final_actual_acceleration_mps2=a,raw_actual_residual_mps2=b-a,maximum_state_error=small_error,
            note='A live original soft-QP output reaches dynamics; downstream jerk can violate the original inequality even after a successful QP')
    artifacts=None
    if (out/'comparison.csv').is_file():
        from PIL import Image
        with (out/'comparison.csv').open(encoding='utf-8-sig',newline='') as f:table=list(csv.DictReader(f))
        assert len(table)==2
        row=table[1]
        near(float(row['first_overlap_original_time_s']),summary['first_contact_original_time_s'])
        near(float(row['minimum266_outline_gap_m']),summary['target266_minimum_obb_gap_m'])
        assert row['passage_time_s']=='' if not summary['task_completed'] else row['passage_time_s']!=''
        assert int(row['hocbf_calls'])==counts['filter_calls'] and int(row['actual_executed_change_steps'])==counts['executed_acceleration_changed']
        assert table[0]['raw_actual_violation_steps']=='', 'Disabled-filter residual assessment must be inapplicable'
        with (destination/'states.csv').open(encoding='utf-8-sig',newline='') as f:
            assert all(r['method']=='legacy_original_hocbf' for r in csv.DictReader(f))
        with (destination/'visibility_frames.csv').open(encoding='utf-8-sig',newline='') as f:
            assert all(r['method']=='legacy_original_hocbf' for r in csv.DictReader(f))
        for name in ('figure1_trajectories_contact.png','figure2_controls_constraints.png'):
            with Image.open(out/name) as im:im.verify()
        artifacts=dict(passed=True,comparison_matches_saved_run=True,two_figures_readable=True,
            disabled_residuals_not_falsely_reported_as_zero=True,enabled_run_labels_correct=True)
    result=dict(passed=True,original_module_integration_passed=True,original_parameters_unchanged=True,
        actual_execution_and_independent_recomputation_passed=True,errors=errors,counts=counts,
        actual_constraint_original_ids=sorted(actual_objects),background_count=116,background_source_frames_checked=len(background),
        protected_files_checked=len(protected),changed_protected_files=changed,
        scene_task_completed=summary['task_completed'],closed_loop_safety_guarantee=False,
        static_wall_proxy_not_dynamic_vru_hocbf=True,prior_hard_hocbf_used=False,
        baseline_comparison=dict(paired_execution_steps=paired,maximum_control_difference=maximum_baseline_control_difference,
            maximum_state_difference=maximum_baseline_state_difference,maximum_risk_difference=maximum_baseline_risk_difference),active_synthetic_case=small_case,artifact_checks=artifacts)
    save(out/'validation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    print(json.dumps(validate(p.parse_args().output_dir),ensure_ascii=False,indent=2))
