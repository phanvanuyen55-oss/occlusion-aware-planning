"""Independent saved-log checks for the four-method JH export, no re-solving."""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import asdict,replace
import json
import math
from pathlib import Path
import sys
import numpy as np
from shapely import polygons,distance,intersection,area
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from failure_analysis.jh_four_method_export import rows,lines
from scripts.run_jh01_closed_loop_comparison import load,make_scene
from datasets.visibility_2d import VisibilityConfig
from datasets.sind_native_commonroad import sha256
from scripts.audit_jh_original_scenes import save_json
from planning_control.jh_four_method_risk import control_context
from planning_control.jh_legacy_planner import LegacyStrategyTracker,packet_from_dict
from scripts.validate_jh01_original_hocbf_integration import independent_physical
from datasets.jh_293_chain_audit import independent_execution_step


def near(a,b,tolerance=1e-8):
    assert abs(a-b)<=tolerance,(a,b,tolerance)


def independent_all_background(scene,states,task,*,case=None):
    """Raw source arrays -> separate interpolation/corner batches -> GEOS.

    Does not call replay.environment, state_at, state_polygon or production
    Body. No connections across missing source indices or oversized intervals.
    Check every saved internal integration tick, not just perception frames.
    """
    ts=np.array([float(s['original_time_s']) for s in states]);n=len(ts)
    x=np.array([float(s['x_m']) for s in states]);y=np.array([float(s['y_m']) for s in states]);yaw=np.array([float(s['body_yaw_model_rad']) for s in states])
    def corners(xx,yy,aa,ll,ww):
        u=np.array([-.5,.5,.5,-.5])[None,:]*np.asarray(ll)[:,None]
        v=np.array([-.5,-.5,.5,.5])[None,:]*np.asarray(ww)[:,None]
        c=np.cos(aa)[:,None];s=np.sin(aa)[:,None]
        return np.stack((xx[:,None]+c*u-s*v,yy[:,None]+s*u+c*v),axis=-1)
    ego=polygons(corners(x,y,yaw,np.full(n,task['initial_state']['length']),np.full(n,task['initial_state']['width'])))
    nearest=np.full(n,np.inf);targetmin={};hits={};allchecks=0
    tol=scene.config['sweep']['timestamp_grid_tolerance_s'];factor=scene.config['sweep']['maximum_source_interval_dt_factor']
    excluded={'276','284'} if case is None else {case['roles']['ego_id'],*case['background']['excluded_ids']}
    diagnostics={'266','293'} if case is None else set(case['evaluation']['diagnostic_ids'])|{case['roles']['target_id']}
    for oid,tr in scene.tracks.items():
        if oid in excluded:continue
        times=np.asarray(tr.times);left=np.searchsorted(times,ts+1e-8,side='right')-1
        l=np.clip(left,0,len(times)-1);exact=np.abs(ts-times[l])<=1e-7;r=np.minimum(l+1,len(times)-1)
        gap=times[r]-times[l]
        valid=(left>=0)&(ts<=times[-1]+1e-7)&(exact|((r>l)&(np.asarray(tr.frames)[r]==np.asarray(tr.frames)[l]+1)&(np.abs(gap-scene.dt)<=tol)&(gap<=scene.dt*factor)))
        idx=np.flatnonzero(valid)
        if not len(idx):continue
        f=np.where(exact[idx],0.,(ts[idx]-times[l[idx]])/np.maximum(gap[idx],1e-15))
        j=l[idx];k=r[idx];xy=(1-f[:,None])*tr.xy[j]+f[:,None]*tr.xy[k]
        dyaw=np.arctan2(np.sin(tr.yaw[k]-tr.yaw[j]),np.cos(tr.yaw[k]-tr.yaw[j]));aa=tr.yaw[j]+f*dyaw
        ll=(1-f)*tr.length[j]+f*tr.length[k];ww=(1-f)*tr.width[j]+f*tr.width[k]
        other=polygons(corners(xy[:,0],xy[:,1],aa,ll,ww));gaps=distance(ego[idx],other);nearest[idx]=np.minimum(nearest[idx],gaps)
        if oid in diagnostics:targetmin[oid]=float(np.min(gaps))
        touches=np.flatnonzero(gaps<=1e-10)
        if len(touches):
            areas=area(intersection(ego[idx[touches]],other[touches]))
            for a,z in zip(areas,touches):
                if a>1e-6:hits.setdefault(int(idx[z]),[]).append(dict(original_id=oid,area_m2=float(a)))
        allchecks+=len(idx)
    recorded=np.array([float(s['minimum_all_background_obb_gap_m']) for s in states])
    error=float(np.max(abs(recorded-nearest)))
    assert error<1e-7,error
    first=min(hits) if hits else None
    return dict(minimum_all_background_outline_gap_m=float(np.min(nearest)),minimum266_outline_gap_m=targetmin.get('266'),
        minimum293_outline_gap_m=targetmin.get('293'),first_overlap_original_time_s=None if first is None else float(ts[first]),
        first_overlap_original_ids=[] if first is None else sorted(h['original_id'] for h in hits[first]),
        diagnostic_minimum_obb_gaps_m=targetmin,first_overlap_state_index=first,maximum_saved_gap_error_m=error,background_pairs_checked=allchecks,
        internal_ticks_checked=n,first_overlap_details=[] if first is None else hits[first])


def validate(out,scene=None,*,case=None):
    out=Path(out).resolve();frozen=load(out/'frozen_config.json');base=frozen['common'];task=frozen['task']
    entries=load(out/'run_index.json');table=load(out/'four_method_results.json')
    if scene is None:
        scene,_,_,_,_=make_scene(base['baseline']);scene=replace(scene,visibility_config=VisibilityConfig.from_dict(base['visibility_config']))
    assert len(entries)==4 and len({e['method_key'] for e in entries})==4
    expected_count=116 if case is None else len(scene.tracks)-1-len(case['background']['excluded_ids'])
    assert len(rows(out/'background_manifest.csv'))==expected_count
    results=[]
    for entry,metric in zip(entries,table):
        path=Path(entry['result_source']);actual=load(path/'frozen_config.json');cfg=actual['request'];method=entry['method_key']
        for key in ('vehicle','legacy_policy','planner','baseline','jh_config','risk_inference_config','visibility_config'):
            assert base[key]==actual[key],(method,key)
        excluded_request={'name','enable_hocbf','worker_script','reactive_only','worst_case_hidden_risk','enable_occluder_abnormal_evidence'}
        assert {k:v for k,v in cfg.items() if k not in excluded_request}=={k:v for k,v in base['request'].items() if k not in excluded_request}
        assert bool(cfg['enable_hocbf'])==entry['enable_hocbf']
        assert load(path/'frozen_task.json')==task
        role_reference=ROOT/frozen['request']['baseline_output']/'participant_roles.csv' if case is None else out/'participant_roles.csv'
        assert (path/'participant_roles.csv').read_bytes()==role_reference.read_bytes()
        # Every fresh method owns its inference sequence and planner process;
        # reused groups own their original independent closed-loop logs.
        risklog=list(lines(path/'risk_inputs_and_updates.jsonl.gz'));contexts={}
        for r in risklog:
            used=r['planner_context'];diagnostic=r.get('diagnostic_context',used)
            assert control_context(method,diagnostic,r['path_results'])==used
            assert r['source_time_s']==used['source_time_s']
            assert all(d['measurement_time_s']<=r['source_time_s']+1e-7 for d in r['current_measurements'])
            contexts[r['update_id']]=used
        plans={p['plan_index']:p for p in lines(path/'planning_cycles.jsonl.gz')}
        solve_ms=np.array([p['solve_s']*1000 for p in plans.values()])
        near(metric['planning_mean_ms'],float(np.mean(solve_ms)))
        near(metric['planning_p95_ms'],float(np.percentile(solve_ms,95)))
        near(metric['planning_max_ms'],float(np.max(solve_ms)))
        assert metric['planning_budget_misses']==int(sum(solve_ms>cfg['planning_wall_time_budget_s']*1000))
        assert metric['planning_solver_failure_cycles']==sum(not p['solver_success'] for p in plans.values())
        for p in plans.values():
            c=contexts[p['risk_input']['risk_update_id']]
            near(p['risk_input']['p_hidden'],c['final_belief']);near(p['risk_input']['abnormal_evidence'],c['evidence_max'])
            near(p['actual_nlp_risk_parameters']['p_hidden'],c['final_belief'])
            near(p['actual_nlp_risk_parameters']['abnormal_evidence'],c['evidence_max'])
            assert p['nlp_capacity']==8 and p['nlp_actor_count']<=8
            assert all(pr['last_measurement_time_s']<=p['source_time_s']+1e-7 for pr in p['allowed_predictions'])
            assert p['forbidden_call_count']==0
        tracker=LegacyStrategyTracker(actual['vehicle'],cfg,actual['legacy_policy'])
        errors=dict(control=0.,state=0.,qp_residual=0.,replanning=0.);previous=None;first_control={};count=0;calls=0;deceleration=0.
        for row,raw in zip(lines(path/'execution_steps.jsonl.gz'),lines(path/'controller_inputs.jsonl.gz'),strict=True):
            packet=packet_from_dict({k:v for k,v in raw.items() if k!='control_index'})
            if previous:
                for k in ('x','y','v','phi','a','omega','steering','slip_angle'):near(packet.ego.__dict__[k],previous[k])
            first_control.setdefault(row['plan_index'],row)
            command,trace=tracker.command(packet,plans[row['plan_index']],row['elapsed_since_plan_s'],row['dt_s'],contexts[row['risk_update_id']])
            near(trace['policy_acceleration_mps2'],row['policy_acceleration_mps2'])
            near(trace['motion_rate_requested_radps'],row['motion_rate_requested_radps'])
            if entry['enable_hocbf']:
                e=row['hocbf'];calls+=bool(e['hocbf_called'])
                expected_gate=any(a['hard_stop_required'] or a['predicted_conflict'] for a in trace['explicit_assessments'])
                assert e['trigger']==expected_gate==row['hocbf_called']
                near(command.acceleration,row['unfiltered_actual_acceleration_mps2'])
                near(command.steering,row['unfiltered_actual_steering_rad'])
                request=load(ROOT/'outputs/jh01_original_hocbf_integration/frozen_config.json')['hocbf_request'] if case is None else load(path/'hocbf_request.json')
                par=request['parameters']
                a=e['filter_output_mps2']
                rate=3 if case is None else cfg['strategy']['maximum_acceleration_rate_mps3']
                limited=max(packet.ego.a-rate*row['dt_s'],min(packet.ego.a+rate*row['dt_s'],a))
                a,steer=independent_physical(row['before_state'],limited,trace['motion_rate_requested_radps'],row['dt_s'],actual['vehicle'])
                if e['hocbf_called']:
                    assert e['actual_constraint_ids']==['266' if case is None else case['hocbf']['target_id']]
                    stop_distance=1.8 if case is None else case['hocbf']['hard_stop_distance_m']
                    q=e['target_current_cv_state'];near(math.hypot(q['x']-packet.ego.x,q['y']-packet.ego.y)-stop_distance,e['raw_d_min_m'])
                    h=max(e['raw_d_min_m'],0.)-par['d_buffer'];b=-(par['p1']+par['p2'])*packet.ego.v+par['p1']*par['p2']*h
                    near(e['h_m'],h);near(e['b'],b);near(e['psi1_mps'],-packet.ego.v+par['p1']*h)
                    errors['qp_residual']=max(errors['qp_residual'],abs(e['raw_residual_actual_mps2']-(b-row['actual_acceleration_mps2'])))
                    near(e['raw_residual_filter_mps2'],b-e['filter_output_mps2'])
                    if e.get('qp') and not e['original_failure_handling']:
                        sol=e['qp']['solution'];near(e['qp_with_slack_residual_mps2'],b-sol[0]+sol[1])
                        near(e['qp_slack_mps2'],sol[1])
            else:
                assert not row['hocbf_called'];a=command.acceleration;steer=command.steering
            errors['control']=max(errors['control'],abs(a-row['actual_acceleration_mps2']),abs(steer-row['actual_steering_rad']))
            errors['state']=max(errors['state'],independent_execution_step(row,actual['vehicle']))
            deceleration=max(deceleration,-row['actual_acceleration_mps2'])
            previous=row['after_state'];count+=1
        for i,p in plans.items():
            row=first_control[i];near(row['elapsed_since_plan_s'],0.)
            near(p['source_time_s'],row['source_time_s'])
            for k in ('x','y','v','phi','a','omega','steering','slip_angle'):
                errors['replanning']=max(errors['replanning'],abs(p['initial_state'][k]-row['before_state'][k]))
        assert max(errors.values())<1e-7,(method,errors)
        checks=rows(path/'background_consistency.csv')
        assert all(float(r['maximum_state_error'])==0 for r in checks)
        excluded={'276','284'} if case is None else {case['roles']['ego_id'],*case['background']['excluded_ids']}
        assert all(not (set(json.loads(r['active_original_ids_json']))&excluded) for r in checks)
        states=rows(path/'states.csv');audit=independent_all_background(scene,states,task,case=case)
        for key in ('minimum_all_background_outline_gap_m','minimum266_outline_gap_m','minimum293_outline_gap_m'):
            if audit[key] is None:assert metric[key] is None
            else:near(audit[key],metric[key],1e-7)
        if case is not None:
            target_gap = audit['diagnostic_minimum_obb_gaps_m'].get(case['roles']['target_id'])
            if target_gap is None:
                # A real participant may not enter the source record before
                # this run terminates. No common samples means N/A, not0m.
                assert metric['minimum_target_outline_gap_m'] is None
            else:
                near(target_gap,metric['minimum_target_outline_gap_m'],1e-7)
        assert audit['first_overlap_original_time_s']==metric['first_overlap_original_time_s']
        if audit['first_overlap_original_ids']:
            assert metric['first_overlap_original_id'] in audit['first_overlap_original_ids']
            assert audit['first_overlap_state_index']==len(states)-1
        termination=load(path/'termination.json')
        near(float(states[-1]['original_time_s']),termination['original_time_s'])
        assert metric['task_completed']==termination['task_completed']
        if not metric['task_completed']:assert metric['task_completion_time_s'] is None and metric['efficiency'] is None
        assert calls==metric['hocbf_calls'] and count==metric['control_steps']
        near(metric['maximum_longitudinal_deceleration_mps2'],deceleration)
        results.append(dict(method_key=method,passed=True,errors=errors,control_steps=count,planning_cycles=len(plans),hocbf_calls=calls,geometry=audit))
        print('VALIDATED '+entry['method'],flush=True)
    protected=load(out/'protected_inputs_before.json');changed=[name for name,h in protected.items() if sha256(Path(name))!=h]
    assert not changed,changed
    # CSV nulls must remain empty, not zero-valued fake solves.
    for csvrow,metric in zip(rows(out/'four_method_results.csv'),table):
        assert csvrow['method']==metric['method']
        for k,v in metric.items():
            if v is None:assert csvrow[k]=='',(k,csvrow[k])
            elif isinstance(v,bool):assert csvrow[k].lower()==str(v).lower()
            elif isinstance(v,(float,int)):near(float(csvrow[k]),v)
            elif isinstance(v,(dict,list)):assert json.loads(csvrow[k])==v
            else:assert csvrow[k]==str(v)
        if metric['qp_samples']==0:assert csvrow['qp_mean_ms']==csvrow['qp_p95_ms']==csvrow['qp_max_ms']==''
        if not metric['task_completed']:assert csvrow['task_completion_time_s']==''
    from PIL import Image
    for p in out.glob('figure*.png'):
        with Image.open(p) as im:im.verify()
    assert len(list(out.glob('figure*.png')))==3
    verdict=dict(passed=True,methods=results,protected_files_checked=len(protected),changed_protected_files=changed,
        no_shared_algorithm_files_modified=not (case is not None and case['case']['adapter']=='sind_package_v1'),
        shared_numerical_formulas_and_solver_policy_unchanged=True,
        interface_extension='SinD sensor-clock freshness keyword only; default JH0.061s retained; see temporal AST proof' if case is not None and case['case']['adapter']=='sind_package_v1' else None,
        comparison_does_not_assume_method_ranking=True,
        geometry_scope=f'All effective{expected_count} backgrounds at every saved internal integration tick; independent raw bracketing and corner batches, GEOS predicates; no continuous-time collision claim',
        interpretation='Interface/process/metric checks, not a safety or realtime guarantee')
    save_json(out/'validation.json',verdict);return verdict


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();print(json.dumps(validate(a.output_dir),ensure_ascii=False,indent=2))
