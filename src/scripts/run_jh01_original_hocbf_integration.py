"""JH01 original398 HOCBF integration: one enabled run, frozen baseline reuse."""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import asdict,replace
import gzip
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
from planning_control.controlled_ego_336 import EgoState,ObservationMemory,Detection
from planning_control.paper_risk_inference import PaperRiskInference
from planning_control.jh_original_hocbf import OriginalHOCBFExecution
from datasets.visibility_2d import VisibilityConfig
from datasets.jh_background_ablation import FixedIdAblationEnvironment
from datasets.sind_native_commonroad import sha256,environment_inventory
from scripts.audit_jh_original_scenes import save_json,save_csv
from scripts.run_jh01_closed_loop_comparison import make_scene,initialize,warmup,public_visibility,load,statistics
from scripts.run_jh01_legacy_planner_integration import PlannerWorker,run,fresh_output


def test_suite(out,python):
    jobs=[('integration',[python,'-X','utf8','-m','unittest','tests.test_jh_original_hocbf','-v']),
        ('original_regression',[python,'-X','utf8','-m','pytest','tests/test_solver_and_shield_safety.py','-q','-p','no:cacheprovider'])]
    results=[]
    for name,command in jobs:
        r=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
        (out/(name+'_tests.txt')).write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
        results.append(dict(name=name,command=command,returncode=r.returncode))
        if r.returncode:save_json(out/'test_results.json',dict(passed=False,jobs=results));raise RuntimeError('Tests failed: '+name)
    save_json(out/'test_results.json',dict(passed=True,jobs=results))


def augment_metrics(path,scene,*,enabled=False,diagnostic_ids=None):
    import math
    from shapely.geometry import Polygon
    from planning_control.independent_obb import vertices
    from datasets.jh_obb_occlusion_audit import independent_source_state
    from scripts.validate_jh01_legacy_planner_integration import csv_rows,json_lines
    summary=load(path/'summary.json');states=csv_rows(path/'states.csv');minimum=None
    diagnostic_ids=['293'] if diagnostic_ids is None else list(diagnostic_ids)
    initial=load(path/'frozen_task.json')['initial_state']
    diagnostic_minima={oid:None for oid in diagnostic_ids}
    for row in states:
        ego=Polygon(vertices((float(row['x_m']),float(row['y_m'])),float(row['body_yaw_model_rad']),initial['length'],initial['width']))
        for oid in diagnostic_ids:
            if oid not in scene.tracks:continue
            target=independent_source_state(scene.tracks[oid],float(row['original_time_s']),scene.dt,scene.config['sweep'])
            if target is None:continue
            other=Polygon(vertices(target['xy'],target['yaw'],target['length'],target['width']))
            gap=float(ego.distance(other));old=diagnostic_minima[oid]
            diagnostic_minima[oid]=gap if old is None else min(old,gap)
    summary['target293_minimum_obb_gap_m']=diagnostic_minima.get('293')
    summary['diagnostic_minimum_obb_gaps_m']=diagnostic_minima
    events=[row['hocbf'] for row in json_lines(path/'execution_steps.jsonl.gz')] if enabled else []
    active=[e for e in events if e['hocbf_called']];tol=.001
    qp=[e['qp']['wall_s'] for e in active if e.get('qp') is not None]
    summary['original_hocbf']=dict(enabled=enabled,filter_calls=len(active),
        filter_output_changed_steps=sum(e['filter_output_changed'] for e in active),
        executed_acceleration_changed_steps=sum(e['executed_acceleration_changed'] for e in events),
        hocbf_inequality_binding_steps=sum(e.get('qp_hocbf_inequality_binding') is True for e in active),
        slack_max_mps2=max([e['qp_slack_mps2'] for e in active if e['qp_slack_mps2'] is not None],default=None),
        original_raw_filter_violation_steps=sum(e['raw_residual_filter_mps2']<-tol for e in active),
        softened_qp_violation_steps=sum(e['qp_with_slack_residual_mps2'] is not None and e['qp_with_slack_residual_mps2']<-tol for e in active),
        original_raw_actual_violation_steps=sum(e['raw_residual_actual_mps2']<-tol for e in active),
        original_raw_actual_violation_discrete_duration_s=sum(e['dt_s'] for e in active if e['raw_residual_actual_mps2']<-tol),
        h_negative_steps=sum(e['h_m']<0 for e in active),psi1_negative_steps=sum(e['psi1_mps']<0 for e in active),
        original_qp_failure_steps=sum(e['original_failure_handling'] for e in active),
        transport_failure_steps=sum(e['transport_failure_handling'] for e in active),
        actual_constraint_original_ids=sorted({oid for e in active for oid in e['actual_constraint_ids']}),
        qp_timing=statistics(qp),filter_timing=statistics([e['filter_wall_s'] for e in active if e['filter_wall_s'] is not None]),
        filter_transport_timing=statistics([e['filter_transport_s'] for e in active]),
        qp_budget_misses=sum(e['qp'] is not None and e['qp']['wall_s']>e['dt_s'] for e in active),
        filter_transport_budget_misses=sum(e['filter_transport_s']>e['dt_s'] for e in active))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/jh01_original_hocbf_integration.json')
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/jh01_original_hocbf_integration')
    p.add_argument('--prepared-output',action='store_true',help='Only reuse a pre-change snapshot directory without run outputs')
    a=p.parse_args();request=load(a.config);source=ROOT/request['baseline_output'];base=load(source/'frozen_config.json')
    if a.prepared_output:
        out=a.output_dir.resolve()
        if not out.is_relative_to(ROOT/'outputs') or not (out/'pre_change_implementation.json').is_file() or (out/'with_hocbf').exists():raise ValueError('Not an unused prepared directory')
    else:
        out=fresh_output(a.output_dir)
        names=['scripts/run_jh01_legacy_planner_integration.py','four/safety_shield_v4_osqp.py','four/hocbf_constraint_core.py']
        for name in names:
            path=out/'pre_change_sources'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((ROOT/name).read_bytes())
        save_json(out/'pre_change_implementation.json',{n:sha256(ROOT/n) for n in names})
    print('OUTPUT_DIR='+str(out),flush=True)
    assert base['request']['enable_risk_inference'] and not base['request']['enable_hocbf']
    assert base['visibility_config']['occluder_classes']==['car','bus','truck']
    assert base['request']['background_ablation']['excluded_original_ids']==['284']
    assert base['request']['strategy']['legacy_explicit_target_original_id']==request['designated_original_id']=='266'
    old=load(ROOT/request['original_parameters']);original=load(ROOT/request['original_frozen_config']);parameters=old['hocbf']
    for name,key in [('four/safety_shield_v4_osqp.py','safety_shield_v4_osqp'),('four/hocbf_constraint_core.py','hocbf_constraint_core')]:
        assert sha256(ROOT/name)==original['imported_implementation'][key]['sha256']
    hocbf_request=dict(request,parameters=parameters,hard_stop_distance_m=base['legacy_policy']['explicit_hard_stop_distance'],
        maximum_acceleration_rate_mps3=base['request']['strategy']['maximum_acceleration_rate_mps3'])
    assert parameters['a_min']==base['vehicle']['minimum_acceleration_mps2'] and parameters['a_max']==base['vehicle']['maximum_acceleration_mps2']
    before=load(source/'protected_inputs_before.json');authorized=[]
    for path,h in list(before.items()):
        if sha256(Path(path))!=h:
            if Path(path).resolve()!=ROOT/'scripts/run_jh01_legacy_planner_integration.py':raise ValueError('Protected file already changed: '+path)
            authorized.append(dict(path=path,before_sha256=h,after_sha256=sha256(Path(path)),reason='Optional execution-filter hook; default legacy branch preserved'))
            before[path]=sha256(Path(path))
    for parent in (source.parent,*list((ROOT/'outputs').glob('jh01_293_prediction_execution_audit*'))):
        for file in parent.rglob('*'):
            if file.is_file() and '__pycache__' not in file.parts:before[str(file.resolve())]=sha256(file)
    for name in ('planning_control/jh_legacy_planner.py','scripts/jh_legacy_planner_worker.py','four/safety_shield_v4_osqp.py','four/hocbf_constraint_core.py'):
        before[str((ROOT/name).resolve())]=sha256(ROOT/name)
    save_json(out/'protected_inputs_before.json',before)
    save_json(out/'frozen_config.json',dict(request=request,hocbf_request=hocbf_request,baseline_source=str(source.resolve()),
        source_frozen_sha256=sha256(source/'frozen_config.json'),original398_parameters_sha256=sha256(ROOT/request['original_parameters']),
        baseline_resolved=base,authorized_shared_code_changes=authorized,
        environment=environment_inventory(),frozen_before_closed_loop=True,
        open_items=['Full diagnostic risk grid is not consumed directly by NLP','Static-wall HOCBF proxy and original single266 activation; no293 or hidden-path constraint automatically added','Template dimensions/course proxies, nonreactive replay,9m assumed corridor'],
        frequency=dict(perception='native frame_time, nominal0.04s',risk='once per fresh perception sample',planning_s=base['request']['planning_period_s'],
            control_and_contact='native interval split by frozen control_step_s, typically0.01s',filter='same control tick ONLY when original explicit266 hard-stop/conflict trigger holds',
            hocbf_gains='Continuous static-wall p1/p2 in1/s unchanged; algebra does not take dt; post-filter rate uses actual dt')))
    save_json(out/'parameter_sources.json',dict(hocbf= dict(path=request['original_parameters'],parameters=parameters),
        hard_stop_distance=dict(value=hocbf_request['hard_stop_distance_m'],path='Frozen JH legacy_policy.explicit_hard_stop_distance from398'),
        activation='planning_control/joint_simulator.py original hard_safety_active and filter invocation',
        execution='Existing JH strategy motion request; original rate_limit_acceleration with actual dt; existing physical_command and propagate',
        new_behavior='Only original filter insertion after policy and IPC-failure handling. No new hard/dynamic filter or object-selection policy.'))
    test_suite(out,base['request']['worker_python'])
    from scripts.validate_jh01_original_hocbf_integration import disabled_replay,validate
    disabled_replay(source,out)
    print('Disabled baseline replay passed.',flush=True)
    scene,route,_,_,_=make_scene(base['baseline']);scene=replace(scene,visibility_config=VisibilityConfig.from_dict(base['visibility_config']))
    assert len(scene.tracks)-2==116
    env=FixedIdAblationEnvironment(scene,'276',{'284'});start_step,initial=initialize(scene,route,base['vehicle'],base['baseline'])
    task=load(source/'frozen_task.json');assert asdict(initial)==task['initial_state']
    memory,measurements,history,init=warmup(scene,env,route,base['vehicle'],base['baseline'],start_step)
    paths=load(source.parent/'frozen_config.json')['hypothetical_crossings']
    engine=PaperRiskInference(base['risk_inference_config'],paths,scene.visibility_config)
    hm=ObservationMemory(base['baseline']['takeover']['memory_horizon_s'])
    for step in sorted({d['source_frame'] for d in measurements}|{r['analysis_sample_index'] for r in history}):
        r=scene.frames[step]['276'];now=scene.times[step]
        ego=EgoState(r['x'],r['y'],(r['vx']**2+r['vy']**2)**.5,r['yaw_proxy_rad'],length=r['length'],width=r['width'])
        ds=[Detection(**d) for d in measurements if d['source_frame']==step];hm.update(ds)
        engine.update(hm.packet(scene_uid=scene.uid,ego=ego,source_time_s=now,sim_time_s=now-task['start_time_s'],source_left_frame=step,measurements=ds),phase='history')
    dest=out/'with_hocbf';dest.mkdir();cfg=deepcopy(base['request']);cfg.update(name=request['name'],enable_hocbf=True,worker_script=request['worker_script'])
    current=deepcopy(base);current['request']=cfg;save_json(dest/'frozen_config.json',current);save_json(dest/'frozen_task.json',task)
    save_json(dest/'protected_inputs_before.json',before);save_json(dest/'initialization.json',init)
    save_csv(dest/'history_measurements.csv',measurements,rename=False);save_csv(dest/'history_visibility.csv',public_visibility(history),rename=False)
    (dest/'participant_roles.csv').write_bytes((source/'participant_roles.csv').read_bytes())
    worker=PlannerWorker(cfg,dest,deepcopy(base['worker_initialization']))
    save_json(dest/'planner_worker_identity.json',worker.identity)
    identity=worker.request(dict(op='initialize_hocbf',parameters=parameters));save_json(dest/'original_hocbf_identity.json',identity)
    bridge=OriginalHOCBFExecution(worker,base['vehicle'],hocbf_request)
    files=['configs/jh01_original_hocbf_integration.json','planning_control/jh_original_hocbf.py','scripts/jh_legacy_hocbf_worker.py',
        'scripts/run_jh01_original_hocbf_integration.py','scripts/run_jh01_legacy_planner_integration.py','scripts/validate_jh01_original_hocbf_integration.py',
        'datasets/jh_original_hocbf_rendering.py','tests/test_jh_original_hocbf.py']
    save_json(out/'implementation_manifest.json',{n:sha256(ROOT/n) for n in files if (ROOT/n).is_file()})
    try:run(scene,route,env,base['baseline'],base['jh_config'],cfg,base['vehicle'],task,initial,start_step,memory,history,dest,worker,base['legacy_policy'],risk_engine=engine,execution_filter=bridge)
    finally:worker.close()
    with gzip.open(dest/'hocbf_events.jsonl.gz','wt',encoding='utf-8') as f:
        for event in bridge.events:f.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
    constraints=[];objects=[]
    for i,event in enumerate(bridge.events):
        row={k:v for k,v in event.items() if k not in ('legal_prediction_ids','legal_objects_not_constrained','target_current_cv_state','target_risk_assessment','qp')}
        row.update(control_index=i,qp_status='NOT_CALLED' if event['qp'] is None else event['qp']['status'],
            qp_iterations=None if event['qp'] is None else event['qp']['iterations'],qp_wall_s=None if event['qp'] is None else event['qp']['wall_s'])
        constraints.append(row)
        objects.extend(dict(control_index=i,source_time_s=event['source_time_s'],constrained=False,**obj) for obj in event['legal_objects_not_constrained'])
        if event['trigger']:objects.append(dict(control_index=i,source_time_s=event['source_time_s'],constrained=True,original_id='266',measurement_time_s=event['target_information_time_s'],reason='ORIGINAL_EXPLICIT_TRIGGER'))
    save_csv(dest/'hocbf_constraints.csv',constraints,rename=False);save_csv(dest/'hocbf_object_membership.csv',objects,rename=False)
    without=augment_metrics(source,scene);with_filter=augment_metrics(dest,scene,enabled=True)
    save_json(out/'without_hocbf_reused_metrics.json',without);save_json(dest/'summary.json',with_filter)
    verdict=validate(out)
    from datasets.jh_original_hocbf_rendering import render
    render(out,scene,without,with_filter,verdict)
    print('VERDICT='+json.dumps(verdict,ensure_ascii=False),flush=True)
    return out


if __name__=='__main__':main()
