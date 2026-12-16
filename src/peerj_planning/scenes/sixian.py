"""Scene 1: a common approach followed by Proposed, EM or FRS."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict,replace
import gzip
import json
from pathlib import Path
import sys
import time

from peerj_planning.paths import SOURCE,check_inputs,initialization,read,save,scene1_configuration,em_binary


def gzrows(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream: yield json.loads(line)


def setup(profile, inputs, worker_python, out):
    sys.path[:0]=[str(SOURCE),str(SOURCE/'scene_geometry')]
    from experiments import run_sixian_three_method_comparison as f
    from planning_control.jh_legacy_planner import packet_from_dict
    base=check_inputs('scene1',inputs)
    cfg=scene1_configuration(inputs,profile)
    b=f.integration.construct(cfg)
    wi=initialization('scene1',profile,worker_python)
    b['wi']=wi;b['cfg']=wi['config']
    memory,_,_,engine,paths=f.integration.warm_history(b,cfg)
    h=read(base/'history/handover.json');entry=packet_from_dict(h['entry_packet'])
    for raw in list(gzrows(base/'history/common/inputs.jsonl.gz'))+[h['entry_packet']]:
        packet=packet_from_dict(raw)
        memory.update(packet.current_measurements,free_space=packet.free_space)
        if round(packet.source_time_s/.01)%4==0: engine.update(packet,None)
    with gzip.open(base/'history/prepared_prefix.json.gz','rt',encoding='utf-8') as stream:
        prefix=json.load(stream)
    if profile['method']=='proposed':
        from conflict_field import enable
        enable(b['cfg'],paths,b['risk_config'])
    save(out/'effective_initialization.json',wi)
    save(out/'scene_configuration.json',cfg)
    save(out/'hypothetical_paths.json',paths)
    save(out/'risk_config.json',engine.config)
    return f,cfg,b,memory,engine,paths,entry,prefix


def run(profile, inputs, output, worker_python=None, binary=None):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    f,cfg,b,memory,engine,paths,entry,prefix=setup(profile,inputs,worker_python,out)
    from planning_control.jh_legacy_planner import packet_from_dict
    method=profile['method'];state=entry.ego;ds=entry.current_measurements
    start_step=round(entry.source_time_s/.01);last_step=round(profile['duration_s']/.01)
    rows=prefix['rows'];controls=prefix['controls'];vis=prefix['visibility'];plans=prefix['plans']
    active=None;last_plan=None;last_recovery=False;update_wall=0.;errors=[];termination='TIME_LIMIT'
    worker=None;coordinator=None;bridge=None;controller=None;frs_count=0
    started=time.perf_counter()
    try:
        if method=='proposed':
            worker=f.PlannerWorker(b['cfg'],out,b['wi'])
            save(out/'worker_identity.json',worker.identity)
            for op in ['initialize_hocbf','initialize_hocbf_forecast']:
                save(out/(op+'.json'),worker.request(dict(op=op,parameters=b['hocbf_request']['parameters'])))
            save(out/'priming.json',[worker.request(q) for q in prefix['priming']])
            bridge=f.OriginalHOCBFExecution(worker,b['vehicle'],b['hocbf_request'])
            coordinator=f.CheckedRecoveryCoordinator(f.LegacyStrategyTracker(b['vehicle'],b['cfg'],b['legacy_policy']),
                b['vehicle'],b['route'],b['corridor'],b['cfg'],proposal_filter=bridge)
        elif method=='em':
            reference=read(check_inputs('scene1',inputs)/'history/common/static_reference.json')['points_xy_m']
            import numpy as np
            reference=np.asarray(reference)
            worker=f.Worker(em_binary(binary),reference,f.road_bounds(reference,b['corridor']),out/'worker_stderr.log',
                reference_speed_mps=profile['reference_speed_mps'],maximum_speed_mps=b['vehicle']['maximum_speed_mps'])
            controller=f.CommonApproach(worker,b['corridor'],b['vehicle'],b['route'].project(b['task']['goal']['center_x_m'],b['task']['goal']['center_y_m']),goal_speed_mps=None)
            controller.memory=memory
            save(out/'worker_identity.json',worker.identity)
        else:
            from experiments.frs_sixian_occlusion.config import FRSConfig
            config_path=out/'scene_configuration.json'
            settings=replace(FRSConfig(),reference_speed_mps=profile['reference_speed_mps'],replanning_period_s=profile['planning_period_s'],
                search_horizon_s=profile['frs_search_horizon_s'],search_step_s=profile['frs_search_step_s'])
            scene=f.build_scene_context(config_path,root=SOURCE,planner_config=settings)
            controller=f.FRSController(scene)
            for raw in gzrows(check_inputs('scene1',inputs)/'history/common/inputs.jsonl.gz'):
                controller.observe(packet_from_dict(raw))
            controller.observe(entry)
            save(out/'frs_configuration.json',dict(settings=asdict(settings),planning=asdict(controller.config),hidden=controller.world.config.as_dict()))
        with gzip.open(out/'plans.jsonl.gz','wt',encoding='utf-8') as pf,gzip.open(out/'inputs.jsonl.gz','wt',encoding='utf-8') as ip,gzip.open(out/'controls.jsonl.gz','wt',encoding='utf-8') as cf:
            for c in controls:f.line(cf,c)
            for step in range(start_step,last_step+1):
                now=step*.01
                row,reason=f.evaluate(b,state,step,'INDEPENDENT',last_recovery);rows.append(row)
                if reason:termination=reason;break
                if step==last_step:break
                begin=time.perf_counter()
                if step!=start_step and step%4==0:
                    if method=='proposed':ds=f.sense(b,state,step,memory,engine,vis,active)
                    else:
                        diagnostics={};free={}
                        ds,_=f.sensed_detections(b['env'].ego_body(state),b['env'].background(step//4),
                            b['scene'].visibility_config,b['scene'].uid,step//4,now,'5002',
                            namespace_prefix=b['scene'].sensor_namespace_prefix,diagnostics=diagnostics,free_space_output=free)
                        memory.update(ds,free_space=free['observation'])
                        for oid,d in diagnostics.items():
                            vis.append(dict(time_s=now,id=str(oid),measurement_received=any(m.original_id==str(oid) for m in ds),
                                **{k:d[k] for k in ('occlusion_class','visible_samples','center_los_blocked','center_in_range')}))
                packet=f.packet_at(b,memory,state,step,ds);context=engine.planner_context();f.line(ip,asdict(packet))
                update_wall+=time.perf_counter()-begin
                if method=='frs':
                    controller.observe(packet);begin=time.perf_counter();decision=controller.command(packet)
                    elapsed=time.perf_counter()-begin
                    fresh=controller.plans[frs_count:]
                    budget_ok=not fresh or update_wall+elapsed<=b['cfg']['computation_mode']['request_budget_s']
                    for p in fresh:
                        f.line(pf,p);plans.append(dict(time_s=now,phase='INDEPENDENT',ok=p['normal_plan_accepted'] and budget_ok,wall_s=update_wall+elapsed))
                    frs_count=len(controller.plans)
                    if fresh:update_wall=0.
                    if not decision.certified or not budget_ok:
                        termination='FRS_NO_CERTIFIED_ACTION' if not decision.certified else 'FRS_REQUEST_BUDGET_REJECTED'
                        errors.append(dict(time_s=now,error=decision.reason,mode=decision.mode));break
                    command=decision.control;recovery=decision.mode!='INDEPENDENT_PLAN'
                    trace=dict(mode=decision.mode,certified=decision.certified,recovery_active=recovery)
                else:
                    if (step-start_step)%round(profile['planning_period_s']/.01)==0:
                        begin=time.perf_counter()
                        try:
                            if method=='proposed':
                                request=dict(op='plan',packet=asdict(packet),risk_context=context)
                                from conflict_field import support_payload
                                request['field_support']=support_payload(engine.records[-1])
                                active=worker.request(request)
                                ok=bool(active['solver_success']) and not active.get('candidate_validation_failure',False)
                            else:
                                active=controller.plan(state,now,max(.2,min(6.,cfg['deadline_s']-now)))
                                ok=bool(active.get('speed_ok'))
                            if update_wall+time.perf_counter()-begin>b['cfg']['computation_mode']['request_budget_s']:
                                raise TimeoutError('OFFLINE_REQUEST_ACCEPTANCE_BUDGET')
                            f.line(pf,active)
                        except Exception as error:
                            e=dict(time_s=now,error=str(error),failure_kind=getattr(error,'failure_kind',type(error).__name__),
                                reference_diagnostics=getattr(error,'reference_diagnostics',None))
                            errors.append(e);f.line(pf,e);ok=False
                            active=dict(plan_index=-len(errors),source_time_s=now,solver_success=False,candidate_validation_failure=True,planning_error=str(error))
                            if method=='em':controller.last_plan=None;controller.plan_time=None
                        wall=update_wall+time.perf_counter()-begin;update_wall=0.;last_plan=step
                        plans.append(dict(time_s=now,phase='INDEPENDENT',ok=ok,wall_s=wall))
                        print(f'{method} t={now:.2f} v={state.v:.3f} ok={ok}',flush=True)
                    try:
                        if method=='proposed':
                            command,trace=coordinator.prepare(packet,active,(step-last_plan)*.01,.01,context)
                            coordinator.ensure_unchanged(state,command,.01);recovery=trace['recovery_active']
                        else:
                            command,recovery=controller.command(state,now,.01,b['route'])
                            trace=dict(recovery_active=recovery,hocbf_called=False)
                    except Exception as error:
                        termination='NO_EXECUTABLE_ACTION';errors.append(dict(time_s=now,error=str(error)));break
                moved,residual=f.advance_checked(state,command,b)
                if coordinator:coordinator.record_applied(state,command,moved,.01,trace)
                c=dict(time_s=now,before=asdict(state),after=asdict(moved),command=asdict(command),trace=trace,
                    recovery_active=recovery,independent_dynamics_residual=residual)
                controls.append(c);f.line(cf,c);state=moved;last_recovery=recovery
                if step%10==0:f.write_csv(out/'states.csv',rows)
        result=f.summary(rows,plans,controls,vis,engine,started)
        result.update(method='Proposed' if method=='proposed' else method.upper(),termination_reason=termination,
            entry_time_s=entry.source_time_s,replanning_period_s=profile['planning_period_s'],reference_speed_mps=profile['reference_speed_mps'])
        if method!='proposed':result['first_positive_risk_s']=None
        for name,data in [('states',rows),('planning_events',plans),('visibility',vis)]:f.write_csv(out/(name+'.csv'),data)
        f.write_csv(out/'risk.csv',[{k:r[k] for k in ['source_time_s','final_belief','evidence_max','valid_path_count']} for r in engine.records])
        save(out/'summary.json',result);save(out/'planning_errors.json',errors)
        if coordinator:
            save(out/'recovery_attempts.json',coordinator.recovery_attempts)
            for name,data in [('risk_inputs_and_updates',engine.records),('execution_checks',coordinator.events),('hocbf_events',bridge.events)]:
                with gzip.open(out/(name+'.jsonl.gz'),'wt',encoding='utf-8') as stream:
                    for row in data:f.line(stream,row)
        save(out/'status.json',dict(status='COMPLETE',termination_reason=termination,end_time_s=rows[-1]['time_s']))
        return result
    finally:
        if worker:worker.close()
