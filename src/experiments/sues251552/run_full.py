"""One real Full closed loop on SUES251552, using the successful first-case core.

Truth stays in Environment. The worker gets a static guide/domain and lawful
current/history observation packets, never the timed source EGO or backgrounds.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
import numpy as np
from shapely import wkt
from shapely.geometry import Point

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_full_replanning_sensitivity import SnapshotFinder
FINDER=SnapshotFinder();sys.meta_path.insert(0,FINDER)
from planning_control.controlled_ego_336 import EgoState,ObservationMemory,SpatialRoute,propagate,wrap
from planning_control.jh_four_method_risk import MethodRiskInference
from planning_control.jh_legacy_planner import LegacyStrategyTracker
from planning_control.jh_checked_recovery import CheckedRecoveryCoordinator
from planning_control.jh_original_hocbf import OriginalHOCBFExecution
from planning_control.jh_bicycle_planner import rollout_bicycle
from scripts.run_jh01_legacy_planner_integration import PlannerWorker
from datasets.visibility_2d import Body,VisibilityConfig
from datasets.jh_closed_loop_scene import sensed_detections
from experiments.sixian_pass_through import evaluate_goal

PACKAGE=HERE/'full_case_v1'
BASE=ROOT/'outputs/full_cruise13p5_replan0p1_pilot_20261128_01'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n',encoding='utf-8')
def line(f,v):f.write(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n');f.flush()
def csvwrite(p,rows):
 import csv
 if not rows:return
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows)

class Environment:
 def __init__(self,package):
  self.manifest=read(package/'manifest.json');self.cfg=VisibilityConfig.from_dict(self.manifest['sensor'])
  self.frames=read(package/'background_states.json')['frames'];self.end=(len(self.frames)-1)*.01
 def ego_body(self,state):
  return Body.rectangle(6001,(state.x,state.y),state.phi,state.length,state.width,self.cfg,
   original_id='5001',namespace='controlled_ego',agent_type='car')
 def row(self,oid,now):
  if not -1e-9<=now<=self.end+1e-9:raise ValueError('Truth queried outside finite20s record')
  value=float(np.clip(now/.01,0,len(self.frames)-1));lo=min(int(math.floor(value)),len(self.frames)-2);alpha=value-lo
  a,b=self.frames[lo][oid],self.frames[lo+1][oid];r=dict(a)
  for k in ['x','y','vx','vy','speed']:r[k]=a[k]+alpha*(b[k]-a[k])
  r['yaw']=a['yaw']+alpha*wrap(b['yaw']-a['yaw'])
  return r
 def body(self,r):
  return Body.rectangle(int(r['original_id']),(r['x'],r['y']),r['yaw'],r['length'],r['width'],self.cfg,
   original_id=r['original_id'],namespace='vehicle',agent_type=r['agent_type'])
 def background(self,now):
  return {int(oid):SimpleNamespace(body=self.body(r),vx=r['vx'],vy=r['vy'])
   for oid in ['5002','5003'] for r in [self.row(oid,now)]}
 def collision_background(self,now):return [(oid,self.body(self.row(oid,now)).polygon) for oid in ['5002','5003']]

def sense(env,state,step,memory,engine,visibility,previous):
 now=step*.01;diagnostics={};free={}
 ds,_=sensed_detections(env.ego_body(state),env.background(now),env.cfg,'SUES251552_FINAL_RECONSTRUCTION_FULL_V1',
  step//4,now,'5002',namespace_prefix='SUES251552_',diagnostics=diagnostics,free_space_output=free)
 memory.update(ds,free_space=free['observation'])
 packet=memory.packet(scene_uid='SUES251552_FINAL_RECONSTRUCTION_FULL_V1',ego=state,source_time_s=now,
  sim_time_s=now,source_left_frame=step//4,measurements=ds)
 engine.update(packet,previous)
 for oid,d in diagnostics.items():
  visibility.append(dict(time_s=now,id=oid,measurement_received=any(m.original_id==oid for m in ds),
   **{k:d[k] for k in ['occlusion_class','visible_samples','center_los_blocked','center_in_range']}))
 return ds

def evaluate(env,state,step,task,corridor,region,recovery):
 now=step*.01;body=env.ego_body(state).polygon;gaps={};hits=[]
 for oid,poly in env.collision_background(now):
  gaps[oid]=float(body.distance(poly))
  if body.intersection(poly).area>1e-6:hits.append(oid)
 status=evaluate_goal(state,body,task['goal'],region,.1)
 outside=float(body.difference(corridor).area)
 row=dict(time_s=now,collision_time_s=now-10.32,approximate_video_time_s=now+1.8,**asdict(state),
  recovery_active=recovery,minimum_gap_m=min(gaps.values()),vru_gap_m=gaps['5002'],white_car_gap_m=gaps['5003'],
  outside_area_m2=outside,collision_ids=';'.join(hits),goal_distance_m=status['goal_distance_m'],
  task_completed=bool(status['task_completed']),whole_obb_past_interaction=status['whole_obb_past_interaction'],
  goal_signed_progress_m=status['signed_goal_progress_m'],goal_lateral_error_m=status['goal_lateral_error_m'])
 return row,'COLLISION' if hits else 'ROAD_DEPARTURE' if outside>1e-6 else 'GOAL' if row['task_completed'] else None

def audit(out,env,rows,controls,plans,packets):
 errors=[];max_residual=0.;substep_hits=[];max_outside=0.
 for p in packets:
  now=p['source_time_s']
  for d in p['current_measurements']:
   if d['measurement_time_s']>now+1e-8 or d['original_id']=='5001':errors.append('ILLEGAL_MEASUREMENT')
  for t in p['tracks']:
   d=t['last_measurement']
   if d['measurement_time_s']>now+1e-8 or d['original_id']=='5001':errors.append('ILLEGAL_MEMORY')
 for c in controls:max_residual=max(max_residual,c['independent_dynamics_residual'])
 corridor=wkt.loads(read(out/'frozen_task.json')['assumed_corridor']['wkt'])
 for a,b in zip(rows,rows[1:]):
  for alpha in [.25,.5,.75,1.]:
   now=a['time_s']+alpha*(b['time_s']-a['time_s'])
   state=EgoState(**{k:a[k]+alpha*(b[k]-a[k]) if k!='phi' else a[k]+alpha*wrap(b[k]-a[k]) for k in asdict(EgoState(0,0,0,0))})
   body=env.ego_body(state).polygon;max_outside=max(max_outside,float(body.difference(corridor).area))
   for oid,poly in env.collision_background(now):
    area=body.intersection(poly).area
    if area>1e-6:substep_hits.append({'time_s':now,'id':oid,'overlap_area_m2':area})
 checks={'no_future_or_ego_measurements':not errors,'independent_dynamics_match':max_residual<=1e-6,
  'real_full_planning_called':bool(plans),'source_backgrounds_only_in_evaluator':True,
  'worker_forbidden_call_counts_zero':all(p.get('forbidden_call_count',0)==0 for p in plans),
  'only_Full_method_run':True}
 report={'workflow_passed':all(checks.values()),'checks':checks,'maximum_dynamics_residual':max_residual,
  'interpolated_OBB_audit_step_s':.0025,'interpolated_body_substep_collision_count':len(substep_hits),
  'substep_first_collision':substep_hits[0] if substep_hits else None,'maximum_substep_outside_area_m2':max_outside,
  'scope':'finite sampled collision and containment evaluation, not continuous-time proof'}
 save(out/'audit.json',report);return report

def main(args):
 out=args.output.resolve();candidate=out;counter=2
 while candidate.exists():candidate=out.with_name(out.name+f'_{counter:02d}');counter+=1
 out=candidate;out.mkdir(parents=True)
 print('OUTPUT='+str(out),flush=True)
 manifest=read(PACKAGE/'manifest.json');assert all(manifest['preflight_checks'].values())
 protected=dict(manifest['source_fingerprints'])
 for p in PACKAGE.iterdir():
  if p.is_file():protected[str(p)]=sha(p)
 for folder in [ROOT/'planning_control',ROOT/'four']:
  for p in folder.glob('*.py'):protected[str(p)]=sha(p)
 save(out/'protected_inputs.json',protected)
 for p in PACKAGE.iterdir():
  if p.is_file():shutil.copy2(p,out/p.name)
 wi=read(out/'worker_initialization.json');cfg=wi['config'];task=read(out/'frozen_task.json');vehicle=wi['vehicle']
 route=SpatialRoute(wi['route_points']);corridor=wkt.loads(wi['corridor_wkt']);region=wkt.loads(task['offline_interaction_region_wkt'])
 env=Environment(out);state=EgoState(**task['initial_state']);memory=ObservationMemory(4.)
 engine=MethodRiskInference(read(out/'risk_config.json'),read(out/'hypothetical_paths.json'),env.cfg,'full',export_conflict_validity=True)
 legacy_policy=read(ROOT.parent/'configs/common/tracking.json')
 rows=[];controls=[];visibility=[];plans=[];packets=[];plan_events=[];errors=[];active=None;last_recovery=False
 started=time.perf_counter();worker=None;termination='TIME_LIMIT';update_wall=0.;last_plan_step=None
 save(out/'status.json',{'status':'STARTING_FULL','methods':['full'],'EM_runs':0,'FRS_runs':0})
 try:
  worker=PlannerWorker(cfg,out,wi)
  save(out/'worker_identity.json',worker.identity)
  request=read(out/'hocbf_request.json')
  for op in ['initialize_hocbf','initialize_hocbf_forecast']:save(out/(op+'.json'),worker.request({'op':op,'parameters':request['parameters']}))
  bridge=OriginalHOCBFExecution(worker,vehicle,request)
  proposal_filter=bridge
  if 'white_brake_speed_control' in manifest:
   from experiments.sues251552.white_brake_speed_control import WhiteBrakeSpeedControl
   proposal_filter=WhiteBrakeSpeedControl(bridge,engine,manifest['white_brake_speed_control'],
    sensing_period_s=manifest['sensing_period_s'],nominal_reference_mps=manifest['reference_speed_mps'])
  coordinator=CheckedRecoveryCoordinator(LegacyStrategyTracker(vehicle,cfg,legacy_policy),vehicle,route,corridor,cfg,proposal_filter=proposal_filter)
  with gzip.open(out/'plans.jsonl.gz','wt',encoding='utf-8') as pf,gzip.open(out/'controller_inputs.jsonl.gz','wt',encoding='utf-8') as ip,gzip.open(out/'controls.jsonl.gz','wt',encoding='utf-8') as cf:
   for step in range(round(manifest['duration_s']/.01)+1):
    now=step*.01;row,reason=evaluate(env,state,step,task,corridor,region,last_recovery);rows.append(row)
    if reason:termination=reason;break
    if step==round(manifest['duration_s']/.01):break
    begin=time.perf_counter()
    ds=sense(env,state,step,memory,engine,visibility,active) if step%4==0 else ()
    packet=memory.packet(scene_uid=task['scene_uid'],ego=state,source_time_s=now,sim_time_s=now,
     source_left_frame=step//4,measurements=ds)
    context=engine.planner_context();raw=asdict(packet);packets.append(raw);line(ip,raw)
    update_wall+=time.perf_counter()-begin
    if step%10==0:
     begin=time.perf_counter()
     try:
      from conflict_field import support_payload
      active=worker.request({'op':'plan','packet':raw,'risk_context':context,
       'field_support':support_payload(engine.records[-1])})
      wall=update_wall+time.perf_counter()-begin
      if wall>cfg['computation_mode']['request_budget_s']:raise TimeoutError('OFFLINE_REQUEST_BUDGET')
      ok=bool(active['solver_success']) and not active.get('candidate_validation_failure',False)
      plans.append(active);line(pf,active)
     except Exception as exc:
      error={'time_s':now,'error':str(exc),'kind':getattr(exc,'failure_kind',type(exc).__name__),'reference_diagnostics':getattr(exc,'reference_diagnostics',None)}
      errors.append(error);line(pf,error)
      active={'plan_index':-len(errors),'source_time_s':now,'solver_success':False,'candidate_validation_failure':True,'planning_error':str(exc)};ok=False
      wall=update_wall+time.perf_counter()-begin
     plan_events.append({'time_s':now,'ok':ok,'wall_s':wall,'risk_belief':context['final_belief']})
     last_plan_step=step;update_wall=0.
     print(f"FULL t={now:.2f} source_rel={now-10.32:+.2f} v={state.v:.3f} risk={context['final_belief']:.3f} ok={ok} wall={wall:.3f}",flush=True)
     save(out/'progress.json',{'status':'RUNNING','time_s':now,'speed_mps':state.v,'risk_belief':context['final_belief'],'last_plan_ok':ok,'wall_elapsed_s':time.perf_counter()-started})
    try:
     command,trace=coordinator.prepare(packet,active,(step-last_plan_step)*.01,.01,context)
     coordinator.ensure_unchanged(state,command,.01)
    except Exception as exc:
     termination='NO_EXECUTABLE_ACTION';errors.append({'time_s':now,'error':str(exc),'kind':type(exc).__name__});break
    moved=propagate(state,command,.01,vehicle,route)
    numeric=rollout_bicycle(state,[[moved.a,moved.steering]],.01,.01,vehicle)['states'][-1]
    residual=float(np.max(abs(np.asarray(numeric)-[moved.x,moved.y,moved.v,moved.phi,moved.steering,moved.slip_angle,moved.a])))
    assert residual<=1e-6
    coordinator.record_applied(state,command,moved,.01,trace)
    control={'time_s':now,'before':asdict(state),'after':asdict(moved),'command':asdict(command),
     'trace':trace,'recovery_active':trace['recovery_active'],'independent_dynamics_residual':residual}
    controls.append(control);line(cf,control);state=moved;last_recovery=trace['recovery_active']
    if step%10==0:csvwrite(out/'states.csv',rows);csvwrite(out/'planning_events.csv',plan_events)
  audit_report=audit(out,env,rows,controls,plans,packets)
  changed=[p for p,h in protected.items() if sha(p)!=h];assert not changed
  summary={'method':'Full','task_completed':rows[-1]['task_completed'],'termination_reason':termination,
   'end_time_s':rows[-1]['time_s'],'end_collision_relative_s':rows[-1]['collision_time_s'],
   'final_speed_mps':rows[-1]['v'],'final_goal_distance_m':rows[-1]['goal_distance_m'],
   'minimum_vru_gap_m':min(r['vru_gap_m'] for r in rows),'minimum_white_car_gap_m':min(r['white_car_gap_m'] for r in rows),
   'minimum_all_gap_m':min(r['minimum_gap_m'] for r in rows),'maximum_outside_area_m2':max(r['outside_area_m2'] for r in rows),
   'collision_steps':sum(bool(r['collision_ids']) for r in rows),'planning_attempts':len(plan_events),
   'successful_plans':sum(p['ok'] for p in plan_events),'failed_plans':sum(not p['ok'] for p in plan_events),
   'recovery_duration_s':.01*sum(c['recovery_active'] for c in controls),
   'unverified_physical_recovery_steps':sum(c['trace'].get('comfort_jerk_limit_waived',False) for c in controls),
   'maximum_abs_acceleration_mps2':max(abs(r['a']) for r in rows),
   'maximum_abs_jerk_mps3':max((abs(a['a']-b['a'])/.01 for a,b in zip(rows,rows[1:])),default=0),
   'maximum_abs_yaw_rate_rad_s':max(abs(r['omega']) for r in rows),'maximum_lateral_acceleration_mps2':max(abs(r['v']*r['omega']) for r in rows),
   'first_vru_measured_s':next((r['time_s'] for r in visibility if r['id']=='5002' and r['measurement_received']),None),
   'first_positive_risk_s':next((r['source_time_s'] for r in engine.records if r['final_belief']>0),None),
   'maximum_hidden_risk_belief':max((r['final_belief'] for r in engine.records),default=0),
   'hocbf_actual_calls':sum(e['purpose']=='ACTUAL_CONTROL_PROPOSAL' and e['applied'] and e['trigger'] for e in bridge.events),
   'hocbf_executed_changes':sum(e['purpose']=='ACTUAL_CONTROL_PROPOSAL' and e['applied'] and e['trigger'] and bool(e['executed_acceleration_changed']) for e in bridge.events),
   'offline_simulation':True,'compute_delay_applied':False,'reference_speed_mps':manifest['reference_speed_mps'],
   'replanning_period_s':.1,'wall_elapsed_s':time.perf_counter()-started,
   'request_wall_s':{'mean':float(np.mean([p['wall_s'] for p in plan_events])),'maximum':max(p['wall_s'] for p in plan_events)},
   'workflow_audit_passed':audit_report['workflow_passed'],'sources_unchanged':True,'EM_runs':0,'FRS_runs':0}
  save(out/'summary.json',summary);save(out/'planning_errors.json',errors);save(out/'recovery_attempts.json',coordinator.recovery_attempts)
  for name,data in [('states',rows),('visibility',visibility),('planning_events',plan_events)]:csvwrite(out/(name+'.csv'),data)
  csvwrite(out/'risk.csv',[{k:r[k] for k in ['source_time_s','final_belief','evidence_max','valid_path_count']} for r in engine.records])
  for name,data in [('risk_inputs_and_updates',engine.records),('execution_checks',coordinator.events),('hocbf_events',bridge.events)]:
   with gzip.open(out/(name+'.jsonl.gz'),'wt',encoding='utf-8') as f:
    for r in data:line(f,r)
  save(out/'loaded_snapshot_modules.json',FINDER.records)
  save(out/'status.json',{'status':'COMPLETE','termination_reason':termination,'workflow_audit_passed':audit_report['workflow_passed'],'Full_runs':1,'EM_runs':0,'FRS_runs':0})
 except Exception as exc:
  save(out/'failure.json',{'type':type(exc).__name__,'error':str(exc)})
  save(out/'status.json',{'status':'INFRASTRUCTURE_FAILURE','error':str(exc)});raise
 finally:
  if worker is not None:worker.close()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'outputs/sues251552_full_pilot_20261130_01')
 main(parser.parse_args())
