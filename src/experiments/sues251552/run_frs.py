"""One native FRS trial on the immutable SUES Full/EM scene."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict,replace
import gzip
import json
import math
from pathlib import Path
import shutil
import sys
import time
from types import MappingProxyType
import numpy as np
from shapely import wkt

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
# Shared evaluator only: no Full/EM controller is constructed or run.
from experiments.sues251552.run_full import Environment,evaluate,read,save,sha,csvwrite,line,FINDER
from planning_control.controlled_ego_336 import EgoState,ObservationMemory,propagate
from planning_control.jh_bicycle_planner import rollout_bicycle
from datasets.jh_closed_loop_scene import sensed_detections
from experiments.frs_sixian_occlusion.config import FRSConfig
from experiments.frs_sixian_occlusion.scene_adapter import StaticSceneContext,StaticMap,StaticRoute,CrossingHypothesis,footprint
from experiments.frs_sixian_occlusion.controller import FRSController
from experiments.frs_sixian_occlusion.planning_config import PlanningConfig,vehicle_model
from experiments.frs_sixian_occlusion.hidden_config import HiddenFRSConfig
from experiments.frs_sixian_occlusion import trajectory

FULL=ROOT/'outputs/sues251552_full_pilot_20261130_01'
EM=ROOT/'outputs/sues251552_em_pilot_20261130_01'
SHARED=['manifest.json','background_states.json','reference_path.json','frozen_task.json','corridor.geojson',
 'corridor_provenance.json','hypothetical_paths.json']

class CadRoute(StaticRoute):
 """Chart identifier only; physical bounds remain the unchanged CAD polygon."""
 def find_nominal_lane(self,p):return 9001,float(p)

@contextmanager
def bind_case_body(settings):
 # Native nominal edge poses otherwise carry the old case's default 4.8x1.8m.
 # Bind only dimensions; motion equations and every safety check stay intact.
 original=trajectory.motion_pose
 def actual_body(*args,**kwargs):
  return replace(original(*args,**kwargs),length=settings.vehicle_length_m,width=settings.vehicle_width_m)
 trajectory.motion_pose=actual_body
 try:yield
 finally:trajectory.motion_pose=original

def context(out):
 task=read(out/'frozen_task.json');manifest=read(out/'manifest.json');wi=read(FULL/'worker_initialization.json')
 initial=EgoState(**task['initial_state'])
 settings=replace(FRSConfig(),initial_speed_mps=initial.v,reference_speed_mps=manifest['reference_speed_mps'],
  vehicle_length_m=initial.length,vehicle_width_m=initial.width,replanning_period_s=.1,sensing_period_s=.04,control_step_s=.01)
 assert settings.replanning_period_s==.1 and settings.sensing_period_s==.04 and settings.control_step_s==.01
 corridor=wkt.loads(wi['corridor_wkt']);region=wkt.loads(task['offline_interaction_region_wkt'])
 route=CadRoute(wi['route_points'],corridor,settings.vehicle,{},())
 hypotheses=tuple(CrossingHypothesis(q['path_id'],q['guide_station_m'],tuple(map(tuple,q['points'])),q['direction_rad'],q['provenance'])
  for q in read(out/'hypothetical_paths.json'))
 geometry=read(FULL/'risk_config.json')['geometry']
 scene=StaticSceneContext(StaticMap('SUES251552_CAD_STATIC',.04,MappingProxyType({})),route,corridor,region,region,region,
  hypotheses,MappingProxyType(task['goal']),settings,manifest['sensor'],
  MappingProxyType({str(out/n):sha(out/n) for n in SHARED if n!='background_states.json'}),MappingProxyType(geometry))
 vehicle=vehicle_model(settings)
 assert all(abs(value-wi['vehicle'][key])<1e-12 for key,value in vehicle.items())
 return scene,initial,task,vehicle

def audit(out,env,rows,controls,plans,measurements,visibility,protected):
 problems=[];seen={(round(r['time_s'],8),r['id']):r for r in visibility}
 for m in measurements:
  if not seen[(round(m['measurement_time_s'],8),m['original_id'])]['measurement_received']:problems.append('MEASUREMENT_NOT_VISIBLE')
 for p in plans:
  if p['forbidden_future_observation_calls'] or p['future_observation_conditioning']:problems.append('FUTURE_CONDITIONING')
  if abs(p['request_time_s']-p['observation_cutoff_s'])>1e-9:problems.append('CUTOFF_MISMATCH')
  if p['maximum_measurement_time_s'] is not None and p['maximum_measurement_time_s']>p['time_s']+1e-9:problems.append('FUTURE_MEASUREMENT')
 corridor=wkt.loads(read(out/'frozen_task.json')['assumed_corridor']['wkt']);hits=[];outside=0.;fine_gap=min(r['minimum_gap_m'] for r in rows)
 for a,b in zip(rows,rows[1:]):
  for alpha in [.25,.5,.75,1.]:
   now=a['time_s']+alpha*(b['time_s']-a['time_s'])
   values={k:a[k]+alpha*(b[k]-a[k]) for k in asdict(EgoState(0,0,0,0))}
   values['phi']=a['phi']+alpha*math.atan2(math.sin(b['phi']-a['phi']),math.cos(b['phi']-a['phi']))
   body=env.ego_body(EgoState(**values)).polygon;outside=max(outside,float(body.difference(corridor).area))
   for oid,poly in env.collision_background(now):
    fine_gap=min(fine_gap,float(body.distance(poly)))
    if body.intersection(poly).area>1e-6:hits.append({'time_s':now,'id':oid})
 residual=max((c['independent_dynamics_residual'] for c in controls),default=0.)
 checks={'native_A_star_called':bool(plans),'all_measurements_visible_and_cutoffs_causal':not problems,
  'all_executed_controls_certified':all(c['decision']['certified'] for c in controls),'independent_dynamics_match':residual<=1e-6,
  'protected_sources_unchanged':all(sha(p)==h for p,h in protected.items()),'no_Full_or_EM_runs':True,
  'actual_CAD_ego_dimensions_in_all_executed_states':all(abs(r['length']-rows[0]['length'])<1e-12 and abs(r['width']-rows[0]['width'])<1e-12 for r in rows)}
 report={'workflow_passed':all(checks.values()),'checks':checks,'problems':problems,'maximum_dynamics_residual':residual,
  'interpolated_OBB_audit_step_s':.0025,'interpolated_body_substep_collision_count':len(hits),
  'substep_first_collision':hits[0] if hits else None,'maximum_substep_outside_area_m2':outside,
  'minimum_substep_all_gap_m':fine_gap,'scope':'Finite sampled/interpolated OBB checks, not continuous-time proof'}
 save(out/'audit.json',report);return report

def main(args):
 out=args.output.resolve();base=out;n=2
 while out.exists():out=base.with_name(base.name+f'_{n:02d}');n+=1
 out.mkdir(parents=True);print('OUTPUT='+str(out),flush=True)
 protected={str(p):sha(p) for d in [FULL,EM] for p in d.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
 protected.update(read(FULL/'protected_inputs.json'))
 for record in FINDER.records.values():protected[record['source']]=sha(record['source'])
 save(out/'protected_inputs.json',protected)
 for name in SHARED:shutil.copy2(FULL/name,out/name)
 scene,state,task,vehicle=context(out);env=Environment(out);settings=scene.settings
 hidden=HiddenFRSConfig();planning=PlanningConfig()
 config={'method':'FRS','reference_speed_mps':settings.reference_speed_mps,'planning_period_s':.1,'sensing_period_s':.04,
  'control_step_s':.01,'maximum_duration_s':20.,'vehicle':vehicle,'frs_settings':asdict(settings),
  'hidden_reachability':asdict(hidden),'planning':asdict(planning),'sensor':read(out/'manifest.json')['sensor'],
  'offline_simulation':True,'compute_delay_applied':False,'native_core_modified':False,
  'case_adapter_changes':'CAD polygon and static route chart; nominal edge pose body dimensions bound to actual CAD ego body; no search/prediction/safety math changes',
  'uncertified_action_policy':'Stop before executing EMERGENCY_UNCERTIFIED; never force an unverified brake',
  'route_chart_id_9001_is_physical_lanelet':False,'background_continuation':read(out/'manifest.json')['background_straight_continuation']}
 save(out/'config.json',config);save(out/'static_context.json',scene.as_static_dict())
 save(out/'common_input_equivalence.json',{'same_frozen_files_as_Full':{n:sha(out/n)==sha(FULL/n) for n in SHARED},
  'same_initial_state':asdict(state)==task['initial_state'],'same_physical_vehicle':True,'same_sensor':True,
  'same_reference_speed_mps':settings.reference_speed_mps,'new_Full_runs':0,'new_EM_runs':0})
 save(out/'status.json',{'status':'RUNNING','method':'FRS'})
 rows=[];controls=[];plans=[];events=[];visibility=[];measurements=[];errors=[];termination='TIME_LIMIT';last_recovery=False;rejected=None
 started=time.perf_counter();memory=ObservationMemory(4.);uid='SUES251552_FINAL_RECONSTRUCTION_FULL_V1'
 try:
  with bind_case_body(settings),gzip.open(out/'plans.jsonl.gz','wt',encoding='utf-8') as pf,gzip.open(out/'controls.jsonl.gz','wt',encoding='utf-8') as cf:
   # Geometry preflight only, before the one closed-loop trial.
   probe=trajectory.motion_pose(scene.route,state.p_e,0.,state.v,0.)
   assert abs(footprint(probe,settings.vehicle).area-state.length*state.width)<1e-8
   controller=FRSController(scene,hidden_config=hidden,planning_config=planning)
   for step in range(round(globals().get("RUN_DURATION_S",20.)/.01)+1):
    now=step*.01;row,reason=evaluate(env,state,step,task,scene.corridor,scene.interaction_region,last_recovery);rows.append(row)
    if reason:termination=reason;break
    if step==round(globals().get("RUN_DURATION_S",20.)/.01):break
    ds=()
    if step%4==0:
     diagnostics={};free={}
     ds,_=sensed_detections(env.ego_body(state),env.background(now),env.cfg,uid,step//4,now,'5002',
      namespace_prefix='SUES251552_',diagnostics=diagnostics,free_space_output=free)
     memory.update(ds,free_space=free['observation']);measurements.extend(asdict(d) for d in ds)
     for oid,d in diagnostics.items():visibility.append(dict(time_s=now,id=oid,measurement_received=any(m.original_id==oid for m in ds),
      **{k:d[k] for k in ['occlusion_class','visible_samples','center_los_blocked','center_in_range']}))
    packet=memory.packet(scene_uid=uid,ego=state,source_time_s=now,sim_time_s=now,source_left_frame=step//4,measurements=ds)
    begin=time.perf_counter();previous_count=len(controller.plans);decision=controller.command(packet);wall=time.perf_counter()-begin
    for p in controller.plans[previous_count:]:
     plans.append(p);line(pf,p);events.append({'time_s':now,'ok':p['normal_plan_accepted'],'mode':p['mode'],'failure':p['failure'],'wall_s':p['wall_s']})
     if not p['normal_plan_accepted']:errors.append({'time_s':now,'error':p['failure'],'mode':p['mode']})
     csvwrite(out/'states.csv',rows);csvwrite(out/'planning_events.csv',events)
     save(out/'progress.json',{'status':'RUNNING','time_s':now,'speed_mps':state.v,'last_mode':p['mode'],'wall_elapsed_s':time.perf_counter()-started})
     print(f"FRS t={now:.2f} v={state.v:.3f} mode={p['mode']} failure={p['failure']} wall={p['wall_s']:.3f}",flush=True)
    if wall>60.:termination='REQUEST_WALL_BUDGET';rejected=asdict(decision);break
    if not decision.certified:termination='FRS_NO_CERTIFIED_ACTION';rejected=asdict(decision);break
    moved=propagate(state,decision.control,.01,vehicle,scene.route)
    numeric=rollout_bicycle(state,[[moved.a,moved.steering]],.01,.01,vehicle)['states'][-1]
    residual=float(np.max(abs(np.asarray(numeric)-[moved.x,moved.y,moved.v,moved.phi,moved.steering,moved.slip_angle,moved.a])))
    assert residual<=1e-6
    recovery=decision.mode=='CERTIFIED_BRAKE'
    c={'time_s':now,'before':asdict(state),'after':asdict(moved),'command':asdict(decision.control),'decision':asdict(decision),
     'recovery_active':recovery,'independent_dynamics_residual':residual}
    controls.append(c);line(cf,c);state=moved;last_recovery=recovery
  report=audit(out,env,rows,controls,plans,measurements,visibility,protected)
  summary={'method':'FRS','task_completed':rows[-1]['task_completed'],'termination_reason':termination,'end_time_s':rows[-1]['time_s'],
   'end_collision_relative_s':rows[-1]['collision_time_s'],'final_speed_mps':rows[-1]['v'],'final_goal_distance_m':rows[-1]['goal_distance_m'],
   'minimum_vru_gap_m':min(r['vru_gap_m'] for r in rows),'minimum_white_car_gap_m':min(r['white_car_gap_m'] for r in rows),
   'minimum_all_gap_m':min(r['minimum_gap_m'] for r in rows),'maximum_outside_area_m2':max(r['outside_area_m2'] for r in rows),
   'collision_steps':sum(bool(r['collision_ids']) for r in rows),'planning_attempts':len(events),'successful_plans':sum(e['ok'] for e in events),
   'failed_plans':sum(not e['ok'] for e in events),'planning_mode_counts':dict(Counter(e['mode'] for e in events)),
   'recovery_duration_s':.01*sum(c['recovery_active'] for c in controls),'executed_control_steps':len(controls),
   'uncertified_actions_executed':0,'rejected_decision':rejected,'maximum_abs_acceleration_mps2':max(abs(r['a']) for r in rows),
   'maximum_abs_jerk_mps3':max((abs(a['a']-b['a'])/.01 for a,b in zip(rows,rows[1:])),default=0),
   'maximum_abs_yaw_rate_rad_s':max(abs(r['omega']) for r in rows),'maximum_lateral_acceleration_mps2':max(abs(r['v']*r['omega']) for r in rows),
   'first_vru_measured_s':next((r['time_s'] for r in visibility if r['id']=='5002' and r['measurement_received']),None),
   'hocbf_actual_calls':0,'offline_simulation':True,'compute_delay_applied':False,'reference_speed_mps':settings.reference_speed_mps,
   'replanning_period_s':.1,'wall_elapsed_s':time.perf_counter()-started,
   'request_wall_s':{'mean':float(np.mean([e['wall_s'] for e in events])),'maximum':max(e['wall_s'] for e in events)},
   'workflow_audit_passed':report['workflow_passed'],'new_Full_runs':0,'new_EM_runs':0,'new_FRS_runs':1}
  for name,data in [('states',rows),('visibility',visibility),('measurements',measurements),('planning_events',events)]:csvwrite(out/(name+'.csv'),data)
  save(out/'summary.json',summary);save(out/'planning_errors.json',errors);save(out/'loaded_snapshot_modules.json',FINDER.records)
  save(out/'status.json',{'status':'COMPLETE','method':'FRS','termination_reason':termination,'workflow_audit_passed':report['workflow_passed']})
  save(out/'progress.json',{'status':'COMPLETE','time_s':rows[-1]['time_s'],'termination_reason':termination})
  snapshot=out/'case_source_snapshot';snapshot.mkdir()
  shutil.copy2(HERE/'run_frs.py',snapshot/'run_frs.py');save(out/'case_source_sha256.json',{str(HERE/'run_frs.py'):sha(HERE/'run_frs.py')})
  print('FRS_FINISHED '+json.dumps(summary,ensure_ascii=False),flush=True)
 except Exception as exc:
  save(out/'failure.json',{'type':type(exc).__name__,'error':str(exc)});save(out/'status.json',{'status':'INFRASTRUCTURE_FAILURE','error':str(exc)});raise

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'outputs/sues251552_frs_pilot_20261130_01');main(parser.parse_args())
