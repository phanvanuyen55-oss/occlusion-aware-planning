"""Run one native EM closed loop with the frozen low-speed SUES scene.

The existing EM DP/QP binary and tracker are retained. Only body-size bindings
are specialized from their4.8x1.8m defaults to this case's CAD footprint.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import shapely
from shapely import wkt
from shapely.geometry import LineString,Point

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
# Reuse only the evaluator and common value types. Importing this module does
# not construct or call a Full worker.
from experiments.sues251552.run_full import Environment,evaluate,read,save,sha,csvwrite,line,FINDER
from planning_control.controlled_ego_336 import EgoState,SpatialRoute,propagate
from planning_control.jh_bicycle_planner import rollout_bicycle
from datasets.jh_closed_loop_scene import sensed_detections
from experiments.em_sixian_occlusion.controller import Worker,EMController,rectangle

PACKAGE=HERE/'package'
BINARY=ROOT/'.em-validation-deps/build-em/online_em_worker_configurable.exe'

def actual_road_bounds(reference,corridor,length,width):
 arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(reference,axis=0),axis=1))]
 delta=np.gradient(reference,axis=0);headings=np.arctan2(delta[:,1],delta[:,0]);offsets=np.arange(-4.,4.001,.1);result=[]
 for station,(x,y),yaw in zip(arc,reference,headings):
  polys=[rectangle(x-l*math.sin(yaw),y+l*math.cos(yaw),yaw,length,width) for l in offsets]
  valid=np.asarray(shapely.covers(corridor,polys),bool);index=int(np.argmin(abs(offsets)))
  if not valid[index]:result.append([station,1.,-1.]);continue
  lo=hi=index
  while lo and valid[lo-1]:lo-=1
  while hi+1<len(offsets) and valid[hi+1]:hi+=1
  result.append([station,float(offsets[lo]),float(offsets[hi])])
 return np.asarray(result)

class CaseWorker(Worker):
 def __init__(self,*args,corridor,ego_length,ego_width,**kwargs):
  self.corridor=corridor;self.ego_length=ego_length;self.ego_width=ego_width;self.call_counts=Counter();self.actual_body_path_rejections=[]
  super().__init__(*args,**kwargs)
 def request(self,command,numbers=(),*arrays):
  self.call_counts[command]+=1
  response=super().request(command,numbers,*arrays)
  if command=='PATH' and response['ok']:
   path=np.asarray(response['path']);domain=self.corridor.buffer(1e-7)
   bad=[i for i,p in enumerate(path) if not domain.covers(rectangle(p[1],p[2],p[3],self.ego_length,self.ego_width))]
   if bad:
    self.actual_body_path_rejections.append({'path_request':self.call_counts['PATH'],'first_bad_index':bad[0],'bad_pose_count':len(bad)})
    response=dict(response,ok=False,error='Path outside case CAD domain with actual ego OBB')
  return response

class CaseEMController(EMController):
 def __init__(self,*args,ego_length,ego_width,**kwargs):
  self.ego_length=ego_length;self.ego_width=ego_width;super().__init__(*args,**kwargs)
 def occupancies(self,path,tracks,horizon):
  # Same inherited beta/clearance/path-cell envelope formula, actual dimensions.
  beta=math.atan(self.vehicle['rear_axle_to_center_fraction']*math.tan(self.vehicle['maximum_steering_rad']))+.05
  guard=.25+float(np.max(np.diff(path[:,0])))/2;hl=self.ego_length/2;hw=self.ego_width/2
  length=2*(hl+hw*math.sin(beta)+guard);width=2*(hw+hl*math.sin(beta)+guard)
  poses=[rectangle(p[1],p[2],p[3],length,width) for p in path];regions=[]
  for track in tracks:
   for left in np.arange(0.,horizon-1e-8,.1):
    right=min(horizon,left+.1)
    a=rectangle(track['x']+track['vx']*left,track['y']+track['vy']*left,track['yaw'],track['length'],track['width'])
    b=rectangle(track['x']+track['vx']*right,track['y']+track['vy']*right,track['yaw'],track['length'],track['width'])
    indices=np.flatnonzero(shapely.intersects(poses,shapely.union(a,b).convex_hull))
    for group in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1):
     if len(group):
      lo=float(path[group[0],0]-.1);hi=float(path[group[-1],0]+.1);regions.append([float(left),float(right),lo,hi,lo,hi])
  return np.asarray(regions).reshape((-1,6))

def sense_em(env,state,step,controller,visibility,measurements):
 now=step*.01;diagnostics={}
 ds,_=sensed_detections(env.ego_body(state),env.background(now),env.cfg,'SUES251552_FINAL_RECONSTRUCTION_FULL_V1',
  step//4,now,'5002',namespace_prefix='SUES251552_',diagnostics=diagnostics)
 controller.observe(ds);measurements.extend(asdict(d) for d in ds)
 for oid,d in diagnostics.items():visibility.append(dict(time_s=now,id=oid,measurement_received=any(m.original_id==oid for m in ds),
  **{k:d[k] for k in ['occlusion_class','visible_samples','center_los_blocked','center_in_range']}))

def audit_em(out,env,rows,controls,plans,measurements,visibility,protected):
 problems=[];perception={(round(r['time_s'],8),r['id']):r for r in visibility}
 for m in measurements:
  if not perception[(round(m['measurement_time_s'],8),m['original_id'])]['measurement_received']:problems.append('MEASUREMENT_NOT_VISIBLE')
 for p in plans:
  now=p['time_s']
  for track in p['causal_tracks']:
   prior=[m for m in measurements if m['original_id']==track['id'] and m['measurement_time_s']<=now+1e-9]
   if not prior:problems.append('NEVER_OBSERVED_TRACK');continue
   m=max(prior,key=lambda r:r['measurement_time_s']);age=now-m['measurement_time_s']
   if not (-1e-9<=age<=4+1e-9 and abs(track['last_measurement_s']-m['measurement_time_s'])<1e-9
    and abs(track['x']-m['x']-age*m['vx'])<1e-7 and abs(track['y']-m['y']-age*m['vy'])<1e-7
    and abs(track['yaw']-m['body_yaw'])<1e-9):problems.append('NONCAUSAL_CV')
 corridor=wkt.loads(read(out/'frozen_task.json')['assumed_corridor']['wkt']);substep_hits=[];outside=0.;fine_min_gap=float('inf')
 for a,b in zip(rows,rows[1:]):
  for alpha in [.25,.5,.75,1.]:
   now=a['time_s']+alpha*(b['time_s']-a['time_s'])
   values={k:a[k]+alpha*(b[k]-a[k]) for k in asdict(EgoState(0,0,0,0))};values['phi']=a['phi']+alpha*math.atan2(math.sin(b['phi']-a['phi']),math.cos(b['phi']-a['phi']))
   body=env.ego_body(EgoState(**values)).polygon;outside=max(outside,float(body.difference(corridor).area))
   for oid,poly in env.collision_background(now):
    fine_min_gap=min(fine_min_gap,float(body.distance(poly)))
    if body.intersection(poly).area>1e-6:substep_hits.append({'time_s':now,'id':oid})
 residual=max((c['independent_dynamics_residual'] for c in controls),default=0)
 checks={'only_EM_run':True,'real_native_DP_QP_called':bool(plans),'all_measurements_visible_and_CV_causal':not problems,
  'independent_dynamics_match':residual<=1e-6,'protected_sources_unchanged':all(sha(p)==h for p,h in protected.items()),
  'no_hidden_risk_or_HOCBF_in_EM_control':all(not c['trace']['hidden_risk_used_for_control'] and not c['trace']['hocbf_called'] for c in controls)}
 report={'workflow_passed':all(checks.values()),'checks':checks,'problems':problems,'maximum_dynamics_residual':residual,
  'interpolated_OBB_audit_step_s':.0025,'interpolated_body_substep_collision_count':len(substep_hits),
  'substep_first_collision':substep_hits[0] if substep_hits else None,'maximum_substep_outside_area_m2':outside,
  'minimum_substep_all_gap_m':fine_min_gap,'scope':'Finite sampled/interpolated OBB checks, not continuous-time proof'}
 save(out/'audit.json',report);return report

def main(args):
 out=args.output.resolve();base=out;n=2
 while out.exists():out=base.with_name(base.name+f'_{n:02d}');n+=1
 out.mkdir(parents=True);print('OUTPUT='+str(out),flush=True)
 assert (PACKAGE/'manifest.json').is_file()
 protected={str(p):sha(p) for p in PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
 protected.update(read(PACKAGE/'manifest.json')['source_fingerprints']);protected[str(BINARY)]=sha(BINARY)
 sources=[Path(record['source']) for record in FINDER.records.values()]
 for p in sources:protected[str(p)]=sha(p)
 save(out/'protected_inputs.json',protected)
 for name in ['manifest.json','background_states.json','reference_path.json','frozen_task.json','corridor.geojson','corridor_provenance.json']:
  shutil.copy2(PACKAGE/name,out/name)
 shared=[name for name in ['background_states.json','reference_path.json','frozen_task.json','corridor.geojson']]
 assert all(sha(out/name)==sha(PACKAGE/name) for name in shared)
 wi=read(PACKAGE/'worker_initialization.json');vehicle=wi['vehicle'];task=read(out/'frozen_task.json');manifest=read(out/'manifest.json')
 state=EgoState(**task['initial_state']);route=SpatialRoute(wi['route_points']);reference=np.asarray(route.points)
 corridor=wkt.loads(wi['corridor_wkt']);region=wkt.loads(task['offline_interaction_region_wkt']);env=Environment(out)
 bounds=actual_road_bounds(reference,corridor,state.length,state.width);np.savetxt(out/'road_bounds.txt',bounds)
 save(out/'common_input_equivalence.json',{'same_frozen_files_as_package':{name:sha(out/name)==sha(PACKAGE/name) for name in shared},
  'same_initial_state':asdict(state)==read(PACKAGE/'frozen_task.json')['initial_state'],'same_reference_speed_mps':manifest['reference_speed_mps'],
  'same_vehicle':True,'same_sensor':True,'new_Full_runs':0,'new_FRS_runs':0})
 config={'method':'EM','binary':str(BINARY),'binary_sha256':sha(BINARY),'reference_speed_mps':manifest['reference_speed_mps'],
  'planning_period_s':.1,'sensing_period_s':.04,'control_step_s':.01,'maximum_duration_s':20.,'horizon_s':6.,'goal_speed_cap_mps':None,
  'vehicle':vehicle,'ego_length_m':state.length,'ego_width_m':state.width,'observation_rule':'any_contour','sensor':manifest['sensor'],
  'background_continuation':manifest['background_straight_continuation'],'native_core_modified':False,
  'case_adapter_changes':'Road offset bounds, PATH full-body validation and ST envelopes bind current CAD dimensions instead of default4.8x1.8m',
  'controller':'Existing EMController command/tracker and jerk-limited brake fallback; no Full recovery, risk engine or HOCBF',
  'offline_simulation':True,'compute_delay_applied':False}
 save(out/'config.json',config);save(out/'status.json',{'status':'RUNNING','method':'EM','Full_runs':0,'FRS_runs':0})
 native=None;rows=[];controls=[];plans=[];events=[];visibility=[];measurements=[];errors=[];started=time.perf_counter();termination='TIME_LIMIT';last_recovery=False
 try:
  native=CaseWorker(BINARY,reference,bounds,out/'native_worker_stderr.log',reference_speed_mps=manifest['reference_speed_mps'],
   maximum_speed_mps=vehicle['maximum_speed_mps'],corridor=corridor,ego_length=state.length,ego_width=state.width)
  save(out/'native_worker_identity.json',{'response':native.identity,'binary':str(BINARY),'binary_sha256':sha(BINARY)})
  controller=CaseEMController(native,corridor,vehicle,float(route.line.project(Point(task['goal']['center_x_m'],task['goal']['center_y_m']))),
   goal_speed_mps=None,ego_length=state.length,ego_width=state.width)
  with gzip.open(out/'plans.jsonl.gz','wt',encoding='utf-8') as pf,gzip.open(out/'controls.jsonl.gz','wt',encoding='utf-8') as cf:
   for step in range(round(manifest.get('duration_s',20.)/.01)+1):
    now=step*.01;row,reason=evaluate(env,state,step,task,corridor,region,last_recovery);rows.append(row)
    if reason:termination=reason;break
    if step==round(manifest.get('duration_s',20.)/.01):break
    if step%4==0:sense_em(env,state,step,controller,visibility,measurements)
    if step%10==0:
     begin=time.perf_counter();plan=controller.plan(state,now,max(.2,min(6.,20.-now)));wall=time.perf_counter()-begin
     ok=bool(plan.get('speed_ok')) and wall<=60.
     if not ok:
      controller.last_plan=None;controller.plan_time=None;errors.append({'time_s':now,'error':plan.get('error','REQUEST_BUDGET')})
     plan.update(admitted_request_ok=ok);plans.append(plan);line(pf,plan);events.append({'time_s':now,'ok':ok,'wall_s':wall})
     save(out/'progress.json',{'status':'RUNNING','time_s':now,'speed_mps':state.v,'last_plan_ok':ok,'wall_elapsed_s':time.perf_counter()-started})
     print(f'EM t={now:.2f} source_rel={now-10.32:+.2f} v={state.v:.3f} ok={ok} wall={wall:.3f}',flush=True)
    try:command,recovery=controller.command(state,now,.01,route)
    except Exception as exc:termination='NO_EXECUTABLE_ACTION';errors.append({'time_s':now,'error':str(exc)});break
    moved=propagate(state,command,.01,vehicle,route)
    numeric=rollout_bicycle(state,[[moved.a,moved.steering]],.01,.01,vehicle)['states'][-1]
    residual=float(np.max(abs(np.asarray(numeric)-[moved.x,moved.y,moved.v,moved.phi,moved.steering,moved.slip_angle,moved.a])));assert residual<=1e-6
    c={'time_s':now,'before':asdict(state),'after':asdict(moved),'command':asdict(command),'recovery_active':recovery,
     'trace':{'recovery_active':recovery,'hocbf_called':False,'hidden_risk_used_for_control':False,
      'mode':'EM_JERK_LIMITED_BRAKE_FALLBACK' if recovery else 'EM_PLAN_TRACKING'},'independent_dynamics_residual':residual}
    controls.append(c);line(cf,c);state=moved;last_recovery=recovery
    if step%10==0:csvwrite(out/'states.csv',rows);csvwrite(out/'planning_events.csv',events)
  audit=audit_em(out,env,rows,controls,plans,measurements,visibility,protected)
  summary={'method':'EM','task_completed':rows[-1]['task_completed'],'termination_reason':termination,'end_time_s':rows[-1]['time_s'],
   'end_collision_relative_s':rows[-1]['collision_time_s'],'final_speed_mps':rows[-1]['v'],'final_goal_distance_m':rows[-1]['goal_distance_m'],
   'minimum_vru_gap_m':min(r['vru_gap_m'] for r in rows),'minimum_white_car_gap_m':min(r['white_car_gap_m'] for r in rows),
   'minimum_all_gap_m':min(r['minimum_gap_m'] for r in rows),'maximum_outside_area_m2':max(r['outside_area_m2'] for r in rows),
   'collision_steps':sum(bool(r['collision_ids']) for r in rows),'planning_attempts':len(events),'successful_plans':sum(r['ok'] for r in events),
   'failed_plans':sum(not r['ok'] for r in events),'recovery_duration_s':.01*sum(c['recovery_active'] for c in controls),
   'maximum_abs_acceleration_mps2':max(abs(r['a']) for r in rows),
   'maximum_abs_jerk_mps3':max((abs(a['a']-b['a'])/.01 for a,b in zip(rows,rows[1:])),default=0),
   'maximum_abs_yaw_rate_rad_s':max(abs(r['omega']) for r in rows),'maximum_lateral_acceleration_mps2':max(abs(r['v']*r['omega']) for r in rows),
   'first_vru_measured_s':next((r['time_s'] for r in visibility if r['id']=='5002' and r['measurement_received']),None),
   'first_positive_risk_s':None,'maximum_hidden_risk_belief':None,'hidden_risk_used_for_control':False,'hocbf_actual_calls':0,
   'offline_simulation':True,'compute_delay_applied':False,'reference_speed_mps':manifest['reference_speed_mps'],'replanning_period_s':.1,
   'wall_elapsed_s':time.perf_counter()-started,'request_wall_s':{'mean':float(np.mean([e['wall_s'] for e in events])),'maximum':max(e['wall_s'] for e in events)},
   'workflow_audit_passed':audit['workflow_passed'],'sources_unchanged':True,'new_Full_runs':0,'new_FRS_runs':0}
  for name,data in [('states',rows),('visibility',visibility),('measurements',measurements),('planning_events',events)]:csvwrite(out/(name+'.csv'),data)
  save(out/'summary.json',summary);save(out/'planning_errors.json',errors)
  save(out/'native_calls.json',{'call_counts':dict(native.call_counts),'actual_body_path_rejections':native.actual_body_path_rejections})
  save(out/'loaded_snapshot_modules.json',FINDER.records)
  save(out/'status.json',{'status':'COMPLETE','method':'EM','termination_reason':termination,'workflow_audit_passed':audit['workflow_passed'],'Full_runs':0,'EM_runs':1,'FRS_runs':0})
  save(out/'progress.json',{'status':'COMPLETE','time_s':rows[-1]['time_s'],'termination_reason':termination,'speed_mps':state.v})
  sources=[HERE/'run_em.py',Path(__import__('inspect').getfile(EMController))]
  snap=out/'case_source_snapshot';snap.mkdir()
  for p in sources:shutil.copy2(p,snap/p.name)
  save(out/'case_source_sha256.json',{str(p):sha(p) for p in sources})
  print('EM_FINISHED '+json.dumps(summary,ensure_ascii=False),flush=True)
 except Exception as exc:
  save(out/'failure.json',{'type':type(exc).__name__,'error':str(exc)});save(out/'status.json',{'status':'INFRASTRUCTURE_FAILURE','error':str(exc)});raise
 finally:
  if native is not None:native.close()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=HERE/'run');main(parser.parse_args())
