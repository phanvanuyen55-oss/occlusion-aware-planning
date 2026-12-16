"""Opt-in clearance of the designated VRU using a checked causal ego plan.

This module receives the same lawful CV predictions as the tracker. It never
reads scene truth or original trajectories. Clearance only releases tracking;
it does not issue acceleration or bypass hard-stop, HOCBF or execution checks.
"""
from __future__ import annotations
import math
import numpy as np
import shapely
from planning_control.jh_legacy_geometry import rectangle_vertices

MODE='CHECKED_PLAN_CV_CLEARANCE_ABSOLUTE_TIME_V1'
DEFAULT=dict(enabled=True,mode=MODE,sample_step_s=.1,minimum_plan_horizon_s=2.5,
    minimum_current_distance_m=10.,minimum_predicted_center_distance_m=6.,
    minimum_predicted_outline_gap_m=3.,maximum_tracking_position_error_m=.5,
    maximum_tracking_speed_error_mps=.5,maximum_tracking_heading_error_rad=math.radians(5.),
    maximum_target_age_s=.5)


def resolve(value,request):
    if value is None or value.get('enabled') is False:return None
    if set(value)!=set(DEFAULT) or value['enabled'] is not True or value['mode']!=MODE:
        raise ValueError('Unsupported explicit clearance-release options')
    for key in set(DEFAULT)-{'enabled','mode'}:
        x=value[key]
        if isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) or x<=0:
            raise ValueError('explicit_clearance_release.'+key+': positive finite number required')
    if any(not request.get(k,{}).get('enabled') for k in ('kinematic_consistency','candidate_validation','execution_validation')):
        raise ValueError('Clearance release requires checked bicycle candidates and final execution checks')
    if value['sample_step_s']>.1 or value['minimum_plan_horizon_s']<request['execution_validation']['horizon_s']:
        raise ValueError('Insufficient clearance sampling/coverage')
    if not request.get('strategy',{}).get('legacy_explicit_target_original_id'):
        raise ValueError('Preserve the designated single-VRU interface')
    return dict(value)


def evaluate(packet,plan,elapsed,predictions,assessments,options,*,information_anchor_s):
    now=float(packet.source_time_s);ego=packet.ego
    record=dict(mode=MODE,eligible=False,reason='UNCHECKED',absolute_time_s=now,
        information_anchor_s=float(information_anchor_s),plan_index=plan.get('plan_index'),
        plan_anchor_s=plan.get('source_time_s'),predicted_minimum_outline_gap_m=None,
        predicted_minimum_center_distance_m=None)
    def blocked(reason):
        record['reason']=reason
        return record
    if not assessments:return blocked('NO_DESIGNATED_LAWFUL_VRU')
    if any(a['hard_stop_required'] or a['predicted_conflict'] for a in assessments):
        return blocked('ORIGINAL_HARD_STOP_OR_CV_CONFLICT')
    if any(a['min_predicted_distance']<options['minimum_predicted_center_distance_m'] for a in assessments):
        return blocked('ORIGINAL_CV_CLEARANCE_INSUFFICIENT')
    if not plan.get('solver_success') or plan.get('candidate_validation_failure'):
        return blocked('NO_SUCCESSFUL_CHECKED_PLAN')
    selected=plan.get('selected_candidate_id')
    candidates=plan.get('candidates',[])
    if selected is None or not 0<=selected<len(candidates):return blocked('NO_SELECTED_CANDIDATE')
    candidate=candidates[selected]
    if candidate.get('online_validity',{}).get('validity')!='VALID':return blocked('CANDIDATE_NOT_VALIDATED')
    trajectory=candidate.get('bicycle_trajectory')
    if trajectory is None:return blocked('NO_BODY_YAW_BICYCLE_TRAJECTORY')
    times=np.asarray(trajectory['relative_times_s'],float);states=np.asarray(trajectory['states'],float)
    if states.shape!=(len(times),7) or not np.isfinite(states).all() or np.any(np.diff(times)<=0):
        return blocked('MALFORMED_PLANNED_TRAJECTORY')
    age=now-float(plan['source_time_s'])
    if abs(age-elapsed)>1e-7 or age< -1e-7:return blocked('PLAN_CLOCK_MISMATCH')
    if float(plan['source_time_s'])>information_anchor_s+1e-7:return blocked('PLAN_AFTER_INFORMATION_ANCHOR')
    remaining=float(times[-1]-age)
    record['evaluated_prediction_horizon_s']=remaining
    if remaining<options['minimum_plan_horizon_s']-1e-7:return blocked('INSUFFICIENT_PLAN_HORIZON')
    designated={str(a['original_id']) for a in assessments}
    targets=[p for p in predictions if str(p['original_id']) in designated]
    if len(targets)!=len(designated):return blocked('MISSING_LAWFUL_TARGET_PREDICTION')
    if any(not math.isfinite(p[k]) for p in targets for k in ('x','y','vx','vy','body_yaw','length','width','last_measurement_time_s')):
        return blocked('NONFINITE_TARGET_PREDICTION')
    if any(p['length']<=0 or p['width']<=0 for p in targets):return blocked('INVALID_TARGET_DIMENSIONS')
    if any(p['last_measurement_time_s']>information_anchor_s+1e-7 for p in targets):
        return blocked('TARGET_MEASUREMENT_AFTER_INFORMATION_ANCHOR')
    if any(now-p['last_measurement_time_s']>options['maximum_target_age_s']+1e-7 for p in targets):
        return blocked('TARGET_PREDICTION_TOO_OLD')
    yaw=np.unwrap(states[:,3])
    origin=np.array([np.interp(age,times,states[:,j]) for j in (0,1)])
    plan_speed=float(np.interp(age,times,states[:,2]));plan_yaw=float(np.interp(age,times,yaw))
    position_error=float(np.linalg.norm(np.array([ego.x,ego.y])-origin))
    speed_error=abs(ego.v-plan_speed)
    heading_error=math.atan2(math.sin(ego.phi-plan_yaw),math.cos(ego.phi-plan_yaw))
    record.update(tracking_position_error_m=position_error,tracking_speed_error_mps=speed_error,
        tracking_body_yaw_error_rad=heading_error)
    if (position_error>options['maximum_tracking_position_error_m'] or speed_error>options['maximum_tracking_speed_error_mps']
            or abs(heading_error)>options['maximum_tracking_heading_error_rad']):
        return blocked('TRACKING_ERROR_EXCEEDS_RELEASE_DOMAIN')
    offsets=np.r_[np.arange(0.,remaining-1e-8,options['sample_step_s']),remaining]
    queries=age+offsets
    path=np.column_stack([np.interp(queries,times,states[:,j]) for j in (0,1)])-origin
    c,s=math.cos(heading_error),math.sin(heading_error)
    path=path@np.array([[c,s],[-s,c]])+np.array([ego.x,ego.y])
    headings=np.interp(queries,times,yaw)+heading_error
    bodies=shapely.polygons(rectangle_vertices(path[:,0],path[:,1],headings,ego.length,ego.width))
    uncertainty=position_error+speed_error*remaining+ego.length*abs(math.sin(heading_error/2.))
    required=options['minimum_predicted_outline_gap_m']+uncertainty
    gaps=[];center_gaps=[];current_distances=[]
    for target in targets:
        tx=target['x']+target['vx']*offsets;ty=target['y']+target['vy']*offsets
        other=shapely.polygons(rectangle_vertices(tx,ty,target['body_yaw'],target['length'],target['width']))
        gaps.append(float(np.min(shapely.distance(bodies,other))))
        center_gaps.append(float(np.min(np.hypot(path[:,0]-tx,path[:,1]-ty))))
        current_distances.append(math.hypot(ego.x-target['x'],ego.y-target['y']))
    record.update(predicted_minimum_outline_gap_m=min(gaps),predicted_minimum_center_distance_m=min(center_gaps),
        current_minimum_center_distance_m=min(current_distances),required_outline_gap_m=required,
        tracking_uncertainty_margin_m=uncertainty,target_last_measurement_times_s=[p['last_measurement_time_s'] for p in targets],
        evaluated_absolute_time_range_s=[now,now+remaining],sample_count=len(offsets),
        ego_prediction='Checked selected bicycle plan reanchored to current actual pose; no future ego truth',
        target_prediction='LAST_LAWFUL_MEASUREMENT_CV',finite_sampled_prediction_only=True)
    if min(current_distances)<options['minimum_current_distance_m']:return blocked('CURRENT_DISTANCE_INSUFFICIENT')
    if min(center_gaps)<options['minimum_predicted_center_distance_m']:return blocked('PLANNED_CENTER_CLEARANCE_INSUFFICIENT')
    if min(gaps)<required:return blocked('PLANNED_OUTLINE_CLEARANCE_INSUFFICIENT')
    record.update(eligible=True,reason='CHECKED_PLAN_AND_LAWFUL_CV_CLEAR_WITH_MARGIN')
    return record
