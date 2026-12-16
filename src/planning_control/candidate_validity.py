"""Opt-in, finite-horizon validation AFTER the unchanged joint NLP.

Only lawful prediction records enter this module. No scene/CSV reader, risk
formula, optimizer cost, execution controller or safety filter is defined here.
Body footprints retain the legacy candidate's motion-heading proxy. Sampling
at the executor's maximum 10ms spacing is NOT continuous collision detection.
"""
from __future__ import annotations
from dataclasses import replace
import math
import time

import numpy as np
import shapely

from planning_control.jh_legacy_geometry import rectangle_vertices
from planning_control.prediction_occupancy import immutable_array, legacy_cv_grid


SCHEMA = dict(enabled=bool, sampling_step_s=float, require_valid_backup=bool,
              position_tolerance_m=float, heading_tolerance_rad=float,
              speed_tolerance_mps=float, control_tolerance=float,
              road_area_tolerance_m2=float, overlap_area_tolerance_m2=float)

REQUIRE_VALID_BACKUP_V1 = 'REQUIRE_VALID_BACKUP_V1'
ANY_VALID_CANDIDATE_V1 = 'ANY_VALID_CANDIDATE_V1'


def validation_schema(value):
    """Old case shape remains exact; an explicitly named mode is optional."""
    return dict(SCHEMA, selection_mode=str) if 'selection_mode' in value else dict(SCHEMA)


def resolve_validation(value, case):
    if value is None:
        return None  # Frozen schema1 cases preserve their exact old request.
    if not 0 < value['sampling_step_s'] <= case['time']['control_max_step_s'] + 1e-12:
        raise ValueError('candidate_validation sampling must be no coarser than execution checks')
    mode=value.get('selection_mode',REQUIRE_VALID_BACKUP_V1)
    if mode not in (REQUIRE_VALID_BACKUP_V1,ANY_VALID_CANDIDATE_V1):
        raise ValueError('Unsupported candidate selection mode: '+str(mode))
    if value['require_valid_backup'] != (mode==REQUIRE_VALID_BACKUP_V1):
        raise ValueError('require_valid_backup must agree with the explicit selection mode')
    for k in ('position_tolerance_m','heading_tolerance_rad','speed_tolerance_mps','control_tolerance'):
        if value[k] != case['equivalence']['tolerances'][{
                'position_tolerance_m':'position','heading_tolerance_rad':'heading',
                'speed_tolerance_mps':'speed','control_tolerance':'control'}[k]]:
            raise ValueError('Candidate tolerance must use the frozen existing numerical tolerance: '+k)
    if value['road_area_tolerance_m2'] != case['task']['corridor_tolerance_m2']:
        raise ValueError('Candidate road tolerance must match the frozen corridor tolerance')
    if value['overlap_area_tolerance_m2'] != case['evaluation']['collision_area_tolerance_m2']:
        raise ValueError('Candidate overlap tolerance must match the frozen OBB evaluation')
    return dict(value)


def identity(p):
    if isinstance(p, dict): return str(p['namespace']),str(p['original_id'])
    return p.namespace,p.original_id


class CandidateCheckContext:
    """One shared read-only refined occupancy view per planning cycle.

    All original package knots are reused; only intermediate 10ms CV geometry
    is added, once for both candidates. A missing package actor is completed
    using the SAME existing CV kernel on its lawful track (never scene truth).
    Invalid/missing track metadata makes BOTH checks INCOMPLETE.
    """
    def __init__(self, package, expected_predictions, step_s):
        begin=time.perf_counter();self.package=package;self.issues=[]
        n=package.step_count;dt=package.grid_dt_s
        subdivisions=int(math.ceil(dt/step_s-1e-10))
        self.times=immutable_array(np.arange(n*subdivisions+1)*(dt/subdivisions))
        self.actual_step_s=dt/subdivisions
        self.actor_keys=[identity(a) for a in package.actors]
        if len(set(self.actor_keys))!=len(self.actor_keys):self.issues.append('DUPLICATE_PACKAGE_IDENTITY')
        expected={identity(p):p for p in expected_predictions}
        if len(expected)!=len(expected_predictions):self.issues.append('DUPLICATE_LAWFUL_IDENTITY')
        unexpected=set(self.actor_keys)-set(expected)
        if unexpected:self.issues.append('PACKAGE_CONTAINS_NONCURRENT_LAWFUL_IDENTITY')
        self.supplemented_ids=[];corners=[];original_indices=[]
        q=np.arange(len(self.times));lo=np.minimum(q//subdivisions,n)
        hi=np.minimum(lo+1,n);alpha=(q%subdivisions)/subdivisions
        for i,a in enumerate(package.actors):
            if not a.geometry_valid:
                self.issues.append('INVALID_OCCUPANCY:'+a.original_id+':'+','.join(a.invalid_data_reasons))
            corners.append(package.obb_corners_xy[i,lo]*(1-alpha[:,None,None])+package.obb_corners_xy[i,hi]*alpha[:,None,None])
            original_indices.append(i)
        for key,p in expected.items():
            if key in self.actor_keys:continue
            self.actor_keys.append(key);self.supplemented_ids.append(key[1]);original_indices.append(None)
            values=[p.get(k) for k in ('x','y','vx','vy','body_yaw','length','width','last_measurement_time_s')]
            if (any(v is None or not math.isfinite(v) for v in values) or p['length']<=0 or p['width']<=0
                    or p['last_measurement_time_s']>package.source_time_s+1e-7):
                self.issues.append('INVALID_MISSING_LAWFUL_OCCUPANCY:'+key[1])
                corners.append(np.full((len(self.times),4,2),np.nan));continue
            # Same kernel/time arithmetic; subgrid is only CV linear translation.
            _,_,x,y=legacy_cv_grid([p],n,dt,1)
            x=np.r_[p['x'],x[0]];y=np.r_[p['y'],y[0]]
            coarse=rectangle_vertices(x,y,p['body_yaw'],p['length'],p['width'])
            corners.append(coarse[lo]*(1-alpha[:,None,None])+coarse[hi]*alpha[:,None,None])
        self.corners=immutable_array(np.asarray(corners).reshape((-1,len(self.times),4,2)))
        valid=np.isfinite(self.corners).all(axis=(1,2,3))
        shapes=np.empty((len(self.times),len(self.actor_keys)),dtype=object);shapes[:]=None
        for j,valid_actor in enumerate(valid):
            if not valid_actor:continue
            # Avoid recomputing package knot polygons. Intermediate R is held
            # just as the upstream lawful CV proxy heading is held.
            mid=q%subdivisions!=0
            shapes[mid,j]=shapely.polygons(self.corners[j,mid])
            for k in np.flatnonzero(~mid):
                i=original_indices[j]
                shapes[k,j]=(package.shapes_by_step[k//subdivisions][i] if i is not None
                             else shapely.Polygon(self.corners[j,k]))
        self.shapes=shapes;self.shapes.setflags(write=False)
        self.valid_actor_indices=np.flatnonzero(valid)
        self.build_s=time.perf_counter()-begin
        self.coverage=dict(package_uid=package.uid,lawful_actor_count=len(expected),
            checked_actor_count=len(self.actor_keys),nlp_actor_count=package.nlp_actor_count,
            actor_identities=[list(k) for k in self.actor_keys],
            nlp_slots=[dict(slot=s.slot_index,original_id=s.original_id,mask=s.mask) for s in package.slots],
            supplemented_from_lawful_cv_ids=self.supplemented_ids,issues=list(self.issues),
            stale_history_not_predicted=[dict(namespace=t.namespace,original_id=t.original_id,reason=t.reason)
                                         for t in package.unpredicted_tracks],
            sampling_step_s=self.actual_step_s,samples=len(self.times),
            interval_policy='linear candidate pose/unwrap heading and lawful CV translation on <=10ms subgrid; no extrapolation, no inflation, no continuous-contact guarantee',
            heading_policy='legacy candidate motion-direction OBB proxy; actual execution bicycle/body-yaw is a separate evaluator',
            uncertainty_inflation_m=0.)


def check_candidate(candidate, initial, context, corridor, vehicle, planner, policy, physical_mapper, *, numerical_residuals=False,speed_constraints=None):
    """Same checker for both candidates; never changes controls or states."""
    begin=time.perf_counter();failures=[];incomplete=list(context.issues)
    times=context.times;dt=context.package.grid_dt_s;n=context.package.step_count
    states=np.asarray(candidate.get('states',[]),float);controls=np.asarray(candidate.get('controls',[]),float)
    result=dict(branch=candidate['branch'],candidate_id=candidate['candidate_id'],
        package_uid=context.package.uid,validity='INCOMPLETE',check_complete=False,
        first_failure_relative_time_s=None,first_failure_source_time_s=None,
        first_failure_object_id=None,minimum_predicted_outline_gap_m=None,
        overlap_records=[],road_violations=[],motion_violations=[],
        dimensions=dict(length_m=initial.length,width_m=initial.width),
        occupancy_coverage=context.coverage)
    if states.shape!=(n+1,4) or controls.shape!=(n,2) or not np.isfinite(states).all() or not np.isfinite(controls).all():
        incomplete.append('MALFORMED_OR_NONFINITE_CANDIDATE')
        result.update(reasons=incomplete,timing_s=dict(road=0.,dynamic=0.,motion=0.,total=time.perf_counter()-begin));return result
    tol=policy['control_tolerance'];t0=time.perf_counter()
    def motion_failure(reason,t,**detail):
        event=dict(reason=reason,relative_time_s=float(t),**detail)
        result['motion_violations'].append(event);failures.append(event)
    def angle(x):return (x+math.pi)%(2*math.pi)-math.pi
    anchor=states[0];psi=initial.phi+initial.slip_angle
    if (np.hypot(anchor[0]-initial.x,anchor[1]-initial.y)>policy['position_tolerance_m'] or
        abs(anchor[2]-initial.v)>policy['speed_tolerance_mps'] or abs(angle(anchor[3]-psi))>policy['heading_tolerance_rad']):
        motion_failure('INITIAL_ACTUAL_STATE_DISCONTINUITY',0.)
    required=replace(initial)
    if speed_constraints is not None:
        speed_constraints.validate_grid(context.package.source_time_s,times)
        result['speed_constraint_uid']=speed_constraints.uid
        result['speed_constraint_tolerance_mps']=speed_constraints.speed_tolerance_mps
    bicycle=candidate.get('bicycle_trajectory')
    bicycle_states=None
    if bicycle is not None:
        from planning_control.jh_bicycle_planner import check_bicycle_motion
        bicycle_states,motion_issues,detail=check_bicycle_motion(bicycle,initial,vehicle,planner,policy,speed_constraints=speed_constraints)
        result['bicycle_motion_diagnostics']=detail
        if bicycle_states is None:incomplete.append(detail['reason'])
        for event in motion_issues:result['motion_violations'].append(event);failures.append(event)
    for k,(a,w) in enumerate([] if bicycle is not None else controls):
        q,r=states[k],states[k+1]
        if speed_constraints is None:
            if not -policy['speed_tolerance_mps']<=r[2]<=min(planner['v_limit'],vehicle['maximum_speed_mps'])+policy['speed_tolerance_mps']:
                motion_failure('SPEED_BOUND', (k+1)*dt,value=float(r[2]))
        else:
            upper=speed_constraints.upper_at_relative((k+1)*dt);stol=speed_constraints.speed_tolerance_mps
            if not -stol<=r[2]<=speed_constraints.physical_speed_limit_mps+stol:
                motion_failure('PHYSICAL_SPEED_BOUND',(k+1)*dt,value=float(r[2]))
            if r[2]>upper+stol:motion_failure('POLICY_SPEED_BOUND',(k+1)*dt,value=float(r[2]),effective_upper_mps=upper)
        if not max(planner['a_min'],vehicle['minimum_acceleration_mps2'])-tol<=a<=min(planner['a_max'],vehicle['maximum_acceleration_mps2'])+tol:
            motion_failure('ACCELERATION_BOUND',k*dt,value=float(a))
        if abs(w)>min(planner['omega_max'],vehicle['maximum_yaw_rate_rad_s'])+tol:
            motion_failure('MOTION_RATE_BOUND',k*dt,value=float(w))
        v=float(np.clip(q[2]+a*dt,0.,planner['v_limit']));h=q[3]+w*dt
        expected=np.array([q[0]+v*math.cos(h)*dt,q[1]+v*math.sin(h)*dt,v,h])
        if (np.hypot(*(expected[:2]-r[:2]))>policy['position_tolerance_m'] or abs(expected[2]-r[2])>policy['speed_tolerance_mps'] or
                abs(angle(expected[3]-r[3]))>policy['heading_tolerance_rad']):
            motion_failure('ORIGINAL_ROLLOUT_INCONSISTENCY',(k+1)*dt)
        # Feasibility only: inverse existing bicycle motion-rate mapping using
        # effective dv/dt after the unchanged NLP's speed clipping. No new jerk
        # limit; existing strategy jerk processing is logged AFTER selection.
        try:
            actual,detail=physical_mapper(required,float((r[2]-q[2])/dt),float(w),dt,vehicle,float(r[2]))
            if numerical_residuals:
                change=float(actual.acceleration-(r[2]-q[2])/dt)
                if abs(change)>tol:
                    motion_failure('ACCELERATION_EXECUTION_RESIDUAL',(k+1)*dt,raw=float((r[2]-q[2])/dt),
                        corrected=float(actual.acceleration),residual=change,tolerance=tol)
                if abs(detail['motion_rate_mapping_error_radps'])>tol:
                    beta_req=required.slip_angle
                    lr=vehicle['wheelbase_m']*vehicle['rear_axle_to_center_fraction']
                    for _ in range(30):
                        f=beta_req-required.slip_angle+dt*r[2]/lr*math.sin(beta_req)-w*dt
                        beta_req-=f/(1+dt*r[2]/lr*math.cos(beta_req))
                    delta_req=math.atan(math.tan(beta_req)/vehicle['rear_axle_to_center_fraction'])
                    if abs(delta_req)>vehicle['maximum_steering_rad']+tol:
                        motion_failure('STEERING_ANGLE_BOUND',(k+1)*dt,value=delta_req,limit=vehicle['maximum_steering_rad'])
                    elif abs(delta_req-required.steering)>vehicle['maximum_steering_rate_rad_s']*dt+tol:
                        motion_failure('STEERING_RATE_BOUND',(k+1)*dt,value=(delta_req-required.steering)/dt,limit=vehicle['maximum_steering_rate_rad_s'])
                    else:motion_failure('MOTION_RATE_EXECUTION_RESIDUAL',(k+1)*dt,residual=detail['motion_rate_mapping_error_radps'],tolerance=tol)
            elif abs(detail['motion_rate_mapping_error_radps'])>tol or detail['acceleration_limited']:
                motion_failure('BICYCLE_STEERING_OR_RATE_NOT_REALIZABLE',(k+1)*dt,
                               motion_rate_error_radps=detail['motion_rate_mapping_error_radps'])
            beta=math.atan(vehicle['rear_axle_to_center_fraction']*math.tan(actual.steering))
            required=replace(required,x=r[0],y=r[1],v=r[2],phi=r[3]-beta,steering=actual.steering,slip_angle=beta,a=actual.acceleration)
        except ValueError as exc:
            motion_failure('BICYCLE_MAPPING_INFEASIBLE',(k+1)*dt,error=str(exc))
    motion_s=time.perf_counter()-t0
    coarse=context.package.relative_times_s
    refined=np.column_stack([np.interp(times,coarse,states[:,j] if j!=3 else np.unwrap(states[:,j])) for j in range(4)])
    if bicycle_states is not None:
        bt=np.asarray(bicycle['relative_times_s'])
        refined=np.column_stack([np.interp(times,bt,bicycle_states[:,j]) for j in [0,1,2,3]])
        result['ego_footprint_heading']='EXECUTOR_MODEL_BODY_YAW'
    # Centre already is geometry centre; no rear-axle shift is applied here.
    footprints=shapely.polygons(rectangle_vertices(refined[:,0],refined[:,1],refined[:,3],initial.length,initial.width))
    t0=time.perf_counter();outside=shapely.area(shapely.difference(footprints,corridor))
    bad=np.flatnonzero(outside>policy['road_area_tolerance_m2'])
    result['corridor_max_outside_area_m2']=float(np.max(outside))
    for k in bad:
        event=dict(reason='WHOLE_OBB_OUTSIDE_ASSUMED_CORRIDOR',relative_time_s=float(times[k]),outside_area_m2=float(outside[k]))
        result['road_violations'].append(event);failures.append(event)
    road_s=time.perf_counter()-t0
    t0=time.perf_counter();ids=context.valid_actor_indices
    if len(ids):
        others=context.shapes[:,ids]
        distance=shapely.distance(footprints[:,None],others)
        result['minimum_predicted_outline_gap_m']=float(np.min(distance))
        # AABB/distance broad phase only eliminates separated polygons. Every
        # actor, including objects OUTSIDE the eight NLP slots, is covered.
        rows,cols=np.nonzero(distance<=0.)
        area=shapely.area(shapely.intersection(footprints[rows],others[rows,cols]))
        for j in np.flatnonzero(area>policy['overlap_area_tolerance_m2']):
            k,ai=int(rows[j]),int(ids[cols[j]])
            event=dict(reason='SAME_TIME_PREDICTED_TEMPLATE_OBB_OVERLAP',relative_time_s=float(times[k]),
                original_id=context.actor_keys[ai][1],namespace=context.actor_keys[ai][0],overlap_area_m2=float(area[j]))
            result['overlap_records'].append(event);failures.append(event)
    dynamic_s=time.perf_counter()-t0
    first=min(failures,key=lambda f:f['relative_time_s']) if failures else None
    result.update(validity='INCOMPLETE' if incomplete else 'INVALID' if failures else 'VALID',
        check_complete=not incomplete,reasons=list(dict.fromkeys(incomplete+[f['reason'] for f in failures])),
        first_failure_relative_time_s=None if first is None else first['relative_time_s'],
        first_failure_source_time_s=None if first is None else context.package.source_time_s+first['relative_time_s'],
        first_failure_object_id=None if first is None else first.get('original_id'),
        first_failure_reason=None if first is None else first['reason'],
        timing_s=dict(motion=motion_s,road=road_s,dynamic=dynamic_s,total=time.perf_counter()-begin))
    return result


def select_checked_candidates(candidates, checks, *, solver_success, common_prefix_steps, policy,normal_only=False):
    """Two opt-in finite-horizon selection rules, without a safety guarantee.

    Source architecture only gives equal controls over N_s steps. No terminal
    invariant-set or indefinite safe-stop guarantee exists. We check that same
    prefix remains diagnostic in ANY_VALID_CANDIDATE_V1: an invalid companion
    cannot veto a fully checked valid candidate. The solver-success prerequisite
    and each candidate's own actual-state connection checks remain unchanged.
    """
    begin=time.perf_counter()
    if normal_only:
        if len(candidates)!=1 or len(checks)!=1:raise ValueError('Reactive requires exactly one normal candidate')
        valid=checks[0]['check_complete'] and checks[0]['validity']=='VALID'
        selected=0 if solver_success and valid else None
        return dict(selected_candidate_id=selected,
            reason='REACTIVE_VALID_NORMAL' if selected==0 else 'REACTIVE_NORMAL_FAILED_OR_INVALID',
            planning_failure=selected is None,validity=[checks[0]['validity']],prefix_compatible=None,
            common_prefix_control_max_error=None,compatibility_basis='ONE_NORMAL_BRANCH_NO_HIDDEN_COMPANION',
            require_valid_backup=False,selection_s=time.perf_counter()-begin,selection_mode='REACTIVE_NORMAL_ONLY_V2',
            execution_modifications_revalidated=False,finite_horizon_only=True,continuous_valid_backup_required=False,
            continuous_backup_safety_guarantee=False)
    # Missing/truncated candidate controls are an INCOMPLETE check, not a
    # transport exception (nor an empty-array max that bypasses failure policy).
    a=np.asarray(candidates[0].get('controls',[]),float)
    b=np.asarray(candidates[1].get('controls',[]),float)
    prefix_available=(a.ndim==2 and b.ndim==2 and a.shape[1:]==(2,) and b.shape[1:]==(2,)
                      and len(a)>=common_prefix_steps and len(b)>=common_prefix_steps
                      and np.isfinite(a[:common_prefix_steps]).all() and np.isfinite(b[:common_prefix_steps]).all())
    error=float(np.max(np.abs(a[:common_prefix_steps]-b[:common_prefix_steps]))) if prefix_available else None
    compatible=prefix_available and error<=policy['control_tolerance'] and all(not any(r=='INITIAL_ACTUAL_STATE_DISCONTINUITY' for r in c['reasons']) for c in checks)
    valid=[c['check_complete'] and c['validity']=='VALID' for c in checks]
    mode=policy.get('selection_mode',REQUIRE_VALID_BACKUP_V1)
    if mode not in (REQUIRE_VALID_BACKUP_V1,ANY_VALID_CANDIDATE_V1):raise ValueError('Unsupported candidate selection mode')
    if not solver_success:
        selected=None;reason='ORIGINAL_NLP_FAILURE_USE_ORIGINAL_EMERGENCY';failed=True
    elif mode==ANY_VALID_CANDIDATE_V1:
        if valid[0]:
            selected=0;reason='ANY_VALID_EXPLORATION_PREFERRED' if valid[1] else 'ANY_VALID_EXPLORATION_WITHOUT_VALID_BACKUP';failed=False
        elif valid[1]:
            selected=1;reason='ANY_VALID_BACKUP_ONLY';failed=False
        else:
            selected=None;reason='NO_VALID_COMPLETE_CANDIDATE';failed=True
    elif not compatible:
        selected=None;reason='COMMON_CONTROL_PREFIX_OR_INITIAL_CONNECTION_INVALID';failed=True
    elif valid[0] and valid[1]:
        selected=0;reason='BOTH_VALID_ORIGINAL_EXPLORATION_PREFERENCE';failed=False
    elif not valid[0] and valid[1]:
        selected=1;reason='EXPLORATION_INVALID_OR_INCOMPLETE_VALID_COMPATIBLE_BACKUP';failed=False
    elif valid[0] and not valid[1]:
        selected=None;reason='EXPLORATION_VALID_BUT_REQUIRED_BACKUP_UNAVAILABLE';failed=True
    else:
        selected=None;reason='NO_VALID_COMPLETE_CANDIDATE';failed=True
    result=dict(selected_candidate_id=selected,reason=reason,planning_failure=failed,
        validity=[c['validity'] for c in checks],prefix_compatible=compatible,common_prefix_control_max_error=error,
        compatibility_basis='original N_s equal-control prefix + actual-state connection only; no terminal-safe-set implementation',
        require_valid_backup=policy['require_valid_backup'],selection_s=time.perf_counter()-begin,
        execution_modifications_revalidated=False,finite_horizon_only=True)
    if 'selection_mode' in policy:
        result.update(selection_mode=mode,continuous_valid_backup_required=mode==REQUIRE_VALID_BACKUP_V1,
            continuous_backup_safety_guarantee=False)
    return result
