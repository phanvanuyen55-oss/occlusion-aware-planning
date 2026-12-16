"""Opt-in final-action preparation/checking using lawful CV only.

No planner, scene reader or background-truth interface. One existing
policy/failure-reference proposal, optionally filtered by the original HOCBF
bridge, is rolled out for the next planning period.
If it cannot be verified the SIMULATION terminates before applying it; this
does not assert that braking is safe or that no other feasible action exists.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict,replace
import hashlib
import json
import math
import time
import numpy as np
import shapely

from planning_control.controlled_ego_336 import Control,propagate
from planning_control.jh_legacy_planner import legal_predictions,physical_command
from planning_control.prediction_occupancy import PredictionOccupancyPackage,legacy_cv_grid
from planning_control.jh_legacy_geometry import rectangle_vertices
from planning_control.longitudinal_jerk import resolve_jerk_policy,acceleration_interval,jerk_bounds

SCHEMA=dict(enabled=bool,horizon_s=float,check_every_control_step=bool,priority=str,
    fail_action=str,jerk_semantics=str,forecast_information=str,reuse_occupancy_cache=bool)


def resolve_execution(value,case):
    if value is None:return None
    if not value['enabled']:return dict(value)
    required=dict(priority='GLOBAL_FAILURE_BEFORE_SINGLE_TARGET_POLICY',
        fail_action='TERMINATE_NO_VERIFIED_EXECUTION_ACTION',jerk_semantics='COMFORT_RATE_REQUIRED_FOR_VERIFIED_ACTION',
        forecast_information='CURRENT_LAWFUL_CV_AND_RISK_HELD_NO_NEW_MEASUREMENTS')
    if any(value[k]!=v for k,v in required.items()):raise ValueError('Unsupported execution priority/information/termination policy')
    if not value['check_every_control_step'] or not value['reuse_occupancy_cache']:raise ValueError('This branch requires per-control checking and occupancy reuse')
    if not case.get('kinematic_consistency',{}).get('enabled'):raise ValueError('Final-action checking requires the accepted JH bicycle model')
    if value['horizon_s']!=case['time']['planning_period_s']:raise ValueError('This bounded branch checks exactly one planning period')
    return dict(value)


class NoVerifiedExecutionAction(RuntimeError):
    def __init__(self,event):
        super().__init__('no_verified_execution_action');self.event=event


def control_token(state,control,dt):
    value=dict(state=asdict(state),a=control.acceleration,delta=control.steering,dt=dt)
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def prepare_physical(state,proposal,dt,vehicle,jerk,tol,*,jerk_policy=None):
    """One joint physical/comfort-rate interval; one physical mapper call.

    No post-mapping jerk pass. An empty interval or a mapper change outside
    that interval is reported as unverified, not hidden by a second clip.
    """
    requested=proposal['acceleration'];w=proposal['motion_rate']
    if not all(math.isfinite(x) for x in [requested,w,dt,state.v,state.a,state.steering]) or dt<=0:
        return None,dict(preparation_valid=False,reason='NONFINITE_OR_INVALID_CONTROL_INPUT',physical_mapper_calls=0)
    physical_lo=max(vehicle['minimum_acceleration_mps2'],-state.v/dt)
    physical_hi=min(vehicle['maximum_acceleration_mps2'],(vehicle['maximum_speed_mps']-state.v)/dt)
    rate_lo,rate_hi=acceleration_interval(state.a,dt,jerk,jerk_policy)
    lo=max(physical_lo,rate_lo);hi=min(physical_hi,rate_hi)
    detail=dict(raw_acceleration_mps2=requested,raw_motion_rate_radps=w,
        physical_acceleration_interval=[physical_lo,physical_hi],comfort_rate_interval=[rate_lo,rate_hi],
        joint_acceleration_interval=[lo,hi],jerk_semantics='engineering comfort/smoothness bound; no measured actuator-jerk evidence',
        physical_mapper_calls=0)
    if jerk_policy is not None:detail['comfort_jerk_bounds_mps3']=list(jerk_bounds(jerk,jerk_policy))
    if lo>hi+tol:return None,dict(detail,preparation_valid=False,reason='PHYSICAL_AND_COMFORT_RATE_INTERVAL_EMPTY')
    if lo>hi:return None,dict(detail,preparation_valid=False,reason='NUMERICALLY_EMPTY_JOINT_INTERVAL')
    a=float(np.clip(requested,lo,hi));detail['joint_processed_acceleration_mps2']=a
    detail['diagnostic_comfort_only_clip']=float(np.clip(requested,rate_lo,rate_hi))
    detail['diagnostic_physical_only_clip']=float(np.clip(requested,physical_lo,physical_hi))
    detail['diagnostic_clips_not_applied_sequentially']=True
    detail['physical_mapper_calls']=1
    try:command,mapping=physical_command(state,a,w,dt,vehicle,proposal['target_speed'])
    except ValueError as exc:return None,dict(detail,preparation_valid=False,reason='PHYSICAL_MAPPING_INTERVAL_EMPTY',error=str(exc))
    detail.update(mapping)
    residual=max(0.,lo-command.acceleration,command.acceleration-hi,
        abs(command.steering)-vehicle['maximum_steering_rad'],
        abs(command.steering-state.steering)/dt-vehicle['maximum_steering_rate_rad_s'])
    detail.update(final_acceleration_mps2=command.acceleration,final_steering_rad=command.steering,
        command_jerk_mps3=(command.acceleration-state.a)/dt,preparation_residual=residual,
        acceleration_rate_limited=abs(detail['diagnostic_comfort_only_clip']-requested)>1e-8,
        rate_limited_acceleration_mps2=a,
        modification_reason='JOINT_PHYSICAL_AND_COMFORT_RATE_INTERVAL' if abs(a-requested)>1e-8 else 'UNCHANGED',
        preparation_valid=residual<=tol,reason=None if residual<=tol else 'PHYSICAL_MAPPING_LEFT_JOINT_RATE_INTERVAL')
    return (command if residual<=tol else None),detail


class ExecutionOccupancyCache:
    """Exact measurement-version/absolute-time cache; no approximate state reuse."""
    def __init__(self):self.package=None;self.polygons={};self.base_corners={}

    def get(self,packet,plan,times):
        begin=time.perf_counter();predictions=legal_predictions(packet);issues=[];reused=0;created=0;shared=0
        record=plan.get('prediction_occupancy_package')
        if record is None:return None,dict(issues=['MISSING_SHARED_PREDICTION_PACKAGE'],build_s=time.perf_counter()-begin)
        try:
            if self.package is None or self.package.uid!=record['uid']:self.package=PredictionOccupancyPackage.from_record(record)
        except (ValueError,KeyError,TypeError) as exc:
            return None,dict(issues=['MALFORMED_SHARED_PREDICTION_PACKAGE'],error=str(exc),build_s=time.perf_counter()-begin)
        package=self.package
        if package.scene_uid!=packet.scene_uid:issues.append('SHARED_PACKAGE_SCENE_MISMATCH')
        actor_index={(a.namespace,a.original_id):i for i,a in enumerate(package.actors)}
        originals={(p['namespace'],p['original_id']):p for p in plan['allowed_predictions']}
        # Missing/nonfinite geometry for a CURRENT lawful object is incomplete.
        for p in predictions:
            if any(p.get(k) is None or not math.isfinite(p[k]) for k in ['x','y','vx','vy','body_yaw','length','width']):issues.append('INVALID_LAWFUL_GEOMETRY:'+p['original_id'])
            elif p['length']<=0 or p['width']<=0:issues.append('NONPOSITIVE_LAWFUL_SIZE:'+p['original_id'])
        if issues:return None,dict(issues=issues,build_s=time.perf_counter()-begin)
        _,_,xx,yy=legacy_cv_grid(predictions,len(times)-1,float(times[1]-times[0]),len(predictions))
        centres=np.concatenate((np.asarray([[p['x'],p['y']] for p in predictions]).reshape((-1,1,2)),np.stack((xx,yy),axis=-1)),axis=1)
        shapes=np.empty((len(times),len(predictions)),dtype=object);sources=[];current_versions=set()
        tracks={(t.last_measurement.namespace,t.last_measurement.original_id):t for t in packet.tracks}
        for ai,p in enumerate(predictions):
            key=(p['namespace'],p['original_id']);d=tracks[key].last_measurement
            version=(key,d.measurement_time_s,d.x,d.y,d.vx,d.vy,d.body_yaw,d.length,d.width);current_versions.add(version)
            j=actor_index.get(key);old=originals.get(key)
            match=(j is not None and old is not None and package.actors[j].geometry_valid and
                old['last_measurement_time_s']==p['last_measurement_time_s'] and
                all(old[k]==p[k] for k in ['vx','vy','body_yaw','length','width']))
            if match:
                age=packet.source_time_s-package.source_time_s
                match=max(abs(old['x']+old['vx']*age-p['x']),abs(old['y']+old['vy']*age-p['y']))<1e-6
            sources.append(dict(namespace=key[0],original_id=key[1],last_measurement_time_s=d.measurement_time_s,
                source='SHARED_PACKAGE_GEOMETRY' if match else 'CURRENT_LAWFUL_CV_REVISION_SAME_KERNEL',
                in_nlp_slots=any(s.namespace==key[0] and s.original_id==key[1] and s.mask for s in package.slots)))
            if not match and version not in self.base_corners:self.base_corners[version]=rectangle_vertices(0.,0.,p['body_yaw'],p['length'],p['width'])
            for k,stamp in enumerate(times):
                cache_key=(version,round(float(stamp),10))
                poly=self.polygons.get(cache_key)
                if poly is not None:reused+=1
                else:
                    relative=(stamp-package.source_time_s)/package.grid_dt_s
                    if match and -1e-8<=relative<=package.step_count+1e-8:
                        relative=float(np.clip(relative,0,package.step_count));nearest=round(relative)
                        if abs(relative-nearest)<1e-8:poly=package.shapes_by_step[nearest][j]
                        else:
                            low=int(math.floor(relative));alpha=relative-low
                            corners=package.obb_corners_xy[j,low]*(1-alpha)+package.obb_corners_xy[j,low+1]*alpha
                            poly=shapely.Polygon(corners)
                        shared+=1
                    else:
                        if version not in self.base_corners:self.base_corners[version]=rectangle_vertices(0.,0.,p['body_yaw'],p['length'],p['width'])
                        poly=shapely.Polygon(self.base_corners[version]+centres[ai,k]);created+=1
                    self.polygons[cache_key]=poly
                shapes[k,ai]=poly
        self.polygons={k:v for k,v in self.polygons.items() if k[0] in current_versions and k[1]>=times[0]-1e-8}
        self.base_corners={k:v for k,v in self.base_corners.items() if k in current_versions}
        shapes.setflags(write=False)
        return shapes,dict(issues=[],package_uid=package.uid,package_anchor_s=package.source_time_s,
            execution_anchor_s=packet.source_time_s,absolute_times_s=times.tolist(),actor_sources=sources,
            lawful_actor_count=len(predictions),nlp_actor_count=package.nlp_actor_count,
            reused_cached_polygons=reused,borrowed_or_interpolated_shared_geometry=shared,
            new_current_measurement_geometry=created,build_s=time.perf_counter()-begin,
            cache_rule='same complete last-lawful-measurement signature and absolute timestamp; invalidate on new measurement; no truth lookup')


def forecast_packet(packet,state,stamp):
    tracks=[]
    for t in packet.tracks:
        d=t.last_measurement;age=stamp-d.measurement_time_s
        # Stale/missing tracks at the real anchor are never resurrected.
        tracks.append(replace(t,age_s=age,status=t.status if t.predicted_x is None else 'CAUSAL_CV_PREDICTION',
            predicted_x=None if t.predicted_x is None else d.x+d.vx*age,
            predicted_y=None if t.predicted_y is None else d.y+d.vy*age))
    return replace(packet,ego=state,source_time_s=stamp,sim_time_s=packet.sim_time_s+stamp-packet.source_time_s,
        current_measurements=(),tracks=tuple(tracks))


class ExecutionCoordinator:
    def __init__(self,tracker,vehicle,route,corridor,config,*,proposal_filter=None):
        self.tracker=tracker;self.vehicle=vehicle;self.route=route;self.corridor=corridor;self.cfg=config
        self.options=config['execution_validation'];self.tol=config['candidate_validation']['control_tolerance']
        self.jerk=config['strategy']['maximum_acceleration_rate_mps3'];self.cache=ExecutionOccupancyCache();self.events=[]
        self.jerk_policy=resolve_jerk_policy(config.get('longitudinal_jerk'),config)
        self.previous_measured_acceleration=None;self.previous_mode=None;self.last_token=None
        self.proposal_filter=proposal_filter

    def prepare(self,packet,plan,elapsed,dt,risk_context=None):
        begin=time.perf_counter();n=int(math.ceil(self.options['horizon_s']/dt-1e-7));h=self.options['horizon_s']/n
        from planning_control.wait_boundary_schedule import execution_context
        yield_context=execution_context(plan,self.cfg)
        if abs(h-dt)>1e-7:raise ValueError('Execution forecast grid differs from actual control timing')
        times=packet.source_time_s+np.arange(n+1)*dt
        event=dict(check_id=len(self.events),plan_index=plan['plan_index'],source_time_s=packet.source_time_s,
            initial_state=asdict(packet.ego),horizon_s=self.options['horizon_s'],dt_s=dt,
            information_assumption=self.options['forecast_information'],future_measurements_used=False,
            no_verified_execution_action=False,check_complete=True,status='UNCHECKED',
            subsequent_control_assumption='same selected reference and priority policy, held current risk/CV, no hypothetical replanning; only first control applied',
            projected_states=[asdict(packet.ego)],projected_controls=[],projected_traces=[],reasons=[],overlaps=[],road_violations=[])
        if yield_context is not None and yield_context.get('wait_boundary_schedule') is not None:
            event['wait_boundary_schedule']=deepcopy(yield_context['wait_boundary_schedule'])
        projection=deepcopy(self.tracker);state=packet.ego;first_command=None;first_trace=None;first_tracker=None
        prep_begin=time.perf_counter()
        for k in range(n):
            projected=packet if k==0 else forecast_packet(packet,state,float(times[k]))
            try:
                raw,trace=projection.command(projected,plan,elapsed+k*dt,dt,risk_context,raw_only=True,
                    global_failure_priority=True,forecast_anchor_s=None if k==0 else packet.source_time_s)
            except ValueError as exc:
                event['reasons'].append('INVALID_CAUSAL_CONTROL_INPUT');event['preparation_error']=str(exc);event['check_complete']=False;break
            nominal_command=None;nominal_detail=None
            if self.proposal_filter is not None:
                # Diagnostic only: same-packet unfiltered command for counting
                # actual HOCBF modifications after the common physical limits.
                # It is never applied and creates no second execution path.
                if k==0:nominal_command,nominal_detail=prepare_physical(state,raw,dt,self.vehicle,self.jerk,self.tol,jerk_policy=self.jerk_policy)
                raw,trace=self.proposal_filter.filter_raw_proposal(projected,raw,trace,dt,
                    check_id=event['check_id'],forecast_anchor_s=None if k==0 else packet.source_time_s)
            command,detail=prepare_physical(state,raw,dt,self.vehicle,self.jerk,self.tol,jerk_policy=self.jerk_policy)
            trace.update(detail);event['projected_traces'].append(trace)
            if self.proposal_filter is not None:
                he=trace['hocbf'];he.update(preparation_valid=command is not None,
                    preparation_failure_reason=detail.get('reason'),
                    final_acceleration_mps2=None if command is None else command.acceleration,
                    final_steering_rad=None if command is None else command.steering)
                if k==0:
                    he.update(nominal_unfiltered_preparation_valid=nominal_command is not None,
                        nominal_unfiltered_preparation_reason=nominal_detail.get('reason'),
                        nominal_already_processed_acceleration_mps2=None if nominal_command is None else nominal_command.acceleration,
                        nominal_already_processed_steering_rad=None if nominal_command is None else nominal_command.steering)
                    if command is not None and nominal_command is not None:
                        tol=self.proposal_filter.request['diagnostic_change_tolerance_mps2']
                        he.update(executed_acceleration_changed=abs(command.acceleration-nominal_command.acceleration)>tol,
                            steering_mapping_changed=abs(command.steering-nominal_command.steering)>1e-9,
                            total_delta_from_unfiltered_execution_mps2=command.acceleration-nominal_command.acceleration)
                if command is not None and he['trigger']:he['raw_residual_actual_mps2']=he['b']-he['A']*command.acceleration
            if command is None:
                event['reasons'].append(detail['reason']);event['first_failure_time_s']=float(times[k]);break
            trace.update(actual_acceleration_mps2=command.acceleration,actual_steering_rad=command.steering)
            if yield_context is not None:
                context=yield_context
                trace.update(autonomous_yield_active=context['active'],
                    autonomous_yield_behavior='NLP_PLANNED_YIELD' if context['active'] else 'NORMAL_ROUTE_PROGRESS',
                    autonomous_yield_actor_ids=[v['original_id'] for v in context['conflicts']])
            try:moved=propagate(state,command,dt,self.vehicle,self.route)
            except ValueError as exc:
                event['reasons'].append('EXECUTOR_DYNAMICS_REJECTED_CONTROL');event['preparation_error']=str(exc);break
            event['projected_controls'].append(dict(acceleration=command.acceleration,steering=command.steering))
            event['projected_states'].append(asdict(moved))
            if k==0:first_command=command;first_trace=trace;first_tracker=deepcopy(projection)
            state=moved
        event['preparation_s']=time.perf_counter()-prep_begin
        shape_begin=time.perf_counter()
        try:background,coverage=self.cache.get(packet,plan,times)
        except ValueError as exc:background=None;coverage=dict(issues=['INVALID_CAUSAL_PREDICTION_INPUT'],error=str(exc))
        event['occupancy']=coverage
        if background is None:event['reasons'].extend(coverage['issues']);event['check_complete']=False
        event['occupancy_s']=time.perf_counter()-shape_begin;road_s=0.;dynamic_s=0.
        if len(event['projected_states'])==n+1:
            q=event['projected_states'];bodies=shapely.polygons(rectangle_vertices(
                [s['x'] for s in q],[s['y'] for s in q],[s['phi'] for s in q],packet.ego.length,packet.ego.width))
            if self.cfg.get('speed_constraint_policy',{}).get('enabled'):
                # Same trusted planner time series; never call describe() here,
                # which could incorrectly start a new grace period at each step.
                from planning_control.speed_constraint_policy import SpeedConstraintDescriptor
                try:
                    descriptor=SpeedConstraintDescriptor.from_record(plan['kinematic_solver']['speed_constraints'])
                    expected=self.cfg['speed_constraint_policy']
                    if (descriptor.source_time_s!=plan['source_time_s'] or
                        descriptor.policy_speed_limit_mps!=expected['policy_speed_limit_mps'] or
                        descriptor.physical_speed_limit_mps!=self.vehicle['maximum_speed_mps']):
                        raise ValueError('Execution speed contract differs from planner/config')
                    checks=[]
                    for stamp,s in zip(times,q):
                        upper=descriptor.upper_at_relative(float(stamp-descriptor.source_time_s))
                        checks.append(dict(source_time_s=float(stamp),speed_mps=s['v'],
                            policy_limit_mps=descriptor.policy_speed_limit_mps,physical_limit_mps=descriptor.physical_speed_limit_mps,
                            effective_upper_mps=upper,original_policy_excess_mps=max(0.,s['v']-descriptor.policy_speed_limit_mps),
                            allowed_transition_excess_mps=upper-descriptor.policy_speed_limit_mps,
                            policy_residual_mps=max(0.,s['v']-upper),
                            physical_residual_mps=max(0.,-s['v'],s['v']-descriptor.physical_speed_limit_mps)))
                    event['speed_constraints']=dict(uid=descriptor.uid,planner_anchor_s=descriptor.source_time_s,
                        activation_time_s=json.loads(descriptor.episode_json)['activation_time_s'],
                        deadline_time_s=json.loads(descriptor.episode_json)['deadline_time_s'],nodes=checks,
                        tolerance_mps=descriptor.speed_tolerance_mps,reconstructed_from_planner_not_reinitialized=True)
                    if any(x['policy_residual_mps']>descriptor.speed_tolerance_mps for x in checks):event['reasons'].append('FINAL_EXECUTION_POLICY_SPEED_BOUND')
                    if any(x['physical_residual_mps']>descriptor.speed_tolerance_mps for x in checks):event['reasons'].append('FINAL_EXECUTION_PHYSICAL_SPEED_BOUND')
                except (KeyError,ValueError,TypeError) as exc:
                    event['reasons'].append('INCOMPLETE_EXECUTION_SPEED_DESCRIPTOR');event['check_complete']=False
                    event['speed_descriptor_error']=str(exc)
            b=time.perf_counter();outside=shapely.area(shapely.difference(bodies,self.corridor));bad=np.flatnonzero(outside>self.cfg['candidate_validation']['road_area_tolerance_m2'])
            event['maximum_corridor_outside_area_m2']=float(outside.max(initial=0.))
            event['road_violations']=[dict(time_s=float(times[k]),outside_area_m2=float(outside[k])) for k in bad]
            if len(bad):event['reasons'].append('FINAL_EXECUTION_OBB_OUTSIDE_ASSUMED_CORRIDOR')
            if yield_context is not None and yield_context.get('active',False):
                from planning_control.oncoming_yield import wall_residual
                context=yield_context
                residual=wall_residual([[s['x'],s['y'],s['v'],s['phi']] for s in q],
                    packet.ego.length,packet.ego.width,context)
                event['autonomous_yield']=dict(maximum_footprint_wall_residual_m=residual,held_plan_context=context)
                if residual>self.cfg['candidate_validation']['control_tolerance']:
                    event['reasons'].append('FINAL_EXECUTION_ONCOMING_YIELD_BOUNDARY_VIOLATION')
            road_s=time.perf_counter()-b;b=time.perf_counter()
            if background is not None and background.shape[1]:
                gaps=shapely.distance(bodies[:,None],background);event['minimum_predicted_outline_gap_m']=float(gaps.min())
                rows,cols=np.nonzero(gaps<=0.)
                areas=shapely.area(shapely.intersection(bodies[rows],background[rows,cols]))
                for j in np.flatnonzero(areas>self.cfg['candidate_validation']['overlap_area_tolerance_m2']):
                    k,ai=int(rows[j]),int(cols[j]);identity=coverage['actor_sources'][ai]
                    event['overlaps'].append(dict(time_s=float(times[k]),relative_time_s=float(times[k]-packet.source_time_s),
                        original_id=identity['original_id'],namespace=identity['namespace'],area_m2=float(areas[j])))
                if event['overlaps']:event['reasons'].append('FINAL_EXECUTION_PREDICTED_TEMPLATE_OBB_OVERLAP')
            dynamic_s=time.perf_counter()-b
        event.update(road_s=road_s,dynamic_s=dynamic_s,total_s=time.perf_counter()-begin)
        event['reasons']=list(dict.fromkeys(event['reasons']))
        if self.proposal_filter is not None:
            for tr in event['projected_traces']:
                if 'hocbf' in tr:tr['hocbf']['final_execution_check_status']=(
                    'INCOMPLETE' if not event['check_complete'] else 'REJECTED') if event['reasons'] else 'VERIFIED_FINITE_HORIZON'
        if event['reasons']:
            event.update(status='INCOMPLETE' if not event['check_complete'] else 'REJECTED',no_verified_execution_action=True,
                disposition='terminate simulation before applying any control; no assertion that no other action exists',applied=False,
                unapplied_controller_input=asdict(packet),held_risk_context=deepcopy(risk_context))
            self.events.append(event);raise NoVerifiedExecutionAction(event)
        event.update(status='VERIFIED_FINITE_HORIZON',applied=False,
            final_control_token=control_token(packet.ego,first_command,dt),execution_mode=first_trace['execution_mode'])
        self.last_token=event['final_control_token'];self.tracker=first_tracker;self.events.append(event)
        first_trace.update(execution_check_id=event['check_id'],execution_check_status=event['status'],
            execution_mode=event['execution_mode'],execution_horizon_s=self.options['horizon_s'],
            execution_check_s=event['total_s'],execution_preparation_s=event['preparation_s'],
            execution_occupancy_s=event['occupancy_s'],execution_road_s=road_s,execution_dynamic_s=dynamic_s,
            no_verified_execution_action=False,final_control_token=self.last_token,execution_modifications_revalidated=True)
        return first_command,first_trace

    def ensure_unchanged(self,state,command,dt):
        if control_token(state,command,dt)!=self.last_token:raise ValueError('POST_CHECK_CONTROL_CHANGE_UNVERIFIED')

    def record_applied(self,before,command,after,dt,trace):
        measured=(after.v-before.v)/dt
        trace.update(command_acceleration_mps2=command.acceleration,command_jerk_mps3=(command.acceleration-before.a)/dt,
            speed_derived_acceleration_mps2=measured,
            speed_derived_jerk_mps3=None if self.previous_measured_acceleration is None else (measured-self.previous_measured_acceleration)/dt,
            speed_derived_jerk_unavailable_reason='NO_PREVIOUS_EXECUTED_VELOCITY_INTERVAL' if self.previous_measured_acceleration is None else None,
            velocity_clamp_changed_state=abs(after.v-(before.v+command.acceleration*dt))>1e-8,
            zero_speed_state=after.v<=1e-8,execution_mode_switch=self.previous_mode is not None and self.previous_mode!=trace['execution_mode'],
            previous_execution_mode=self.previous_mode,post_check_control_unchanged=True)
        self.previous_measured_acceleration=measured;self.previous_mode=trace['execution_mode']
        self.events[-1]['applied']=True
        if self.proposal_filter is not None:trace['hocbf']['applied']=True
