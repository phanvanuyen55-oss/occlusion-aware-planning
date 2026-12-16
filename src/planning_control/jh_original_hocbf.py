"""398-original soft OSQP bridge. Original module and QP are not modified.

The backend lives in the existing Anaconda worker. The execution adapter uses
only ControllerInput and existing single-designated-VRU strategy assessments.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import time
import numpy as np


@dataclass
class LongitudinalState:
    v: float
    p_e: float=0.

    def get_longitudinal_state(self):return self.p_e,self.v


class SolverTap:
    def __init__(self,solver):self.solver=solver;self.last=None;self.updated=None
    def __getattr__(self,name):return getattr(self.solver,name)
    def update(self,**kw):
        self.updated={k:np.asarray(v).tolist() for k,v in kw.items()}
        return self.solver.update(**kw)
    def solve(self,*args,**kw):
        begin=time.perf_counter()
        try:
            result=self.solver.solve(*args,**kw);info=result.info
            x=None if result.x is None else np.asarray(result.x,dtype=float).ravel()
            self.last=dict(status=str(info.status),status_val=int(info.status_val),iterations=int(info.iter),
                solution=None if x is None or not np.isfinite(x).all() else x.tolist(),
                wall_s=time.perf_counter()-begin,run_time_s=float(info.run_time),
                primal_residual=getattr(info,'prim_res',None),dual_residual=getattr(info,'dual_res',None))
            return result
        except Exception as exc:
            self.last=dict(status='EXCEPTION',status_val=None,iterations=None,solution=None,
                wall_s=time.perf_counter()-begin,run_time_s=None,primal_residual=None,dual_residual=None,error=repr(exc))
            raise


class OriginalHOCBFBackend:
    def __init__(self,parameters):
        from four.safety_shield_v4_osqp import CBFConfig,HOCBFSafetyFilter
        self.shield=HOCBFSafetyFilter(CBFConfig(**parameters))
        self.tap=SolverTap(self.shield.qp_optimizer.solver);self.shield.qp_optimizer.solver=self.tap
        self.calls=0

    def filter(self,data):
        if set(data)!={'u_nom','speed_mps','progress_m','d_min_m','source_time_s'}:raise ValueError('Unexpected original filter fields')
        state=LongitudinalState(float(data['speed_mps']),float(data['progress_m']))
        distance=float(data['d_min_m']);distance=distance if math.isfinite(distance) else 0.;distance=max(distance,0.)
        A,b=self.shield.cbf_formulator.get_cbf_constraints(state,distance)
        self.tap.last=None;begin=time.perf_counter()
        value=self.shield.filter(float(data['u_nom']),state,float(data['d_min_m']),True)
        elapsed=time.perf_counter()-begin;self.calls+=1;qp=self.tap.last
        solved=bool(qp and qp['status'].lower() in ('solved','solved inaccurate') and qp['solution'] is not None)
        raw=qp['solution'][0] if solved else None
        slack=qp['solution'][1] if solved and len(qp['solution'])>1 else None
        h=distance-self.shield.config.d_buffer
        return dict(source_time_s=data['source_time_s'],filter_output_mps2=float(value),A=float(A),b=float(b),
            raw_d_min_m=data['d_min_m'],sanitized_d_min_m=distance,h_m=h,psi1_mps=-state.v+self.shield.config.p1*h,
            qp=qp,qp_solution_acceleration_mps2=raw,qp_slack_mps2=slack,
            raw_residual_filter_mps2=float(b-A*value),
            qp_without_slack_residual_mps2=None if raw is None else float(b-A*raw),
            qp_with_slack_residual_mps2=None if raw is None or slack is None else float(b-A*raw+slack),
            slack_bound_residual_mps2=slack,
            qp_acceleration_bound_lower_residual_mps2=None if raw is None else raw-self.shield.config.a_min,
            qp_acceleration_bound_upper_residual_mps2=None if raw is None else self.shield.config.a_max-raw,
            qp_hocbf_inequality_binding=None if raw is None else abs(b-A*raw+slack)<=self.shield.config.epsilon,
            qp_acceleration_lower_bound_active=None if raw is None else abs(raw-self.shield.config.a_min)<=self.shield.config.epsilon,
            qp_acceleration_upper_bound_active=None if raw is None else abs(raw-self.shield.config.a_max)<=self.shield.config.epsilon,
            filter_wall_s=elapsed,original_failure_handling=not solved,
            failure_reason=None if solved else 'ORIGINAL_QP_FAILURE_RETURNS_A_MIN',
            requested_active=True,actual_active=True,filtered_variable='longitudinal_acceleration_only')


class OriginalHOCBFExecution:
    def __init__(self,worker,vehicle,request,*,enabled=True):
        self.worker=worker;self.vehicle=vehicle;self.request=request;self.enabled=enabled;self.events=[]
        self.target=request['designated_original_id'];self.calls=0

    def __call__(self,packet,unfiltered,trace,dt):
        # Exact legacy no-filter branch, including its previous order and all
        # physical processing. Used to verify baseline numerical equivalence.
        if not self.enabled:return unfiltered,trace
        from planning_control.jh_legacy_planner import legal_predictions,physical_command
        from planning_control.creep_policy import rate_limit_acceleration
        predictions=legal_predictions(packet);lookup={p['original_id']:p for p in predictions}
        assessments=trace['explicit_assessments']
        if any(r['original_id']!=self.target for r in assessments):raise ValueError('Original single-target contract changed')
        risk=next(iter(assessments),None);target=lookup.get(self.target)
        trigger=bool(risk and (risk['hard_stop_required'] or risk['predicted_conflict']))
        if trigger and target is None:raise ValueError('Cannot constrain a target without lawful state')
        nominal=float(trace['policy_acceleration_mps2'])
        event=dict(source_time_s=packet.source_time_s,dt_s=dt,designated_original_id=self.target,
            legal_prediction_ids=[p['original_id'] for p in predictions],actual_constraint_ids=[self.target] if trigger else [],
            trigger=trigger,trigger_basis='EXACT_398_HARD_STOP_OR_PREDICTED_CONFLICT',
            target_information_time_s=None if target is None else target['last_measurement_time_s'],
            target_estimate_age_s=None if target is None else target['age_s'],
            target_current_cv_state=target,target_risk_assessment=risk,
            nominal_acceleration_mps2=nominal,previous_executed_acceleration_mps2=packet.ego.a,
            nominal_requested_motion_rate_radps=trace['motion_rate_requested_radps'],
            legal_objects_not_constrained=[dict(original_id=p['original_id'],namespace=p['namespace'],
                measurement_time_s=p['last_measurement_time_s'],age_s=p['age_s'],reason=(
                'ORIGINAL_TRIGGER_FALSE' if p['original_id']==self.target else 'NOT_DESIGNATED_398_SINGLE_EXPLICIT_VRU'))
                for p in predictions if p['original_id']!=self.target or not trigger],
            hidden_path_constraint_reason='ORIGINAL_FILTER_HAS_NO_HIDDEN_PATH_CONSTRAINT_INTERFACE',
            hocbf_called=trigger,original_failure_handling=False,transport_failure_handling=False,
            qp=None,qp_slack_mps2=None,A=None,b=None,h_m=None,psi1_mps=None,
            raw_residual_filter_mps2=None,qp_without_slack_residual_mps2=None,qp_with_slack_residual_mps2=None,
            raw_residual_actual_mps2=None,filter_wall_s=None,filter_transport_s=None,
            qp_solution_acceleration_mps2=None)
        filtered=nominal
        if trigger:
            d_min=float(risk['current_distance']-self.request['hard_stop_distance_m'])
            message=dict(u_nom=nominal,speed_mps=packet.ego.v,progress_m=packet.ego.p_e,
                d_min_m=d_min,source_time_s=packet.source_time_s)
            begin=time.perf_counter()
            try:
                result=self.worker.request(dict(op='legacy_filter',data=message))
                if abs(result['source_time_s']-packet.source_time_s)>1e-8 or not math.isfinite(result['filter_output_mps2']):raise ValueError('Invalid filter response')
                event.update(result);filtered=float(result['filter_output_mps2'])
            except Exception as exc:
                # New IPC edge: retain the original module's a_min failure
                # command, followed by the SAME jerk/physical execution limits.
                cfg=self.request['parameters'];distance=max(d_min,0.)
                b=-(cfg['p1']+cfg['p2'])*packet.ego.v+cfg['p1']*cfg['p2']*(distance-cfg['d_buffer'])
                filtered=cfg['a_min'];event.update(A=1.,b=b,raw_d_min_m=d_min,sanitized_d_min_m=distance,
                    h_m=distance-cfg['d_buffer'],psi1_mps=-packet.ego.v+cfg['p1']*(distance-cfg['d_buffer']),
                    transport_failure_handling=True,failure_reason='ADDED_IPC_FAILURE_A_MIN_NOT_SAFETY_CERTIFIED',error=repr(exc),
                    raw_residual_filter_mps2=b-filtered)
            event['filter_transport_s']=time.perf_counter()-begin;self.calls+=1
        rate=rate_limit_acceleration(filtered,packet.ego.a,dt,self.request['maximum_acceleration_rate_mps3'])
        control,physical=physical_command(packet.ego,rate,trace['motion_rate_requested_radps'],dt,self.vehicle,trace['reference_speed_mps'])
        tol=self.request['diagnostic_change_tolerance_mps2']
        event.update(filter_output_mps2=filtered,rate_limited_after_filter_mps2=rate,
            actual_acceleration_mps2=control.acceleration,actual_steering_rad=control.steering,
            nominal_already_processed_acceleration_mps2=unfiltered.acceleration,nominal_already_processed_steering_rad=unfiltered.steering,
            filter_output_changed=trigger and abs(filtered-nominal)>tol,
            executed_acceleration_changed=abs(control.acceleration-unfiltered.acceleration)>tol,
            steering_mapping_changed=abs(control.steering-unfiltered.steering)>1e-9,
            post_filter_rate_changed=abs(rate-filtered)>tol,post_filter_physical_acceleration_changed=abs(control.acceleration-rate)>tol,
            hocbf_delta_mps2=filtered-nominal,post_filter_delta_mps2=control.acceleration-filtered,
            total_delta_from_unfiltered_execution_mps2=control.acceleration-unfiltered.acceleration)
        if trigger:event['raw_residual_actual_mps2']=event['b']-event['A']*control.acceleration
        result=dict(trace,unfiltered_actual_acceleration_mps2=unfiltered.acceleration,
            unfiltered_actual_steering_rad=unfiltered.steering,unfiltered_rate_limited_acceleration_mps2=trace['rate_limited_acceleration_mps2'],
            rate_limited_acceleration_mps2=rate,acceleration_rate_limited=abs(rate-filtered)>1e-8,
            actual_acceleration_mps2=control.acceleration,actual_steering_rad=control.steering,
            **physical,hocbf_called=trigger,hocbf_recovery_called=False,hocbf=event)
        self.events.append(event)
        return control,result

    def filter_raw_proposal(self,packet,proposal,trace,dt,*,check_id,forecast_anchor_s=None):
        """Original gate/QP at the checked branch's pre-physical interface.

        The legacy __call__ above retains its original physical processing.
        Here the coordinator performs the existing joint physical/comfort
        mapping and checks the resulting segment. Forecast QPs use a separate
        identical backend, so their warm starts cannot change the real backend.
        """
        if not self.enabled:return proposal,trace
        from planning_control.jh_legacy_planner import legal_predictions
        predictions=legal_predictions(packet);lookup={p['original_id']:p for p in predictions}
        assessments=trace['explicit_assessments']
        if any(r['original_id']!=self.target for r in assessments):raise ValueError('Original single-target contract changed')
        risk=next(iter(assessments),None);target=lookup.get(self.target)
        trigger=bool(risk and (risk['hard_stop_required'] or risk['predicted_conflict']))
        if trigger and target is None:raise ValueError('Cannot constrain a target without lawful state')
        forecast=forecast_anchor_s is not None;nominal=float(proposal['acceleration'])
        event=dict(event_id=len(self.events),check_id=check_id,source_time_s=packet.source_time_s,dt_s=dt,
            purpose='FORECAST_ONLY' if forecast else 'ACTUAL_CONTROL_PROPOSAL',
            information_anchor_s=packet.source_time_s if not forecast else forecast_anchor_s,
            future_measurements_used=False,designated_original_id=self.target,
            legal_prediction_ids=[p['original_id'] for p in predictions],actual_constraint_ids=[self.target] if trigger else [],
            trigger=trigger,trigger_basis='EXACT_398_HARD_STOP_OR_PREDICTED_CONFLICT',
            target_information_time_s=None if target is None else target['last_measurement_time_s'],
            target_estimate_age_s=None if target is None else target['age_s'],
            target_current_cv_state=target,target_risk_assessment=risk,
            nominal_acceleration_mps2=nominal,previous_executed_acceleration_mps2=packet.ego.a,
            nominal_requested_motion_rate_radps=proposal['motion_rate'],
            legal_objects_not_constrained=[dict(original_id=p['original_id'],namespace=p['namespace'],
                measurement_time_s=p['last_measurement_time_s'],age_s=p['age_s'],reason=(
                'ORIGINAL_TRIGGER_FALSE' if p['original_id']==self.target else 'NOT_DESIGNATED_398_SINGLE_EXPLICIT_VRU'))
                for p in predictions if p['original_id']!=self.target or not trigger],
            hidden_path_constraint_reason='ORIGINAL_FILTER_HAS_NO_HIDDEN_PATH_CONSTRAINT_INTERFACE',
            hocbf_called=trigger,original_failure_handling=False,transport_failure_handling=False,
            qp=None,qp_slack_mps2=None,A=None,b=None,h_m=None,psi1_mps=None,
            raw_residual_actual_mps2=None,filter_wall_s=None,filter_transport_s=None,
            applied=False,final_execution_check_status='PENDING',executed_acceleration_changed=None,
            steering_mapping_changed=None,pipeline='ORIGINAL_RAW_POLICY_OR_FAILURE -> ORIGINAL_HOCBF -> JOINT_PHYSICAL_COMFORT -> FINAL_SEGMENT_CHECK')
        filtered=nominal
        if trigger:
            d_min=float(risk['current_distance']-self.request['hard_stop_distance_m'])
            message=dict(u_nom=nominal,speed_mps=packet.ego.v,progress_m=packet.ego.p_e,
                d_min_m=d_min,source_time_s=packet.source_time_s)
            begin=time.perf_counter()
            try:
                result=self.worker.request(dict(op='legacy_filter_forecast' if forecast else 'legacy_filter',data=message))
                if abs(result['source_time_s']-packet.source_time_s)>1e-8 or not math.isfinite(result['filter_output_mps2']):raise ValueError('Invalid filter response')
                event.update(result);filtered=float(result['filter_output_mps2'])
            except Exception as exc:
                cfg=self.request['parameters'];distance=max(d_min,0.)
                b=-(cfg['p1']+cfg['p2'])*packet.ego.v+cfg['p1']*cfg['p2']*(distance-cfg['d_buffer'])
                filtered=cfg['a_min'];event.update(A=1.,b=b,raw_d_min_m=d_min,sanitized_d_min_m=distance,
                    h_m=distance-cfg['d_buffer'],psi1_mps=-packet.ego.v+cfg['p1']*(distance-cfg['d_buffer']),
                    transport_failure_handling=True,failure_reason='ADDED_IPC_FAILURE_A_MIN_NOT_SAFETY_CERTIFIED',error=repr(exc),
                    raw_residual_filter_mps2=b-filtered)
            event['filter_transport_s']=time.perf_counter()-begin;self.calls+=1
        event.update(filter_output_mps2=filtered,filter_output_changed=trigger and
            abs(filtered-nominal)>self.request['diagnostic_change_tolerance_mps2'],hocbf_delta_mps2=filtered-nominal)
        self.events.append(event)
        return dict(proposal,acceleration=filtered),dict(trace,hocbf_called=trigger,hocbf_recovery_called=False,hocbf=event)
