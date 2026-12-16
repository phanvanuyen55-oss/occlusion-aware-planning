"""Opt-in checked continuation/braking before inherited physical recovery.

This module receives lawful controller packets, a static route and current
plans. It has no scene reader. V1 emergency recovery remains explicitly
unverified and is never relabelled as a checked action.
"""
from __future__ import annotations
from copy import deepcopy
import math
import numpy as np
from planning_control.jh_execution_validation import ExecutionCoordinator,NoVerifiedExecutionAction
from planning_control.jh_four_method_recovery_adapter import HOCBFRecoveryCoordinator
from planning_control.jh_legacy_planner import legal_predictions,explicit_assessments
from planning_control.prediction_occupancy import build_prediction_occupancy

VERSION='CHECKED_CONTINUATION_JERK_BRAKE_THEN_PHYSICAL_V2'


class RoadBrakeTracker:
    def __init__(self, route, vehicle, explicit):
        self.route=route;self.vehicle=vehicle;self.explicit=explicit

    def command(self,packet,plan,elapsed,dt,risk_context=None,**kwargs):
        s=packet.ego;v=self.vehicle
        station=self.route.project(s.x,s.y)
        tx,ty=self.route.point(min(self.route.length,station+max(3.,.4*s.v)))
        alpha=math.atan2(ty-s.y,tx-s.x)-(s.phi+s.slip_angle)
        kappa=2*math.sin(alpha)/max(math.hypot(tx-s.x,ty-s.y),.1)
        # The existing joint physical/jerk mapper creates the final a/delta.
        # Release braking early enough to preserve a nonnegative-speed ramp.
        desired=max(v['minimum_acceleration_mps2'],5*dt-math.sqrt((5*dt)**2+10*s.v))
        assessments=explicit_assessments(packet,legal_predictions(packet),self.explicit)
        return dict(acceleration=desired,motion_rate=s.v*kappa,target_speed=0.),dict(
            execution_mode='CHECKED_JERK_BRAKE',strategy_mode='NUMERICAL_RECOVERY',
            explicit_assessments=assessments,hocbf_called=False,hocbf_recovery_called=False)


class CheckedRecoveryCoordinator(HOCBFRecoveryCoordinator):
    """Existing Full normal path, explicitly checked alternatives on failure."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.cfg.get('checked_recovery')!={'version':VERSION}:
            raise ValueError('Checked V2 recovery must be explicitly configured')
        self.last_good_plan=None
        self.brake_tracker=RoadBrakeTracker(self.route,self.vehicle,self.tracker.explicit)
        self.recovery_attempts=[]

    def current_package(self,packet,plan):
        predictions=legal_predictions(packet)
        package=build_prediction_occupancy(packet,predictions,predictions[:8],
            cycle_id=plan['plan_index'],step_count=2,dt=.1,capacity=8,enabled=True)
        return dict(plan,allowed_predictions=predictions,prediction_occupancy_package=package.to_record())

    def prepare(self,packet,plan,elapsed,dt,risk_context=None):
        failed=not plan.get('solver_success',False) or plan.get('candidate_validation_failure',False)
        if not failed:
            try:
                command,trace=ExecutionCoordinator.prepare(self,packet,plan,elapsed,dt,risk_context)
                if self.last_good_plan is None or self.last_good_plan['plan_index']!=plan['plan_index']:
                    self.last_good_plan=deepcopy(plan)
                trace.update(recovery_active=False,comfort_jerk_limit_waived=False)
                return command,trace
            except NoVerifiedExecutionAction:
                failed=True
        trigger=dict(kind='PLANNING_FAILURE' if not plan.get('solver_success',False) else 'EXECUTION_CHECK_REJECTION',
            plan_index=plan['plan_index'],source_time_s=packet.source_time_s,
            planning_error=plan.get('planning_error'),rejected_action_applied=False)
        old=self.last_good_plan
        if old is not None:
            age=packet.source_time_s-old['source_time_s']
            horizon=len(old['candidates'][0]['controls'])*old['grid_dt_s']
            if 0<=age<=horizon-self.options['horizon_s']-1e-8:
                try:
                    command,trace=ExecutionCoordinator.prepare(self,packet,old,age,dt,risk_context)
                    trace.update(recovery_active=True,recovery_version=VERSION,recovery_trigger=trigger,
                        recovery_kind='REVALIDATED_PREVIOUS_PLAN',comfort_jerk_limit_waived=False)
                    return command,trace
                except NoVerifiedExecutionAction:
                    pass
        original=self.tracker
        self.tracker=self.brake_tracker
        try:
            checked=self.current_package(packet,plan)
            # This independent brake forecast has no speed-policy grace period.
            # The policy cap is checked directly below, with the same tolerance.
            config=self.cfg
            self.cfg=dict(config,speed_constraint_policy=dict(config['speed_constraint_policy'],enabled=False))
            try:
                command,trace=ExecutionCoordinator.prepare(self,packet,checked,0.,dt,risk_context)
            finally:self.cfg=config
            q=self.events[-1]['projected_states']
            upper=config['speed_constraint_policy']['policy_speed_limit_mps']
            tol=config['speed_constraint_policy']['speed_tolerance_mps']
            if max(s['v'] for s in q)>upper+tol:
                self.events[-1].update(status='REJECTED',reasons=['RECOVERY_POLICY_SPEED_BOUND'])
                raise NoVerifiedExecutionAction(self.events[-1])
            trace.update(recovery_active=True,recovery_version=VERSION,recovery_trigger=trigger,
                recovery_kind='VERIFIED_JERK_BRAKE',comfort_jerk_limit_waived=False)
            return command,trace
        except NoVerifiedExecutionAction:
            pass
        finally:
            self.tracker=original
        return self.prepare_recovery(packet,self.current_package(packet,plan),dt,risk_context,trigger)

    def record_applied(self,before,command,after,dt,trace):
        if trace.get('recovery_kind'):
            return ExecutionCoordinator.record_applied(self,before,command,after,dt,trace)
        return super().record_applied(before,command,after,dt,trace)
