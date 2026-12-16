"""Opt-in physical braking recovery; predictive clearance is never a guarantee.

The ordinary coordinator is unchanged. This layer has no environment, departure
schedule or source-trajectory interface. Only a current lawful packet/plan enters
its diagnostic prediction. Rejected proposals are retained and never applied.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
import math
import time
import numpy as np
import shapely

from planning_control.controlled_ego_336 import Control, propagate
from planning_control.jh_execution_validation import (
    ExecutionCoordinator, NoVerifiedExecutionAction, control_token)
from planning_control.jh_legacy_geometry import rectangle_vertices
from planning_control.longitudinal_jerk import acceleration_interval,jerk_bounds,jerk_excess

SCHEMA = dict(enabled=bool, version=str, trigger=str, control=str,
    comfort_jerk=str, predictive_failure=str,
    stagnation=dict(window_s=float, maximum_speed_mps=float,
        maximum_distance_m=float, stop_early=bool))


def resolve_recovery(value, case):
    if not value['enabled']:
        return deepcopy(value)
    required = dict(version='PHYSICAL_BRAKE_RECOVERY_V1',
        trigger='PLANNING_OR_FINAL_EXECUTION_FAILURE',
        control='MAXIMUM_PHYSICAL_BRAKING_HOLD_STEERING',
        comfort_jerk='RECOVERY_ONLY_WAIVED_AND_LOGGED',
        predictive_failure='RECORD_AND_APPLY_UNVERIFIED_PHYSICAL_CONTROL')
    if any(value[k] != v for k, v in required.items()):
        raise ValueError('Unsupported physical recovery policy')
    if not case.get('execution_validation', {}).get('enabled'):
        raise ValueError('Recovery requires unchanged normal execution checks')
    if not case.get('kinematic_consistency', {}).get('enabled'):
        raise ValueError('Recovery requires the accepted bicycle dynamics')
    s = value['stagnation']
    if (s['window_s'] <= 0 or s['maximum_speed_mps'] < 0 or
            s['maximum_distance_m'] < 0 or s['stop_early']):
        raise ValueError('Stagnation is diagnostic only; run to the existing time limit')
    return deepcopy(value)


def physical_recovery_command(state, dt, vehicle, jerk, *, jerk_policy=None):
    """Strongest physical braking, without reversing or changing steering.

    Steering/yaw/lateral bounds are also checked by propagate before execution.
    Comfort jerk is measured against the same unchanged normal-branch limit.
    """
    if not all(math.isfinite(x) for x in (state.v, state.a, state.steering, dt)) or dt <= 0:
        raise ValueError('NONFINITE_RECOVERY_STATE_OR_DT')
    lower = max(vehicle['minimum_acceleration_mps2'], -state.v / dt)
    upper = min(vehicle['maximum_acceleration_mps2'],
        (vehicle['maximum_speed_mps'] - state.v) / dt)
    if lower > upper:
        raise ValueError('EMPTY_PHYSICAL_RECOVERY_ACCELERATION_INTERVAL')
    a = float(np.clip(vehicle['minimum_acceleration_mps2'], lower, upper))
    delta = state.steering
    if abs(delta) > vehicle['maximum_steering_rad'] + 1e-9:
        raise ValueError('RECOVERY_CURRENT_STEERING_OUTSIDE_PHYSICAL_LIMIT')
    command = Control(a, delta, 0., 0., False, False, 0., 0.)
    actual_jerk = (a - state.a) / dt
    detail = dict(physical_acceleration_interval=[lower, upper],
        comfort_rate_interval=list(acceleration_interval(state.a,dt,jerk,jerk_policy)),
        recovery_active=True, physical_preparation_valid=True,
        preparation_valid=True, physical_mapper_calls=0,
        acceleration_rate_limited=False, acceleration_limited=a != vehicle['minimum_acceleration_mps2'],
        motion_rate_limited=False, comfort_jerk_limit_waived=True,
        comfort_jerk_limit_mps3=jerk, command_jerk_mps3=actual_jerk,
        comfort_jerk_excess_mps3=jerk_excess(actual_jerk,jerk,jerk_policy),
        comfort_jerk_exceeded=(abs(actual_jerk)>jerk+1e-6 if jerk_policy is None else
            jerk_excess(actual_jerk,jerk,jerk_policy)>1e-6),
        jerk_semantics='RECOVERY_ONLY_WAIVED_AND_LOGGED',
        steering_rule='HOLD_CURRENT_ACTUAL_STEERING',
        raw_acceleration_mps2=vehicle['minimum_acceleration_mps2'],
        actual_acceleration_mps2=a, actual_steering_rad=delta)
    if jerk_policy is not None:
        detail.update(comfort_jerk_bounds_mps3=list(jerk_bounds(jerk,jerk_policy)),
            comfort_jerk_limit_mps3=None)
    return command, detail


class PhysicalRecoveryUnavailable(RuntimeError):
    def __init__(self, event):
        super().__init__('PHYSICAL_RECOVERY_UNAVAILABLE')
        self.event = event


class RecoveryExecutionCoordinator(ExecutionCoordinator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.proposal_filter is not None or self.cfg.get('enable_hocbf'):
            raise ValueError('This isolated recovery experiment requires HOCBF off')
        if not self.cfg.get('failure_recovery', {}).get('enabled'):
            raise ValueError('Recovery must be explicitly enabled')

    def prepare(self, packet, plan, elapsed, dt, risk_context=None):
        failed = (not plan['solver_success'] or plan.get('candidate_validation_failure', False))
        if failed:
            trigger = dict(kind='PLANNING_FAILURE', plan_index=plan['plan_index'],
                source_time_s=packet.source_time_s, solver_success=plan['solver_success'],
                candidate_validation_failure=plan.get('candidate_validation_failure', False),
                planning_error=plan.get('planning_error'), rejected_action_applied=False)
        else:
            try:
                command, trace = super().prepare(packet, plan, elapsed, dt, risk_context)
                trace.update(recovery_active=False, comfort_jerk_limit_waived=False)
                return command, trace
            except NoVerifiedExecutionAction as exc:
                exc.event.update(disposition='retain rejected proposal; recompute independent physical recovery',
                    recovery_version=self.cfg['failure_recovery']['version'])
                trigger = dict(kind='EXECUTION_CHECK_REJECTION',
                    rejected_check_id=exc.event['check_id'], reasons=exc.event['reasons'],
                    predicted_objects=sorted({o['original_id'] for o in exc.event['overlaps']}),
                    rejected_action_applied=False)
        return self.prepare_recovery(packet, plan, dt, risk_context, trigger)

    def prepare_recovery(self, packet, plan, dt, risk_context, trigger):
        begin = time.perf_counter()
        n = int(math.ceil(self.options['horizon_s'] / dt - 1e-7))
        if abs(self.options['horizon_s'] / n - dt) > 1e-7:
            raise ValueError('Recovery forecast grid differs from actual control timing')
        times = packet.source_time_s + np.arange(n + 1) * dt
        event = dict(check_id=len(self.events), plan_index=plan['plan_index'],
            source_time_s=packet.source_time_s, initial_state=asdict(packet.ego),
            horizon_s=self.options['horizon_s'], dt_s=dt, recovery_trigger=trigger,
            recovery_version=self.cfg['failure_recovery']['version'],
            information_assumption=self.options['forecast_information'],
            future_measurements_used=False, no_verified_execution_action=True,
            check_complete=True, status='UNVERIFIED_PHYSICAL_RECOVERY', applied=False,
            safety_verified=False, comfort_jerk_limit_waived=True,
            subsequent_control_assumption='recompute physical braking from each projected state; only first control applied',
            disposition='apply independently recomputed physical recovery, without predictive safety verification',
            projected_states=[asdict(packet.ego)], projected_controls=[], projected_traces=[],
            reasons=[], overlaps=[], road_violations=[])
        state = packet.ego
        prep = time.perf_counter()
        try:
            for k in range(n):
                command, detail = physical_recovery_command(state, dt, self.vehicle, self.jerk,jerk_policy=self.jerk_policy)
                moved = propagate(state, command, dt, self.vehicle, self.route)
                event['projected_controls'].append(dict(acceleration=command.acceleration, steering=command.steering))
                event['projected_traces'].append(detail)
                event['projected_states'].append(asdict(moved))
                if k == 0:
                    first_command, first_detail = command, detail
                state = moved
        except ValueError as exc:
            event.update(status='PHYSICAL_RECOVERY_UNAVAILABLE', check_complete=False,
                preparation_error=str(exc), reasons=['NO_PHYSICALLY_FEASIBLE_RECOVERY'],
                preparation_s=time.perf_counter() - prep, occupancy_s=0., road_s=0., dynamic_s=0.,
                total_s=time.perf_counter() - begin)
            self.events.append(event)
            raise PhysicalRecoveryUnavailable(event) from exc
        event['preparation_s'] = time.perf_counter() - prep
        shape_begin = time.perf_counter()
        try:
            background, coverage = self.cache.get(packet, plan, times)
        except (ValueError, KeyError, TypeError) as exc:
            background = None
            coverage = dict(issues=['INVALID_CAUSAL_PREDICTION_INPUT'], error=str(exc))
        event['occupancy'] = coverage
        if background is None:
            event['reasons'].extend(coverage['issues'])
            event['check_complete'] = False
        event['occupancy_s'] = time.perf_counter() - shape_begin
        q = event['projected_states']
        bodies = shapely.polygons(rectangle_vertices(
            [s['x'] for s in q], [s['y'] for s in q], [s['phi'] for s in q], packet.ego.length, packet.ego.width))
        b = time.perf_counter()
        outside = shapely.area(shapely.difference(bodies, self.corridor))
        bad = np.flatnonzero(outside > self.cfg['candidate_validation']['road_area_tolerance_m2'])
        event['road_violations'] = [dict(time_s=float(times[k]), outside_area_m2=float(outside[k])) for k in bad]
        event['maximum_corridor_outside_area_m2'] = float(outside.max(initial=0.))
        if len(bad):
            event['reasons'].append('RECOVERY_PREDICTED_OBB_OUTSIDE_ASSUMED_CORRIDOR')
        event['road_s'] = time.perf_counter() - b
        b = time.perf_counter()
        if background is not None and background.shape[1]:
            gaps = shapely.distance(bodies[:, None], background)
            event['minimum_predicted_outline_gap_m'] = float(gaps.min())
            rr, cc = np.nonzero(gaps <= 0.)
            areas = shapely.area(shapely.intersection(bodies[rr], background[rr, cc]))
            for j in np.flatnonzero(areas > self.cfg['candidate_validation']['overlap_area_tolerance_m2']):
                k, ai = int(rr[j]), int(cc[j])
                identity = coverage['actor_sources'][ai]
                event['overlaps'].append(dict(time_s=float(times[k]),
                    relative_time_s=float(times[k] - packet.source_time_s),
                    original_id=identity['original_id'], namespace=identity['namespace'], area_m2=float(areas[j])))
            if event['overlaps']:
                event['reasons'].append('RECOVERY_PREDICTED_TEMPLATE_OBB_OVERLAP')
        event['dynamic_s'] = time.perf_counter() - b
        event['predicted_recovery_status'] = ('INCOMPLETE' if not event['check_complete'] else
            'PREDICTED_CONSTRAINT_VIOLATION' if event['reasons'] else 'PREDICTED_GEOMETRY_CLEAR_ONLY')
        event.update(total_s=time.perf_counter() - begin,
            final_control_token=control_token(packet.ego, first_command, dt),
            execution_mode='PHYSICAL_RECOVERY_UNVERIFIED')
        self.last_token = event['final_control_token']
        self.events.append(event)
        trace = dict(first_detail, plan_index=plan['plan_index'], selected_candidate_id=plan.get('selected_candidate_id'),
            selected_branch=plan.get('selected_branch'), execution_mode=event['execution_mode'],
            strategy_mode='UNVERIFIED_PHYSICAL_RECOVERY', recovery_trigger=trigger,
            recovery_label='未获安全验证的恢复控制', policy_overrode_tracker=False,
            hocbf_called=False, hocbf_recovery_called=False, global_failure_priority_applied=True,
            risk_used=(risk_context['final_belief'] if risk_context is not None else self.cfg.get('fixed_hidden_risk')),
            risk_update_id=None if risk_context is None else risk_context['update_id'],
            execution_check_id=event['check_id'], execution_check_status=event['status'],
            execution_horizon_s=self.options['horizon_s'], execution_check_s=event['total_s'],
            no_verified_execution_action=True, safety_verified=False,
            predicted_recovery_status=event['predicted_recovery_status'],
            final_control_token=self.last_token, execution_modifications_revalidated=False)
        return first_command, trace
