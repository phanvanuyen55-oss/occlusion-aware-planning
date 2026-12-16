"""Causal common-prefix admission for Full, EM and independent FRS.

No actor truth, event time or planner search result selects the entry. A normal
shared policy is used only while all declared geometric/causal gates allow it.
"""
from dataclasses import asdict
import hashlib
import json
import math
import numpy as np

from experiments.sixian_intersection_protocol import bounded_braking_distance,entry_reason
from experiments.frs_sixian_occlusion.planning_request import FrozenPlanningRequest
from planning_control.controlled_ego_336 import propagate


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def extend_entry_policy(base,route,settings):
    speed=max(settings.reference_speed_mps,settings.initial_speed_mps)
    stop=bounded_braking_distance(speed,0.,0.,-settings.minimum_acceleration_mps2,settings.normal_jerk_limit_mps3)
    preview=stop+speed*settings.replanning_period_s+base['margin_m']
    station=max(0.,base['first_static_conflict_station_m']-preview)
    return dict(base,mode='THREE_METHOD_CAUSAL_COMMON_ENTRY_V1',
        previous_two_method_static_entry_station_m=base['entry_station_m'],
        frs_static_full_stop_entry_station_m=station,frs_static_stop_preview_m=preview,
        frs_physical_deceleration_mps2=-settings.minimum_acceleration_mps2,
        frs_normal_jerk_mps3=settings.normal_jerk_limit_mps3,
        entry_station_m=min(base['entry_station_m'],station),
        entry_xy_m=list(route.point(min(base['entry_station_m'],station))),
        frs_nominal_lookahead_s=settings.search_horizon_s,frs_braking_backup_s=5.,
        sensing_gate_period_s=settings.sensing_period_s,
        gate_rule='Earliest existing Full/explicit/static gate OR fixed-cutoff FRS rejection of the common normal policy/backup. Search failures never trigger entry.')


def common_rollout(common,state,now,duration,b,frs,*,brake_from=None):
    states=[state];times=[now]
    for index in range(round(duration/.01)):
        t=now+index*.01
        if brake_from is not None and t>=brake_from-1e-8:
            command=frs.tracker.control(states[-1],t,.01,brake=True)
        else:
            command,fallback=common.command(states[-1],t,.01,b['route'])
            if fallback:raise ValueError('Entry preview requires a valid shared online normal plan')
        states.append(propagate(states[-1],command,.01,b['vehicle'],b['route']))
        times.append(now+(index+1)*.01)
    return tuple(states),np.asarray(times)


def frs_entry_gate(common,state,packet,b,frs,snapshot):
    request=FrozenPlanningRequest(frs.scene,snapshot,packet,frs.config)
    normal=common_rollout(common,state,packet.source_time_s,frs.scene.settings.search_horizon_s,b,frs)
    normal_check=request.state_checker.check_trajectory(*normal)
    backup=common_rollout(common,state,packet.source_time_s,5.,b,frs,
        brake_from=packet.source_time_s+frs.scene.settings.replanning_period_s)
    backup_check=request.state_checker.check_trajectory(*backup)
    stopped=backup[0][-1].v<.05
    defend=not normal_check['passed'] or not backup_check['passed'] or not stopped
    return dict(time_s=packet.source_time_s,requires_defense=defend,
        reason='FRS_COMMON_NORMAL_OR_STOPPING_BACKUP_REJECTED' if defend else None,
        normal_check=normal_check,backup_check=backup_check,backup_stopped=stopped,
        snapshot_sha256=request.snapshot_sha256,observation_cutoff_s=request.request_time_s,
        search_called=False,future_observation_conditioning=False)


def select_entry(state,station,context,assessments,policy,frs_check=None):
    reasons=[]
    old=entry_reason(state,station,context,assessments,policy)
    if old:reasons.append(old)
    stop=bounded_braking_distance(state.v,state.a,0.,policy['frs_physical_deceleration_mps2'],
        policy['frs_normal_jerk_mps3'])+state.v*policy['reaction_time_s']+policy['margin_m']
    if policy['first_static_conflict_station_m']-station<=stop:reasons.append('ACTUAL_FULL_STOP_BRAKING_PREVIEW')
    if frs_check and frs_check['requires_defense']:reasons.append(frs_check['reason'])
    return reasons
