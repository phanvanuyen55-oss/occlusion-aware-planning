"""Map/feedback-only entry policy. No scene or actor truth interface."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
import math
import numpy as np


def bounded_braking_distance(speed, acceleration, target, deceleration=2., jerk=5., dt=.01):
    """Right-Euler comfort braking from the actual a, without an a reset."""
    if not all(math.isfinite(x) for x in (speed, acceleration, target, deceleration, jerk, dt)):
        raise ValueError('Nonfinite braking input')
    if min(speed,target)<0 or min(deceleration,jerk,dt)<=0:raise ValueError('Invalid braking input')
    v,a,d=float(speed),float(acceleration),0.
    for _ in range(20000):
        if v<=target:return d
        a=max(-deceleration,a-jerk*dt)
        after=max(target,v+a*dt)
        d+=after*dt;v=after
    raise ValueError('Braking integration did not terminate')


def map_entry_policy(route, paths, vehicle, *, reference_speed=20.):
    first=min(float(p['guide_station_m']) for p in paths)
    # Six metres is the inherited static guide lookahead. This local window
    # selects a geometric crossing speed, never the source VRU trajectory.
    arc=np.asarray(route.arc)
    mask=(arc>=first)&(arc<=first+6.)
    k=np.abs(route.reference.kappa_ref[mask])
    if not len(k):raise ValueError('No static geometry in entry window')
    caps=np.minimum.reduce([np.full_like(k,reference_speed),
        np.sqrt(vehicle['maximum_lateral_acceleration_mps2']/np.maximum(k,1e-12)),
        vehicle['maximum_yaw_rate_rad_s']/np.maximum(k,1e-12)])
    target=float(caps.min())
    reaction=.2;margin=5.
    nominal=bounded_braking_distance(reference_speed,0.,target)+reference_speed*reaction+margin
    entry=max(0.,first-nominal)
    return dict(mode='STATIC_CONFLICT_ENTRY_WITH_CAUSAL_EARLY_TAKEOVER_V1',
        first_static_conflict_station_m=first,local_geometry_window_m=6.,
        crossing_geometric_speed_mps=target,reference_speed_mps=reference_speed,
        comfortable_deceleration_mps2=2.,jerk_mps3=5.,reaction_time_s=reaction,
        margin_m=margin,nominal_braking_preview_m=nominal,entry_station_m=entry,
        entry_xy_m=list(route.point(entry)),
        basis='Static hypothetical crossing stations + static R0 curvature + declared feedback limits; no actor future')


def entry_reason(state, station, context, assessments, policy):
    if context['final_belief']>0 or context.get('valid_hidden_path_ids'):
        return 'CAUSAL_HIDDEN_RISK_OR_VALID_CONFLICT'
    if any(r['hard_stop_required'] or r['predicted_conflict'] for r in assessments):
        return 'CURRENT_LAWFUL_EXPLICIT_CONFLICT'
    if station>=policy['entry_station_m']-1e-8:return 'PREDECLARED_STATIC_ENTRY'
    distance=bounded_braking_distance(state.v,state.a,policy['crossing_geometric_speed_mps'],
        policy['comfortable_deceleration_mps2'],policy['jerk_mps3'])
    distance+=state.v*policy['reaction_time_s']+policy['margin_m']
    if policy['first_static_conflict_station_m']-station<=distance:
        return 'ACTUAL_STATE_BRAKING_PREVIEW'
    return None


def state_signature(state):
    return hashlib.sha256(json.dumps(asdict(state),sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def plan_within_budget(plan, limit):
    elapsed=plan.get('transport_wall_s',plan.get('wall_time_s'))
    return elapsed is not None and math.isfinite(elapsed) and 0<=elapsed<=limit
