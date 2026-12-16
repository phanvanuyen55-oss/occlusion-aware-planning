"""Optional signed longitudinal jerk bounds; missing config is legacy +/-J."""
from __future__ import annotations
from copy import deepcopy
import math

MODE='ASYMMETRIC_LONGITUDINAL_JERK_V1'
SCHEMA=dict(mode=str,minimum_jerk_mps3=float,maximum_jerk_mps3=float)
DEFAULT=dict(mode=MODE,minimum_jerk_mps3=-5.,maximum_jerk_mps3=3.)


def resolve_jerk_policy(value,request):
    if value is None:return None
    if not isinstance(value,dict) or set(value)!=set(SCHEMA) or value['mode']!=MODE:
        raise ValueError('Unsupported longitudinal jerk configuration')
    for k in ('minimum_jerk_mps3','maximum_jerk_mps3'):
        if isinstance(value[k],bool) or not isinstance(value[k],(int,float)) or not math.isfinite(value[k]):
            raise ValueError('Finite numeric jerk bound required: '+k)
    if not value['minimum_jerk_mps3']<0.<value['maximum_jerk_mps3']:
        raise ValueError('Signed jerk interval must contain zero in its interior')
    if not request.get('kinematic_consistency',{}).get('enabled'):
        raise ValueError('Signed jerk policy requires the JH bicycle generation/checking path')
    if not request.get('execution_validation',{}).get('enabled'):
        raise ValueError('Signed jerk policy requires the matching final execution checks')
    return deepcopy(value)


def jerk_bounds(legacy_limit,policy=None):
    if policy is None:return -legacy_limit,legacy_limit
    return policy['minimum_jerk_mps3'],policy['maximum_jerk_mps3']


def acceleration_interval(previous,dt,legacy_limit,policy=None):
    if policy is None:
        # Preserve the original arithmetic for every frozen legacy request.
        return previous-legacy_limit*dt,previous+legacy_limit*dt
    lower,upper=jerk_bounds(legacy_limit,policy)
    return previous+lower*dt,previous+upper*dt


def jerk_excess(value,legacy_limit,policy=None):
    if policy is None:return max(0.,abs(value)-legacy_limit)
    lower,upper=jerk_bounds(legacy_limit,policy)
    return max(0.,lower-value,value-upper)
