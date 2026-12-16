"""Explicit case-only validity bound for backward measured-velocity differences.

The original differentiator, numerical tolerances and all evidence/Bayes formulas
are unchanged. Missing policy means the original absolute configured bound.
"""
from copy import deepcopy
import math


TIMING_SCHEMA = {
    'mode': str, 'source_interval_s': float, 'interval_multiplier': float,
    'interval_tolerance_s': float, 'duplicate_tolerance_s': float,
    'source_basis': str,
}


def resolve_evidence_timing(config, source_dt_s, policy=None):
    result = deepcopy(config)
    old = float(config['maximum_derivative_gap_s'])
    info = dict(mode='LEGACY_ABSOLUTE_CONFIGURED_LIMIT',
                source_interval_s=source_dt_s, interval_multiplier=None,
                interval_tolerance_s=1e-8, duplicate_tolerance_s=1e-9,
                previous_configured_limit_s=old, effective_limit_s=old,
                source_basis='Original referenced risk configuration; no timing override')
    if policy is None:
        return result, info
    if set(policy) != set(TIMING_SCHEMA):
        raise ValueError('evidence_timing: missing or unsupported field')
    if policy['mode'] != 'SOURCE_INTERVAL_MULTIPLIER':
        raise ValueError('Unsupported evidence_timing.mode')
    normal, gamma = policy['source_interval_s'], policy['interval_multiplier']
    if not all(math.isfinite(x) for x in (normal, gamma)) or normal <= 0 or gamma < 1:
        raise ValueError('Evidence source interval must be positive and multiplier >=1')
    if abs(normal-source_dt_s) > 1e-9:
        raise ValueError('evidence_timing.source_interval_s differs from source timestamp contract')
    # These are the actual existing differentiator constants. This task does
    # not silently change duplicate handling or numerical boundary tolerance.
    if policy['interval_tolerance_s'] != 1e-8 or policy['duplicate_tolerance_s'] != 1e-9:
        raise ValueError('Changing original evidence numerical tolerances is not supported')
    if not policy['source_basis'].strip():
        raise ValueError('Evidence sampling adaptation requires a source_basis')
    result['maximum_derivative_gap_s'] = gamma*normal
    info.update(policy, effective_limit_s=gamma*normal)
    return result, info
