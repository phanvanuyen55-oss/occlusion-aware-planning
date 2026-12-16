"""Causal opt-in activation of backup low-speed and stopping objectives.

Inputs are current legal CV assessments and geometry-valid hidden-path beliefs.
This module has no scene, original-ego trajectory or future-actor reader.
"""
from __future__ import annotations
import math
from planning_control.paper_risk_inference import validate_planner_risk

MODE='VALID_CONFLICT_REFERENCE_BLEND_V1'
DEFAULT=dict(enabled=True,mode=MODE,maximum_target_age_s=.5)


def resolve(value,request):
    if value is None or value.get('enabled') is False:return None
    if set(value)!=set(DEFAULT) or value['enabled'] is not True or value['mode']!=MODE:
        raise ValueError('Unsupported backup-speed policy')
    age=value['maximum_target_age_s']
    if isinstance(age,bool) or not isinstance(age,(int,float)) or not math.isfinite(age) or age<=0:
        raise ValueError('backup_speed_policy.maximum_target_age_s must be positive and finite')
    for key in ('kinematic_consistency','candidate_validation','execution_validation'):
        if not request.get(key,{}).get('enabled'):
            raise ValueError('Backup-speed policy requires existing bicycle and independent validation')
    if (request.get('obb_nlp_constraints') or {}).get('mode')!='OBB_CONSTRAINED_NLP_V1':
        raise ValueError('Preserve hard OBB constraints for both branches')
    if not request.get('enable_risk_inference'):
        raise ValueError('Backup-speed policy requires causal method risk context')
    return dict(value)


def clip(x):return min(1.,max(0.,float(x)))


def evaluate(packet,context,predictions,assessments,options,planner,explicit,topology,*,max_risk_age_s=.061):
    now=float(packet.source_time_s)
    if not math.isfinite(now) or context is None:
        raise ValueError('Missing finite causal backup-conflict inputs')
    validate_planner_risk(context,now,max_age_s=max_risk_age_s)
    if 'valid_hidden_path_ids' not in context:
        raise ValueError('Backup-speed policy requires geometry-valid hidden path IDs')
    valid=list(context['valid_hidden_path_ids'])
    active=[key for key in valid if context['path_beliefs'][key]>0.]
    hidden=max((context['path_beliefs'][key] for key in active),default=0.)
    if not 0<=hidden<=1:raise ValueError('Invalid active hidden belief')
    # Retain the inherited hidden stopping severity. The new activation is a
    # separate parameter; absence of conflict never means unconditional crawl.
    bg=clip((hidden-planner['fallback_stop_belief_threshold'])/max(1-planner['fallback_stop_belief_threshold'],1e-3))
    eg=clip((context['evidence_max']-planner['fallback_stop_abnormal_threshold'])/max(1-planner['fallback_stop_abnormal_threshold'],1e-3))
    dlos=float(topology.d_los)
    if not math.isfinite(dlos) or dlos<0:raise ValueError('Invalid causal d_los input')
    dg=clip((planner['fallback_stop_dlos_start']-dlos)/max(planner['fallback_stop_dlos_start']-planner['fallback_stop_dlos_full'],1e-3))
    hidden_severity=clip(max(bg*dg+eg*dg,planner['fallback_stop_gate_floor'])) if active else 0.
    activation=float(hidden);stop=float(hidden)*hidden_severity
    explicit_ids=[];hard_stop_ids=[];ignored_stale=[]
    by_id={p['original_id']:p for p in predictions}
    for a in assessments:
        key=a['original_id'];p=by_id.get(key)
        if p is None:raise ValueError('Assessment without a lawful CV prediction')
        stamp=float(p['last_measurement_time_s'])
        if not math.isfinite(stamp) or stamp>now+1e-7:raise ValueError('Future/nonfinite target measurement')
        if now-stamp>options['maximum_target_age_s']+1e-7:
            ignored_stale.append(key);continue
        distance=float(a['min_predicted_distance'])
        current=float(a['current_distance'])
        if not all(math.isfinite(v) and v>=0 for v in (distance,current)):
            raise ValueError('Invalid explicit conflict geometry')
        if not (a['predicted_conflict'] or a['hard_stop_required']):continue
        explicit_ids.append(key);activation=1.
        if a['hard_stop_required']:
            hard_stop_ids.append(key);stop=1.
        else:
            severity=clip((explicit.conflict_distance-distance)/max(explicit.conflict_distance-explicit.hard_stop_distance,1e-3))
            stop=max(stop,severity)
    if not 0<=stop<=activation<=1:raise ValueError('Invalid backup objective weights')
    return dict(mode=MODE,source_time_s=now,risk_source_time_s=context['source_time_s'],risk_update_id=context['update_id'],
        valid_hidden_path_ids=valid,active_hidden_path_ids=active,hidden_activation_weight=float(hidden),
        hidden_stop_severity=hidden_severity,explicit_conflict_ids=explicit_ids,explicit_hard_stop_ids=hard_stop_ids,
        ignored_stale_explicit_ids=ignored_stale,activation_weight=activation,stop_weight=stop,
        reason='NO_EFFECTIVE_CONFLICT_NORMAL_REFERENCE' if activation==0 else 'EXPLICIT_CV_CONFLICT' if explicit_ids else 'VALID_HIDDEN_PATH_RISK',
        normal_reference_weight=1-activation,
        stopping_semantics='Inherited hidden risk/evidence/d_los severity; explicit hard-stop overrides to one',
        gate_semantics='Objective weights only; collision/dynamics/shared-prefix constraints remain active')
