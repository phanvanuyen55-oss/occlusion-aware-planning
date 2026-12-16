"""Opt-in JH700 scene-time intervention, not an autonomous clearance claim.

Inputs are the current planning anchor, static route station interval and lawful
CV states. No scene, future trajectory, departure table or risk memory API.
"""
from __future__ import annotations
from copy import deepcopy
import math
from planning_control.oncoming_yield import OncomingYield,DEFAULT

MODE='JH700_WAIT_BOUNDARY_SCHEDULE_V1'
METHODS=('reactive_only','worst_case_hidden','no_hocbf','full')
FIELDS={'mode','method_key','junction_release_source_s','global_disable_source_s',
        'junction_region_id','junction_station_interval_m','clock_policy','threshold_comparison'}


def resolve(value,request=None):
    if value is None:return None
    if not isinstance(value,dict) or set(value)!=FIELDS or value['mode']!=MODE:
        raise ValueError('Invalid wait-boundary schedule configuration')
    if value['method_key'] not in METHODS:raise ValueError('Unknown scheduled method')
    if value['clock_policy']!='CURRENT_PLANNING_ANCHOR_ONLY_NO_EVENT_REPLAN':raise ValueError('Unsupported schedule clock')
    if value['threshold_comparison']!='STRICTLY_AFTER':raise ValueError('Unsupported threshold comparison')
    for k in ('junction_release_source_s','global_disable_source_s'):
        if isinstance(value[k],bool) or not isinstance(value[k],(int,float)) or not math.isfinite(value[k]):
            raise ValueError('Finite source-time threshold required')
    if value['junction_release_source_s']>=value['global_disable_source_s']:raise ValueError('Schedule thresholds out of order')
    interval=value['junction_station_interval_m']
    if (not isinstance(interval,list) or len(interval)!=2 or
        any(isinstance(s,bool) or not isinstance(s,(int,float)) or not math.isfinite(s) for s in interval) or
        not 0<=interval[0]<interval[1]):raise ValueError('Invalid frozen route station interval')
    if not isinstance(value['junction_region_id'],str) or not value['junction_region_id'].strip():raise ValueError('Region ID required')
    if request is not None and bool(request.get('reactive_only'))!=(value['method_key']=='reactive_only'):
        raise ValueError('Scheduled method and actual reactive switch disagree')
    return deepcopy(value)


def effective_request(request):
    schedule=resolve(request.get('wait_boundary_schedule'),request)
    if schedule is None:return request
    result=deepcopy(request)
    if schedule['method_key']=='reactive_only':result['oncoming_yield']=None
    return result


def region_for_station(station,schedule):
    lo,hi=schedule['junction_station_interval_m']
    return schedule['junction_region_id'] if lo<=max(0.,float(station))<=hi else 'OUTSIDE_JUNCTION'


class ScheduledOncomingYield(OncomingYield):
    def __init__(self,route,geometry_config,schedule):
        super().__init__(route,geometry_config or DEFAULT)
        self.schedule=resolve(schedule);self.last_anchor=None
        if self.schedule['junction_station_interval_m'][1]>route.length:raise ValueError('Scheduled region exceeds frozen route')
        self.junction_disabled=False;self.global_disabled=False
        self.junction_effective_s=None;self.global_effective_s=None
        self.suppressed=[]
        self.masked_samples=0;self.masked_ids=set()
        self.reactive_effective_s=None

    def _station_allowed(self,station,prediction):
        allowed=not (self.junction_disabled and
            region_for_station(station-self.cfg['holding_clearance_m'],self.schedule)==self.schedule['junction_region_id'])
        if not allowed:
            self.masked_samples+=1;self.masked_ids.add(prediction['original_id'])
        return allowed

    def _filter_conflicts(self,conflicts):
        accepted=[]
        for item in conflicts:
            item=dict(item,boundary_region=region_for_station(item['stop_station_m'],self.schedule))
            if self.junction_disabled and item['boundary_region']==self.schedule['junction_region_id']:
                self.suppressed.append(item)
            else:accepted.append(item)
        return accepted

    def _inactive(self,reason):
        self.wall=None;self.clear_count=0
        return dict(mode=MODE,active=False,wall=None,conflicts=[],clear_cycles=0,
            release_clear_cycles=self.cfg['release_clear_cycles'],current_footprint_wall_residual_m=0.,
            activation=reason,information='USER_SCENE_TIME_INTERVENTION_NOT_AUTONOMOUS_CLEARANCE',
            configuration=dict(self.cfg),safety_claim='NO_ADDED_SAFETY_GUARANTEE')

    def update_at(self,state,predictions,source_time_s):
        if isinstance(source_time_s,bool) or not math.isfinite(source_time_s):raise ValueError('Finite planning source anchor required')
        now=float(source_time_s)
        if self.last_anchor is not None and now<=self.last_anchor:raise ValueError('One increasing anchor per planning cycle required')
        self.last_anchor=now;self.suppressed=[];self.masked_samples=0;self.masked_ids=set()
        s=self.schedule;previous=deepcopy(self.wall)
        reactive=s['method_key']=='reactive_only'
        if reactive and self.reactive_effective_s is None:self.reactive_effective_s=now
        if now>s['junction_release_source_s']:
            self.junction_disabled=True
            if self.junction_effective_s is None:self.junction_effective_s=now
        if now>s['global_disable_source_s']:
            self.global_disabled=True
            if self.global_effective_s is None:self.global_effective_s=now
        released=None
        if reactive:context=self._inactive('REACTIVE_WAIT_BOUNDARY_DISABLED')
        elif self.global_disabled:
            context=self._inactive('GLOBAL_SOURCE_TIME_DISABLED')
            if previous is not None:released='GLOBAL_SOURCE_TIME_CUTOFF'
        else:
            if self.junction_disabled and self.wall is not None and region_for_station(self.wall['stop_station_m'],s)==s['junction_region_id']:
                self.wall=None;self.clear_count=0;released='JUNCTION_SOURCE_TIME_CUTOFF'
            context=super().update(state,predictions)
            if released and not context['active']:self.clear_count=0;context['clear_cycles']=0
            if previous is not None and not context['active'] and released is None:released='ORIGINAL_CLEAR_CONFIRMATION'
        context['mode']=MODE
        context['information']='USER_SCENE_TIME_INTERVENTION_PLUS_LAWFUL_CV_NOT_AUTONOMOUS_CLEARANCE'
        context['wait_boundary_schedule']=dict(s,source_time_s=now,
            boundary_region=None if not context['active'] else region_for_station(context['wall']['stop_station_m'],s),
            previous_boundary_region=None if previous is None else region_for_station(previous['stop_station_m'],s),
            junction_relock_forbidden=self.junction_disabled or reactive,
            all_relock_forbidden=self.global_disabled or reactive,
            junction_actual_effective_source_s=self.junction_effective_s,
            global_actual_effective_source_s=self.global_effective_s,
            reactive_actual_disabled_source_s=self.reactive_effective_s,
            release_reason=released or ('REACTIVE_DISABLED_FROM_INITIALIZATION' if reactive else None),
            decision_reason=('REACTIVE_DISABLED' if reactive else 'GLOBAL_CUTOFF' if self.global_disabled else
                'JUNCTION_REGION_PERMANENTLY_MASKED' if self.junction_disabled else 'ORIGINAL_GEOMETRIC_RULE'),
            suppressed_junction_conflicts=self.suppressed,
            masked_junction_station_samples=self.masked_samples,masked_junction_actor_ids=sorted(self.masked_ids),
            wall_constraint_enabled=bool(context['active']),terminal_stop_enabled=bool(context['active']),
            wall_and_terminal_groups_built=not reactive,
            timed_intervention=True,future_truth_used=False)
        return context


def execution_context(plan,request):
    """Defend against a stale held wall using the PLAN anchor, not forecast time."""
    context=plan.get('autonomous_yield')
    schedule=resolve(request.get('wait_boundary_schedule'),request)
    if schedule is None or context is None:return context
    now=float(plan['source_time_s']);reactive=schedule['method_key']=='reactive_only'
    forbidden=reactive or now>schedule['global_disable_source_s']
    if context.get('active') and now>schedule['junction_release_source_s']:
        forbidden|=region_for_station(context['wall']['stop_station_m'],schedule)==schedule['junction_region_id']
    if not forbidden:return context
    if not context.get('active') and context.get('wall') is None and context.get('clear_cycles',0)==0:return context
    result=deepcopy(context)
    result.update(active=False,wall=None,conflicts=[],clear_cycles=0)
    result['execution_schedule_suppressed_stale_boundary']=bool(context.get('active'))
    metadata=deepcopy(context.get('wait_boundary_schedule',{}));metadata.update(schedule)
    metadata.update(source_time_s=now,
        wall_constraint_enabled=False,terminal_stop_enabled=False,
        decision_reason='EXECUTION_PLAN_ANCHOR_SCHEDULE_SUPPRESSION',
        wall_and_terminal_groups_built=not reactive,
        junction_relock_forbidden=reactive or now>schedule['junction_release_source_s'],
        all_relock_forbidden=reactive or now>schedule['global_disable_source_s'])
    result['wait_boundary_schedule']=metadata
    return result
