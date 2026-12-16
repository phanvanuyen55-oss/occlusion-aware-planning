"""Opt-in separation of reference, experimental policy cap and physical cap.

Only ego state, clock and frozen actuator limits enter this module. The single
episode clock survives failed solves; a new planning cycle cannot renew grace.
The initial overspeed construction is deliberately limited to the audited zero
initial acceleration example. Unsupported initialization is explicit, not zeroed.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json,math
from planning_control.longitudinal_jerk import jerk_bounds,jerk_excess

SCHEMA=dict(enabled=bool,reference_speed_mps=float,policy_speed_limit_mps=float,
    physical_speed_limit_mps=float,speed_tolerance_mps=float,time_tolerance_s=float,
    transition=dict(mode=str,duration_s=float),
    sources=dict(reference=str,policy=str,physical=str,initial_acceleration=str,previous_control=str))
MODE='GRID_ALIGNED_ZERO_ACCELERATION_RAMP'


def resolve_speed_policy(value,vehicle,planner,kinematic,validation):
    if value is None or value.get('enabled') is False:return None
    if value.get('enabled') is not True:raise ValueError('speed_constraint_policy.enabled must be boolean')
    def shape(v,s,p):
        if not isinstance(v,dict) or set(v)!=set(s):raise ValueError(p+': missing/unknown fields')
        for k,t in s.items():
            if isinstance(t,dict):shape(v[k],t,p+'.'+k)
            elif t is float:
                if isinstance(v[k],bool) or not isinstance(v[k],(int,float)) or not math.isfinite(v[k]):raise ValueError(p+'.'+k+': finite number required')
            elif type(v[k]) is not t:raise ValueError(p+'.'+k+': wrong type')
    shape(value,SCHEMA,'speed_constraint_policy')
    if not kinematic or not kinematic.get('enabled') or not validation or not validation.get('enabled'):
        raise ValueError('Speed policy requires the opt-in consistent bicycle and candidate checker')
    physical=value['physical_speed_limit_mps']
    if physical!=vehicle['maximum_speed_mps']:raise ValueError('Physical speed limit must match existing vehicle configuration')
    if not 0<value['reference_speed_mps']<=physical or not 0<value['policy_speed_limit_mps']<=physical:
        raise ValueError('Independent reference and explicit policy cap must be inside the physical domain')
    if value['speed_tolerance_mps']!=validation['speed_tolerance_mps']:
        raise ValueError('Use the existing candidate speed tolerance')
    if value['time_tolerance_s']!=1e-7:raise ValueError('Use the frozen1e-7 source-time alignment tolerance')
    if value['transition']['mode']!=MODE or value['transition']['duration_s']<=0:
        raise ValueError('Unsupported finite initial-speed transition')
    steps=value['transition']['duration_s']/planner['dt']
    if abs(steps-round(steps))>1e-9:raise ValueError('Transition deadline must align with the existing endpoint grid')
    if any(not v.strip() for v in value['sources'].values()):raise ValueError('All speed and initialization sources must be explicit')
    return json.loads(json.dumps(value))


def zero_acceleration_witness(v0,a0,cap,duration,H,h,amin,amax,J,tol,*,jerk_policy=None):
    if a0!=0.:
        return dict(valid=False,reason='UNSUPPORTED_NONZERO_INITIAL_ACCELERATION_NOT_REPLACED',initial_acceleration=a0)
    n=round(duration/H);m=round(H/h)
    if n<1 or m<1 or abs(m*h-H)>1e-10:return dict(valid=False,reason='INVALID_DISCRETE_GRID')
    # Maximal admissible nonpositive endpoint envelope with a0=aN=0.
    if jerk_policy is None:unit=[-min(-amin,J*k*H,J*(n-k)*H) for k in range(1,n+1)]
    else:
        lower,upper=jerk_bounds(J,jerk_policy)
        unit=[-min(-amin,-lower*k*H,upper*(n-k)*H) for k in range(1,n+1)]
    area=H*sum(-x for x in unit);drop=v0-cap
    if area<=0 or drop>area+tol:
        return dict(valid=False,reason='FIXED_TRANSITION_DURATION_INSUFFICIENT_FOR_THIS_WITNESS',
            required_drop_mps=drop,maximum_grid_drop_mps=area)
    ep=[x*drop/area for x in unit];v=v0;a=a0;times=[0.];speeds=[v];acc=[a];jerks=[None]
    for k,end in enumerate(ep):
        begin=a
        for j in range(1,m+1):
            previous=a;a=begin+(end-begin)*j/m;v+=a*h
            times.append((k*m+j)*h);speeds.append(v);acc.append(a);jerks.append((a-previous)/h)
    valid=(min(speeds)>=-tol and min(acc)>=amin-tol and max(acc)<=amax+tol and
        (max(abs(x) for x in jerks[1:])<=J+tol if jerk_policy is None else
         max(jerk_excess(x,J,jerk_policy) for x in jerks[1:])<=tol) and abs(speeds[-1]-cap)<=tol and abs(acc[-1])<=tol)
    return dict(valid=valid,reason='BOUNDED_DISCRETE_LONGITUDINAL_WITNESS' if valid else 'WITNESS_RESIDUAL_FAILURE',
        relative_times_s=times,speed_mps=speeds,acceleration_mps2=acc,jerk_mps3=jerks,
        endpoint_accelerations_mps2=ep,terminal_speed_mps=v,terminal_acceleration_mps2=a,
        maximum_absolute_jerk_mps3=max(abs(x) for x in jerks[1:]),not_a_2d_collision_free_plan=True)


@dataclass(frozen=True)
class SpeedConstraintDescriptor:
    source_time_s: float
    relative_times_s: tuple
    absolute_times_s: tuple
    effective_upper_mps: tuple
    transition_upper_mps: tuple
    reference_speed_mps: float
    policy_speed_limit_mps: float
    physical_speed_limit_mps: float
    speed_tolerance_mps: float
    time_tolerance_s: float
    episode_json: str
    input_check_json: str
    sources_json: str
    uid: str

    @classmethod
    def from_record(cls,r):
        """Recover a trusted planner descriptor without starting a new episode."""
        payload=dict(source_time_s=r['source_time_s'],absolute_times_s=r['absolute_times_s'],effective_upper_mps=r['effective_upper_mps'],
            reference_speed_mps=r['reference_speed_mps'],policy_speed_limit_mps=r['policy_speed_limit_mps'],
            physical_speed_limit_mps=r['physical_speed_limit_mps'],speed_tolerance_mps=r['speed_tolerance_mps'],episode=r['episode'])
        digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if digest!=r['uid']:raise ValueError('Speed descriptor fingerprint mismatch')
        times=tuple(r['relative_times_s']);absolute=tuple(r['absolute_times_s']);upper=tuple(r['effective_upper_mps'])
        if len(times)<2 or len(times)!=len(absolute) or len(times)!=len(upper):raise ValueError('Malformed speed descriptor grid')
        if any(not math.isfinite(x) or not 0<=x<=r['physical_speed_limit_mps'] for x in upper):raise ValueError('Invalid effective speed bounds')
        if any(abs(a-r['source_time_s']-t)>r['time_tolerance_s'] for a,t in zip(absolute,times)):
            raise ValueError('Speed descriptor absolute time mismatch')
        return cls(float(r['source_time_s']),times,absolute,upper,tuple(r['transition_upper_mps']),
            r['reference_speed_mps'],r['policy_speed_limit_mps'],r['physical_speed_limit_mps'],r['speed_tolerance_mps'],r['time_tolerance_s'],
            json.dumps(r['episode']),json.dumps(r['input_check']),json.dumps(r['sources']),digest)

    def upper_at_relative(self,t):
        h=self.relative_times_s[1];k=round(t/h)
        if not 0<=k<len(self.relative_times_s) or abs(self.relative_times_s[k]-t)>self.time_tolerance_s:
            raise ValueError('Candidate speed check does not match trusted fine-node time grid')
        return self.effective_upper_mps[k]

    def validate_grid(self,anchor,times):
        if abs(anchor-self.source_time_s)>self.time_tolerance_s or len(times)!=len(self.relative_times_s):
            raise ValueError('Speed descriptor anchor/grid differs from prediction check context')
        if max(abs(float(t)-q) for t,q in zip(times,self.relative_times_s))>self.time_tolerance_s:
            raise ValueError('Speed descriptor fine time grid mismatch')

    def to_record(self):
        return dict(uid=self.uid,source_time_s=self.source_time_s,relative_times_s=list(self.relative_times_s),
            absolute_times_s=list(self.absolute_times_s),effective_upper_mps=list(self.effective_upper_mps),
            transition_upper_mps=list(self.transition_upper_mps),reference_speed_mps=self.reference_speed_mps,
            policy_speed_limit_mps=self.policy_speed_limit_mps,physical_speed_limit_mps=self.physical_speed_limit_mps,
            speed_tolerance_mps=self.speed_tolerance_mps,time_tolerance_s=self.time_tolerance_s,
            episode=json.loads(self.episode_json),input_check=json.loads(self.input_check_json),sources=json.loads(self.sources_json),
            same_descriptor_for_both_branches=True,lower_speed_mps=0.,no_initial_state_clipping=True)


def speed_input_check(state,upper,H,h,amin,J,physical,tol,*,jerk_policy=None):
    """A necessary lower reachability bound only, not general NLP feasibility."""
    issues=[]
    if state.v < -tol or state.v>physical+tol:
        issues.append(dict(reason='INITIAL_SPEED_OUTSIDE_PHYSICAL_DOMAIN',relative_time_s=0.,value=state.v,upper=physical))
    v=state.v;a=state.a;m=round(H/h);bounds=[v]
    for k in range((len(upper)-1)//m):
        end=max(amin,a-J*H if jerk_policy is None else a+jerk_bounds(J,jerk_policy)[0]*H);begin=a
        for j in range(1,m+1):
            an=begin+(end-begin)*j/m;v+=an*h;bounds.append(v)
        a=end
    for i,(lower,cap) in enumerate(zip(bounds[1:],upper[1:]),1):
        if lower>cap+tol:
            issues.append(dict(reason='PROVEN_SPEED_UPPER_BELOW_MIN_REACHABLE_SPEED',relative_time_s=i*h,
                minimum_reachable_speed_mps=lower,upper_mps=cap,unavoidable_residual_mps=lower-cap))
    return dict(status='PROVEN_SPEED_SUBCONSTRAINT_CONFLICT' if issues else 'NO_PROVEN_SPEED_SUBCONSTRAINT_CONFLICT',
        issues=issues,first_issue=issues[0] if issues else None,
        minimum_speed_lower_bound_mps=bounds,general_nlp_feasibility='NOT_DETERMINED',
        solver_failure_does_not_imply_infeasibility=True)


class FiniteSpeedPolicy:
    """One immutable initial episode per adapter; failed solves do not reset it."""
    def __init__(self,config,vehicle,planner,J,*,jerk_policy=None):
        self.config=config;self.vehicle=vehicle;self.planner=planner;self.J=J
        self.jerk_policy=jerk_policy
        self.episode=None;self.descriptor_builds=0

    def describe(self,state,now,N,H,h):
        c=self.config;cap=c['policy_speed_limit_mps'];tol=c['speed_tolerance_mps']
        amin=max(self.planner['a_min'],self.vehicle['minimum_acceleration_mps2'])
        amax=min(self.planner['a_max'],self.vehicle['maximum_acceleration_mps2'])
        physical=c['physical_speed_limit_mps'];duration=c['transition']['duration_s']
        if self.episode is None:
            needed=state.v>cap+tol
            witness=(zero_acceleration_witness(state.v,state.a,cap,duration,H,h,amin,amax,self.J,tol,jerk_policy=self.jerk_policy)
                if needed and -tol<=state.v<=physical+tol else None)
            active=bool(needed and witness and witness['valid'])
            self.episode=dict(initialization_time_s=float(now),activation_time_s=float(now) if active else None,
                deadline_time_s=float(now+duration) if active else None,initial_speed_mps=state.v,
                initial_acceleration_mps2=state.a,previous_actual_control_status=c['sources']['previous_control'],
                activated=active,witness=witness,status='FINITE_TRANSITION' if active else 'NO_TRANSITION_REQUIRED' if not needed else 'TRANSITION_NOT_CONSTRUCTED',
                reset_on_replan=False,reset_on_solver_failure=False)
        if now<self.episode['initialization_time_s']-c['time_tolerance_s']:raise ValueError('Speed policy clock cannot go backward')
        episode=self.episode;times=tuple(i*h for i in range(N*round(H/h)+1));absolute=tuple(now+t for t in times)
        def upper(t):
            if not episode['activated'] or t>=episode['deadline_time_s']-c['time_tolerance_s']:return cap
            rel=max(0.,t-episode['activation_time_s']);w=episode['witness'];index=min(len(w['speed_mps'])-2,int(rel/h))
            alpha=min(1.,max(0.,(rel-w['relative_times_s'][index])/h))
            return max(cap,w['speed_mps'][index]*(1-alpha)+w['speed_mps'][index+1]*alpha)
        transition=tuple(upper(t) for t in absolute);effective=tuple(min(physical,x) for x in transition)
        precheck=speed_input_check(state,effective,H,h,amin,self.J,physical,tol,jerk_policy=self.jerk_policy)
        payload=dict(source_time_s=now,absolute_times_s=absolute,effective_upper_mps=effective,
            reference_speed_mps=c['reference_speed_mps'],policy_speed_limit_mps=cap,physical_speed_limit_mps=physical,
            speed_tolerance_mps=tol,episode=episode)
        uid=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.descriptor_builds+=1
        return SpeedConstraintDescriptor(float(now),times,absolute,effective,transition,c['reference_speed_mps'],cap,physical,tol,c['time_tolerance_s'],
            json.dumps(episode),json.dumps(precheck),json.dumps(c['sources']),uid)
