"""Opt-in JH model-consistency branch. Original 398 solver stays untouched.

The original two-branch stage/terminal objectives are evaluated on the
executor's geometry-centre bicycle rollout. Decisions are acceleration and
steering ENDPOINTS on the original .1s grid, linearly advanced on .01s steps.
This is a dynamics/actuator interface correction, not a new risk/selection policy.
"""
from __future__ import annotations
from dataclasses import asdict
import math
import json
import time
import numpy as np
from planning_control.longitudinal_jerk import (
    resolve_jerk_policy,jerk_bounds,acceleration_interval,jerk_excess)

SCHEMA=dict(enabled=bool,model=str,integration_step_s=float,
            numerical_residual_tolerance=float,warm_start_mode=str,retain_solver_diagnostics=bool)
MODEL='GEOMETRY_CENTRE_BICYCLE_V1'
STATE_COLUMNS=['center_x_m','center_y_m','speed_mps','body_yaw_rad','steering_rad','slip_angle_rad','acceleration_mps2']
SOLVER_OPTIONS_SCHEMA=dict(maximum_iterations=int)


def resolve_solver_options(value,request):
    """Optional IPOPT iteration budget; absent requests retain the frozen30."""
    if value is None:return None
    if not isinstance(value,dict) or set(value)!=set(SOLVER_OPTIONS_SCHEMA):
        raise ValueError('Unsupported NLP solver options')
    limit=value['maximum_iterations']
    if isinstance(limit,bool) or not isinstance(limit,int) or limit<1:
        raise ValueError('maximum_iterations must be a positive integer')
    if not request.get('kinematic_consistency',{}).get('enabled'):
        raise ValueError('NLP iteration budget requires JHBicycleSolver')
    return dict(value)


def resolve_consistency(value,case):
    if value is None:return None
    if not value['enabled']:return dict(value)
    if case['case']['adapter']!='jh_package_v1':raise ValueError('Bicycle consistency is validated only for JH adapter')
    if value['model']!=MODEL or value['warm_start_mode']!='ELAPSED_TIME_ENDPOINT_INTERPOLATION':raise ValueError('Unsupported model/warm-start policy')
    if value['integration_step_s']!=case['time']['control_max_step_s']:raise ValueError('Bicycle integration must equal actual control step')
    if value['numerical_residual_tolerance']!=case['candidate_validation']['control_tolerance']:raise ValueError('Use the existing control residual tolerance')
    if not case['candidate_validation']['enabled']:raise ValueError('Consistent model requires existing candidate checks')
    if not value['retain_solver_diagnostics']:raise ValueError('Solver failure evidence must be retained')
    return dict(value)


def rollout_bicycle(initial,endpoints,dt,h,vehicle):
    """Numeric formula matching propagate(), with no route projection/reader.

    Raw controls are not silently clipped. Normalization, if any, is separate
    and bounded by the existing numerical tolerance, with raw values logged.
    """
    v=vehicle;r=v['rear_axle_to_center_fraction'];lr=v['wheelbase_m']*r
    sub=int(round(dt/h))
    if sub<1 or abs(sub*h-dt)>1e-10:raise ValueError('Prediction grid must contain exact integration substeps')
    s=np.array([initial.x,initial.y,initial.v,initial.phi,initial.steering,initial.slip_angle,initial.a],float)
    states=[s.copy()];controls=[];motion=[]
    for ae,de in np.asarray(endpoints):
        a0,d0=s[6],s[4]
        for j in range(1,sub+1):
            a=a0+(ae-a0)*j/sub;d=d0+(de-d0)*j/sub
            beta=math.atan(r*math.tan(d));nv=float(np.clip(s[2]+a*h,0.,v['maximum_speed_mps']))
            w=nv/lr*math.sin(beta);psi=s[3]+w*h+beta
            s=np.array([s[0]+nv*math.cos(psi)*h,s[1]+nv*math.sin(psi)*h,nv,s[3]+w*h,d,beta,a])
            states.append(s.copy());controls.append([a,d]);motion.append((psi-(states[-2][3]+states[-2][5]))/h)
    return dict(model=MODEL,state_columns=STATE_COLUMNS,integration_step_s=h,
        relative_times_s=(np.arange(len(states))*h).tolist(),states=np.asarray(states).tolist(),
        execution_controls=np.asarray(controls).tolist(),motion_rates_radps=motion,
        endpoint_controls=np.asarray(endpoints).tolist(),endpoint_control_columns=['acceleration_mps2','steering_rad'])


def normalize_endpoints(raw,initial,vehicle,dt,jerk,tol,*,jerk_policy=None):
    """Only repair floating-point-sized actuator-bound residuals; not a filter."""
    answer=[];changes=[];a,d=initial.a,initial.steering
    for k,(aa,dd) in enumerate(np.asarray(raw)):
        lower,upper=acceleration_interval(a,dt,jerk,jerk_policy)
        bounds=[(max(vehicle['minimum_acceleration_mps2'],lower),min(vehicle['maximum_acceleration_mps2'],upper)),
                (max(-vehicle['maximum_steering_rad'],d-vehicle['maximum_steering_rate_rad_s']*dt),min(vehicle['maximum_steering_rad'],d+vehicle['maximum_steering_rate_rad_s']*dt))]
        q=[]
        for j,u in enumerate([aa,dd]):
            z=float(np.clip(u,*bounds[j]));difference=z-float(u)
            corrected=z if abs(difference)<=tol else float(u)
            if difference:changes.append(dict(step=k,variable='acceleration' if j==0 else 'steering',raw=float(u),bounded=z,
                applied=corrected,raw_residual=abs(difference),within_numerical_tolerance=abs(difference)<=tol))
            q.append(corrected)
        a,d=q;answer.append(q)
    return np.asarray(answer),changes


def check_bicycle_motion(trajectory,initial,vehicle,planner,policy,*,speed_constraints=None):
    """Independent residual checks on every fine execution step, no clamping."""
    states=np.asarray(trajectory.get('states',[]),float);controls=np.asarray(trajectory.get('execution_controls',[]),float)
    times=np.asarray(trajectory.get('relative_times_s',[]),float);failures=[];maxima={}
    if states.shape!=(len(times),7) or controls.shape!=(len(times)-1,2) or not np.isfinite(states).all() or not np.isfinite(controls).all():
        return None,[],dict(reason='MALFORMED_BICYCLE_TRAJECTORY')
    tol=policy['control_tolerance'];r=vehicle['rear_axle_to_center_fraction'];lr=vehicle['wheelbase_m']*r
    def test(name,violation,t,limit_tolerance=None,**details):
        threshold=tol if limit_tolerance is None else limit_tolerance
        maxima[name]=max(maxima.get(name,0.),float(violation))
        if violation>threshold:failures.append(dict(reason=name,relative_time_s=float(t),residual=float(violation),tolerance=threshold,**details))
    initial_vector=np.array([initial.x,initial.y,initial.v,initial.phi,initial.steering,initial.slip_angle,initial.a])
    if np.max(abs(states[0]-initial_vector))>max(policy['position_tolerance_m'],tol):
        failures.append(dict(reason='INITIAL_ACTUAL_STATE_DISCONTINUITY',relative_time_s=0.))
    if speed_constraints is not None:
        speed_constraints.validate_grid(speed_constraints.source_time_s,times)
        test('PHYSICAL_SPEED_BOUND',max(0.,-states[0,2],states[0,2]-speed_constraints.physical_speed_limit_mps),0.,
            limit_tolerance=speed_constraints.speed_tolerance_mps,value=float(states[0,2]))
    for k,(a,d) in enumerate(controls):
        q=states[k];z=states[k+1];h=times[k+1]-times[k]
        if h<=0:return None,[],dict(reason='NONPOSITIVE_BICYCLE_GRID')
        beta=math.atan(r*math.tan(d));v=float(np.clip(q[2]+a*h,0.,vehicle['maximum_speed_mps']))
        wr=v/lr*math.sin(beta);psi=q[3]+wr*h+beta
        expected=np.array([q[0]+v*math.cos(psi)*h,q[1]+v*math.sin(psi)*h,v,q[3]+wr*h,d,beta,a])
        position=float(np.hypot(*(expected[:2]-z[:2])))
        test('BICYCLE_ROLLOUT_INCONSISTENCY',max(0.,position-policy['position_tolerance_m']+tol,
            float(np.max(abs(expected[2:]-z[2:])))),times[k+1],state_update_error=float(np.max(abs(expected-z))))
        test('ACCELERATION_BOUND',max(0.,max(planner['a_min'],vehicle['minimum_acceleration_mps2'])-a,a-min(planner['a_max'],vehicle['maximum_acceleration_mps2'])),times[k+1],value=float(a))
        test('STEERING_ANGLE_BOUND',max(0.,abs(d)-vehicle['maximum_steering_rad']),times[k+1],value=float(d))
        test('STEERING_RATE_BOUND',max(0.,abs((d-q[4])/h)-vehicle['maximum_steering_rate_rad_s']),times[k+1],value=float((d-q[4])/h))
        test('ACCELERATION_RATE_BOUND',jerk_excess((a-q[6])/h,trajectory['maximum_acceleration_rate_mps3'],
            trajectory.get('longitudinal_jerk')),times[k+1],value=float((a-q[6])/h))
        if speed_constraints is None:
            test('SPEED_BOUND',max(0.,-z[2],z[2]-min(planner['v_limit'],vehicle['maximum_speed_mps'])),times[k+1],value=float(z[2]))
        else:
            upper=speed_constraints.upper_at_relative(times[k+1])
            test('PHYSICAL_SPEED_BOUND',max(0.,-z[2],z[2]-speed_constraints.physical_speed_limit_mps),times[k+1],
                limit_tolerance=speed_constraints.speed_tolerance_mps,value=float(z[2]))
            test('POLICY_SPEED_BOUND',max(0.,z[2]-upper),times[k+1],limit_tolerance=speed_constraints.speed_tolerance_mps,
                value=float(z[2]),effective_upper_mps=upper,original_policy_excess_mps=max(0.,float(z[2])-speed_constraints.policy_speed_limit_mps))
        test('BODY_YAW_RATE_BOUND',max(0.,abs(wr)-vehicle['maximum_yaw_rate_rad_s']),times[k+1],value=float(wr))
        wm=wr+(beta-q[5])/h
        test('MOTION_RATE_BOUND',max(0.,abs(wm)-planner['omega_max']),times[k+1],value=float(wm))
        test('LATERAL_ACCELERATION_BOUND',max(0.,abs(v*wr)-vehicle['maximum_lateral_acceleration_mps2']),times[k+1],value=float(v*wr))
    return states,failures,dict(maximum_residuals=maxima,check_dt_s=float(np.max(np.diff(times))),
        numerical_corrections=trajectory.get('numerical_corrections',[]),heading='MODEL_BODY_YAW_NOT_MOTION_PROXY')


def advance_warm_start(previous,previous_initial,elapsed,initial,n,dt,vehicle,jerk,*,jerk_policy=None):
    """Interpolate controls by elapsed seconds, re-anchor rollout at actual state.

    Holding the final endpoint extends CONTROLS only; every new state is
    regenerated with the same bicycle. No old planned state overwrites ego.
    """
    if elapsed<0:raise ValueError('Planning time must increase')
    old_times=np.arange(n+1)*dt;query=elapsed+np.arange(1,n+1)*dt
    new=[]
    for branch in range(len(previous)):
        old=np.asarray(previous[branch]);anchor=[previous_initial.a,previous_initial.steering]
        values=np.vstack((anchor,old))
        shifted=np.column_stack([np.interp(query,old_times,values[:,j]) for j in range(2)])
        # Seed projection is NOT a correction of a solved trajectory. Respect
        # actuator slew from the CURRENT actual a/delta when choosing x0.
        aa,dd=initial.a,initial.steering
        for k in range(n):
            lower,upper=acceleration_interval(aa,dt,jerk,jerk_policy)
            shifted[k,0]=np.clip(shifted[k,0],max(vehicle['minimum_acceleration_mps2'],lower),min(vehicle['maximum_acceleration_mps2'],upper))
            shifted[k,1]=np.clip(shifted[k,1],max(-vehicle['maximum_steering_rad'],dd-vehicle['maximum_steering_rate_rad_s']*dt),min(vehicle['maximum_steering_rad'],dd+vehicle['maximum_steering_rate_rad_s']*dt))
            aa,dd=shifted[k]
        new.append(shifted)
    return new,dict(elapsed_s=elapsed,elapsed_grid_steps=elapsed/dt,query_times_s=query.tolist(),
        tail_control_hold_steps=int(np.sum(query>old_times[-1]+1e-10)),
        state_anchor_policy='CURRENT_ACTUAL_STATE; all states rerolled, no old state splice',
        tail_state_rule='same bicycle integration from current actual state')


def stage_cost(ca,c,x,y,v,psi,a,w,ref,target,hidden,branch,k):
    """Restored objective by default; optional causal backup-speed blending."""
    rx,ry,rh,rk=ref;ox,oy,masks=target;px,py,p,has,dlos,evidence=hidden
    lat=ca.cos(rh)*(y-ry)-ca.sin(rh)*(x-rx)
    heading=ca.atan2(ca.sin(psi-rh),ca.cos(psi-rh))
    value=c.w_smooth*(a*a+w*w)+(c.w_lat+c.w_route_lat)*lat*lat+(c.w_head+c.w_route_heading)*heading*heading
    value+=c.w_route_omega_ref*(w-v*rk)**2
    value+=c.w_exp*10*ca.sum1(masks*ca.exp(-.5*ca.sqrt((x-ox)**2+(y-oy)**2+1e-3)))
    p=ca.fmin(ca.fmax(p,0),1);has=ca.fmin(ca.fmax(has,0),1)
    evidence=ca.fmin(ca.fmax(evidence,0),1);dlos=ca.fmax(dlos,0)
    implicit=(c.w_imp*p*5*ca.exp(-.3*ca.sqrt((x-px)**2+(y-py)**2+1e-3))
              if getattr(c,'_hidden_risk_enabled',True) else 0.)
    if getattr(c,'_field_options',None):
        from conflict_field import symbolic
        implicit=5*c.w_imp*symbolic(ca,c._field_options,c._field_parameters,x,y,(k+1)*c.dt)
    if branch==0:return value+implicit+2*c.w_eff*(v-c._symbolic_v_des)**2
    value+=c.fallback_implicit_gain*implicit
    if k<c.N_s:return value+c.w_eff*(v-c._symbolic_v_des)**2
    if getattr(c,'_backup_conflict_activation',None) is not None:
        activation=ca.fmin(ca.fmax(c._backup_conflict_activation,0),1)
        stop=ca.fmin(activation,ca.fmax(c._backup_conflict_stop,0))*(k-c.N_s+1)/max(1,c.N-c.N_s)
        return (value+(1-activation)*c.w_eff*(v-c._symbolic_v_des)**2
                +(activation-stop)*c.w_eff*(v-c.fallback_min_pass_speed)**2
                +stop*c.w_stop*c.fallback_stop_gain*v*v)
    bg=ca.fmin(ca.fmax((p-c.fallback_stop_belief_threshold)/max(1-c.fallback_stop_belief_threshold,1e-3),0),1)
    eg=ca.fmin(ca.fmax((evidence-c.fallback_stop_abnormal_threshold)/max(1-c.fallback_stop_abnormal_threshold,1e-3),0),1)
    dg=ca.fmin(ca.fmax((c.fallback_stop_dlos_start-dlos)/max(c.fallback_stop_dlos_start-c.fallback_stop_dlos_full,1e-3),0),1)
    gate=has*ca.fmin(ca.fmax(bg*dg+eg*dg,c.fallback_stop_gate_floor),1)*(k-c.N_s+1)/max(1,c.N-c.N_s)
    return value+gate*c.w_stop*c.fallback_stop_gain*v*v+(1-gate)*c.w_eff*(v-c.fallback_min_pass_speed)**2


class JHBicycleSolver:
    """Original planner interface with a separately gated, consistent JH NLP."""
    def __init__(self,original,vehicle,config):
        self.original=original;self.config=original.config;self.vehicle=dict(vehicle);self.request=config
        self.reactive_only=bool(config.get('reactive_only',False))
        self.branch_count=1 if self.reactive_only else 2
        self.decision_blocks=['exploration_a','exploration_delta']+([] if self.reactive_only else ['backup_a','backup_delta'])
        self.options=config['kinematic_consistency'];self.maximum_actors=8
        self.h=self.options['integration_step_s'];self.jerk=config['strategy']['maximum_acceleration_rate_mps3']
        self.jerk_policy=resolve_jerk_policy(config.get('longitudinal_jerk'),config)
        self.iteration_limit=(resolve_solver_options(config.get('nlp_solver_options'),config) or {}).get('maximum_iterations',30)
        from planning_control.oncoming_yield import resolve as resolve_oncoming_yield
        self.oncoming_yield_options=resolve_oncoming_yield(config.get('oncoming_yield'))
        self.oncoming_yield_context=None
        self.last_stats={};self.last_call_parameters=None;self.calls=0;self.last_U_opt=None;self.previous=None
        self.prediction_package_usage=None;self.diagnostics=None
        from planning_control.obb_nlp_constraints import resolve_obb_constraints
        self.obb_options=resolve_obb_constraints(config.get('obb_nlp_constraints'),config)
        from planning_control.speed_constraint_policy import resolve_speed_policy,FiniteSpeedPolicy
        self.speed_policy_config=resolve_speed_policy(config.get('speed_constraint_policy'),vehicle,asdict(self.config),
            config.get('kinematic_consistency'),config.get('candidate_validation'))
        self.speed_manager=(FiniteSpeedPolicy(self.speed_policy_config,self.vehicle,asdict(self.config),self.jerk,jerk_policy=self.jerk_policy)
            if self.speed_policy_config is not None else None)
        self.current_speed_constraints=None
        from planning_control.route_speed_reference import resolve as resolve_route_speed
        self.route_speed_options=resolve_route_speed(config.get('route_speed_profile'),vehicle,self.config,config)
        self.route_speed_reference=None
        self.route_speed_diagnostics=None
        from planning_control.backup_speed_policy import resolve as resolve_backup_speed
        self.backup_speed_options=resolve_backup_speed(config.get('backup_speed_policy'),config)
        if self.reactive_only:self.backup_speed_options=None
        self.backup_speed_context=None
        begin=time.perf_counter();self._build();self.build_s=time.perf_counter()-begin
        self.obb=None
        if self.obb_options is not None:
            from planning_control.obb_nlp_constraints import BicycleOBBConstraints
            self.obb=BicycleOBBConstraints(self,self.obb_options)

    def _build(self):
        import casadi as ca
        c=self.config;n=c.N;dt=c.dt;sub=int(round(dt/self.h));h=dt/sub;v=self.vehicle
        if abs(h-self.h)>1e-10:raise ValueError('Prediction/integration grids disagree')
        self.sub=sub;self.P0_size=5+4*n+2+6;extra_size=1+8*(1+2*n)
        U=ca.SX.sym('bicycle_endpoint_controls',2*n*self.branch_count)
        legacy_parameter_size=self.P0_size+extra_size+3
        self.yield_parameter_offset=legacy_parameter_size
        base_parameter_size=legacy_parameter_size+(5 if self.oncoming_yield_options is not None else 0)
        self.speed_parameter_offset=base_parameter_size
        speed_parameter_size=(n*sub+1 if self.speed_manager is not None else 0)
        self.route_reference_parameter_offset=base_parameter_size+speed_parameter_size
        self.backup_parameter_offset=self.route_reference_parameter_offset+(n if self.route_speed_options is not None else 0)
        self.field_options=self.request.get('conflict_field')
        self.field_parameter_offset=self.backup_parameter_offset+(2 if self.backup_speed_options is not None else 0)
        field_size=(len(self.field_options['paths'])*(1+2*self.field_options['quadrature_points']) if self.field_options else 0)
        P=ca.SX.sym('bicycle_parameters',self.field_parameter_offset+field_size)
        offset=self.P0_size;mask=P[offset+1:offset+9]
        xx=ca.reshape(P[offset+9:offset+9+8*n],8,n);yy=ca.reshape(P[offset+9+8*n:offset+extra_size],8,n)
        body,delta,acc=P[legacy_parameter_size-3],P[legacy_parameter_size-2],P[legacy_parameter_size-1]
        r=v['rear_axle_to_center_fraction'];lr=v['wheelbase_m']*r
        g=[];lo=[];hi=[];groups=[];objective=0.
        def constraint(expr,l,u,group):g.append(expr);lo.append(l);hi.append(u);groups.append(group)
        if self.speed_manager is not None:
            constraint(P[2],0.,self.speed_policy_config['physical_speed_limit_mps'],'INITIAL_PHYSICAL_SPEED')
        # Keep the original cost function's desired-speed parameter explicit.
        from types import SimpleNamespace
        cost_cfg=SimpleNamespace(**asdict(c),_symbolic_v_des=P[4])
        if self.reactive_only:cost_cfg._hidden_risk_enabled=False
        if self.backup_speed_options is not None:
            cost_cfg._backup_conflict_activation=P[self.backup_parameter_offset]
            cost_cfg._backup_conflict_stop=P[self.backup_parameter_offset+1]
        if self.field_options:
            cost_cfg._field_options=self.field_options
            cost_cfg._field_parameters=P[self.field_parameter_offset:]
        fine_poses=[]
        for branch in range(self.branch_count):
            start=branch*2*n;aa=U[start:start+n];dd=U[start+n:start+2*n]
            x,y,speed,phi,d,a=P[0],P[1],P[2],body,delta,acc
            poses=[(x,y,phi)]
            for k in range(n):
                a0,d0=a,d;psi0=phi+ca.atan(r*ca.tan(d))
                constraint((aa[k]-a0)/dt,*jerk_bounds(self.jerk,self.jerk_policy),'ACCELERATION_RATE')
                constraint((dd[k]-d0)/dt,-v['maximum_steering_rate_rad_s'],v['maximum_steering_rate_rad_s'],'STEERING_RATE')
                for j in range(1,sub+1):
                    an=a0+(aa[k]-a0)*j/sub;dn=d0+(dd[k]-d0)*j/sub
                    beta_before=ca.atan(r*ca.tan(d));beta=ca.atan(r*ca.tan(dn))
                    speed=speed+an*h
                    wr=speed/lr*ca.sin(beta);wm=wr+(beta-beta_before)/h
                    phi=phi+wr*h;psi=phi+beta
                    x=x+speed*ca.cos(psi)*h;y=y+speed*ca.sin(psi)*h;d,a=dn,an
                    if self.obb_options is not None:poses.append((x,y,phi))
                    if self.speed_manager is None:
                        constraint(speed,0.,min(c.v_limit,v['maximum_speed_mps']),'SPEED')
                    else:
                        physical=self.speed_policy_config['physical_speed_limit_mps']
                        constraint(speed,0.,physical,'PHYSICAL_SPEED')
                        # The lower bound is redundant given physical speed>=0
                        # and a trusted upper in[0,physical]. Keep finite bounds
                        # so frozen JSON diagnostics contain no Infinity values.
                        node=k*sub+j
                        constraint(speed-P[self.speed_parameter_offset+node],-physical,0.,'POLICY_SPEED')
                    constraint(wr,-v['maximum_yaw_rate_rad_s'],v['maximum_yaw_rate_rad_s'],'BODY_YAW_RATE')
                    constraint(wm,-c.omega_max,c.omega_max,'MOTION_RATE')
                    constraint(speed*wr,-v['maximum_lateral_acceleration_mps2'],v['maximum_lateral_acceleration_mps2'],'LATERAL_ACCELERATION')
                omega_mean=(psi-psi0)/dt
                a_mean=(a0*(sub-1)+aa[k]*(sub+1))/(2*sub)
                ref=[P[5+k],P[5+n+k],P[5+2*n+k],P[5+3*n+k]]
                implicit_start=5+4*n+2
                hidden=[P[implicit_start+j] for j in range(6)]
                if self.route_speed_options is not None:
                    cost_cfg._symbolic_v_des=P[self.route_reference_parameter_offset+k]
                objective+=stage_cost(ca,cost_cfg,x,y,speed,psi,a_mean,omega_mean,ref,(xx[:,k],yy[:,k],mask),hidden,branch,k)
                if self.oncoming_yield_options is not None:
                    nx,ny,b=P[self.yield_parameter_offset],P[self.yield_parameter_offset+1],P[self.yield_parameter_offset+2]
                    for longitudinal,lateral in ((.5,.5),(.5,-.5),(-.5,-.5),(-.5,.5)):
                        ex=x+P[self.yield_parameter_offset+3]*longitudinal*ca.cos(phi)-P[self.yield_parameter_offset+4]*lateral*ca.sin(phi)
                        ey=y+P[self.yield_parameter_offset+3]*longitudinal*ca.sin(phi)+P[self.yield_parameter_offset+4]*lateral*ca.cos(phi)
                        constraint(nx*ex+ny*ey-b,-math.inf,0.,'ONCOMING_YIELD_WALL')
            if self.oncoming_yield_options is not None:
                # Bounds are activated only for a lawful yielding episode.
                # Both branches finish with v=a=0 so a stopped normal state
                # is not forced back into the known brake-release conflict.
                constraint(speed,0.,v['maximum_speed_mps'],'ONCOMING_YIELD_TERMINAL_SPEED')
                constraint(a,v['minimum_acceleration_mps2'],v['maximum_acceleration_mps2'],'ONCOMING_YIELD_TERMINAL_ACCELERATION')
            long_error=ca.cos(P[5+3*n-1])*(x-P[5+n-1])+ca.sin(P[5+3*n-1])*(y-P[5+2*n-1])
            objective+=c.w_route_progress*ca.fmax(0.,-long_error)**2
            fine_poses.append(poses)
        for k in range(c.N_s if self.branch_count==2 else 0):
            constraint(U[k]-U[2*n+k],0.,0.,'SHARED_PREFIX_A')
            constraint(U[n+k]-U[3*n+k],0.,0.,'SHARED_PREFIX_STEERING')
        self.lbg=np.asarray(lo);self.ubg=np.asarray(hi);self.groups=groups
        self.lbx=np.tile(np.r_[np.full(n,max(c.a_min,v['minimum_acceleration_mps2'])),np.full(n,-v['maximum_steering_rad'])],self.branch_count)
        self.ubx=np.tile(np.r_[np.full(n,min(c.a_max,v['maximum_acceleration_mps2'])),np.full(n,v['maximum_steering_rad'])],self.branch_count)
        self.solver_options={'ipopt.print_level':0,'ipopt.max_iter':self.iteration_limit,'ipopt.acceptable_tol':1e-2,'print_time':0,'ipopt.sb':'yes'}
        self.engine=ca.nlpsol('jh_consistent_bicycle','ipopt',dict(x=U,p=P,f=objective,g=ca.vertcat(*g)),self.solver_options)
        self.eval_fg=ca.Function('bicycle_f_g',[U,P],[objective,ca.vertcat(*g)])
        if self.obb_options is not None:
            self.obb_base_symbolic=(U,P,objective,ca.vertcat(*g));self.obb_fine_poses=fine_poses

    def set_actual_state(self,state,source_time_s):
        self.actual=state;self.anchor=float(source_time_s)
        if self.speed_manager is not None:
            self.current_speed_constraints=self.speed_manager.describe(state,self.anchor,self.config.N,self.config.dt,self.h)

    def prediction_capacity(self,count):
        if count>8:raise ValueError('Nearest-eight capacity exceeded')
        return 8

    def set_predictions(self,package,enabled=True):
        if package.nlp_capacity!=8 or package.grid_dt_s!=self.config.dt or package.step_count!=self.config.N:raise ValueError('Prediction grid/capacity mismatch')
        if not enabled:raise ValueError('This JH branch preserves the enabled lawful CV protocol')
        begin=time.perf_counter();a=package.for_branch('exploration')
        b=a if self.reactive_only else package.for_branch('backup')
        self.extra=a.nlp_parameters;self.prediction_package=package
        if self.obb is not None:self.obb.set_package(package)
        self.prediction_package_usage=dict(package_uid=package.uid,exploration_and_backup_same_package=a is b,
            both_nlp_branches_same_parameter_buffer=self.extra is b.nlp_parameters,read_s=time.perf_counter()-begin)
        if self.reactive_only:self.prediction_package_usage.update(exploration_and_backup_same_package=None,
            both_nlp_branches_same_parameter_buffer=None,optimized_branch_count=1,consumers=['exploration'])

    def prediction_payload(self):
        n=self.config.N;m=8
        return dict(enabled=True,mask=self.extra[1:9].tolist(),x_m=self.extra[9:9+m*n].reshape((m,n),order='F').tolist(),
            y_m=self.extra[9+m*n:].reshape((m,n),order='F').tolist(),grid_dt_s=self.config.dt,first_prediction_offset_s=self.config.dt)

    def cache_info(self):
        result=dict(capacity_bins=[8],built_capacities=[8],prebuilt_capacities=[8],build_seconds_by_capacity={'8':self.build_s},
            total_build_s=self.build_s,active_capacity=8,switches=0,cache_miss_this_plan=False,online_build_s=0.,
            shared_original_warm_start=False,shared_speed_profile=True,model=MODEL)
        if self.reactive_only:result.update(optimized_branch_count=1,hidden_backup_enabled=False)
        return result

    def stats(self):return self.last_stats

    def refine_obb_and_resolve(self,checks):
        """Same inputs/desired speed, no second EMA/risk/prediction update."""
        if self.obb is None or not self.last_stats.get('success',False) or not self.obb.add_refinements(checks):return None
        return self.solve(*self.obb_solve_inputs)

    def _make_emergency_brake_sequence(self,*args,**kwargs):
        # Preserve the previous failure reference/priority. It is deliberately
        # not relabelled as an optimized/validated bicycle trajectory.
        return self.original._make_emergency_brake_sequence(*args,**kwargs)

    def solve(self,frame,topology,v_des,ref_info):
        from game_theoretic_planner_v8 import ControlSequence
        n=self.config.N;dt=self.config.dt;s=self.actual;ego=frame.ego_state
        if self.obb is not None:self.obb_solve_inputs=(frame,topology,v_des,ref_info)
        route_target=None
        if self.route_speed_options is not None:
            if self.route_speed_reference is None:raise ValueError('Missing static route-speed reference binding')
            route_target,ref_info,self.route_speed_diagnostics=self.route_speed_reference.build(
                s,ego.p_e,v_des,self.anchor,deadline_s=getattr(self,'reference_deadline_s',None),
                cycle_start_s=getattr(self,'reference_cycle_start_s',None))
        target=frame.target_vehicle_state
        dlos=float(topology.d_los);dlos=dlos if math.isfinite(dlos) else 50.
        p0=np.r_[[ego.x,ego.y,ego.v,ego.phi,v_des],ref_info['ref_x'],ref_info['ref_y'],ref_info['ref_theta'],ref_info['ref_kappa'],
            [target.x if target else 0.,target.y if target else 0.],
            [*topology.p_occ_worst,frame.p_hidden,float(topology.has_potential_conflict),dlos,float(frame.hidden_abnormal_evidence)]]
        self.last_call_parameters=p0.tolist();parameters=np.r_[p0,self.extra,[s.phi,s.steering,s.a]]
        if self.oncoming_yield_options is not None:
            context=self.oncoming_yield_context
            if context is None:raise ValueError('Missing lawful oncoming-yield context')
            wall=context['wall'] if context['active'] else None
            # Disabled half-plane lies beyond the physically reachable NLP
            # region. It is not an obstacle mask or an unobserved object.
            line=[*wall['normal_xy'],wall['offset_m']] if wall else [1.,0.,s.x+s.length+2*self.vehicle['maximum_speed_mps']*n*dt]
            parameters=np.r_[parameters,line,[s.length,s.width]]
        if self.speed_manager is not None:
            if self.current_speed_constraints is None:raise ValueError('Actual speed state/clock must be set before solve')
            parameters=np.r_[parameters,self.current_speed_constraints.effective_upper_mps]
        if route_target is not None:
            parameters=np.r_[parameters,route_target]
        if self.backup_speed_options is not None:
            context=self.backup_speed_context
            if context is None or abs(context['source_time_s']-self.anchor)>1e-7:
                raise ValueError('Missing/current-clock backup-speed context')
            parameters=np.r_[parameters,context['activation_weight'],context['stop_weight']]
        if self.field_options:
            parameters=np.r_[parameters,self.field_values]
        if abs(s.slip_angle-math.atan(self.vehicle['rear_axle_to_center_fraction']*math.tan(s.steering)))>1e-6:raise ValueError('Actual steering/slip state inconsistent')
        if self.previous is None:
            endpoints=[np.tile([s.a,s.steering],(n,1)) for _ in range(self.branch_count)]
            warm=dict(source='COLD_HOLD_CURRENT_ACTUAL_A_STEERING',elapsed_s=None,elapsed_grid_steps=None,state_anchor=asdict(s))
        else:
            endpoints,detail=advance_warm_start(self.previous['endpoints'],self.previous['initial'],self.anchor-self.previous['time'],s,n,dt,self.vehicle,self.jerk,jerk_policy=self.jerk_policy)
            warm=dict(source='ELAPSED_TIME_INTERPOLATION_PREVIOUS_SUCCESSFUL_SOLUTION',**detail,previous_anchor_s=self.previous['time'],state_anchor=asdict(s))
        u0=np.concatenate([column for ep in endpoints for column in (ep[:,0],ep[:,1])])
        if self.obb is not None:parameters,u0=self.obb.prepare(parameters,u0,endpoints)
        if self.oncoming_yield_options is not None:
            from planning_control.oncoming_yield import bind_constraint_bounds
            self.lbg,self.ubg=bind_constraint_bounds(self.lbg,self.ubg,self.groups,
                self.vehicle,self.oncoming_yield_context)
        self.calls+=1;begin=time.perf_counter();answer=None;exception=None
        try:answer=self.engine(x0=u0,p=parameters,lbx=self.lbx,ubx=self.ubx,lbg=self.lbg,ubg=self.ubg);self.last_stats=self.engine.stats()
        except Exception as exc:
            exception=repr(exc)
            try:self.last_stats=self.engine.stats()
            except Exception:self.last_stats={}
            self.last_stats=dict(self.last_stats,success=False,return_status='EXCEPTION',exception=exception)
        solve_s=time.perf_counter()-begin
        raw=None if answer is None else np.asarray(answer['x']).ravel()
        gval=None if answer is None else np.asarray(answer['g']).ravel()
        violations=None if gval is None else np.maximum(np.maximum(self.lbg-gval,gval-self.ubg),0.)
        bound=None if raw is None else np.maximum(np.maximum(self.lbx-raw,raw-self.ubx),0.)
        iterations=self.last_stats.get('iterations',{})
        self.diagnostics=dict(model=MODEL,decision_columns=['endpoint_acceleration_mps2','endpoint_steering_rad'],
            decision_blocks=list(self.decision_blocks),
            initial_actual_state=asdict(s),anchor_s=self.anchor,warm_start=warm,x0=u0.tolist(),
            solver_status=self.last_stats.get('return_status','UNKNOWN'),solver_success=bool(self.last_stats.get('success',False)),
            solver_iterations=self.last_stats.get('iter_count'),solver_options=self.solver_options,
            objective=None if answer is None else float(answer['f']),raw_solution=None if raw is None else raw.tolist(),
            raw_constraint_max_violation=None if violations is None else float(max(violations.max(initial=0),bound.max(initial=0))),
            raw_constraint_violation_by_group=None if violations is None else {group:float(violations[np.asarray(self.groups)==group].max(initial=0)) for group in set(self.groups)},
            final_primal_infeasibility=iterations.get('inf_pr',[None])[-1],final_dual_infeasibility=iterations.get('inf_du',[None])[-1],
            primal_dual_source='IPOPT iterations.inf_pr/inf_du, None if unavailable; not fabricated KKT',
            solver_stats=self.last_stats,raw_constraint_values=None if gval is None else gval.tolist(),
            lower_constraints=self.lbg.tolist(),upper_constraints=self.ubg.tolist(),constraint_groups=self.groups,
            lam_x=None if answer is None else np.asarray(answer['lam_x']).ravel().tolist(),
            lam_g=None if answer is None else np.asarray(answer['lam_g']).ravel().tolist(),
            engine_solve_s=solve_s,exception=exception,failed_iterate_saved=raw is not None and not self.last_stats.get('success',False))
        if self.jerk_policy is not None:self.diagnostics['longitudinal_jerk']=dict(self.jerk_policy)
        if self.obb is not None:
            from planning_control.obb_nlp_constraints import finite_bounds
            self.diagnostics.update(lower_constraints=finite_bounds(self.lbg),upper_constraints=finite_bounds(self.ubg),
                actual_parameters=parameters.tolist(),decision_blocks=self.decision_blocks+['per_object_time_theta_b'],
                unbounded_constraint_json_encoding='null represents the exact infinite bound; no finite big-M obstacle mask')
            self.obb.finish(raw,gval,self.diagnostics)
        if self.current_speed_constraints is not None:
            self.diagnostics.update(speed_constraints=self.current_speed_constraints.to_record(),
                actual_parameters=parameters.tolist(),speed_parameter_offset=self.speed_parameter_offset,
                speed_input_check=json.loads(self.current_speed_constraints.input_check_json))
        if self.route_speed_options is not None:
            self.diagnostics.update(route_speed_reference=self.route_speed_diagnostics,
                route_reference_parameter_offset=self.route_reference_parameter_offset,
                actual_parameters=parameters.tolist())
        if self.backup_speed_options is not None:
            self.diagnostics.update(backup_speed_policy=dict(self.backup_speed_context,
                parameter_offset=self.backup_parameter_offset,
                shared_prefix_s=self.config.N_s*self.config.dt,
                backup_pass_speed_mps=self.config.fallback_min_pass_speed),
                actual_parameters=parameters.tolist())
        if self.reactive_only:
            self.diagnostics['reactive_contract']=dict(optimized_branches=1,hidden_backup_enabled=False,
                implicit_hidden_cost_enabled=False,legacy_backup_fields='NORMAL_TRAJECTORY_API_ALIASES_ONLY')
        if raw is None or not np.isfinite(raw).all() or not self.last_stats.get('success',False):
            self.previous=None;self.last_U_opt=None
            return self._make_emergency_brake_sequence(ego,solve_s*1000,ref_info)
        trajectories=[];corrected=[]
        for j in range(self.branch_count):
            start=j*2*n;ep=np.column_stack((raw[start:start+n],raw[start+n:start+2*n]))
            norm,changes=normalize_endpoints(ep,s,self.vehicle,dt,self.jerk,self.options['numerical_residual_tolerance'],jerk_policy=self.jerk_policy)
            tr=rollout_bicycle(s,norm,dt,self.h,self.vehicle);tr['raw_endpoint_controls']=ep.tolist();tr['numerical_corrections']=changes
            tr['maximum_acceleration_rate_mps3']=self.jerk
            if self.jerk_policy is not None:tr['longitudinal_jerk']=dict(self.jerk_policy)
            trajectories.append(tr);corrected.append(norm)
        self.previous=dict(endpoints=corrected,initial=s,time=self.anchor);self.last_U_opt=raw.copy()
        coarse=[np.asarray(t['states'])[::self.sub] for t in trajectories]
        motion=[q[:,3]+q[:,5] for q in coarse]
        derived=[np.column_stack((np.diff(q[:,2])/dt,np.diff(psi)/dt)) for q,psi in zip(coarse,motion)]
        companion=0 if self.reactive_only else 1
        seq=ControlSequence(a_seq=derived[0][:,0],omega_seq=derived[0][:,1],a_fb_seq=derived[companion][:,0],omega_fb_seq=derived[companion][:,1],
            predicted_v_exp=coarse[0][1:,2],predicted_v_fb=coarse[companion][1:,2],
            pred_x_exp=coarse[0][1:,0],pred_y_exp=coarse[0][1:,1],pred_x_fb=coarse[companion][1:,0],pred_y_fb=coarse[companion][1:,1],solve_time_ms=solve_s*1000)
        seq.bicycle_trajectories=trajectories
        return seq.update_diagnostics(dt)
