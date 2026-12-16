"""Causal joint acceleration/steering-rate trajectory shooting and hard filter.

Controller-side only: accepts immutable ControllerInput and static task geometry.
No scene reader, truth oracle, recording timeline or future track is accessible.
The measured guide supplies only a soft cost and search initialization, not a
state constraint. Each candidate integrates controls from the current ego.
"""
from __future__ import annotations
from dataclasses import asdict, replace
import math
import time
import numpy as np
import shapely
from shapely.geometry import Polygon, Point
from planning_control.controlled_ego_336 import Control, wrap
from planning_control.jh_closed_loop import observable_targets, dynamic_rows
from planning_control.explicit_vru_risk import assess_explicit_vru_risk, ExplicitVRURiskConfig
from planning_control.risk_margin import compute_dynamic_safety_margin, RiskMarginConfig
from datasets.jh_failure_attribution import hard_feasibility


def corners(x, y, yaw, length, width):
    """Broadcast arrays -> (...,4,2), footprint centre, x longitudinal."""
    x,y,yaw=np.broadcast_arrays(x,y,yaw)
    l=np.asarray(length)[...,None]*np.array([.5,.5,-.5,-.5])
    w=np.asarray(width)[...,None]*np.array([.5,-.5,-.5,.5])
    c=np.cos(yaw)[...,None];s=np.sin(yaw)[...,None]
    return np.stack((x[...,None]+l*c-w*s,y[...,None]+l*s+w*c),axis=-1)


def sat_gap(ego_xy, ego_yaw, length, width, other):
    """Signed rectangular separating-axis gap [candidate,time]; negative=overlap.

    Positive gap is a separating-axis lower bound, NOT Euclidean OBB distance.
    Evaluation uses independent Shapely Euclidean distance/intersection.
    """
    x,y,theta,ol,ow=other
    d=np.stack((ego_xy[...,0]-x,ego_xy[...,1]-y),axis=-1)
    e=np.stack((np.cos(ego_yaw),np.sin(ego_yaw)),axis=-1)
    n=np.stack((-e[...,1],e[...,0]),axis=-1)
    u=np.array([math.cos(theta),math.sin(theta)]);v=np.array([-u[1],u[0]])
    result=[]
    for axis in (e,n,np.broadcast_to(u,e.shape),np.broadcast_to(v,e.shape)):
        radius=(length/2*np.abs(np.sum(e*axis,axis=-1))+width/2*np.abs(np.sum(n*axis,axis=-1))+
            ol/2*np.abs(np.sum(u*axis,axis=-1))+ow/2*np.abs(np.sum(v*axis,axis=-1)))
        result.append(np.abs(np.sum(d*axis,axis=-1))-radius)
    return np.maximum.reduce(result)


def steering_and_acceleration_bounds(state, desired_delta, dt, vehicle):
    """Intersect hard actuator limits with next-speed yaw/lateral restrictions.

    Steering is rate limited first. At minimum reachable speed, reduce its
    magnitude only if required for joint physical feasibility. For that fixed
    steering derive the EXACT upper bound on acceleration (next speed).
    """
    lower=max(vehicle['minimum_acceleration_mps2'],-state.v/dt)
    upper=min(vehicle['maximum_acceleration_mps2'],(vehicle['maximum_speed_mps']-state.v)/dt)
    minimum_speed=max(0.,state.v+lower*dt)
    ratio=vehicle['rear_axle_to_center_fraction'];lr=vehicle['wheelbase_m']*ratio
    sb=min(1.,vehicle['maximum_yaw_rate_rad_s']*lr/max(minimum_speed,1e-10),
        vehicle['maximum_lateral_acceleration_mps2']*lr/max(minimum_speed**2,1e-10))
    angle_bound=min(vehicle['maximum_steering_rad'],math.atan(math.tan(math.asin(sb))/ratio))
    lo=max(-angle_bound,state.steering-vehicle['maximum_steering_rate_rad_s']*dt)
    hi=min(angle_bound,state.steering+vehicle['maximum_steering_rate_rad_s']*dt)
    if lo>hi+1e-8:raise ValueError('Physical steering/rate constraints infeasible; no silent override')
    delta=float(np.clip(desired_delta,lo,hi));beta=math.atan(ratio*math.tan(delta))
    if abs(math.sin(beta))>1e-10:
        vmax=min(vehicle['maximum_speed_mps'],vehicle['maximum_yaw_rate_rad_s']*lr/abs(math.sin(beta)),
            math.sqrt(vehicle['maximum_lateral_acceleration_mps2']*lr/abs(math.sin(beta))))
        upper=min(upper,(vmax-state.v)/dt)
    if upper<lower-1e-7:raise ValueError('Joint physical acceleration interval empty')
    return delta,float(lower),float(max(lower,upper))


def hard_filter(packet, nominal_a, desired_delta, dt, vehicle, margin, hocbf, applied):
    begin=time.perf_counter()
    delta,lo,hi=steering_and_acceleration_bounds(packet.ego,desired_delta,dt,vehicle)
    rows=dynamic_rows(packet,delta,dt,vehicle,margin,hocbf)
    feasible=hard_feasibility(rows,lo,hi)
    domain_valid=all(r['h_m']>=0 and r['psi1_mps']>=0 for r in rows)
    if not applied:
        a=float(np.clip(nominal_a,lo,hi));status='NOT_APPLIED';fallback=False
    elif feasible['hard_feasible']:
        a=float(np.clip(nominal_a,feasible['hard_required_lower_mps2'],feasible['hard_required_upper_mps2']))
        status='HARD_QP_SOLVED' if domain_valid else 'DOMAIN_INVALID_RECOVERY'
        fallback=not domain_valid
    else:
        a=feasible['minimum_violation_acceleration_mps2'];status='HARD_INFEASIBLE_RECOVERY';fallback=True
    command=Control(a,delta,0.,0.,False,False,0.,0.)
    # No downstream acceleration or steering clip: this is the actual control.
    for row in rows:
        row.update(nominal_residual_mps2=row['b']-row['A']*nominal_a,
            actual_residual_mps2=row['b']-row['A']*a,
            domain_h_valid=row['h_m']>=0,domain_psi1_valid=row['psi1_mps']>=0)
    return command,rows,dict(**feasible,domain_valid=domain_valid,status=status,fallback=fallback,
        filter_applied=applied,slack_used=False,qp_acceleration_mps2=a,
        steering_adjusted_for_physics=abs(delta-desired_delta)>1e-9,
        solve_s=time.perf_counter()-begin,
        maximum_original_row_violation_mps2=max([0.]+[-r['actual_residual_mps2'] for r in rows]))


def integrate_batch(initial, parameters, vehicle, dt, horizon, knot_s):
    """Vectorized exact same semi-implicit centre bicycle as accepted propagate.

    Parameters are [a knot0..K-1, delta_dot knot0..K-1]. Commands are bounded
    physically during shooting and their ACTUAL values are returned. No XY
    interpolation or source-time scaling occurs.
    """
    parameters=np.atleast_2d(parameters);count=len(parameters);knots=parameters.shape[1]//2
    n=round(horizon/dt);ratio=vehicle['rear_axle_to_center_fraction'];lr=vehicle['wheelbase_m']*ratio
    q=np.tile([initial.x,initial.y,initial.v,initial.phi,initial.steering],(count,1))
    states=np.empty((count,n+1,5));states[:,0]=q;controls=np.empty((count,n,2))
    for k in range(n):
        j=min(int((k*dt+1e-8)/knot_s),knots-1)
        a=np.clip(parameters[:,j],vehicle['minimum_acceleration_mps2'],vehicle['maximum_acceleration_mps2'])
        nv=np.clip(q[:,2]+a*dt,0,vehicle['maximum_speed_mps']);a=(nv-q[:,2])/dt
        sb=np.minimum.reduce([np.ones(count),vehicle['maximum_yaw_rate_rad_s']*lr/np.maximum(nv,1e-10),
            vehicle['maximum_lateral_acceleration_mps2']*lr/np.maximum(nv**2,1e-10)])
        db=np.minimum(vehicle['maximum_steering_rad'],np.arctan(np.tan(np.arcsin(sb))/ratio))
        rate=np.clip(parameters[:,knots+j],-vehicle['maximum_steering_rate_rad_s'],vehicle['maximum_steering_rate_rad_s'])
        low=np.maximum(-db,q[:,4]-vehicle['maximum_steering_rate_rad_s']*dt)
        high=np.minimum(db,q[:,4]+vehicle['maximum_steering_rate_rad_s']*dt)
        invalid=low>high+1e-8
        # A too-fast acceleration with a large previous steer is repaired by
        # limiting next speed, not violating the steering-rate bound.
        if np.any(invalid):
            dmin=np.maximum(0,np.abs(q[:,4])-vehicle['maximum_steering_rate_rad_s']*dt)
            sinb=np.abs(np.sin(np.arctan(ratio*np.tan(dmin))))
            cap=np.minimum(vehicle['maximum_yaw_rate_rad_s']*lr/np.maximum(sinb,1e-10),
                np.sqrt(vehicle['maximum_lateral_acceleration_mps2']*lr/np.maximum(sinb,1e-10)))
            nv=np.where(invalid,np.minimum(nv,cap),nv);a=(nv-q[:,2])/dt
            sb=np.minimum.reduce([np.ones(count),vehicle['maximum_yaw_rate_rad_s']*lr/np.maximum(nv,1e-10),
                vehicle['maximum_lateral_acceleration_mps2']*lr/np.maximum(nv**2,1e-10)])
            db=np.minimum(vehicle['maximum_steering_rad'],np.arctan(np.tan(np.arcsin(sb))/ratio))
            low=np.maximum(-db,q[:,4]-vehicle['maximum_steering_rate_rad_s']*dt)
            high=np.minimum(db,q[:,4]+vehicle['maximum_steering_rate_rad_s']*dt)
        delta=np.clip(q[:,4]+rate*dt,low,high)
        beta=np.arctan(ratio*np.tan(delta));omega=nv/lr*np.sin(beta)
        # step_global_vehicle_state: next body yaw and next motion heading.
        phi=q[:,3]+omega*dt
        q=np.column_stack((q[:,0]+nv*np.cos(phi+beta)*dt,q[:,1]+nv*np.sin(phi+beta)*dt,nv,phi,delta))
        states[:,k+1]=q;controls[:,k]=np.column_stack((a,delta))
    return states,controls


class OnlineTrajectoryPlanner:
    def __init__(self,route,corridor,goal,vehicle,config,risk):
        self.route=route;self.corridor=corridor;self.goal=dict(goal);self.vehicle=dict(vehicle)
        self.cfg=dict(config);self.risk=dict(risk);self.plan_index=0
        self.margin=compute_dynamic_safety_margin(risk['preset_hidden_risk'],RiskMarginConfig(**risk['margin']))
        self.k=round(config['horizon_s']/config['control_knot_s'])
        self.dt=config['integration_step_s'];self.previous=None
        self.points=np.array(route.points);self.arc=np.array(route.arc);self.headings=np.array(route.headings)
        self.history_signature=[]

    def risk_input(self,packet):
        desired=self.risk['free_speed_mps'];assessment=[]
        for t in observable_targets(packet):
            if t['agent_type'] not in ('motorcycle','bicycle','tricycle','pedestrian'):continue
            obs=dict(is_visible=True,x=t['x'],y=t['y'],vx=t['vx'],vy=t['vy'],
                distance_to_ego=math.hypot(t['x']-packet.ego.x,t['y']-packet.ego.y))
            a=assess_explicit_vru_risk(replace(packet.ego,phi=packet.ego.phi+packet.ego.slip_angle),obs,ExplicitVRURiskConfig())
            assessment.append(dict(original_id=t['original_id'],**asdict(a)))
            if a.hard_stop_required or a.predicted_conflict or a.min_predicted_distance<=self.margin:desired=0.
            elif a.caution_required:desired=min(desired,self.risk['caution_speed_mps'])
        return dict(preset_hidden_risk=self.risk['preset_hidden_risk'],is_inferred_probability=False,
            requested_speed_mps=desired,type='PRESET_0.25_PLUS_LAWFUL_CV',assessments=assessment)

    def seed(self,state,desired,brake=False):
        # Static guide is an initialization only. Optimizer parameters have
        # independent lateral steering-rate knots without equality to guide.
        from planning_control.controlled_ego_336 import EgoState
        params=np.zeros(2*self.k);current=state
        for j in range(self.k):
            s=self.route.line.project(Point(current.x,current.y))
            tx,ty=self.route.point(min(self.route.length,s+2.5+.5*current.v))
            alpha=wrap(math.atan2(ty-current.y,tx-current.x)-(current.phi+current.slip_angle))
            delta=math.atan(self.vehicle['wheelbase_m']*2*math.sin(alpha)/max(.5,math.hypot(tx-current.x,ty-current.y)))
            params[j]=-self.cfg['backup_braking_mps2'] if brake else np.clip(1.5*(desired-current.v),-2.,2.)
            params[self.k+j]=np.clip((delta-current.steering)/self.cfg['control_knot_s'],-.6,.6)
            repeated=np.tile([params[j],params[self.k+j]],(1,1))
            q,_=integrate_batch(current,repeated,self.vehicle,self.dt,self.cfg['control_knot_s'],self.cfg['control_knot_s'])
            x,y,v,phi,d=q[0,-1];current=EgoState(x,y,v,phi,steering=d,slip_angle=math.atan(.5*math.tan(d)),length=state.length,width=state.width)
        return params

    def evaluate(self,packet,parameters,risk,branch):
        states,controls=integrate_batch(packet.ego,parameters,self.vehicle,self.dt,self.cfg['horizon_s'],self.cfg['control_knot_s'])
        stride=self.cfg['footprint_check_stride'];q=states[:,::stride];times=np.arange(q.shape[1])*self.dt*stride
        vertices=corners(q[...,0],q[...,1],q[...,3],packet.ego.length,packet.ego.width)
        polys=shapely.polygons(vertices)
        outside=shapely.area(shapely.difference(polys,self.corridor))
        corridor_bad=outside.max(axis=1)>1e-6
        physical_bad=((controls[...,0]<self.vehicle['minimum_acceleration_mps2']-1e-7)|
            (controls[...,0]>self.vehicle['maximum_acceleration_mps2']+1e-7)).any(axis=1)
        overlap_count=np.zeros(len(states));obstacle_cost=np.zeros(len(states));min_gap=np.full(len(states),np.inf)
        for t in observable_targets(packet):
            gap=sat_gap(q[...,:2],q[...,3],packet.ego.length,packet.ego.width,
                (t['x']+t['vx']*times,t['y']+t['vy']*times, next(z.last_measurement.body_yaw for z in packet.tracks if z.last_measurement.original_id==t['original_id']),t['length'],t['width']))
            overlap_count+=(gap<-self.cfg['predicted_overlap_tolerance_m']).sum(axis=1)
            min_gap=np.minimum(min_gap,gap.min(axis=1))
            obstacle_cost+=(np.maximum(0,self.cfg['obstacle_cost_clearance_m']-gap)**2).mean(axis=1)
        # Soft guide nearest position and heading; no terminal XY is overwritten.
        distances=(q[...,:2][:,:,None,:]-self.points[None,None,:,:])**2
        nearest=distances.sum(axis=-1).argmin(axis=-1)
        dx=q[...,0]-self.points[nearest,0];dy=q[...,1]-self.points[nearest,1];theta=self.headings[nearest]
        lateral=-np.sin(theta)*dx+np.cos(theta)*dy
        heading=np.arctan2(np.sin(q[...,3]-theta),np.cos(q[...,3]-theta))
        progress=self.arc[nearest[:,-1]]-self.arc[nearest[:,0]]
        goal_distance=np.hypot(q[:,-1,0]-self.goal['center_x_m'],q[:,-1,1]-self.goal['center_y_m'])
        w=self.cfg['cost'];desired=risk['requested_speed_mps'] if branch=='exploration' else 0.
        objective=(w['guide_lateral']*(lateral**2).mean(axis=1)+w['guide_heading']*(heading**2).mean(axis=1)+
            w['speed']*((q[...,2]-desired)**2).mean(axis=1)+w['acceleration']*(controls[...,0]**2).mean(axis=1)+
            w['steering_rate']*((np.diff(states[...,4],axis=1)/self.dt)**2).mean(axis=1)+
            w['jerk']*((np.diff(controls[...,0],axis=1)/(self.dt))**2).mean(axis=1)+
            w['obstacle']*(1+risk['preset_hidden_risk'])*obstacle_cost+
            w['goal_distance']*goal_distance-(w['progress'] if branch=='exploration' else 0.)*progress)
        penalty=w['infeasible']*(outside.sum(axis=1)+overlap_count+physical_bad.astype(float))
        return states,controls,dict(cost=objective+penalty,objective=objective,
            feasible=~(corridor_bad|(overlap_count>0)|physical_bad),corridor_max_outside_area_m2=outside.max(axis=1),
            predicted_overlap_samples=overlap_count,physical_invalid=physical_bad,
            minimum_predicted_sat_gap_m=min_gap,progress_m=progress)

    def plan(self,packet):
        begin=time.perf_counter();risk=self.risk_input(packet)
        base=self.seed(packet.ego,risk['requested_speed_mps']);backup=self.seed(packet.ego,0.,True)
        rng=np.random.default_rng(self.cfg['seed']+self.plan_index)
        mean=base.copy();std=np.r_[np.full(self.k,self.cfg['initial_acceleration_std_mps2']),
            np.full(self.k,self.cfg['initial_steering_rate_std_radps'])]
        records=[];best_explore=None;best_backup=None
        for iteration in range(self.cfg['iterations']):
            p=mean+rng.normal(size=(self.cfg['population'],2*self.k))*std
            p[:, :self.k]=np.clip(p[:,:self.k],self.vehicle['minimum_acceleration_mps2'],self.vehicle['maximum_acceleration_mps2'])
            p[:, self.k:]=np.clip(p[:,self.k:],-self.vehicle['maximum_steering_rate_rad_s'],self.vehicle['maximum_steering_rate_rad_s'])
            seeds=[base,backup,mean]
            if self.previous is not None:seeds.append(self.previous)
            p=np.vstack([seeds,p]);branches=['exploration']*len(p);branches[1]='backup'
            states,controls,metrics=self.evaluate(packet,p,risk,'exploration')
            # Backup branch keeps the same dynamic, geometric and observation constraints.
            _,_,bm=self.evaluate(packet,p[1:2],risk,'backup')
            for key in metrics:metrics[key][1]=bm[key][0]
            ranking=np.argsort(metrics['cost']);elite=ranking[:self.cfg['elite_count']]
            frac=self.cfg['distribution_update_fraction']
            mean=frac*p[elite].mean(axis=0)+(1-frac)*mean
            floor=np.r_[np.full(self.k,self.cfg['minimum_acceleration_std_mps2']),np.full(self.k,self.cfg['minimum_steering_rate_std_radps'])]
            std=np.maximum(floor,frac*p[elite].std(axis=0)+(1-frac)*std)
            for i in range(len(p)):
                rec=dict(candidate_id=len(records),iteration=iteration,branch=branches[i],parameters=p[i].tolist(),
                    **{key:np.asarray(value[i]).item() for key,value in metrics.items()},
                    states=states[i].tolist(),executed_controls=controls[i].tolist())
                records.append(rec)
                if branches[i]=='backup':
                    if best_backup is None or rec['cost']<best_backup['cost']:best_backup=rec
                elif rec['feasible'] and (best_explore is None or rec['cost']<best_explore['cost']):best_explore=rec
        # Both branches remain in log even if infeasible. No phantom safe backup.
        if best_explore is not None:chosen=best_explore;reason='FEASIBLE_EXPLORATION_MINIMUM_SEARCH_COST'
        elif best_backup and best_backup['feasible']:chosen=best_backup;reason='EXPLORATION_INFEASIBLE_FEASIBLE_BACKUP'
        else:
            chosen=min(records,key=lambda r:(r['predicted_overlap_samples']+r['corridor_max_outside_area_m2']+float(r['physical_invalid']),r['cost']))
            reason='NO_FEASIBLE_CANDIDATE_LEAST_VIOLATION_RECOVERY_NOT_SAFE'
        self.previous=np.array(chosen['parameters']);elapsed=time.perf_counter()-begin
        plan=dict(plan_index=self.plan_index,source_time_s=packet.source_time_s,initial_state=asdict(packet.ego),
            risk_input=risk,allowed_predictions=observable_targets(packet),
            candidate_count=len(records),selected_candidate_id=chosen['candidate_id'],selection_reason=reason,
            selected_feasible=chosen['feasible'],selected_branch=chosen['branch'],
            selected_parameters=chosen['parameters'],solve_s=elapsed,deadline_exceeded=elapsed>self.cfg['wall_time_budget_s'],
            state_columns=['x_m','y_m','speed_mps','body_yaw_model_rad','steering_rad'],
            control_columns=['actual_acceleration_mps2','actual_steering_rad'],
            candidates=records)
        self.plan_index+=1
        return plan

    def nominal(self,state,plan,elapsed,dt):
        j=min(int((elapsed+1e-8)/self.cfg['control_knot_s']),self.k-1)
        parameters=plan['selected_parameters'];a=parameters[j]
        rate=parameters[self.k+j]
        return float(a),float(state.steering+rate*dt)
