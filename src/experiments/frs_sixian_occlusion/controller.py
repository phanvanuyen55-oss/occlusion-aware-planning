"""Independent open-loop lattice decisions, physical tracking and replanning.

Every search sees one fixed request; only observe(actual_packet) changes the
world belief. A geometric plan must pass physical rollout and a braking backup
before normal execution. Uncertified emergency actions are explicitly labelled.
"""
from __future__ import annotations
from dataclasses import asdict,dataclass
import math
import time

import numpy as np
from shapely.geometry import LineString,Point

from .occlusion import HiddenWorldModel
from .planner import A_star
from .planning_config import PlanningConfig,vehicle_model
from .planning_request import FrozenPlanningRequest
from .trajectory import DensePlan

PORT_STATUS='INDEPENDENT_OPENLOOP_REPLANNING_READY'


def wrap(value):return math.atan2(math.sin(value),math.cos(value))


def state_error(a,b):
    return max(abs(getattr(a,k)-getattr(b,k)) for k in ('x','y','v','phi','a','steering','slip_angle'))


class PhysicalTracker:
    def __init__(self,scene,config):
        self.scene=scene;self.settings=scene.settings;self.config=config;self.vehicle=vehicle_model(scene.settings)
        self._line_cache={}

    def control(self,state,now,dt,plan=None,*,brake=False):
        from planning_control.controlled_ego_336 import Control
        cfg=self.config;v=self.vehicle
        if brake or plan is None:
            requested=self.settings.minimum_acceleration_mps2
            station=self.scene.route.project(state.x,state.y)
            target=self.scene.route.point(min(self.scene.route.length,station+max(cfg.tracker_minimum_lookahead_m,cfg.tracker_lookahead_time_s*state.v)))
        else:
            if now>plan.times[-1]+1e-8:raise ValueError('Expired independent plan')
            at=min(plan.times[-1],now+dt)
            wanted=float(np.interp(at,plan.times,plan.speeds))
            requested=float(np.interp(at,plan.times,plan.accelerations))+cfg.tracker_speed_gain_per_s*(wanted-state.v)
            key=id(plan)
            if key not in self._line_cache:
                self._line_cache={key:LineString(plan.xy)}
            line=self._line_cache[key];station=float(line.project(Point(state.x,state.y)))
            q=line.interpolate(min(line.length,station+max(cfg.tracker_minimum_lookahead_m,cfg.tracker_lookahead_time_s*state.v)))
            target=(q.x,q.y)
        requested=float(np.clip(requested,self.settings.minimum_acceleration_mps2,self.settings.maximum_acceleration_mps2))
        jerk=self.settings.normal_jerk_limit_mps3
        acceleration=float(np.clip(requested,state.a-jerk*dt,state.a+jerk*dt))
        # v+a*dt >= a²/(2J) reserves speed to ramp braking back to zero.
        acceleration=max(acceleration,jerk*dt-math.sqrt((jerk*dt)**2+2*jerk*state.v))
        dx,dy=target[0]-state.x,target[1]-state.y;distance=math.hypot(dx,dy)
        lr=v['wheelbase_m']*v['rear_axle_to_center_fraction']
        if distance<1e-5:desired=state.steering
        else:
            curvature=2*math.sin(wrap(math.atan2(dy,dx)-state.phi-state.slip_angle))/distance
            beta=math.asin(float(np.clip(lr*curvature,-.99,.99)))
            desired=math.atan(math.tan(beta)/v['rear_axle_to_center_fraction'])
        speed=max(0.,state.v+acceleration*dt)
        sin_bound=min(1.,v['maximum_yaw_rate_rad_s']*lr/max(speed,1e-8),
            v['maximum_lateral_acceleration_mps2']*lr/max(speed*speed,1e-8))
        limit=min(v['maximum_steering_rad'],math.atan(math.tan(math.asin(sin_bound))/v['rear_axle_to_center_fraction']))
        low=max(-limit,state.steering-v['maximum_steering_rate_rad_s']*dt)
        high=min(limit,state.steering+v['maximum_steering_rate_rad_s']*dt)
        if low>high+1e-8:raise ValueError('No physical steering command at this state')
        steering=float(np.clip(desired,low,high))
        return Control(acceleration,steering,self.settings.reference_speed_mps,self.settings.reference_speed_mps,
            False,False,max(0.,self.scene.route.length-state.p_e),station)

    def rollout(self,state,start,end,plan=None,*,brake_from=None):
        from planning_control.controlled_ego_336 import propagate
        dt=self.settings.control_step_s;n=int(round((end-start)/dt))
        if n<1 or abs(n*dt-(end-start))>1e-7:raise ValueError('Rollout times must align with control clock')
        states=[state];times=[start];controls=[]
        for i in range(n):
            now=start+i*dt;brake=brake_from is not None and now>=brake_from-1e-8
            control=self.control(states[-1],now,dt,plan,brake=brake)
            after=propagate(states[-1],control,dt,self.vehicle,self.scene.route)
            states.append(after);times.append(start+(i+1)*dt);controls.append(control)
        return tuple(states),np.asarray(times),tuple(controls)


@dataclass(frozen=True)
class ControlDecision:
    control: object
    mode: str
    certified: bool
    reason: str
    observation_cutoff_s: float
    snapshot_sha256: str
    jerk_exception: bool=False


class FRSController:
    def __init__(self,scene,*,hidden_config=None,planning_config=None):
        self.scene=scene;self.config=planning_config or PlanningConfig()
        if abs(self.config.trajectory_step_s-scene.settings.control_step_s)>1e-10:
            raise ValueError('Safety and execution clocks must match')
        self.world=HiddenWorldModel(scene,hidden_config);self.tracker=PhysicalTracker(scene,self.config)
        if scene.settings.search_horizon_s>self.world.config.maximum_future_horizon_s+1e-8:
            raise ValueError('Search horizon exceeds declared hidden prediction coverage')
        if scene.settings.search_horizon_s<scene.settings.replanning_period_s:
            raise ValueError('Search horizon must cover the next scheduled replan')
        self.plans=[];self.decisions=[];self.last_plan=None;self.request=None
        self._normal_rollout=None;self._backup_rollout=None;self._initial_time=None;self._next_replan=-math.inf
        self._mode=None;self._last_decision=None;self._last_command_time=None;self._in_search=False

    def observe(self,packet):
        if self._in_search:raise RuntimeError('Actual observations cannot change an active search request')
        return self.world.update(packet)

    def _record(self,record):
        record.update(self.request.audit_record());record['checker_counts']=dict(self.request.state_checker.counts)
        self.plans.append(record)
        return record

    def plan(self,packet):
        snapshot=self.observe(packet);packet=self.world.current_packet;now=snapshot.time_s;state=packet.ego
        self.request=FrozenPlanningRequest(self.scene,snapshot,packet,self.config)
        self.last_plan=None;self._mode=None;self._normal_rollout=None;self._backup_rollout=None
        record=dict(time_s=now,entry_point='A_star.plan_openloop',normal_plan_accepted=False,
            observation_conditioning='FIXED_DURING_SEARCH',failure=None,actual_initial_state=asdict(state),
            search_horizon_s=self.scene.settings.search_horizon_s,
            search_step_s=self.scene.settings.search_step_s,
            replanning_period_s=self.scene.settings.replanning_period_s,
            sensing_period_s=self.scene.settings.sensing_period_s,
            control_step_s=self.scene.settings.control_step_s,
            hidden_prediction_support_s=snapshot.config.maximum_future_horizon_s,
            braking_backup_horizon_s=snapshot.config.maximum_future_horizon_s)
        started=time.perf_counter();planner=A_star.from_config(self.request,self.scene.route,self.scene.settings)
        self._in_search=True
        try:
            seed=self.scene.route.to_frenet(state.x,state.y)
            record.update(seed_station_m=seed.station_m,seed_lateral_m=seed.lateral_m)
            planner.plan_openloop(seed.station_m,seed.lateral_m,state.v,now,None,snapshot,initial_acceleration=state.a)
            nominal=DensePlan.from_search(planner,self.scene.route,self.scene.settings.control_step_s)
            record.update(search_status=planner.search_status,expanded_nodes=planner.expanded_nodes)
            if nominal is not None:
                normal=self.tracker.rollout(state,now,nominal.times[-1],nominal)
                check=self.request.state_checker.check_trajectory(normal[0],normal[1])
                record['physical_plan_check']=check
                if check['passed']:
                    backup=self.tracker.rollout(state,now,now+snapshot.config.maximum_future_horizon_s,nominal,
                        brake_from=now+self.scene.settings.replanning_period_s)
                    backup_check=self.request.state_checker.check_trajectory(backup[0],backup[1])
                    record['braking_backup_check']=backup_check
                    if backup_check['passed'] and backup[0][-1].v<.05:
                        self.last_plan=nominal;self._mode='INDEPENDENT_PLAN'
                        self._normal_rollout=normal;self._backup_rollout=backup
                        record['normal_plan_accepted']=True
                    else:record['failure']='BRAKING_BACKUP_NOT_CERTIFIED'
                else:record['failure']='PHYSICAL_TRACKING_ROLLOUT_REJECTED'
            else:record['failure']=planner.search_status
        except (ValueError,ArithmeticError) as error:
            record['failure']=type(error).__name__+': '+str(error)
        finally:self._in_search=False
        if self._mode is None:
            try:
                brake=self.tracker.rollout(state,now,now+snapshot.config.maximum_future_horizon_s,brake_from=now)
                check=self.request.state_checker.check_trajectory(brake[0],brake[1])
                record['recovery_check']=check
                if check['passed'] and brake[0][-1].v<.05:
                    self._mode='CERTIFIED_BRAKE';self._normal_rollout=brake;self._backup_rollout=brake
            except (ValueError,ArithmeticError) as error:record['recovery_failure']=str(error)
        if self._mode is None:self._mode='EMERGENCY_UNCERTIFIED'
        self._initial_time=now;self._next_replan=now+self.scene.settings.replanning_period_s
        record.update(mode=self._mode,wall_s=time.perf_counter()-started)
        return self._record(record)

    def _remaining_valid(self,snapshot,packet):
        if self._normal_rollout is None:return False
        expected_index=int(round((snapshot.time_s-self._initial_time)/self.scene.settings.control_step_s))
        normal=self._normal_rollout
        if not 0<=expected_index<len(normal[0])-1 or state_error(normal[0][expected_index],packet.ego)>self.config.expected_state_tolerance:
            return False
        if self.request.snapshot.source_frame==snapshot.source_frame:return True
        # Only actual fresh observations create this new request. Old searches
        # and their occupancies are not edited or given imagined future views.
        fresh=FrozenPlanningRequest(self.scene,snapshot,packet,self.config)
        for rollout in (self._normal_rollout,self._backup_rollout):
            states,times,_=rollout
            if not fresh.state_checker.check_trajectory(states[expected_index:],times[expected_index:])['passed']:
                return False
        self.request=fresh
        return True

    def command(self,packet):
        snapshot=self.observe(packet);accepted=self.world.current_packet;now=snapshot.time_s;state=accepted.ego
        if self._last_command_time is not None and abs(now-self._last_command_time)<1e-9:return self._last_decision
        if now>=self._next_replan-1e-8 or not self._remaining_valid(snapshot,accepted):self.plan(accepted)
        dt=self.scene.settings.control_step_s
        if self._mode=='EMERGENCY_UNCERTIFIED':
            from planning_control.controlled_ego_336 import Control
            control=Control(self.scene.settings.minimum_acceleration_mps2,state.steering,
                self.scene.settings.reference_speed_mps,0.,False,False,0.,state.p_e)
            decision=ControlDecision(control,self._mode,False,'NO_CERTIFIED_PLAN_OR_BRAKING_BACKUP',
                self.request.request_time_s,self.request.snapshot_sha256,True)
        else:
            control=self.tracker.control(state,now,dt,self.last_plan,brake=self._mode=='CERTIFIED_BRAKE')
            decision=ControlDecision(control,self._mode,True,'FIXED_CUTOFF_PLAN_AND_BACKUP_VERIFIED',
                self.request.request_time_s,self.request.snapshot_sha256)
        self._last_command_time=now;self._last_decision=decision;self.decisions.append(decision)
        return decision


def build_controller(scene,**kwargs):return FRSController(scene,**kwargs)
