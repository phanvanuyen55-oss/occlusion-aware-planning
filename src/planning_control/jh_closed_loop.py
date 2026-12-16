"""JH controller whitelist, transparent risk-speed plan and actuator/QP bridge.

No reader, complete scene object, hidden truth or original event time enters the
planner, constraint builder or worker. Fixed hidden risk is NOT inferred belief.
"""
from __future__ import annotations
from dataclasses import asdict,replace
import json
import math
from pathlib import Path
import queue
import subprocess
import threading
import time
from types import SimpleNamespace
import numpy as np
from four.dynamic_hocbf import clearance_constraint,failure_result
from planning_control.controlled_ego_336 import DemoSpeedPathController
from planning_control.explicit_vru_risk import assess_explicit_vru_risk,ExplicitVRURiskConfig
from planning_control.risk_margin import compute_dynamic_safety_margin,RiskMarginConfig


def observable_targets(packet):
    """Only memory predicts hidden actors. No existence oracle or future data."""
    return [dict(original_id=t.last_measurement.original_id,namespace=t.last_measurement.namespace,
        agent_type=t.last_measurement.agent_type,x=t.predicted_x,y=t.predicted_y,
        vx=t.last_measurement.vx,vy=t.last_measurement.vy,ax=0.,ay=0.,
        length=t.last_measurement.length,width=t.last_measurement.width,
        age_s=t.age_s,last_measurement_time_s=t.last_measurement.measurement_time_s,
        history_count=t.history_count,estimate_status=t.status)
        for t in packet.tracks if t.predicted_x is not None and t.predicted_y is not None]


class RiskSpeedPlanner:
    def __init__(self,route,vehicle,path,risk):
        self.route=route;self.vehicle=vehicle;self.path=path;self.config=dict(risk)
        self.margin=compute_dynamic_safety_margin(risk['preset_hidden_risk'],RiskMarginConfig(**risk['margin']))
        self.explicit=ExplicitVRURiskConfig()

    def command(self,packet,dt):
        risk=self.config; requested=risk['free_speed_mps']
        level='preset_only';assessments=[]
        motion_ego=SimpleNamespace(x=packet.ego.x,y=packet.ego.y,v=packet.ego.v,
                                   phi=packet.ego.phi+packet.ego.slip_angle)
        for t in observable_targets(packet):
            if t['agent_type'] not in ('motorcycle','bicycle','tricycle','pedestrian'):continue
            obs=dict(is_visible=True,x=t['x'],y=t['y'],vx=t['vx'],vy=t['vy'],
                distance_to_ego=math.hypot(t['x']-packet.ego.x,t['y']-packet.ego.y))
            a=assess_explicit_vru_risk(motion_ego,obs,self.explicit)
            assessments.append(dict(original_id=t['original_id'],**asdict(a),estimate_age_s=t['age_s']))
            if a.hard_stop_required or a.predicted_conflict or a.min_predicted_distance<=self.margin:
                requested=0.;level='causal_CV_conflict_stop'
            elif a.caution_required:
                requested=min(requested,risk['caution_speed_mps'])
                if level!='causal_CV_conflict_stop':level='causal_CV_caution'
        tracker=DemoSpeedPathController(self.route,self.vehicle,self.path,dict(target_speed_mps=requested))
        command=tracker.command(packet,dt)
        return command,dict(preset_risk=risk['preset_hidden_risk'],risk_input_type=risk['input_type'],
            risk_is_inferred_probability=False,decision=level,requested_speed_mps=requested,
            risk_margin_m=self.margin,explicit_assessments=assessments)


def execution_command(state,command,acceleration,dt,vehicle):
    """Physical bounds shared by A/B; return pre/post controls for residuals."""
    lower=max(vehicle['minimum_acceleration_mps2'],-state.v/dt)
    upper=min(vehicle['maximum_acceleration_mps2'],(vehicle['maximum_speed_mps']-state.v)/dt)
    a=float(np.clip(acceleration,lower,upper));next_speed=state.v+a*dt
    ratio=vehicle['rear_axle_to_center_fraction'];lr=vehicle['wheelbase_m']*ratio
    sinbound=min(1.,vehicle['maximum_yaw_rate_rad_s']*lr/max(next_speed,1e-8),
        vehicle['maximum_lateral_acceleration_mps2']*lr/max(next_speed**2,1e-8))
    bound=min(vehicle['maximum_steering_rad'],math.atan(math.tan(math.asin(sinbound))/ratio))
    lo=max(-bound,state.steering-vehicle['maximum_steering_rate_rad_s']*dt)
    hi=min(bound,state.steering+vehicle['maximum_steering_rate_rad_s']*dt)
    if lo>hi+1e-9:raise ValueError('Actuator steering constraints infeasible')
    delta=float(np.clip(command.steering,lo,hi))
    return replace(command,acceleration=a,steering=delta),dict(lower=lower,upper=upper,
        acceleration_clipped=abs(a-acceleration)>1e-8,steering_clipped=abs(delta-command.steering)>1e-8)


def dynamic_rows(packet,steering,dt,vehicle,margin,cfg):
    rate=(steering-packet.ego.steering)/dt
    return [dict(original_id=t['original_id'],last_measurement_time_s=t['last_measurement_time_s'],
        estimate_age_s=t['age_s'],estimate_status=t['estimate_status'],
        **clearance_constraint(packet.ego,t,rate,vehicle,margin,cfg['p1'],cfg['p2']))
        for t in observable_targets(packet)]


class QPWorker:
    def __init__(self,root,cfg,vehicle,stderr_path):
        self.cfg=cfg;self.counter=0;self.messages=queue.Queue();self.errors=Path(stderr_path).open('w',encoding='utf-8')
        self.process=subprocess.Popen([str(cfg['worker_python']),'-u',str(Path(root)/'scripts/jh01_qp_worker.py')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.errors,text=True,encoding='utf-8',
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        def read():
            for line in self.process.stdout:
                try:self.messages.put(json.loads(line))
                except ValueError:self.messages.put(dict(error='Unexpected worker output: '+line[:200]))
            self.messages.put(dict(error='Worker output closed'))
        self.reader=threading.Thread(target=read,daemon=True);self.reader.start()
        settings=dict(cfg,a_min=vehicle['minimum_acceleration_mps2'],a_max=vehicle['maximum_acceleration_mps2'])
        self.info=self.request(dict(op='init',config=settings),timeout=15.)
        if not self.info.get('ready'):raise RuntimeError('OSQP worker did not initialize')

    def request(self,data,timeout=None):
        self.counter+=1;rid=self.counter
        self.process.stdin.write(json.dumps(dict(data,request_id=rid),allow_nan=False)+'\n');self.process.stdin.flush()
        end=time.monotonic()+(self.cfg['transport_timeout_s'] if timeout is None else timeout)
        while True:
            msg=self.messages.get(timeout=max(.001,end-time.monotonic()))
            if 'error' in msg:raise RuntimeError(msg['error'])
            if msg.get('request_id')==rid:return msg['result']
            if time.monotonic()>=end:raise TimeoutError('QP response deadline')

    def solve(self,nominal,rows,lower,upper):
        begin=time.perf_counter()
        if not rows:
            return dict(acceleration=float(np.clip(nominal,lower,upper)),slack=0.,status='inactive_no_observed_tracks',
                success=True,fallback=False,failure_reason='',solve_wall_s=0.,iterations=0,
                solver_run_time_s=0.,deadline_exceeded=False,round_trip_s=0.)
        try:
            result=self.request(dict(op='solve',nominal=nominal,rows=[dict(A=r['A'],b=r['b']) for r in rows],lower=lower,upper=upper))
        except (Exception,) as exc:
            timed_out=isinstance(exc,(queue.Empty,TimeoutError))
            result=failure_result('WORKER_TRANSPORT_TIMEOUT' if timed_out else 'WORKER_TRANSPORT_FAILURE',lower,type(exc).__name__+': '+str(exc))
            result['deadline_exceeded']=timed_out
        result['round_trip_s']=time.perf_counter()-begin;return result

    def close(self):
        try:
            self.process.stdin.write(json.dumps(dict(op='close',request_id=-1))+'\n');self.process.stdin.flush()
            self.process.wait(timeout=5.)
        except Exception:self.process.terminate()
        self.errors.close()
