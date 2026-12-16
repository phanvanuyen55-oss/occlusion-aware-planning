# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2021, The Trustees of Princeton University and The Regents of the
# University of California. All rights reserved.
# Prediction/braking adaptation informed by the upstream StateChecker; see
# LICENSE, upstream_snapshot and source_manifest.json for provenance and scope.
"""Full-time actor prediction and physical/front-stopping foundation.

Position/speed sets and the front-stopping criterion are one-dimensional.
They do not certify curved-road or crossing collisions: the CommonRoad/R0
intersection adapter must implement is_safe_plan/check_trajectory separately.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from shapely.geometry import MultiPoint, Polygon
from collections import Counter
from types import SimpleNamespace
import numpy as np
import shapely

from .config import FRSConfig, VehicleParameters
from .frs_math import (double_integrator_reachable_tube,
    double_integrator_stop_dangerzone, translate_polygon)

PORT_STATUS = "FOUNDATION_READY_SCENE_ADAPTATION_PENDING"


class PredictionCoverageError(ValueError):
    pass


@dataclass(frozen=True)
class ActorState:
    position_min_m: float
    position_max_m: float
    velocity_min_mps: float
    velocity_max_mps: float
    measurement_time_s: float
    parameters: VehicleParameters

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.position_min_m,self.position_max_m,
                self.velocity_min_mps,self.velocity_max_mps,self.measurement_time_s)):
            raise ValueError('Actor state must be finite')
        if self.position_min_m > self.position_max_m or not 0 <= self.velocity_min_mps <= self.velocity_max_mps <= self.parameters.maximum_speed_mps:
            raise ValueError('Invalid actor state intervals')


@dataclass(frozen=True)
class PhasePrediction:
    geometry: object
    measurement_time_s: float
    sense_time_s: float
    check_start_s: float
    check_end_s: float
    propagation_start_s: float
    propagation_end_s: float


class StateChecker:
    def __init__(self,vehicle: VehicleParameters,*,maximum_prediction_horizon_s=None):
        self.vehicle = vehicle
        self.a_max_accel = vehicle.maximum_acceleration_mps2
        self.a_max_decel = vehicle.maximum_deceleration_mps2
        self.ego_length = vehicle.length_m
        self.ego_width = vehicle.width_m
        if maximum_prediction_horizon_s is not None and (
                not math.isfinite(maximum_prediction_horizon_s) or maximum_prediction_horizon_s <= 0):
            raise ValueError('Prediction coverage limit must be positive')
        self.maximum_prediction_horizon_s = maximum_prediction_horizon_s

    @classmethod
    def from_config(cls,config: FRSConfig,**kwargs):
        return cls(config.vehicle,**kwargs)

    def predict_actor_tube(self,actor: ActorState,t_sense,t_start,t_end,*,n=20):
        if not all(math.isfinite(v) for v in (t_sense,t_start,t_end)):
            raise ValueError('Prediction times must be finite')
        if not actor.measurement_time_s <= t_sense <= t_start <= t_end:
            raise ValueError('Prediction requires causal, ordered timestamps')
        start,end = t_start-actor.measurement_time_s,t_end-actor.measurement_time_s
        if self.maximum_prediction_horizon_s is not None and end > self.maximum_prediction_horizon_s:
            raise PredictionCoverageError('Requested time exceeds declared coverage; prediction is not truncated')
        p = actor.parameters
        geometry = double_integrator_reachable_tube(actor.velocity_min_mps,actor.velocity_max_mps,
            start,end,p.maximum_acceleration_mps2,p.maximum_deceleration_mps2,
            0.,p.maximum_speed_mps,x_extend=p.length_m/2,n=n)
        coords = list(geometry.exterior.coords) if geometry.geom_type == 'Polygon' else list(geometry.coords)
        geometry = MultiPoint([(x+offset,v) for x,v in coords
            for offset in (actor.position_min_m,actor.position_max_m)]).convex_hull
        return PhasePrediction(geometry,actor.measurement_time_s,t_sense,t_start,t_end,start,end)

    def predict_actor_phase(self,actor,t_sense,t_check,*,n=20):
        return self.predict_actor_tube(actor,t_sense,t_check,t_check,n=n)

    def ego_footprint(self,x,y,yaw):
        if not all(math.isfinite(v) for v in (x,y,yaw)):
            raise ValueError('Footprint pose must be finite')
        c,s = math.cos(yaw),math.sin(yaw)
        return Polygon([(x+c*a-s*b,y+s*a+c*b) for a,b in (
            (-self.ego_length/2,-self.ego_width/2),(self.ego_length/2,-self.ego_width/2),
            (self.ego_length/2,self.ego_width/2),(-self.ego_length/2,self.ego_width/2))])

    def front_stopping_safe(self,ego_position,ego_speed,actor,t_sense,t_check):
        """Same-path front-braking margin; ego arguments describe t_check."""
        if not math.isfinite(ego_position) or not math.isfinite(ego_speed) or not 0 <= ego_speed <= self.vehicle.maximum_speed_mps:
            raise ValueError('Invalid ego state')
        prediction = self.predict_actor_phase(actor,t_sense,t_check)
        danger,_ = double_integrator_stop_dangerzone(ego_speed,self.a_max_decel,
            actor.parameters.maximum_speed_mps,x_extend=self.ego_length/2,
            object_max_deceleration=actor.parameters.maximum_deceleration_mps2)
        danger = translate_polygon(danger,ego_position)
        return prediction.geometry.disjoint(danger)

    def is_safe_plan(self,*args,**kwargs):
        raise NotImplementedError('FRS crossing/curved-road scene adaptation is not yet implemented')


def check_trajectory(*args, **kwargs):
    checker,states,times=args
    return checker.check_trajectory(states,times,**kwargs)


class SceneStateChecker(StateChecker):
    """Whole-body edge/rollout checks using ONE immutable observation cutoff."""
    def __init__(self,scene,request,config):
        super().__init__(scene.settings.vehicle)
        self.scene=scene;self.request=request;self.config=config
        shapely.prepare(scene.corridor)
        self.counts=Counter();self.last_reason=None

    def _result(self,passed,reason):
        self.last_reason=reason;self.counts[reason]+=1
        return dict(passed=bool(passed),reason=reason,observation_cutoff_s=self.request.request_time_s,
            snapshot_sha256=self.request.snapshot_sha256,
            scope='POSE_INTERPOLANT_BODY_SWEEP_AND_FIXED_CUTOFF_INTERVAL_OCCUPANCY')

    def check_trajectory(self,states,times,*,check_nominal_dynamics=False):
        from .trajectory import swept_body
        states=tuple(states);times=np.asarray(times,float)
        if len(states)<2 or times.shape!=(len(states),) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
            raise ValueError('Expected ordered dense states/timestamps')
        if times[0]<self.request.request_time_s-1e-8 or times[-1]-self.request.request_time_s>self.request.snapshot.config.maximum_future_horizon_s+1e-8:
            raise ValueError('Trajectory exceeds frozen prediction coverage')
        if np.max(np.diff(times))>self.config.trajectory_step_s+1e-8:
            return self._result(False,'INSUFFICIENT_SAMPLING')
        for index,(before,after) in enumerate(zip(states,states[1:])):
            dt=times[index+1]-times[index]
            if check_nominal_dynamics:
                yaw=math.atan2(math.sin(after.phi-before.phi),math.cos(after.phi-before.phi))/dt
                speed=max(before.v,after.v)
                if speed>self.vehicle.maximum_speed_mps+1e-6 or abs(yaw)>.6+1e-6 or abs(yaw*speed)>self.vehicle.maximum_lateral_acceleration_mps2+1e-6:
                    return self._result(False,'NOMINAL_PHYSICAL_BOUND')
            swept=swept_body(before,after,self.vehicle)
            if not self.scene.corridor.covers(swept) and swept.difference(self.scene.corridor).area>1e-6:
                return self._result(False,'WHOLE_BODY_ROAD_BOUNDARY')
            protected=swept.buffer(self.config.actor_clearance_m/math.cos(math.pi/64),quad_segs=16)
            for occupied in self.request.bins(float(times[index]),float(times[index+1])):
                if not occupied.disjoint(protected):return self._result(False,'FRS_SWEPT_INTERSECTION')
        return self._result(True,'SAFE_UNDER_DECLARED_MODELS')

    def is_safe_edge(self,parent,p,l,v,t0,t_end,snapshot):
        from .trajectory import edge_samples
        if snapshot is not self.request.snapshot or abs(t0-self.request.request_time_s)>1e-8:
            raise ValueError('An edge cannot substitute a new belief inside an open-loop request')
        start=t0+parent.t;duration=t_end-start
        states,times=edge_samples(self.scene.route,parent,p,l,v,duration,self.config.trajectory_step_s)
        result=self.check_trajectory(states,times+start,check_nominal_dynamics=True)
        return result['passed'],0.,0.

    def is_safe_plan(self,*args,**kwargs):
        raise ValueError('Endpoint-only certification is disabled; provide an edge or dense rollout')

