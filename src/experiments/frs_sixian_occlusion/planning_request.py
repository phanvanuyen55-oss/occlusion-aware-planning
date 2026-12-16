"""A fixed observation-time prediction context for independent open-loop A*.

There is no sensing or hidden-set update method. Future hypothetical ego poses
cannot change occupancies. Actual measurements bind a NEW request, leaving every
previous request and its cached predictions unchanged.
"""
from __future__ import annotations
from dataclasses import asdict,replace
import hashlib
import json
import math
from types import SimpleNamespace

import shapely

from .occupancy import union,predict_spatial_envelopes
from .planning_config import PlanningConfig
from .vehicle_prediction import freeze_vehicle_prediction


def snapshot_digest(snapshot,tracks):
    record=dict(time=snapshot.time_s,config=snapshot.config.as_dict(),
        tracks=[asdict(t) for t in tracks],bicycle_history=[asdict(d) for d in snapshot.bicycle_history])
    if snapshot.vehicle_beliefs:record['vehicle_beliefs']=[b.digest_record() for b in snapshot.vehicle_beliefs]
    if snapshot.free_space is not None:record['free_space']=snapshot.free_space.as_dict()
    if snapshot.vehicle_prediction is not None:record['vehicle_state_sha256']=snapshot.vehicle_prediction.state_sha256
    parts=[json.dumps(record,sort_keys=True,allow_nan=False).encode()]
    parts.extend(json.dumps(asdict(b.path),sort_keys=True).encode()+b.phase.wkb for b in snapshot.beliefs)
    return hashlib.sha256(b''.join(parts)).hexdigest()


def vehicle_occupancy(track,start,end,settings,config,*,hidden_config=None):
    """Legacy API delegated to the one shared vehicle model, without conditioning.

    Active planning uses snapshot.vehicle_prediction instead of rebuilding any
    state here. Settings is retained solely for compatibility with old callers.
    """
    from .hidden_config import HiddenFRSConfig
    shared=freeze_vehicle_prediction(SimpleNamespace(source_time_s=start,tracks=(track,)),hidden_config or HiddenFRSConfig())
    shared.validate_planning_bounds(config)
    return shared.occupancies(start,end)[0]


class FrozenPlanningRequest:
    openloop_only=True
    limit_lattice_to_horizon=True

    def __init__(self,scene,snapshot,packet,config=None):
        self.scene=scene;self._snapshot=snapshot;self.settings=scene.settings
        self.config=config or PlanningConfig();self.request_time_s=snapshot.time_s
        if abs(packet.source_time_s-snapshot.time_s)>1e-8:raise ValueError('Packet/snapshot clock mismatch')
        self.tracks=tuple(packet.tracks)
        if any(t.last_measurement.measurement_time_s>self.request_time_s+1e-8 for t in self.tracks):
            raise ValueError('Future track in planning request')
        self.vehicle_prediction=snapshot.vehicle_prediction or freeze_vehicle_prediction(packet,snapshot.config,snapshot.vehicle_beliefs)
        self.vehicle_prediction.validate_source(packet,snapshot.config,snapshot.vehicle_beliefs)
        if self.vehicle_prediction.states:self.vehicle_prediction.validate_planning_bounds(self.config)
        if snapshot.vehicle_prediction is None:self._snapshot=replace(snapshot,vehicle_prediction=self.vehicle_prediction)
        self.snapshot_sha256=snapshot_digest(self._snapshot,self.tracks)
        self._cache={};self.prediction_queries=[];self.forbidden_future_observation_calls=0
        self.object_manager=SimpleNamespace(predict_obstacle=self.explicit_predictions)
        from .state_checker import SceneStateChecker
        self.state_checker=SceneStateChecker(scene,self,self.config)

    @property
    def snapshot(self):return self._snapshot

    def reset_prediction(self):
        # The search may clear memoization, never recondition the belief.
        self._cache.clear();self.prediction_queries.clear()

    def predict(self,*args,**kwargs):
        self.forbidden_future_observation_calls+=1
        raise RuntimeError('Future observation conditioning is forbidden; call plan_openloop()')

    def explicit_predictions(self,start,end=None):
        return self.vehicle_prediction.occupancies(start,end)

    def occupancy(self,start,end):
        if not all(math.isfinite(q) for q in (start,end)) or not self.request_time_s-1e-8<=start<=end:
            raise ValueError('Invalid absolute prediction times')
        if end-self.request_time_s>self.snapshot.config.maximum_future_horizon_s+1e-8:
            raise ValueError('Prediction horizon exceeded; no truncation is permitted')
        key=(round(start-self.request_time_s,10),round(end-self.request_time_s,10))
        if key not in self._cache:
            hidden=predict_spatial_envelopes(self.snapshot,start,end)
            self._cache[key]=union(list(hidden)+list(self.explicit_predictions(start,end)))
            shapely.prepare(self._cache[key])
            self.prediction_queries.append(dict(start_s=start,end_s=end,observation_cutoff_s=self.request_time_s,
                snapshot_sha256=self.snapshot_sha256))
        return self._cache[key]

    def bins(self,start,end):
        step=self.config.occupancy_bin_s;origin=self.request_time_s
        low=int(math.floor((start-origin+1e-8)/step));high=int(math.ceil((end-origin-1e-8)/step))
        high=max(low+1,high)
        horizon=self.snapshot.config.maximum_future_horizon_s
        for index in range(low,high):
            a=origin+index*step;b=origin+min(horizon,(index+1)*step)
            if b<=a or a<origin-1e-8:raise ValueError('Invalid prediction bin')
            yield self.occupancy(a,b)

    def audit_record(self):
        return dict(request_time_s=self.request_time_s,snapshot_sha256=self.snapshot_sha256,
            vehicle_state_sha256=self.vehicle_prediction.state_sha256,
            observation_cutoff_s=self.request_time_s,forbidden_future_observation_calls=self.forbidden_future_observation_calls,
            prediction_bins=len(self._cache),future_observation_conditioning=False,
            maximum_measurement_time_s=max((t.last_measurement.measurement_time_s for t in self.tracks),default=None))
