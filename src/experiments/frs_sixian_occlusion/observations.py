"""Whitelist and causal-memory boundary for the existing ControllerInput.

Only evaluator-produced current measurements may extend history. This module
neither opens actor data nor certifies sensor visibility from measurements alone;
the evaluator must apply the shared visibility rules independently per branch.
At a handover, seed the saved legal packet prefix, never an arbitrary track list.
"""
from __future__ import annotations

from dataclasses import fields
import math

from .config import FRSConfig


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name+' must be a finite number')
    return float(value)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(name+' must be an integer >= '+str(minimum))
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip():raise ValueError(name+' must be nonempty text')
    return value


def _mapping(value, cls):
    if type(value) is cls:
        # Also reject attributes attached by bypassing the frozen dataclass API.
        if set(vars(value)) != {f.name for f in fields(cls)}:raise ValueError('Unexpected object fields')
        value={f.name:getattr(value,f.name) for f in fields(cls)}
    if isinstance(value,dict) and cls.__name__=='ControllerInput' and set(value)=={f.name for f in fields(cls)}-{'free_space'}:
        value=dict(value,free_space=None)  # Historical logs never imply negative evidence.
    if not isinstance(value, dict) or set(value) != {f.name for f in fields(cls)}:
        raise ValueError('Expected exact '+cls.__name__+' whitelist')
    return dict(value)


class CausalObservationAdapter:
    """One branch's transactional, strictly ordered legal observation memory."""
    def __init__(self, settings=None, *, scene_uid=None, history_max_age_s=4.):
        self.settings=settings or FRSConfig()
        self.scene_uid=None if scene_uid is None else _text(scene_uid,'scene_uid')
        self.history_max_age_s=_number(history_max_age_s,'history_max_age_s')
        if self.history_max_age_s < 0:raise ValueError('Negative prediction age')
        self._history={};self._last=None;self._accepted=0

    def accept(self, packet):
        from planning_control.controlled_ego_336 import ControllerInput, EgoState, Detection, TrackEstimate
        raw=_mapping(packet,ControllerInput)
        uid=_text(raw['scene_uid'],'scene_uid')
        if self.scene_uid is not None and uid != self.scene_uid:raise ValueError('Scene changed within stream')
        time=_number(raw['source_time_s'],'source_time_s');sim=_number(raw['sim_time_s'],'sim_time_s')
        frame=_integer(raw['source_left_frame'],'source_left_frame')
        if time < 0 or time > self.settings.duration_s+1e-7 or abs(time-sim)>1e-7:
            raise ValueError('Expected aligned source/simulation clocks in this experiment')
        if frame != math.floor((time+1e-8)/self.settings.sensing_period_s):
            raise ValueError('Source frame/time mismatch')
        tick=time/self.settings.control_step_s
        if abs(tick-round(tick))>1e-6:raise ValueError('Packet is off the control clock')
        ego_raw=_mapping(raw['ego'],EgoState)
        ego=EgoState(**{k:_number(v,'ego.'+k) for k,v in ego_raw.items()})
        if abs(ego.length-self.settings.vehicle_length_m)>1e-9 or abs(ego.width-self.settings.vehicle_width_m)>1e-9:
            raise ValueError('Ego dimensions differ from the declared vehicle')
        if not -1e-7 <= ego.v <= self.settings.maximum_speed_mps+1e-7:raise ValueError('Ego speed outside physical domain')

        def detection(value):
            d=_mapping(value,Detection)
            for k in ('scene_uid','namespace','original_id','agent_type'):d[k]=_text(d[k],k)
            d['source_frame']=_integer(d['source_frame'],'source_frame')
            for k in ('measurement_time_s','x','y','vx','vy','body_yaw','length','width'):d[k]=_number(d[k],k)
            if d['scene_uid'] != uid or d['original_id']=='5001':raise ValueError('Invalid detection identity')
            if d['length']<=0 or d['width']<=0:raise ValueError('Invalid actor dimensions')
            if not 0 <= d['measurement_time_s'] <= time+1e-7:raise ValueError('Future/negative measurement time')
            if abs(d['source_frame']*self.settings.sensing_period_s-d['measurement_time_s'])>1e-7:
                raise ValueError('Measurement is off the sensor clock')
            return Detection(**d)

        if not isinstance(raw['current_measurements'],(list,tuple)) or not isinstance(raw['tracks'],(list,tuple)):
            raise ValueError('Measurements/tracks must be explicit sequences')
        measurements=tuple(detection(d) for d in raw['current_measurements'])
        keys=[d.key for d in measurements]
        if len(set(keys))!=len(keys):raise ValueError('Duplicate current measurement')
        if any(abs(d.measurement_time_s-time)>1e-7 for d in measurements):raise ValueError('Current measurements must be fresh')
        tracks=[]
        for value in raw['tracks']:
            t=_mapping(value,TrackEstimate)
            t['last_measurement']=detection(t['last_measurement'])
            t['history_count']=_integer(t['history_count'],'history_count',1)
            t['age_s']=_number(t['age_s'],'age_s');t['status']=_text(t['status'],'status')
            for k in ('predicted_x','predicted_y'):
                if t[k] is not None:t[k]=_number(t[k],k)
            tracks.append(TrackEstimate(**t))
        from planning_control.free_space_observation import parse_free_space
        evidence=parse_free_space(raw['free_space'],scene_uid=uid,time_s=time,frame=frame,ego=ego)
        if evidence is not None and abs(time/self.settings.sensing_period_s-round(time/self.settings.sensing_period_s))>1e-7:
            raise ValueError('Depth-free evidence is off the sensing clock')
        sanitized=ControllerInput(uid,ego,time,sim,frame,measurements,tuple(tracks),evidence)
        if self._last is not None:
            if time < self._last.source_time_s-1e-9:raise ValueError('Observation clock moved backwards')
            if abs(time-self._last.source_time_s)<1e-9:
                if sanitized == self._last:return self._last
                raise ValueError('Different packet at an already accepted timestamp')

        # Copy and validate first; rejection cannot alter the lawful prefix.
        history=dict(self._history)
        for d in measurements:
            old,count=history.get(d.key,(None,0))
            if old is not None and d.measurement_time_s<=old.measurement_time_s:
                raise ValueError('Current measurements must extend history strictly')
            history[d.key]=(d,count+1)
        track_keys=set()
        for t in tracks:
            d=t.last_measurement
            if d.key in track_keys:raise ValueError('Duplicate track')
            track_keys.add(d.key)
            if d.key not in history or history[d.key]!=(d,t.history_count):
                raise ValueError('Track is not derived from the accepted measurement prefix')
            age=max(0.,time-d.measurement_time_s)
            if abs(t.age_s-age)>1e-7:raise ValueError('Incorrect track age')
            stale=age>self.history_max_age_s
            status='STALE_HISTORY_ONLY' if stale else 'MEASURED_NOW' if age<1e-7 else 'CAUSAL_CV_PREDICTION'
            if t.status!=status:raise ValueError('Incorrect track status')
            if stale:
                if t.predicted_x is not None or t.predicted_y is not None:raise ValueError('Stale track must not claim a CV prediction')
            elif (t.predicted_x is None or t.predicted_y is None or
                    abs(t.predicted_x-(d.x+d.vx*age))>1e-7 or abs(t.predicted_y-(d.y+d.vy*age))>1e-7):
                raise ValueError('Prediction does not follow the causal CV rule')
        if track_keys!=set(history):raise ValueError('Packet must include all accepted history, including stale tracks')
        self._history=history;self._last=sanitized;self.scene_uid=uid;self._accepted+=1
        return sanitized

    def seed_history(self, packets):
        for packet in packets:self.accept(packet)
        return self

    def summary(self):
        return dict(scene_uid=self.scene_uid,accepted_packets=self._accepted,
            last_time_s=None if self._last is None else self._last.source_time_s,
            observed_actor_keys=[list(k) for k in sorted(self._history)],
            measurement_counts={':'.join(k):v[1] for k,v in sorted(self._history.items())},
            sensor_visibility_certified=False,source_csv_opened=False)
