"""One immutable vehicle-state snapshot for occlusion and collision prediction.

An already conditioned VehicleBelief is reused by identity. Historical inputs
without depth evidence get ONE unconditioned state from the same V3 motion
model; consumers never implement their own speed/heading/size assumptions.
"""
from dataclasses import asdict,dataclass
import hashlib
import json
import math

from shapely import wkb

from .vehicle_belief import advance,body_envelope,from_track

MODEL='SIXIAN_SHARED_VEHICLE_STATE_V7_OUTER_AFFINE_COVER'
VEHICLE_CLASSES=('car','truck','bus')


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _track_digest(tracks):
    # CausalObservationAdapter normalizes real-valued inputs to float. Match
    # semantically equal public packets (e.g. x=10 versus x=10.0) canonically.
    records=[]
    for t in sorted(tracks,key=lambda t:t.last_measurement.key):
        if t.last_measurement.agent_type not in VEHICLE_CLASSES:continue
        r=asdict(t);r['age_s']=float(r['age_s'])
        for k in ('predicted_x','predicted_y'):
            if r[k] is not None:r[k]=float(r[k])
        for k in ('measurement_time_s','x','y','vx','vy','body_yaw','length','width'):
            r['last_measurement'][k]=float(r['last_measurement'][k])
        records.append(r)
    return _digest(records)


def _posterior_digest(beliefs):
    return _digest([b.digest_record() for b in sorted(beliefs,key=lambda b:b.key)])


@dataclass(frozen=True)
class VehicleBodySet:
    key: tuple[str,str]
    start_s: float
    end_s: float
    body_wkb: bytes

    @property
    def geometry(self):return wkb.loads(self.body_wkb)


@dataclass(frozen=True)
class VehiclePrediction:
    time_s: float
    config: object
    states: tuple
    current_bodies: tuple[VehicleBodySet,...]
    source_tracks_sha256: str
    source_posteriors_sha256: str
    state_sha256: str

    def validate_source(self,packet,config,beliefs):
        if (abs(packet.source_time_s-self.time_s)>1e-8 or config!=self.config or
            _track_digest(packet.tracks)!=self.source_tracks_sha256 or
            _posterior_digest(beliefs)!=self.source_posteriors_sha256):
            raise ValueError('Vehicle prediction snapshot/source mismatch')

    def validate_planning_bounds(self,planning_config):
        c=self.config;p=planning_config
        requested=((p.vehicle_maximum_acceleration_mps2,c.occluder_maximum_acceleration_mps2),
            (p.vehicle_maximum_deceleration_mps2,c.occluder_maximum_deceleration_mps2),
            (p.vehicle_lateral_growth_mps,c.occluder_lateral_velocity_bound_mps),
            (p.vehicle_position_error_m,c.occluder_position_error_m),
            (p.vehicle_speed_error_mps,c.occluder_measured_speed_error_mps))
        if any(a>b+1e-9 for a,b in requested):
            raise ValueError('Vehicle bounds exceed the shared state model; refreeze before planning')

    def project(self,start,end=None):
        end=start if end is None else end
        if (not all(math.isfinite(v) for v in (start,end)) or start<self.time_s-1e-8 or end<start or
            end-self.time_s>self.config.maximum_future_horizon_s+1e-8):
            raise ValueError('Invalid shared vehicle prediction interval')
        if abs(start-self.time_s)<1e-10 and abs(end-self.time_s)<1e-10:return self.current_bodies
        return tuple(VehicleBodySet(b.key,start,end,body_envelope(b,start,end,self.config).wkb) for b in self.states)

    def occupancies(self,start,end=None):
        return tuple(body.geometry for body in self.project(start,end))


def freeze_vehicle_prediction(packet,config,beliefs=()):
    now=packet.source_time_s
    if isinstance(now,bool) or not math.isfinite(now):raise ValueError('Invalid vehicle state cutoff')
    tracks={t.last_measurement.key:t for t in packet.tracks if t.last_measurement.agent_type in VEHICLE_CLASSES}
    posteriors={b.key:b for b in beliefs}
    if len(posteriors)!=len(beliefs) or posteriors.keys()-tracks.keys():raise ValueError('Unexpected vehicle posterior identities')
    if posteriors and posteriors.keys()!=tracks.keys():raise ValueError('Incomplete vehicle posterior snapshot')
    states=[]
    for key,track in sorted(tracks.items()):
        b=posteriors.get(key)
        if b is None:b=advance(from_track(track,config),now,config)
        elif abs(b.time_s-now)>1e-8 or abs(b.last_measurement_s-track.last_measurement.measurement_time_s)>1e-8:
            raise ValueError('Stale vehicle posterior in current snapshot')
        states.append(b)
    states=tuple(states)
    bodies=tuple(VehicleBodySet(b.key,now,now,body_envelope(b,now,now,config).wkb) for b in states)
    tracks_sha=_track_digest(packet.tracks);posteriors_sha=_posterior_digest(beliefs)
    signature=_digest(dict(model=MODEL,time_s=now,config=config.as_dict(),states=[b.digest_record() for b in states],
        current_body_wkb=[b.body_wkb.hex() for b in bodies],source_tracks_sha256=tracks_sha,source_posteriors_sha256=posteriors_sha))
    return VehiclePrediction(now,config,states,bodies,tracks_sha,posteriors_sha,signature)
