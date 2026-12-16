"""Causal hidden-set filtering using static geometry and legal measurements.

Negative evidence assumes the shared ideal geometric detector: a whole possible
target body that is in coverage and clear of every causal occluder is detected.
Unknown map exterior, range exterior and uncertain vehicle shadows stay hidden.
Seeing one bicycle never consumes another anonymous region or path hypothesis.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
import math
from types import SimpleNamespace

import numpy as np
import shapely
from shapely.geometry import GeometryCollection, MultiPoint, Point, Polygon, box

from .hidden_config import HiddenFRSConfig
from .observations import CausalObservationAdapter
from .occupancy import (HiddenBelief, checked, crossing_domain, maximum_travel,
    outer_disk, propagate_phase, union, observed_occupancy)
from .vehicle_belief import update_vehicle_beliefs
from .vehicle_prediction import freeze_vehicle_prediction

PORT_STATUS='CAUSAL_HIDDEN_SET_FILTER_READY'


def _sensor_coverage(origin,yaw,visibility,guard):
    from planning_control.perception_coverage import coverage_polygon
    cfg=dict(visibility);cfg['sensor_range_m']=float(cfg['sensor_range_m'])-guard
    if cfg['sensor_coverage_mode']=='single_sector':
        cfg['sensor_sectors']=[[0.,float(cfg['sensor_fov_deg'])]]
    elif cfg['sensor_coverage_mode']!='sector_union':raise ValueError('Unsupported shared sensor mode')
    return checked(coverage_polygon(origin,yaw,SimpleNamespace(**cfg)))


def _convex_shadow(origin,body,maximum_range_m,guard):
    """Enclose all rays behind a convex possible vehicle body within range.

    Extreme rays are extended past a far plane enclosing the sensor disk, not
    just to a fixed ray length (which can miss the middle of a wide cone).
    """
    origin=np.asarray(origin,float)
    if body.distance(Point(origin))<=guard:return outer_disk(*origin,maximum_range_m+guard)
    coords=np.asarray(body.exterior.coords)[:-1];angles=np.mod(np.arctan2(coords[:,1]-origin[1],coords[:,0]-origin[0]),2*math.pi)
    angles=np.sort(angles);gaps=np.diff(np.r_[angles,angles[0]+2*math.pi]);cut=int(np.argmax(gaps))
    start=float(angles[(cut+1)%len(angles)]);span=2*math.pi-float(gaps[cut]);end=start+span
    if span>=math.pi-1e-6:return outer_disk(*origin,maximum_range_m+guard)
    far=max(maximum_range_m+guard,float(np.max(np.linalg.norm(coords-origin,axis=1))))*2/math.cos(span/2)
    ends=[origin+far*np.array([math.cos(a),math.sin(a)]) for a in (start,end)]
    return checked(MultiPoint(np.vstack((coords,ends))).convex_hull)


def convex_shadow_pieces(geometry,audit=None,*,guard=1e-6):
    """Cover a valid possibly disconnected/holed body without bridging branches.

    Constrained triangles cover concave polygon interiors and preserve holes.
    Verify coverage separately. A failed triangulation uses a conservative hull
    of that component only and is recorded; no repaired/shrunk set is accepted.
    """
    checked(geometry);pieces=[]
    parts=[geometry]
    while parts:
        part=parts.pop()
        if part.is_empty:continue
        if hasattr(part,'geoms'):
            parts.extend(part.geoms);continue
        if part.geom_type in ('Point','LineString','LinearRing'):
            original=part
            part=part.buffer(2*guard,quad_segs=1,join_style=2)
            if part.is_empty or not part.is_valid or not part.covers(original):
                raise ArithmeticError('Failed to enclose degenerate vehicle-body component')
            if audit is not None:audit['degenerate_pieces_padded']=audit.get('degenerate_pieces_padded',0)+1
        if part.geom_type!='Polygon':raise ValueError('Expected polygonal vehicle body set')
        hull=part.convex_hull
        if hull.equals(part):pieces.append(part);continue
        triangles=tuple(shapely.constrained_delaunay_triangles(part).geoms)
        cover=union(triangles)
        if not triangles or not cover.covers(part) or not part.covers(cover):
            pieces.append(hull)
            if audit is not None:audit['convex_cover_fallbacks']=audit.get('convex_cover_fallbacks',0)+1
        else:pieces.extend(triangles)
    if audit is not None:audit['convex_pieces']=len(pieces)
    return tuple(pieces)


def shadow_envelope(origin,occluder,maximum_range_m,guard=1e-6,*,audit=None):
    """Union rays behind every possible body piece; never hull all branches."""
    if occluder.is_empty:return GeometryCollection()
    checked(occluder)
    if occluder.distance(Point(origin))<=guard:return outer_disk(*origin,maximum_range_m+guard)
    return union(_convex_shadow(origin,piece,maximum_range_m,guard)
        for piece in convex_shadow_pieces(occluder,audit,guard=guard))


def _occluder_body(track,now,config):
    """Compatibility wrapper; uses the SAME state/body model as collisions."""
    packet=SimpleNamespace(source_time_s=now,tracks=(track,))
    return freeze_vehicle_prediction(packet,config).occupancies(now,now)[0]


@dataclass(frozen=True)
class VehicleShadowSet:
    key: tuple
    state_sha256: str
    body_wkb: bytes
    shadow_wkb: bytes
    convex_pieces: int
    convex_cover_fallbacks: int
    degenerate_pieces_padded: int = 0


@dataclass(frozen=True)
class VisibilityFrame:
    time_s: float
    origin: tuple
    sensor_range_m: float
    coverage: object
    shadows: object
    guaranteed_visible: object
    in_range_vehicle_occlusion: object
    out_of_range: object
    out_of_fov: object
    map_unobservable: object
    analysis_domain: object
    causal_occluder_keys: tuple
    vehicle_prediction: object = None
    vehicle_shadow_sets: tuple = ()
    model_visible: object = None
    observed_free: object = None
    sensor_unknown: object = None
    evidence_mode: str = 'MODEL_VISIBILITY_AND_DETECTION_ABSENCE'

    @property
    def certified_empty(self):return self.guaranteed_visible


@dataclass(frozen=True)
class HiddenSnapshot:
    time_s: float
    source_frame: int
    config: HiddenFRSConfig
    conflict_region: object
    beliefs: tuple
    bicycle_tracks: tuple
    visibility: VisibilityFrame
    bicycle_history: tuple = ()
    vehicle_beliefs: tuple = ()
    free_space: object = None
    vehicle_prediction: object = None

    def predict(self,start_s,end_s=None):
        from .occupancy import predict_occupancies
        return predict_occupancies(self,start_s,end_s)


class HiddenWorldModel:
    """One branch's persistent anonymous sets plus identified VRU memory."""
    def __init__(self,scene,config=None):
        self.scene=scene;self.config=config or HiddenFRSConfig();self._sensor=scene.visibility_config
        self._observations=CausalObservationAdapter(scene.settings,history_max_age_s=self.config.stale_track_age_s)
        # Guides also cover the approach/exit shoulders of the junction. Their
        # finite relevance window therefore includes the whole hard road, not
        # only the CAD junction polygon. No hypothesis is dropped at this edge.
        relevance=union([scene.corridor,scene.junction])
        self.paths=tuple(crossing_domain(h,relevance,self.config) for h in scene.hypotheses)
        b=self.config.bicycle;self._radius=b.body_radius_m+b.lateral_center_bound_m+self.config.geometry_guard_m
        self._cells={};domains=[]
        for path in self.paths:
            edges=np.r_[np.arange(path.lower_s,path.upper_s,self.config.visibility_cell_m),path.upper_s]
            cells=tuple(path.rectangle(float(a)-self._radius,float(z)+self._radius,self._radius) for a,z in zip(edges,edges[1:]))
            self._cells[path.path_id]=(edges,np.asarray(cells,dtype=object))
            domains.append(path.rectangle(path.lower_s-self._radius,path.upper_s+self._radius,self._radius))
        self._mapped=union([scene.corridor,scene.junction]);self.analysis_domain=union([self._mapped]+domains)
        self._snapshot=None;self._last_packet=None

    def _visibility(self,packet,vehicle_beliefs=(),vehicle_prediction=None):
        cfg=self._sensor;c=self.config
        origin=(packet.ego.x+cfg['observer_longitudinal_offset_m']*math.cos(packet.ego.phi),
                packet.ego.y+cfg['observer_longitudinal_offset_m']*math.sin(packet.ego.phi))
        coverage=_sensor_coverage(origin,packet.ego.phi,cfg,c.geometry_guard_m)
        radius=float(cfg['sensor_range_m']);occluders=[];keys=[];shadow_sets=[]
        prediction=vehicle_prediction or freeze_vehicle_prediction(packet,c,vehicle_beliefs)
        prediction.validate_source(packet,c,vehicle_beliefs)
        body_sets={body.key:body for body in prediction.current_bodies}
        for t in packet.tracks:
            if t.last_measurement.agent_type in cfg['occluder_classes']:
                key=t.last_measurement.key
                if key not in body_sets:raise ValueError('No shared vehicle model for opaque class: '+t.last_measurement.agent_type)
                body=body_sets[key];audit={}
                shadow=checked(shadow_envelope(origin,body.geometry,radius,c.geometry_guard_m,audit=audit).intersection(coverage))
                occluders.append(shadow);keys.append(key)
                shadow_sets.append(VehicleShadowSet(key,prediction.state_sha256,body.body_wkb,shadow.wkb,
                    audit.get('convex_pieces',0),audit.get('convex_cover_fallbacks',0),audit.get('degenerate_pieces_padded',0)))
        shadows=union(occluders)
        model_visible=checked(coverage.difference(shadows).intersection(self._mapped))
        observed_free=GeometryCollection();sensor_unknown=GeometryCollection()
        evidence_mode='MODEL_VISIBILITY_AND_DETECTION_ABSENCE'
        if packet.free_space is None:
            visible=model_visible
        else:
            # Current sensor evidence is independent of these uncertain bodies:
            # never infer emptiness from a self-shadowing belief. A measured free
            # region is usable outside the car-drivable map as well; unknown
            # range/FOV/shadow exterior still supplies no negative evidence.
            observed_free=checked(packet.free_space.free.intersection(coverage))
            sensor_unknown=checked(coverage.difference(observed_free))
            visible=observed_free;evidence_mode='CURRENT_DEPTH_EMPTY'
            # Keep predicted shadows intact for consistency/audit. Current
            # measured emptiness overrides conservative model shadows, while
            # depth-unknown space is never cleared merely by absent tracks.
        range_disk=outer_disk(*origin,radius+c.geometry_guard_m)
        return VisibilityFrame(packet.source_time_s,origin,radius,coverage,shadows,visible,
            checked(coverage.intersection(shadows)),checked(self.analysis_domain.difference(range_disk)),
            checked(self.analysis_domain.intersection(range_disk).difference(coverage)),
            checked(self._mapped.difference(visible)),self.analysis_domain,tuple(keys),
            prediction,tuple(shadow_sets),model_visible,observed_free,sensor_unknown,evidence_mode)

    @property
    def current_packet(self):
        return self._last_packet

    def _filter(self,path,phase,frame,measured_bicycles):
        edges,cells=self._cells[path.path_id];free=np.asarray(shapely.covers(frame.certified_empty,cells),bool)
        # Existing detections explain occupied neighborhoods, without assuming a
        # known number of VRUs and without deleting any other path's hypotheses.
        occupied=union(outer_disk(d.x,d.y,self.config.bicycle.body_radius_m+
            self.config.bicycle.measured_position_error_m) for d in measured_bicycles)
        nearby=np.asarray(shapely.intersects(cells,occupied),bool)
        free &= ~nearby
        strips=[];start=None
        for i,hidden in enumerate(~free):
            if hidden and start is None:start=i
            if start is not None and (not hidden or i==len(free)-1):
                end=i if not hidden else i+1
                strips.append(box(float(edges[start]),0.,float(edges[end]),self.config.bicycle.maximum_speed_mps));start=None
        filtered=checked(phase.intersection(union(strips)))
        centers=np.array([path.point(float((a+z)/2)) for a,z in zip(edges,edges[1:])])
        outside=np.linalg.norm(centers-np.asarray(frame.origin),axis=1)>frame.sensor_range_m
        unresolved_shadows=frame.shadows if frame.observed_free is None else checked(frame.shadows.difference(frame.observed_free))
        blocked=np.asarray(shapely.intersects(cells,unresolved_shadows),bool)
        counts=(('OUT_OF_RANGE',int(np.count_nonzero(~free & outside))),
                ('IN_RANGE_VEHICLE_OCCLUSION',int(np.count_nonzero(~free & ~outside & blocked))),
                ('DETECTED_TARGET_NEIGHBORHOOD',int(np.count_nonzero(nearby))),
                ('OTHER_UNCERTIFIED',int(np.count_nonzero(~free & ~outside & ~blocked & ~nearby))),
                ('CERTIFIED_EMPTY',int(np.count_nonzero(free))))
        return filtered,counts

    def update(self,packet):
        # A failed geometry/model check cannot advance the legal input prefix.
        candidate=deepcopy(self._observations);accepted=candidate.accept(packet)
        if self._last_packet is not None and accepted==self._last_packet:return self._snapshot
        now=accepted.source_time_s
        from planning_control.free_space_observation import parse_free_space
        parse_free_space(accepted.free_space,scene_uid=accepted.scene_uid,time_s=now,
            frame=accepted.source_left_frame,ego=accepted.ego,config=self._sensor)
        previous_vehicles=() if self._snapshot is None else self._snapshot.vehicle_beliefs
        vehicle_beliefs=update_vehicle_beliefs(previous_vehicles,accepted,self.config)
        vehicle_prediction=freeze_vehicle_prediction(accepted,self.config,vehicle_beliefs)
        bicycles=tuple(t for t in accepted.tracks if t.last_measurement.agent_type=='bicycle')
        unsupported=[t.last_measurement.agent_type for t in accepted.tracks
            if t.last_measurement.agent_type in self._sensor['target_classes'] and t.last_measurement.agent_type!='bicycle']
        if unsupported:raise ValueError('No frozen hidden/observed model for target classes: '+str(unsupported))
        # Immutable actual-measurement history, retained relative to each last
        # measurement even after a target becomes stale. Commit transactionally.
        previous_history=() if self._snapshot is None else self._snapshot.bicycle_history
        history_by_key={(d.key,d.measurement_time_s):d for d in previous_history}
        for d in accepted.current_measurements:
            if d.agent_type=='bicycle':history_by_key[(d.key,d.measurement_time_s)]=d
        latest={t.last_measurement.key:t.last_measurement.measurement_time_s for t in bicycles}
        history=tuple(d for _,d in sorted(history_by_key.items())
            if d.key in latest and latest[d.key]-d.measurement_time_s<=self.config.observed_motion.history_window_s+1e-9)
        for track in bicycles:
            observed_occupancy(track,now,now,now,self.config,self.scene.conflict_region,
                accepted.source_left_frame,history=history)
        on_sense_clock=abs(now/self.scene.settings.sensing_period_s-round(now/self.scene.settings.sensing_period_s))<1e-7
        if self._snapshot is None and not on_sense_clock:raise ValueError('Initialize on a sensor tick or replay its lawful prefix')
        if on_sense_clock:
            frame=self._visibility(accepted,vehicle_beliefs,vehicle_prediction);beliefs=[]
            previous={} if self._snapshot is None else {b.path.path_id:b for b in self._snapshot.beliefs}
            measured=[d for d in accepted.current_measurements if d.agent_type=='bicycle']
            for path in self.paths:
                if path.path_id not in previous:
                    phase=box(path.lower_s,0.,path.upper_s,self.config.bicycle.maximum_speed_mps)
                else:
                    old=previous[path.path_id];dt=now-old.belief_time_s
                    phase=propagate_phase(old.phase,dt,dt,self.config)
                    entering=box(path.lower_s,0.,path.lower_s+self.config.bicycle.maximum_speed_mps*dt,
                        self.config.bicycle.maximum_speed_mps)
                    phase=union([phase,entering])
                phase,counts=self._filter(path,phase,frame,measured)
                beliefs.append(HiddenBelief(path,phase,now,counts))
            snapshot=HiddenSnapshot(now,accepted.source_left_frame,self.config,self.scene.conflict_region,
                tuple(beliefs),bicycles,frame,history,vehicle_beliefs,accepted.free_space,vehicle_prediction)
        else:
            # No new negative evidence between sensor ticks. Occupancy propagation
            # uses the retained belief timestamp, including this measurement age.
            beliefs=self._snapshot.beliefs
            if beliefs and now-min(b.belief_time_s for b in beliefs)>self.scene.settings.sensing_period_s+1e-8:
                # A skipped sensor frame supplies no negative evidence. Include
                # open-boundary arrivals while advancing the stale prior.
                advanced=[]
                for old in beliefs:
                    dt=now-old.belief_time_s;path=old.path
                    phase=propagate_phase(old.phase,dt,dt,self.config)
                    entry=box(path.lower_s,0.,path.lower_s+self.config.bicycle.maximum_speed_mps*dt,
                        self.config.bicycle.maximum_speed_mps)
                    domain=box(path.lower_s,0.,path.upper_s,self.config.bicycle.maximum_speed_mps)
                    advanced.append(HiddenBelief(path,checked(union([phase,entry]).intersection(domain)),now,old.cause_counts))
                beliefs=tuple(advanced)
            snapshot=HiddenSnapshot(now,accepted.source_left_frame,self.config,self.scene.conflict_region,
                beliefs,bicycles,self._snapshot.visibility,history,vehicle_beliefs,None,vehicle_prediction)
        self._observations=candidate;self._last_packet=accepted;self._snapshot=snapshot
        return snapshot


def update_hidden_regions(model,packet):
    if not isinstance(model,HiddenWorldModel):raise TypeError('Expected persistent HiddenWorldModel')
    return model.update(packet)
