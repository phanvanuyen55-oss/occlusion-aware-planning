"""One immutable occupancy package per lawful planning cycle.

No scene/CSV reader, future truth, actor-lifetime lookup or predictor lives here.
The CV kernel below is the arithmetic extracted verbatim from the former
CVGraphAdapter.set_predictions; it remains the compatibility path too.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
import time

import numpy as np
import shapely

from planning_control.jh_legacy_geometry import rectangle_vertices


SCHEMA='LAWFUL_SHARED_PREDICTION_OCCUPANCY_V1'


def legacy_cv_grid(predictions, step_count, dt, capacity):
    """Existing centre-CV kernel, same scalar/vector operations and ordering."""
    if len(predictions)>capacity:
        raise ValueError('Lawful actor capacity exceeded; refuse to silently drop objects')
    mask=np.zeros(capacity);x=np.zeros((capacity,step_count));y=x.copy()
    times=np.arange(1,step_count+1)*dt
    for i,p in enumerate(predictions):
        mask[i]=1.;x[i]=p['x']+p['vx']*times;y[i]=p['y']+p['vy']*times
    return times,mask,x,y


class _ReadOnlyArray(np.ndarray):
    """Also protect a shared ndarray's shape/dtype header from in-place edits."""
    def __setattr__(self,name,value):
        if name in ('shape','dtype','strides'):raise ValueError('Shared prediction array header is immutable')
        super().__setattr__(name,value)

    def resize(self,*args,**kwargs):raise ValueError('Shared prediction array cannot resize')


def immutable_array(value,dtype=float):
    """Bytes-backed array: even setflags(write=True) cannot change the owner."""
    a=np.ascontiguousarray(value,dtype=dtype)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape).view(_ReadOnlyArray)


def key(p):return str(p['namespace']),str(p['original_id'])


def finite_or_none(value):
    try:v=float(value)
    except (ValueError,TypeError):return None
    return v if math.isfinite(v) else None


def array_record(a):
    return a.tolist() if np.isfinite(a).all() else np.where(np.isfinite(a),a,None).tolist()


def provenance_from_case(config,resolved):
    """Static source descriptions only. No hidden actor states or ID roster."""
    metadata=dict(adapter=config['case']['adapter'],
        reference_point=config['data']['coordinates']['reference_point'],
        heading_source='LAST_LAWFUL_DETECTION.body_yaw; per-sample proxy branch not transported by Detection',
        heading_policy=resolved['orientation'],
        dimension_source=('CLASS_TEMPLATE_FROM_LAST_LAWFUL_DETECTION' if config['case']['adapter']=='jh_package_v1'
                          else 'ACCEPTED_SIND_DIMENSIONS_FROM_LAST_LAWFUL_DETECTION'),
        dimension_reference=config['geometry']['templates'],
        angle_semantics='radian motion-direction/body-yaw proxy; not an independent body-yaw measurement' if
            config['case']['adapter']=='jh_package_v1' else 'accepted source body orientation; no new yaw predictor')
    if resolved.get('background_heading') is not None:
        policy=resolved['background_heading']
        metadata['environment_heading_correction']={k:deepcopy(policy[k]) for k in (
            'version','minimum_reliable_speed_mps','maximum_history_gap_s','low_speed_rule',
            'initial_fallback','gap_rule','future_samples_used')}
        metadata['environment_heading_correction']['scope']='EXPLICIT_BACKGROUND_SUBSET_ENVIRONMENT_SIDE'
    return metadata


@dataclass(frozen=True,slots=True)
class PredictionActor:
    namespace: str
    original_id: str
    internal_id: str
    agent_type: str
    nlp_slot: int | None
    nlp_mask: int
    last_measurement_time_s: float
    measurement_age_s: float
    tracking_status: str
    history_count: int
    heading_source: str
    dimension_source: str
    length_m: float | None
    width_m: float | None
    last_heading_rad: float | None
    geometry_valid: bool
    invalid_data_reasons: tuple[str,...]
    internal_id_kind: str='SCENE_NAMESPACE_ORIGINAL_ID_TRACK_KEY_NOT_COMMONROAD_ID'
    heading_model: str='HOLD_LAST_LAWFUL_HEADING_PROXY_NO_TURN_RATE_OR_SMOOTHING'
    uncertainty_status: str='NOT_IMPLEMENTED_NO_INFLATION'


@dataclass(frozen=True,slots=True)
class PredictionSlot:
    slot_index: int
    actor_index: int | None
    namespace: str | None
    original_id: str | None
    mask: int
    invalid_reason: str | None


@dataclass(frozen=True,slots=True)
class UnpredictedTrack:
    namespace: str
    original_id: str
    last_measurement_time_s: float
    tracking_status: str
    reason: str


@dataclass(frozen=True,slots=True)
class PredictionOccupancyPackage:
    uid: str
    scene_uid: str
    cycle_id: int
    source_time_s: float
    simulation_time_s: float
    grid_dt_s: float
    step_count: int
    nlp_capacity: int
    cv_enabled: bool
    actors: tuple[PredictionActor,...]
    slots: tuple[PredictionSlot,...]
    unpredicted_tracks: tuple[UnpredictedTrack,...]
    # Index0 is the existing current-state diagnostic anchor, NOT an NLP step.
    step_indices: np.ndarray
    relative_times_s: np.ndarray
    absolute_times_s: np.ndarray
    simulation_times_s: np.ndarray
    centres_xy: np.ndarray             # actor, anchor+future step, xy
    heading_rad: np.ndarray            # actor, anchor+future step
    length_m: np.ndarray
    width_m: np.ndarray
    rotations: np.ndarray              # actor, anchor+future step, 2,2
    obb_corners_xy: np.ndarray         # actor, anchor+future step, 4,2; CCW
    nlp_parameters: np.ndarray         # ORIGINAL enable/mask/Fortran x/y layout
    shapes_by_step: tuple              # step -> immutable tuple of Shapely2 polygons
    provenance_json: str
    build_timing: tuple[tuple[str,float],...]

    @property
    def horizon_s(self):return self.step_count*self.grid_dt_s

    @property
    def nlp_actor_count(self):return sum(s.mask for s in self.slots)

    def for_branch(self,branch):
        if branch not in ('exploration','backup','diagnostic'):
            raise ValueError('Unknown shared prediction reader: '+str(branch))
        return self

    def nlp_xy(self):
        m,n=self.nlp_capacity,self.step_count
        x=self.nlp_parameters[1+m:1+m+m*n].reshape((m,n),order='F')
        y=self.nlp_parameters[1+m+m*n:].reshape((m,n),order='F')
        return x,y

    def constraint_actor_indices(self):
        """Validate the slot map, then cover ALL lawful package actors.

        Soft point costs keep their old nearest-slot buffer. Hard OBB readers
        must not mistake that buffer's row order for the actor-array order or
        silently omit lawful actors outside it. Empty slots have no geometry.
        """
        mapped=set()
        for expected_slot,s in enumerate(self.slots):
            if s.slot_index!=expected_slot or s.mask not in (0,1):
                raise ValueError('Invalid occupancy slot index/mask')
            if not s.mask:
                if s.actor_index is not None or s.namespace is not None or s.original_id is not None:
                    raise ValueError('Empty slot carries an actor')
                continue
            i=s.actor_index
            if i is None or not 0<=i<len(self.actors) or i in mapped:
                raise ValueError('Invalid/duplicate occupancy slot actor_index')
            a=self.actors[i]
            if (s.namespace,s.original_id)!=(a.namespace,a.original_id) or a.nlp_slot!=s.slot_index or a.nlp_mask!=1:
                raise ValueError('Occupancy slot identity disagrees with actor_index')
            mapped.add(i)
        for i,a in enumerate(self.actors):
            if bool(a.nlp_mask)!=(i in mapped):raise ValueError('Incomplete occupancy slot mapping')
            if not a.geometry_valid or not np.isfinite(self.obb_corners_xy[i]).all():
                raise ValueError('Invalid lawful OBB geometry: '+a.original_id)
        identities=[(a.namespace,a.original_id) for a in self.actors]
        if len(set(identities))!=len(identities):raise ValueError('Duplicate occupancy actor identity')
        return tuple(sorted(range(len(self.actors)),key=lambda i:identities[i]))

    def corners_at_relative(self,actor_index,times):
        """Interpolate STORED CV corners inside the package, no prediction.

        Constant heading makes linear corner interpolation exactly the existing
        constant-velocity translation. No scene or future-truth reader exists.
        """
        t=np.asarray(times,dtype=float)
        if not np.isfinite(t).all() or np.any(t<0.) or np.any(t>self.horizon_s+1e-10):
            raise ValueError('OBB constraint query outside lawful prediction horizon')
        q=np.clip(t/self.grid_dt_s,0.,self.step_count)
        lo=np.minimum(np.floor(q+1e-10).astype(int),self.step_count)
        hi=np.minimum(lo+1,self.step_count);alpha=np.clip(q-lo,0.,1.)
        return (self.obb_corners_xy[actor_index,lo]*(1-alpha[...,None,None])+
                self.obb_corners_xy[actor_index,hi]*alpha[...,None,None])

    def to_record(self):
        return dict(schema=SCHEMA,uid=self.uid,scene_uid=self.scene_uid,cycle_id=self.cycle_id,
            source_time_s=self.source_time_s,simulation_time_s=self.simulation_time_s,
            grid_dt_s=self.grid_dt_s,horizon_s=self.horizon_s,step_count=self.step_count,
            nlp_capacity=self.nlp_capacity,cv_enabled=self.cv_enabled,
            time_contract='occupancy index0=current anchor; NLP reads indices1..N only; absolute=source+relative; simulation=sim_start+relative',
            centre_reference='GEOMETRY_CENTER_ALREADY_CONVERTED_NO_EXTRA_OFFSET',
            heading_model='CONSTANT_LAST_LAWFUL_PROXY_HEADING',uncertainty=None,inflation_m=0.,
            actors=[asdict(a) for a in self.actors],slots=[asdict(s) for s in self.slots],
            unpredicted_tracks=[asdict(t) for t in self.unpredicted_tracks],
            arrays={name:array_record(getattr(self,name)) for name in ARRAY_NAMES},
            provenance=json.loads(self.provenance_json),build_timing_s=dict(self.build_timing),
            online_obb_collision_constraint=False,online_candidate_rejection=False)

    @classmethod
    def from_record(cls,record):
        """Deserialize stored geometry, never re-predict or recompute R/corners."""
        if record['schema']!=SCHEMA:raise ValueError('Unsupported prediction package')
        arrays={k:immutable_array(record['arrays'][k],int if k=='step_indices' else float) for k in ARRAY_NAMES}
        count=len(record['actors']);steps=record['step_count']+1
        # JSON's [] loses zero-dimensional shape information.
        shapes={'centres_xy':(count,steps,2),'heading_rad':(count,steps),'length_m':(count,steps),
                'width_m':(count,steps),'rotations':(count,steps,2,2),'obb_corners_xy':(count,steps,4,2)}
        arrays.update({k:arrays[k].reshape(shape) for k,shape in shapes.items()})
        actors=tuple(PredictionActor(**dict(a,invalid_data_reasons=tuple(a['invalid_data_reasons']))) for a in record['actors'])
        result=cls(uid=record['uid'],scene_uid=record['scene_uid'],cycle_id=record['cycle_id'],source_time_s=record['source_time_s'],
            simulation_time_s=record['simulation_time_s'],grid_dt_s=record['grid_dt_s'],step_count=record['step_count'],
            nlp_capacity=record['nlp_capacity'],cv_enabled=record['cv_enabled'],actors=actors,
            slots=tuple(PredictionSlot(**s) for s in record['slots']),
            unpredicted_tracks=tuple(UnpredictedTrack(**t) for t in record['unpredicted_tracks']),**arrays,
            shapes_by_step=stored_shapes(arrays['obb_corners_xy'],actors),
            provenance_json=json.dumps(record['provenance'],ensure_ascii=False,sort_keys=True),
            build_timing=tuple(record['build_timing_s'].items()))
        if len(result.slots)!=result.nlp_capacity:raise ValueError('Mismatched prediction slots')
        if not np.isfinite(result.nlp_parameters).all():raise ValueError('Invalid NLP centres')
        return result


ARRAY_NAMES=('step_indices','relative_times_s','absolute_times_s','simulation_times_s',
             'centres_xy','heading_rad','length_m','width_m','rotations','obb_corners_xy','nlp_parameters')


def stored_shapes(corners,actors):
    """Construct each immutable Shapely polygon once; tuple has no writable array."""
    count,steps=corners.shape[:2]
    valid=[i for i,a in enumerate(actors) if a.geometry_valid]
    shapes=shapely.polygons(corners[valid]) if valid else None
    lookup={i:j for j,i in enumerate(valid)}
    return tuple(tuple(shapes[lookup[i],k] if i in lookup else None for i in range(count)) for k in range(steps))


def build_prediction_occupancy(packet,predictions,selected,*,cycle_id,step_count,dt,capacity,enabled=True,provenance=None):
    """One construction after unchanged lawful-CV/nearest selection; no cache."""
    begin=time.perf_counter()
    if step_count<1 or dt<=0 or capacity<1:raise ValueError('Invalid prediction grid/capacity')
    index={key(p):i for i,p in enumerate(predictions)}
    selected_index={key(p):j for j,p in enumerate(selected)}
    if len(index)!=len(predictions) or len(selected_index)!=len(selected):raise ValueError('Duplicate lawful identity')
    if not set(selected_index)<=set(index) or len(selected)>capacity:raise ValueError('Invalid selected actor set')
    if any(p['last_measurement_time_s']>packet.source_time_s+1e-7 for p in predictions):raise ValueError('Future measurement')
    provenance=provenance or dict(adapter='NOT_TRANSPORTED',reference_point='GEOMETRY_CENTER_INPUT_NO_CONVERSION',
        heading_source='LAST_LAWFUL_DETECTION.body_yaw; upstream proxy branch not transported',
        dimension_source='LAST_LAWFUL_DETECTION.length,width; upstream size source not transported')
    t=time.perf_counter();future,_,xx,yy=legacy_cv_grid(predictions,step_count,dt,len(predictions))
    cv_s=time.perf_counter()-t
    if not np.isfinite(xx).all() or not np.isfinite(yy).all():raise ValueError('Nonfinite lawful centre prediction')
    anchors=np.asarray([[p['x'],p['y']] for p in predictions],float).reshape((-1,1,2))
    centres=np.concatenate((anchors,np.stack((xx,yy),axis=-1)),axis=1)
    if not np.isfinite(centres).all():raise ValueError('Nonfinite current geometry centre')
    offsets=np.r_[0.,future];a=len(predictions);nt=step_count+1
    actors=[]
    for p in predictions:
        length,width,yaw=(finite_or_none(p.get(k)) for k in ('length','width','body_yaw'))
        reasons=[]
        if length is None or length<=0:reasons.append('INVALID_LENGTH')
        if width is None or width<=0:reasons.append('INVALID_WIDTH')
        if yaw is None:reasons.append('INVALID_LAST_LAWFUL_HEADING')
        slot=selected_index.get(key(p))
        actors.append(PredictionActor(namespace=str(p['namespace']),original_id=str(p['original_id']),
            internal_id=json.dumps([packet.scene_uid,*key(p)],ensure_ascii=False,separators=(',',':')),
            agent_type=str(p['agent_type']),nlp_slot=slot,nlp_mask=int(slot is not None),
            last_measurement_time_s=float(p['last_measurement_time_s']),measurement_age_s=float(p['age_s']),
            tracking_status=p['estimate_status'],history_count=int(p['history_count']),
            heading_source=provenance['heading_source'],dimension_source=provenance['dimension_source'],
            length_m=length,width_m=width,last_heading_rad=yaw,geometry_valid=not reasons,invalid_data_reasons=tuple(reasons)))
    actors=tuple(actors)
    yaw=np.broadcast_to(np.asarray([a.last_heading_rad for a in actors],float)[:,None],(a,nt))
    length=np.broadcast_to(np.asarray([a.length_m for a in actors],float)[:,None],(a,nt))
    width=np.broadcast_to(np.asarray([a.width_m for a in actors],float)[:,None],(a,nt))
    t=time.perf_counter()
    rotations,corners=rectangle_vertices(centres[:,:,0],centres[:,:,1],yaw,length,width,return_rotations=True)
    shapes=stored_shapes(corners,actors);obb_s=time.perf_counter()-t
    # Extract the SAME old eight slots. No second CV calculation, branch copy,
    # predictor, class filtering or changed mask is introduced here.
    t=time.perf_counter();mask=np.zeros(capacity);nx=np.zeros((capacity,step_count));ny=nx.copy();slots=[]
    for slot in range(capacity):
        p=selected[slot] if slot<len(selected) else None;i=None if p is None else index[key(p)]
        if i is not None:mask[slot]=1.;nx[slot]=centres[i,1:,0];ny[slot]=centres[i,1:,1]
        slots.append(PredictionSlot(slot,i,None if p is None else str(p['namespace']),
            None if p is None else str(p['original_id']),int(p is not None),'EMPTY_NLP_SLOT' if p is None else None))
    extra=np.r_[float(enabled),mask,nx.ravel(order='F'),ny.ravel(order='F')]
    extraction_s=time.perf_counter()-t
    skipped=tuple(UnpredictedTrack(t.last_measurement.namespace,t.last_measurement.original_id,
        t.last_measurement.measurement_time_s,t.status,'STALE_HISTORY_ONLY_NO_CURRENT_PREDICTION')
        for t in packet.tracks if t.predicted_x is None or t.predicted_y is None)
    t=time.perf_counter()
    arrays={k:immutable_array(v,int if k=='step_indices' else float) for k,v in dict(
        step_indices=np.arange(nt),relative_times_s=offsets,absolute_times_s=packet.source_time_s+offsets,
        simulation_times_s=packet.sim_time_s+offsets,centres_xy=centres,heading_rad=yaw,length_m=length,width_m=width,
        rotations=rotations,obb_corners_xy=corners,nlp_parameters=extra).items()}
    freeze_s=time.perf_counter()-t
    return PredictionOccupancyPackage(uid=f'{packet.scene_uid}::plan{cycle_id}::t{float(packet.source_time_s).hex()}',
        scene_uid=packet.scene_uid,cycle_id=int(cycle_id),source_time_s=float(packet.source_time_s),simulation_time_s=float(packet.sim_time_s),
        grid_dt_s=float(dt),step_count=int(step_count),nlp_capacity=int(capacity),cv_enabled=bool(enabled),actors=actors,
        slots=tuple(slots),unpredicted_tracks=skipped,**arrays,shapes_by_step=shapes,
        provenance_json=json.dumps(provenance,ensure_ascii=False,sort_keys=True),
        build_timing=tuple(dict(cv_grid_s=cv_s,obb_rotation_corners_polygons_s=obb_s,nlp_extract_s=extraction_s,
            readonly_freeze_s=freeze_s,total_build_s=time.perf_counter()-begin).items()))
