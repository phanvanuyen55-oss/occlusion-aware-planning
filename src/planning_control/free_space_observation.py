"""Immutable current-frame sensor evidence; no replay or actor-truth interface."""
from dataclasses import asdict,dataclass,fields
import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import shapely
from shapely import wkb

from .perception_coverage import coverage_polygon

MODEL='IDEAL_CONTINUOUS_DEPTH_SHARED_OPACITY_V1'


def sensor_signature(config):
    def get(key,default):return config.get(key,default) if isinstance(config,dict) else getattr(config,key,default)
    profile={k:float(get(k,d)) for k,d in dict(sensor_range_m=50.,sensor_fov_deg=120.,
        observer_longitudinal_offset_m=0.,boundary_sample_spacing_m=.5,geometry_tolerance_m=1e-7,
        ray_endpoint_tolerance_m=1e-6,minimum_interior_intersection_length_m=1e-6,
        angular_tolerance_rad=1e-9,coverage_polygon_tolerance_m=.001).items()}
    profile.update(sensor_coverage_mode=get('sensor_coverage_mode','single_sector'),
        sensor_sectors=[list(map(float,s)) for s in get('sensor_sectors',())],
        occluder_classes=list(get('occluder_classes',())),target_classes=list(get('target_classes',())),
        detection_rule='ANY_ELIGIBLE_UNBLOCKED_CONTOUR_SAMPLE',free_space_model=MODEL)
    return hashlib.sha256(json.dumps(profile,sort_keys=True,allow_nan=False).encode()).hexdigest()


def configured_coverage(origin,yaw,config):
    raw=dict(config) if isinstance(config,dict) else dict(vars(config))
    if raw.get('sensor_coverage_mode','single_sector')=='single_sector':
        raw['sensor_sectors']=[[0.,raw['sensor_fov_deg']]]
    return coverage_polygon(origin,yaw,SimpleNamespace(**raw))


@dataclass(frozen=True)
class FreeSpaceObservation:
    scene_uid: str
    measurement_time_s: float
    source_frame: int
    sensor_origin_xy: tuple[float,float]
    observer_yaw_rad: float
    sensor_signature_sha256: str
    coverage_wkb_hex: str
    free_wkb_hex: str
    model: str = MODEL

    @property
    def coverage(self):return wkb.loads(bytes.fromhex(self.coverage_wkb_hex))

    @property
    def free(self):return wkb.loads(bytes.fromhex(self.free_wkb_hex))

    def as_dict(self):return asdict(self)


def parse_free_space(value,*,scene_uid,time_s,frame,ego=None,config=None):
    """Validate the public measurement contract, never reconstruct it from truth."""
    if value is None:return None
    expected={f.name for f in fields(FreeSpaceObservation)}
    raw=vars(value) if type(value) is FreeSpaceObservation else value
    if not isinstance(raw,dict) or set(raw)!=expected:raise ValueError('Unexpected free-space observation fields')
    raw=dict(raw)
    if raw['scene_uid']!=scene_uid or raw['model']!=MODEL:raise ValueError('Free-space scene/model mismatch')
    stamp=raw['measurement_time_s']
    if isinstance(stamp,bool) or not isinstance(stamp,(int,float)) or not math.isfinite(stamp) or abs(stamp-time_s)>1e-8:
        raise ValueError('Free-space evidence must be from this current frame')
    if type(raw['source_frame']) is not int or raw['source_frame']!=frame:raise ValueError('Free-space source frame mismatch')
    origin=raw['sensor_origin_xy'];yaw=raw['observer_yaw_rad']
    if (not isinstance(origin,(list,tuple)) or len(origin)!=2 or
        any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (*origin,yaw))):
        raise ValueError('Invalid free-space sensor pose')
    raw['sensor_origin_xy']=tuple(map(float,origin))
    signature=raw['sensor_signature_sha256']
    if not isinstance(signature,str) or len(signature)!=64 or any(c not in '0123456789abcdef' for c in signature):
        raise ValueError('Invalid sensor signature')
    observation=FreeSpaceObservation(**raw)
    try:coverage=observation.coverage;free=observation.free
    except Exception as exc:raise ValueError('Invalid sensor geometry encoding') from exc
    for geometry in (coverage,free):
        if geometry.geom_type not in ('Polygon','MultiPolygon','GeometryCollection') or not geometry.is_valid:
            raise ValueError('Invalid free-space polygon geometry')
        if geometry.geom_type=='GeometryCollection' and not geometry.is_empty:raise ValueError('Only empty geometry collections are permitted')
        if not np.isfinite(shapely.get_coordinates(geometry)).all():raise ValueError('Nonfinite free-space coordinates')
    if coverage.is_empty or free.difference(coverage).area>1e-9:raise ValueError('Free-space evidence exceeds coverage')
    if ego is not None and abs(math.atan2(math.sin(yaw-ego.phi),math.cos(yaw-ego.phi)))>1e-8:
        raise ValueError('Free-space observer yaw mismatch')
    if config is not None:
        if signature!=sensor_signature(config):raise ValueError('Free-space sensor configuration mismatch')
        offset=config['observer_longitudinal_offset_m'] if isinstance(config,dict) else config.observer_longitudinal_offset_m
        wanted=(ego.x+offset*math.cos(ego.phi),ego.y+offset*math.sin(ego.phi))
        if math.hypot(origin[0]-wanted[0],origin[1]-wanted[1])>1e-8:raise ValueError('Free-space sensor origin mismatch')
        expected_coverage=configured_coverage(wanted,ego.phi,config)
        if coverage.symmetric_difference(expected_coverage).area>1e-8:raise ValueError('Free-space coverage mismatch')
    return observation
