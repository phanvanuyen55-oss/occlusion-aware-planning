"""Explicit road hypotheses in unchanged CSV coordinates.

Standalone opt-in geometry interface: no planner/risk/controller imports or
default candidate. It transforms road polygons only, never scene/goal states.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon,Point,MultiPolygon,mapping
from shapely.ops import unary_union
from shapely.validation import explain_validity


def transform_xy(points,H,denominator_tolerance=1e-9):
    xy=np.asarray(points,dtype=float);matrix=np.asarray(H,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or matrix.shape!=(3,3) or not np.isfinite(xy).all() or not np.isfinite(matrix).all():
        raise ValueError('Finite Nx2 points and3x3 homography required')
    if abs(np.linalg.det(matrix))<=1e-15:raise ValueError('Singular road transform')
    q=np.column_stack((xy,np.ones(len(xy))))@matrix.T;w=q[:,2]
    if np.min(np.abs(w))<=denominator_tolerance or (np.min(w)<0<np.max(w)):
        raise ValueError('Road polygon crosses a projective horizon; refuse clipped/repaired substitute')
    return q[:,:2]/w[:,None]


def transform_polygon(geometry,H,tolerance=1e-9):
    if geometry.geom_type=='Polygon':
        return Polygon(transform_xy(geometry.exterior.coords,H,tolerance),
                       [transform_xy(r.coords,H,tolerance) for r in geometry.interiors])
    if geometry.geom_type=='MultiPolygon':
        return MultiPolygon([transform_polygon(g,H,tolerance) for g in geometry.geoms])
    raise ValueError('Road hypothesis must have polygonal area')


def relative_transform_metadata(csv_to_photo):
    """Relative road0→road180 in the SAME CSV frame, not a physical pivot."""
    relative=np.linalg.inv(np.asarray(csv_to_photo['180'],float))@np.asarray(csv_to_photo['0'],float)
    relative=relative/relative[2,2]
    if np.max(np.abs(relative[2,:2]))>1e-10:raise ValueError('Expected relative affine similarity, not arbitrary warp')
    A=relative[:2,:2];b=relative[:2,2];M=np.eye(2)-A
    centre=np.linalg.solve(M,b) if abs(np.linalg.det(M))>1e-12 else None
    return dict(road_0_to_180_in_csv=relative.tolist(),
        scale=float(np.linalg.norm(A[:,0])),rotation_degrees=math.degrees(math.atan2(A[1,0],A[0,0])),
        algebraic_fixed_point_csv=None if centre is None else centre.tolist(),
        centre_meaning='Algebraic fixed point of relative similarity, NOT a verified physical landmark or survey rotation centre',
        absolute_candidate_parameter_rotation_origin_csv=[0.,0.],
        absolute_origin_meaning='Frozen CSV-to-annotation matrices encode scale/rotation about coordinate origin plus translation; do not discard translation')


@dataclass(frozen=True)
class RoadHypothesis:
    candidate_id: str
    geometry: object
    metadata_json: str
    outside_area_tolerance_m2: float=1e-6
    distance_tolerance_m: float=1e-7

    @property
    def metadata(self):return json.loads(self.metadata_json)

    @property
    def components(self):
        return tuple(self.geometry.geoms) if self.geometry.geom_type=='MultiPolygon' else (self.geometry,)

    def planner_geometry(self):
        """Compatible Polygon/MultiPolygon for explicit future corridor injection.

        Returning this shape does not replace any online planner's corridor.
        """
        if not self.geometry.is_valid or self.geometry.is_empty:
            raise ValueError('Invalid/empty road hypothesis cannot be supplied as planner geometry')
        return self.geometry

    def check_obb(self,body):
        valid=bool(self.geometry.is_valid and not self.geometry.is_empty)
        if not valid:
            return dict(road_valid=False,validity_reason=explain_validity(self.geometry),
                        body_contained=None,outside_area_m2=None,body_status='UNKNOWN_INVALID_ROAD')
        outside=body.difference(self.geometry)
        area=float(outside.area)
        return dict(road_valid=True,validity_reason=explain_validity(self.geometry),
            body_contained=area<=self.outside_area_tolerance_m2,outside_area_m2=area,
            body_status='WITHIN_HYPOTHESIS' if area<=self.outside_area_tolerance_m2 else 'HYPOTHESIS_BOUNDARY_CONFLICT',
            exact_covers=bool(self.geometry.covers(body)),body_area_m2=float(body.area))

    def connectivity(self,start_xy,goal_xy,goal_radius_m):
        if goal_radius_m<=0:raise ValueError('Goal radius must be positive')
        if not self.geometry.is_valid or self.geometry.is_empty:
            return dict(status='UNKNOWN_INVALID_ROAD',start_component_ids=[],goal_centre_component_ids=[],
                full_goal_disk_component_ids=[],centres_same_component=None,start_and_full_goal_disk_same_component=None)
        s,g=Point(start_xy),Point(goal_xy);sc=[];gc=[];gd=[]
        for i,c in enumerate(self.components):
            if c.covers(s):sc.append(i)
            if c.covers(g):
                gc.append(i)
                # Exact disk-vs-polygon test; no polygonal-circle approximation.
                if c.boundary.distance(g)>=goal_radius_m-self.distance_tolerance_m:gd.append(i)
        return dict(status='COMPUTED_STATIC_ONLY',start_component_ids=sc,goal_centre_component_ids=gc,
            full_goal_disk_component_ids=gd,centres_same_component=bool(set(sc)&set(gc)),
            start_and_full_goal_disk_same_component=bool(set(sc)&set(gd)),
            component_count=len(self.components),
            component_definition='Polygon area components; single-point contacts do not merge faces',
            vehicle_passability_proved=False)

    def geojson(self):
        return dict(type='Feature',geometry=mapping(self.geometry),properties=dict(
            candidate_id=self.candidate_id,coordinate_frame='UNCHANGED_JH_CSV_WORLD_XY_M',
            status='ROAD_HYPOTHESIS_NOT_REGISTERED_REAL_ROAD',**self.metadata))


class RoadHypothesisSet:
    """Build both inverse-projected roads once; select explicitly by0/180."""
    def __init__(self,config,alignment,photo_metadata):
        self.config=config;boundary=config['boundary'];self.regions={}
        parts=[Polygon(p['pixel_vertices']) for p in boundary['parts']]
        if any(not p.is_valid for p in parts):
            raise ValueError('Invalid manual source patch; no automatic repair permitted')
        self.photo_geometry=unary_union(parts)
        candidates=alignment['csv_to_photo_candidates']
        H={k:candidates[k]['H_csv_to_photo_candidate'] for k in config['candidates']}
        self.relative=relative_transform_metadata(H)
        for key in config['candidates']:
            forward=np.asarray(H[key],float);inverse=np.linalg.inv(forward);inverse/=inverse[2,2]
            # Cross-check the disclosed annotation bridge, preserving full matrices.
            composed=np.linalg.inv(np.asarray(candidates[key]['H_csv_to_annotation_candidate']))@np.asarray(alignment['photo_annotation_homography'])
            composed/=composed[2,2]
            if np.max(np.abs(inverse-composed))>1e-8:raise ValueError('Frozen image/annotation transform chain inconsistent')
            road=transform_polygon(self.photo_geometry,inverse,config['geometry']['homography_denominator_tolerance'])
            metadata=dict(label=f'ROAD_HYPOTHESIS_{key}',registration_confirmed=False,
                photo_to_csv=inverse.tolist(),csv_to_photo=forward.tolist(),
                csv_to_annotation=candidates[key]['H_csv_to_annotation_candidate'],
                frozen_similarity_parameters=candidates[key]['parameters_scale_angle_translation'],
                relative_rotation=self.relative,boundary_source=boundary,source_photo=photo_metadata,
                automatic_repair=False,scene_transform='IDENTITY',goal_transform='IDENTITY')
            self.regions[key]=RoadHypothesis(key,road,json.dumps(metadata,ensure_ascii=False),
                config['geometry']['body_outside_area_tolerance_m2'],config['geometry']['distance_tolerance_m'])

    @classmethod
    def from_config(cls,path,project_root=None):
        root=Path(project_root) if project_root else Path(__file__).resolve().parents[1]
        path=Path(path);path=path if path.is_absolute() else root/path
        config=json.loads(path.read_text(encoding='utf-8-sig'))
        if config['schema_version']!=1 or config['candidates']!=['0','180']:
            raise ValueError('Only explicit frozen0/180 candidate pair is supported')
        if config['scene_coordinate_policy']!='CSV_UNCHANGED_ROADS_ONLY_TRANSFORMED':
            raise ValueError('Scene rotations are outside this road-only interface')
        inp=root/config['input_directory'];alignment=json.loads((inp/'alignment_status_and_transforms.json').read_text(encoding='utf-8'))
        manifest=json.loads((inp/'input_source_manifest.json').read_text(encoding='utf-8'))
        photo=Path(manifest['photo']['path'])
        digest=hashlib.sha256(photo.read_bytes()).hexdigest()
        if digest!=manifest['photo']['sha256'] or digest!=config['boundary']['source_photo_sha256']:
            raise ValueError('Road digitization source photo differs')
        return cls(config,alignment,manifest['photo'])

    def get(self,candidate_id):
        if candidate_id not in self.regions:raise ValueError('Explicit road candidate0 or180 required')
        return self.regions[candidate_id]
