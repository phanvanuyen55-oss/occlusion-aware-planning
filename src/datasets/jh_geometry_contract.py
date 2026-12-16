"""Traceable units and explicit geometric reference points for JH.

A publisher unit declaration establishes the meaning of units, not independent
metric accuracy or measured footprint/body orientation. Nominal experiments
remain possible but cannot silently produce SI performance/constraint packets.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class UnitContract:
    length_factor: float = 1.0
    time_factor: float = 1.0
    publisher_verified: bool = False
    exploratory_scale: bool = False
    evidence_id: str = 'NO_UNIT_EVIDENCE'

    def __post_init__(self):
        if not all(math.isfinite(v) and v>0 for v in (self.length_factor,self.time_factor)):
            raise ValueError('Unit conversion factors must be finite and positive')

    @property
    def metric_allowed(self):
        return self.publisher_verified and not self.exploratory_scale

    @property
    def status(self):
        return 'PUBLISHER_DECLARED_SI_NOT_INDEPENDENTLY_SURVEYED' if self.metric_allowed else 'NOMINAL_UNITS_ONLY'

    @property
    def length_unit(self):return 'm' if self.metric_allowed else 'u'

    def factor(self, time_power=0):return self.length_factor/self.time_factor**time_power

    def convert(self,value,time_power=0):return np.asarray(value,dtype=float)*self.factor(time_power)

    def require_metric(self,purpose='physical performance'):
        if not self.metric_allowed:raise ValueError(f'{purpose}: SI units require verified publisher/conversion evidence; nominal run must use u, u/s, u/s^2')

    def schema(self):
        u=self.length_unit
        return dict(status=self.status,position_unit=u,velocity_unit=u+'/s',acceleration_unit=u+'/s^2',jerk_unit=u+'/s^3',
            time_unit='s',angle_unit='rad',length_factor=self.length_factor,time_factor=self.time_factor,
            publisher_evidence_verified=self.publisher_verified,independent_length_check_passed=False,
            physical_safety_or_model_calibration_proved=False,evidence_id=self.evidence_id)


def verify_publisher_units(config,source_csv_hash):
    """Check exact JH-specific README and cached official v4 provenance."""
    import json
    readme=Path(config['publisher_readme']);payload=readme.read_bytes();digest=hashlib.sha256(payload).hexdigest()
    if digest!=config['publisher_readme_sha256']:raise ValueError('Publisher README hash differs from accepted v4 artifact')
    downloaded=Path(config['downloaded_readme'])
    if hashlib.sha256(downloaded.read_bytes()).hexdigest()!=digest:raise ValueError('Downloaded official README differs from source package')
    text=payload.decode('utf-8-sig');lines=text.splitlines();header=next(i for i,l in enumerate(lines) if 'JH_total.csv/LC_total.csv' in l)
    unit_index=next(i for i in range(header+1,len(lines)) if '[m/s^3]' in lines[i] and '[m/s^2]' in lines[i])
    header_index=unit_index-2
    names=[v.strip() for v in lines[header_index].strip().strip('|').split('|')]
    units=[v.strip() for v in lines[unit_index].strip().strip('|').split('|')]
    fields=dict(zip(names,units,strict=True))
    expected={'world_x':'[m]','world_y':'[m]','speed_x':'[m/s]','speed_y':'[m/s]',
              'acc_x':'[m/s^2]','acc_y':'[m/s^2]','Jerk_x':'[m/s^3]','Jerk_y':'[m/s^3]','Angle':'rad'}
    if any(fields.get(k)!=v for k,v in expected.items()):raise ValueError('Official units are not the expected JH SI fields')
    manifest=json.loads(Path(config['download_manifest']).read_text(encoding='utf-8'))
    entry=next(r for r in manifest['text_sidecars'] if r['source_name']=='Figure/Figure/Introduction of VUR_Data.md')
    view=json.loads(Path(config['publisher_view']).read_text(encoding='utf-8'))
    ref='zcyan2/mixed-traffic-trajectory-dataset-in-from-shanghai'
    if manifest['ref']!=ref or int(manifest['version'])!=4 or entry['sha256']!=digest or view['ref']!=ref or int(view['currentVersionNumber'])!=4:
        raise ValueError('Official v4 identity/provenance mismatch')
    record=next(r for r in manifest['files'] if r['name']=='Intersection/Intersection/trajectory/JH_total.csv')
    evidence=dict(status='PUBLISHER_DECLARED_SI',source_dataset_ref=ref,source_version=4,source_csv_sha256=source_csv_hash,
        source_csv_declared_bytes=int(record['totalBytes']),publisher_readme=str(readme),publisher_readme_sha256=digest,
        jh_specific_scope_line=header+1,unit_row_line=unit_index+1,fields=expected,frame_time_unit='s',
        sampling_description='0.04 s nominal; use actual source timestamps',angle_semantics='movement course, not body yaw',
        position_reference='projected detection bounding-box centre',publisher_url=config['publisher_url'],paper_url=config['paper_url'],
        official_download_requests=[{k:r.get(k) for k in ('requested_url','http_status','sha256','completed_at_utc')}
            for r in manifest['requests'][:2]],independent_length_check_passed=False,
        correction='Previous baseline missed the JH-specific unit table; lack of independent surveying is distinct from lack of a publisher unit declaration')
    return UnitContract(publisher_verified=True,evidence_id='KAGGLE_V4_JH_README_'+digest[:16]),evidence


@dataclass(frozen=True)
class GeometryPolicy:
    size_multiplier: float = 1.0
    orientation_mode: str = 'legacy'
    observer_yaw_offset_rad: float = 0.0
    observer_centre_bias: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.size_multiplier) or self.size_multiplier<=0:raise ValueError('Invalid dimension multiplier')
        if self.orientation_mode not in ('legacy','raw_angle','causal_hold'):raise ValueError('Unknown orientation proxy policy')
        if not math.isfinite(self.observer_yaw_offset_rad+self.observer_centre_bias):raise ValueError('Nonfinite geometric sensitivity')


@dataclass(frozen=True)
class ReferenceGeometry:
    wheelbase: float = 2.8
    rear_to_reference_fraction: float = 0.5

    def __post_init__(self):
        if not math.isfinite(self.wheelbase+self.rear_to_reference_fraction) or self.wheelbase<=0 or not 0<self.rear_to_reference_fraction<1:raise ValueError('Invalid axle/reference model')

    @property
    def rear_to_center(self):return self.wheelbase*self.rear_to_reference_fraction

    def rear_position(self,center,yaw):return np.asarray(center)-self.rear_to_center*np.array([math.cos(yaw),math.sin(yaw)])

    def center_position(self,rear,yaw):return np.asarray(rear)+self.rear_to_center*np.array([math.cos(yaw),math.sin(yaw)])

    def rear_velocity(self,center_velocity,yaw,yaw_rate):
        return np.asarray(center_velocity)-self.rear_to_center*yaw_rate*np.array([-math.sin(yaw),math.cos(yaw)])

    def rear_acceleration(self,center_acceleration,yaw,yaw_rate,yaw_acceleration):
        e=np.array([math.cos(yaw),math.sin(yaw)]);n=np.array([-e[1],e[0]])
        return np.asarray(center_acceleration)-self.rear_to_center*yaw_acceleration*n+self.rear_to_center*yaw_rate**2*e

    def beta_limit(self,maximum_steering_rad):return math.atan(self.rear_to_reference_fraction*math.tan(maximum_steering_rad))


def causal_hold_heading(row,past_rows,quality,last_reliable=None):
    """Past-only finite-window displacement, holding the last supported course.

    This is a diagnostic alternative, not a validated measurement of body yaw.
    A gap clears history and held heading in the caller.
    """
    t=float(row['frame_time']);xy=np.array([float(row['world_x']),float(row['world_y'])])
    candidates=[r for r in past_rows if t-quality['causal_heading_window_s']-1e-8<=float(r['frame_time'])<t]
    for old in candidates:
        d=xy-np.array([float(old['world_x']),float(old['world_y'])])
        if np.isfinite(d).all() and np.linalg.norm(d)>=quality['minimum_causal_displacement']:
            return math.atan2(d[1],d[0]),'causal_window_course_proxy',True
    if last_reliable is not None:return last_reliable,'held_past_course_proxy_not_body_yaw',False
    angle=float(row['Angle']) if row.get('Angle','') else float('nan')
    if math.isfinite(angle):return math.atan2(math.sin(angle),math.cos(angle)),'initial_Angle_fallback_low_confidence',False
    return None,'orientation_unavailable',False
