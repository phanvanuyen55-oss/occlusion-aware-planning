"""Read-only source-grounded replay models and separate manual-review storage.

No review field is inferred from the geometric model or trajectory labels.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np

from datasets.sind_native_commonroad import (
    RigidTransform, build_road_network, load_raw_recording, parse_native_map,
    read_json, read_recording_metadata, sha256,
)
from datasets.sind_dynamic_commonroad import load_pedestrians, vehicle_stream
from datasets.sind_case_visibility import convertible_native_map, read_case_pb
from datasets.sind_v2_csv_archive import checksums, checksum_name, exact_manifest_entry, extract_checked, resolve_member
from datasets.visibility_2d import Body, VisibilityConfig, analyse_pair, bodies_at_time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = 'SIND_TJ_SHIELD_TJ_8_5_3_R7_169_160_170'
REVIEW_FLAGS = ('left_turn_clear', 'occluded_to_visible_seen', 'suspected_spatiotemporal_conflict',
                'signal_or_right_of_way_pending')


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


@dataclass(frozen=True)
class Case:
    scenario_id: str
    source_scene_name: str
    observer_id: str
    occluder_id: str
    target_id: str
    target_namespace: str
    target_class: str
    start_frame: int
    end_frame: int
    official_shielding_frames: int
    metadata_support: str = 'UNKNOWN'

    @classmethod
    def from_row(cls, row):
        return cls(row['scenario_id'], row['source_scene_name'], row['observer_original_id'],
                   row['occluder_original_id'], row['target_original_id'], row['target_namespace'],
                   row['target_class'], int(row['start_frame']), int(row['end_frame']),
                   int(row['label_shielding_frames']), row.get('metadata_support', 'UNKNOWN'))

    @property
    def identity(self):
        return dict(source_scene_name=self.source_scene_name, observer_original_id=self.observer_id,
                    occluder_original_id=self.occluder_id, target_original_id=self.target_id,
                    target_namespace=self.target_namespace, start_frame=self.start_frame, end_frame=self.end_frame)

    @property
    def uid(self):
        return hashlib.sha256(json.dumps(self.identity, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()[:24]

    @property
    def label(self):
        return f'{self.source_scene_name} | {self.observer_id}—{self.occluder_id}—{self.target_id} | {self.start_frame}–{self.end_frame}'

    @property
    def role_keys(self):
        return [('vehicle', self.observer_id), ('vehicle', self.occluder_id), (self.target_namespace, self.target_id)]

    def matches_search(self, query):
        query = query.lower()
        for character in '—–→,，;；':
            query = query.replace(character, ' ')
        ids = {self.observer_id.lower(), self.occluder_id.lower(), self.target_id.lower()}
        haystack = (self.label+' '+self.target_class+' '+self.scenario_id).lower()
        return all(token in ids if token.isdecimal() or (token.startswith('p') and token[1:].isdecimal())
                   else token in haystack for token in query.split())


def load_catalog(path):
    cases = [Case.from_row(row) for row in csv_rows(path)]
    if len({c.uid for c in cases}) != len(cases) or len({c.scenario_id for c in cases}) != len(cases):
        raise ValueError('Candidate table contains duplicate full case identities or scenario IDs.')
    if any(c.end_frame < c.start_frame or not c.source_scene_name.startswith('tj_') for c in cases):
        raise ValueError('This catalog must retain the verified Tianjin source scene and inclusive label frames.')
    return cases


class ReviewStore:
    """Atomic keyed upsert; test reviews can use a separate review-dir."""
    def __init__(self, directory, cases):
        self.directory = Path(directory).resolve()
        if not self.directory.is_relative_to(ROOT/'outputs/sind_manual_review'):
            raise ValueError('Manual records must stay inside the independent outputs/sind_manual_review directory.')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cases = {c.uid:c for c in cases}
        self.path = self.directory/'manual_reviews.json'
        self.records = read_json(self.path).get('records', {}) if self.path.exists() else {}
        for uid, record in self.records.items():
            if uid not in self.cases or any(record.get(k) != v for k,v in self.cases[uid].identity.items()):
                raise ValueError('Saved review identity differs from the full source/IDs/frame interval; do not guess a replacement.')
        self.session_path = self.directory/'session_state.json'
        self.session = read_json(self.session_path) if self.session_path.exists() else {'frames':{},'ranges':{}}

    def save(self, case, *, conclusion, notes, frame, flags):
        if conclusion not in ('UNREVIEWED', 'KEEP', 'PENDING', 'EXCLUDE'):
            raise ValueError('Unknown manual review conclusion.')
        if set(flags) != set(REVIEW_FLAGS) or any(v not in ('YES','NO','UNKNOWN') for v in flags.values()):
            raise ValueError('Manual fields require independent YES / NO / UNKNOWN values.')
        record = dict(case_uid=case.uid, scenario_id=case.scenario_id, **case.identity,
                      target_original_class=case.target_class, manual_conclusion=conclusion,
                      notes=str(notes), viewed_source_frame=int(frame), **flags,
                      updated_utc=datetime.now(timezone.utc).isoformat(),
                      automatic_main_experiment_qualification=False)
        self.records[case.uid] = record
        atomic_json(self.path, dict(schema_version=1, record_semantics='Human review only; no automatic experiment qualification', records=self.records))
        rows = sorted(self.records.values(), key=lambda r:(r['source_scene_name'],r['start_frame'],r['case_uid']))
        path = self.directory/'manual_reviews.csv'
        temporary = path.with_suffix('.csv.tmp')
        with temporary.open('w',encoding='utf-8-sig',newline='') as file:
            writer=csv.DictWriter(file,list(rows[0]));writer.writeheader();writer.writerows(rows)
        temporary.replace(path)
        self.save_view(case, frame)
        return record

    def save_view(self, case, frame, frame_range=None):
        self.session.setdefault('frames',{})[case.uid] = int(frame)
        if frame_range is not None:
            self.session.setdefault('ranges',{})[case.uid] = list(map(int,frame_range))
        atomic_json(self.session_path,self.session)


class PlaybackClock:
    """Source time follows elapsed wall time; the slider itself holds raw IDs."""
    def __init__(self, times):
        self.times=np.asarray(times,dtype=float)
        if len(self.times)<1 or not np.isfinite(self.times).all() or np.any(np.diff(self.times)<=0):
            raise ValueError('Replay needs strictly increasing measured source timestamps.')
        self.speed=1.0;self.running=False;self.anchor_wall=0.;self.anchor_source=float(self.times[0])

    def seek(self,index,now=None):
        self.anchor_source=float(self.times[index]);self.anchor_wall=time.perf_counter() if now is None else now

    def start(self,index,now=None):
        self.seek(index,now);self.running=True

    def source_time(self,now=None):
        now=time.perf_counter() if now is None else now
        return self.anchor_source+(now-self.anchor_wall)*self.speed if self.running else self.anchor_source

    def set_speed(self,speed,now=None):
        if speed not in (.25,.5,1.,2.):raise ValueError('Unsupported playback speed.')
        now=time.perf_counter() if now is None else now
        self.anchor_source=self.source_time(now);self.anchor_wall=now;self.speed=float(speed)

    def index_at(self,now=None):
        return min(len(self.times)-1,max(0,int(np.searchsorted(self.times,self.source_time(now),side='right')-1)))


@dataclass
class MapLayer:
    scenario: object = None
    native: object = None
    reason: str = ''


@dataclass
class Recording:
    name: str
    dt: float
    origin: float
    first_frame: int
    last_frame: int
    map_layer: MapLayer
    source_description: str
    frames: dict[int,dict[int,Body]] = field(default_factory=dict)
    frame_times: dict[int,float] = field(default_factory=dict)
    streams: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    visibility: dict = field(default_factory=dict)
    model_intervals: list = field(default_factory=list)
    is_accepted: bool = False
    _indices: dict = field(default_factory=dict)
    _track_indices: dict = field(default_factory=dict)
    _body_cache: OrderedDict = field(default_factory=OrderedDict)

    def source_time(self,frame):
        return self.frame_times.get(frame,self.origin+frame*self.dt)

    def prepare_streams(self):
        keys=sorted({(s.namespace,str(raw)) for s in self.streams for raw in np.unique(s.track_ids)})
        object_ids={key:i+1 for i,key in enumerate(keys)}
        for s in self.streams:
            indices=np.argsort(s.frames,kind='stable')
            split=np.flatnonzero(np.diff(s.frames[indices]))+1
            self._indices[s.namespace]={int(s.frames[g[0]]):g for g in np.split(indices,split) if len(g)}
            for raw in np.unique(s.track_ids):
                ii=np.flatnonzero(s.track_ids==raw);ii=ii[np.argsort(s.frames[ii])]
                self._track_indices[s.namespace,str(raw)]=(s,ii,object_ids[s.namespace,str(raw)])

    def bodies(self,frame,config):
        if self.is_accepted:return self.frames.get(frame,{})
        if frame in self._body_cache:
            self._body_cache.move_to_end(frame);return self._body_cache[frame]
        bodies={}
        for stream in self.streams:
            for i in self._indices[stream.namespace].get(frame,[]):
                key=stream.namespace,str(stream.track_ids[i]);oid=self._track_indices[key][2]
                b=Body.rectangle(oid,stream.xy[i],float(stream.yaw[i]) if stream.yaw is not None else 0.,
                    float(stream.length[i]) if stream.length is not None else .6,
                    float(stream.width[i]) if stream.width is not None else .6,config,
                    original_id=key[1],namespace=key[0],agent_type=str(stream.agent_types[i]))
                bodies[oid]=b
        self._body_cache[frame]=bodies
        while len(self._body_cache)>80:self._body_cache.popitem(last=False)
        return bodies

    def presence(self,key,frame,bodies):
        if any((b.namespace,b.original_id)==key for b in bodies.values()):return '在场'
        life=self.metadata.get(key)
        if not life:return '缺席：原始存续期未知'
        if frame<life[0]:return '尚未进入'
        if frame>life[1]:return '已经离开'
        return '缺帧：原始存续期内无状态'

    def tails(self,key,frame,seconds=2.):
        if self.is_accepted:
            points=[]
            for f in range(max(self.first_frame,frame-int(math.ceil(seconds/self.dt)))-1,frame+1):
                if self.source_time(f)<self.source_time(frame)-seconds-1e-9:continue
                body=next((b for b in self.frames.get(f,{}).values() if (b.namespace,b.original_id)==key),None)
                if body is not None:points.append((f,body.center))
        else:
            s,ii,_=self._track_indices[key]
            chosen=ii[(s.frames[ii]<=frame)&(s.time_s[ii]>=self.source_time(frame)-seconds-1e-9)]
            points=[(int(s.frames[i]),s.xy[i]) for i in chosen]
        segments=[]
        for f,xy in points:
            if segments and f==segments[-1][-1][0]+1:segments[-1].append((f,xy))
            else:segments.append([(f,xy)])
        return [np.array([v[1] for v in part]) for part in segments if len(part)>1]

    def extent(self,first,last):
        points=[]
        if self.map_layer.native:points.extend(self.map_layer.native.nodes.values())
        if self.is_accepted:
            points.extend(b.center for f,bb in self.frames.items() if first<=f<=last for b in bb.values())
        else:
            for s in self.streams:
                xy=s.xy[(s.frames>=first)&(s.frames<=last)]
                if len(xy):points.extend([xy.min(axis=0),xy.max(axis=0)])
        if not points:return np.array([-30.,-30.]),np.array([30.,30.])
        xy=np.array(points);return xy.min(axis=0)-4,xy.max(axis=0)+4


def default_window(case,recording):
    if recording.is_accepted:return recording.first_frame,recording.last_frame
    pad=int(math.ceil(5./recording.dt))
    return max(recording.first_frame,case.start_frame-pad),min(recording.last_frame,case.end_frame+pad)


def scalar_row(row):
    result={}
    for key,value in row.items():
        if value=='':result[key]=None
        elif value.startswith(('[','{')):
            result[key]=json.loads(value)
        elif key in {'complete_contour_in_coverage','range_clipped','fov_clipped','center_los_blocked',
                     'center_in_range','center_in_fov','in_official_window','raw_occluded'}:
            result[key]=value=='1'
        elif key.endswith(('_samples','_time_step','_frame_id')) or key=='cr_time_step':
            result[key]=int(value)
        elif key in {'visible_sample_fraction','global_time_s','observer_x_m','observer_y_m','observer_yaw_rad'}:
            result[key]=float(value)
        else:result[key]=value
    return result


class ReplayRepository:
    def __init__(self,directory,config=None,*,retain_raw_rows=False):
        self.directory=Path(directory).resolve()
        if not self.directory.is_relative_to(ROOT/'outputs/sind_manual_review'):
            raise ValueError('Replay cache must be inside outputs/sind_manual_review.')
        self.directory.mkdir(parents=True,exist_ok=True)
        self.dataset=read_json(ROOT/'configs/sind_v2_dataset.json')
        self.archive=Path(self.dataset['dataset_dir'])/self.dataset['archive_name']
        self.config=config or VisibilityConfig.from_dict(read_json(ROOT/'configs/sind_visibility_2d.json'))
        self.retain_raw_rows=bool(retain_raw_rows)
        self.accepted_dir=ROOT/'outputs/sind_v2_case_169_160_170'
        self.records=OrderedDict();self._map_layer=None;self._accepted=None;self._archive_verified=False
        self.known_assets={}
        config_path=self.accepted_dir/'actual_config.json'
        self.accepted_config=read_json(config_path) if config_path.is_file() else None
        if self.accepted_config:
            for a in self.accepted_config['selected_source_assets'].values():
                self.known_assets[a['archive_member']]=a
        for name in ('sind_v2_six_case_check','sind_v2_dataset_check'):
            path=ROOT/'outputs'/name/'selected_assets.csv'
            if path.is_file():
                for row in csv_rows(path):
                    if row.get('archive_member') and row.get('selected_local_path'):
                        self.known_assets.setdefault(row['archive_member'],row)

    def load(self,case,*,force_raw=False,progress=lambda message:None):
        if case.scenario_id==DEFAULT_SCENARIO and not force_raw and self.accepted_config:
            try:return self.load_accepted(case,progress)
            except Exception as exc:
                raise ValueError('169 已验收结果未通过身份/哈希检查，停止默认回放，不静默换用数据：'+str(exc)) from exc
        if case.source_scene_name in self.records:
            recording=self.records[case.source_scene_name];self.records.move_to_end(case.source_scene_name)
        else:
            recording=self.load_raw(case,progress)
            self.records[case.source_scene_name]=recording
            while len(self.records)>2:self.records.popitem(last=False)
        self.validate_case(case,recording)
        # Existing audited visibility remains usable ONLY for the exact same
        # case/source frame, including after expanding that source CSV window.
        if case.scenario_id==DEFAULT_SCENARIO and self._accepted:
            recording.visibility.update(self._accepted.visibility)
            recording.model_intervals=self._accepted.model_intervals
        return recording

    def load_accepted(self,case,progress):
        label=read_json(self.accepted_dir/'official_label.json')
        expected=(case.source_scene_name,case.observer_id,case.occluder_id,case.target_id,case.start_frame,case.end_frame)
        actual=(label['source_scene_name'],str(label['agents']['ego_id']),str(label['agents']['shielding_id']),
                str(label['agents']['shielded_id']),label['time_window']['start_frame'],label['time_window']['end_frame'])
        if expected!=actual:raise ValueError('Accepted scene label is a different full source identity.')
        if self._accepted:
            self.validate_case(case,self._accepted)
            return self._accepted
        acceptance=read_json(self.accepted_dir/'acceptance_checks.json')
        needed=['native_sind_map.pb','native_sind_dynamic.pb','participant_id_mapping.csv','time_mapping.csv',
                'actual_config.json','official_label.json','observer_target_frames.csv','sample_rays.csv',
                'role_source_evidence.csv','full_occlusion_subintervals.json']
        for name in needed:
            if sha256(self.accepted_dir/name)!=acceptance['output_sha256'].get(name):
                raise ValueError('Accepted artifact checksum differs: '+name)
        progress('正在联合读取已验收 Map/Dynamic PB 与原始帧映射…')
        cfg=self.accepted_config;window=cfg['reconstructed_window'];first,last=window['reconstructed_source_frame_range']
        mappings=csv_rows(self.accepted_dir/'participant_id_mapping.csv')
        scene=read_case_pb(self.accepted_dir/'native_sind_map.pb',self.accepted_dir/'native_sind_dynamic.pb',mappings,window['dt_s'])
        map_asset=next(a for k,a in cfg['selected_source_assets'].items() if k.endswith('lanelet2_tj.osm'))
        path=Path(map_asset['selected_local_path'])
        if sha256(path)!=map_asset['sha256']:raise ValueError('Accepted native OSM source hash differs.')
        native=parse_native_map(path,cfg['coordinates']['profile'],RigidTransform())
        layer=MapLayer(scene,native,'已验收 CommonRoad 原生地图；空 R3In3 关系按原验收旁表保留')
        record=Recording(case.source_scene_name,scene.dt,cfg['source_time_audit']['global_time_origin_s'],first,last,layer,
                         '已验收 Map/Dynamic PB 联合重读；原始 ID 映射与时间映射',is_accepted=True)
        mapping={int(m['commonroad_id']):m for m in mappings}
        for row in csv_rows(self.accepted_dir/'time_mapping.csv'):
            frame=int(row['source_frame_id']);step=int(row['cr_time_step'])
            if step!=frame-first:raise ValueError('Accepted original-frame/CR-step mapping differs.')
            record.frames[frame]=bodies_at_time(scene,mapping,step,self.config)
            record.frame_times[frame]=float(row['global_time_s'])
        for m in mappings:
            record.metadata[m['source_namespace'],m['original_id']]=(int(m['source_first_frame']),int(m['source_last_frame']))
        for r in csv_rows(self.accepted_dir/'role_source_evidence.csv'):
            record.metadata['vehicle',r['original_id']]=(int(r['first_source_frame']),int(r['last_source_frame']))
        pairs={int(r['source_frame_id']):scalar_row(r) for r in csv_rows(self.accepted_dir/'observer_target_frames.csv')}
        for r in pairs.values():r.update(samples=[],result_source='已验收结果',sample_fraction_kind='可见有效边界采样点比例；不是面积比例')
        for ray in csv_rows(self.accepted_dir/'sample_rays.csv'):
            if ray['ray_type']!='contour':continue
            pairs[int(ray['source_frame_id'])]['samples'].append(dict(sample_index=int(ray['sample_index']),
                point=[float(ray['endpoint_x_m']),float(ray['endpoint_y_m'])],eligible=ray['eligible_contour_sample']=='1',
                blocked=None if ray['blocked']=='' else ray['blocked']=='1',
                blocker_original_ids=json.loads(ray['blocker_original_ids'])))
        record.visibility[case.uid]=pairs
        record.model_intervals=[r for r in read_json(self.accepted_dir/'full_occlusion_subintervals.json') if r['scope']=='reconstructed']
        self.validate_case(case,record)
        self._accepted=record
        return record

    def load_raw(self,case,progress):
        if not self.archive.is_file():raise FileNotFoundError('完整 CSV ZIP 不可用：'+str(self.archive))
        if not self._archive_verified:
            progress('首次核对完整数据包版本与 SHA-256…')
            expected=read_json(ROOT/'outputs/sind_left_turn_shielding/mining_summary.json')['archive_sha256']
            if sha256(self.archive)!=expected:raise ValueError('完整 ZIP 与候选挖掘所用版本不同。禁止猜测 ID/片段映射。')
            self._archive_verified=True
        prefix='SinD_v2.0_CSV_Dataset/'
        with zipfile.ZipFile(self.archive) as z:
            names=set(z.namelist());sums=checksums(z,prefix)
            def asset(relative):
                member=resolve_member(names,prefix+relative)
                expected=sums[checksum_name(member.removeprefix(prefix),sums)]
                known=self.known_assets.get(member)
                if known and Path(known['selected_local_path']).is_file():
                    path=Path(known['selected_local_path'])
                    if sha256(path)!=expected:raise ValueError('已知原始文件与交付哈希不同：'+member)
                    return path
                item=extract_checked(z,member,prefix,sums,self.directory/'source_cache')
                return Path(item['selected_local_path'])
            manifest=csv_rows(asset('Conversion_Tools/scene_manifest.csv'))
            selected=exact_manifest_entry(manifest,dict(location='tj',source_scene_name=case.source_scene_name))
            base='Data/'+selected['record_dir'].strip('/')+'/'
            progress('读取原始完整录制 '+case.source_scene_name+'（保留全部交通参与者）…')
            vehicle=asset(base+'Veh_smoothed_tracks.csv');pedestrian=asset(base+'Ped_smoothed_tracks.csv')
            meta=read_recording_metadata(asset(base+'recoding_metas.csv'))
            if meta.get('City')!='Tianjin':raise ValueError('原始录制城市与天津候选不符。')
            metadata={}
            raw_meta={}
            for ns,name in [('vehicle','Veh_tracks_meta.csv'),('pedestrian','Ped_tracks_meta.csv')]:
                for r in csv_rows(asset(base+name)):
                    key=ns,r['trackId']
                    if key in metadata:raise ValueError('原始元数据 ID 重复。')
                    metadata[key]=(int(r['initialFrame']),int(r['finalFrame']));raw_meta[key]=r
            layer=self._map_layer
            if layer is None:
                try:
                    map_path=asset('Maps/lanelet2/lanelet2_tj.osm')
                    if not self.accepted_config:raise ValueError('缺少已核实的新版本天津坐标配置。')
                    profile=self.accepted_config['coordinates']['profile']
                    if sha256(map_path)!=profile['map_sha256']:raise ValueError('OSM 版本与已核实坐标配置不符。')
                    native=parse_native_map(map_path,profile,RigidTransform())
                    usable,_=convertible_native_map(native)
                    road,_,_=build_road_network(usable,.1,profile)
                    layer=MapLayer(road,native,'同版本天津原生地图；继承已核实合成原点/UTM 31，轨迹米制坐标保持原样')
                except Exception as exc:
                    layer=MapLayer(reason='无地图：'+str(exc))
                self._map_layer=layer
        tracks=load_raw_recording(vehicle,RigidTransform(),meta)
        peds=load_pedestrians(pedestrian,RigidTransform(),tracks)
        streams=[vehicle_stream(tracks),peds]
        record=Recording(case.source_scene_name,tracks.dt,tracks.audit['global_time_origin_s'],
            tracks.audit['frame_range'][0],tracks.audit['frame_range'][1],layer,
            '精确 manifest 片段 / 原始 CSV / 交付哈希核对；标签帧保留原始 frame_id',
            streams=streams,metadata=metadata)
        record.raw_metadata=raw_meta
        for s in streams:
            for f,t in zip(s.frames,s.time_s):record.frame_times[int(f)]=float(t)
        record.prepare_streams()
        self.validate_case(case,record)
        # The existing readers validate original vectors/grid/yaw. Arrays retain
        # all observations; discard duplicate in-memory CSV text, not data files.
        if not self.retain_raw_rows:
            for stream in streams:stream.raw_rows.clear()
        return record

    def validate_case(self,case,record):
        if record.name!=case.source_scene_name:raise ValueError('Case source scene differs from raw recording.')
        if not record.first_frame<=case.start_frame<=case.end_frame<=record.last_frame:
            raise ValueError('标注帧区间不在精确原始录制范围内。')
        for key in case.role_keys:
            if key not in record.metadata:raise ValueError('原始参与者不存在（禁止改用其他编号）：'+str(key))
            if not record.metadata[key][0]<=case.start_frame<=case.end_frame<=record.metadata[key][1]:
                raise ValueError('三方原始存续期与标注区间不符：'+str(key))
        if record.is_accepted:
            classes={body.agent_type for f,bodies in record.frames.items() if case.start_frame<=f<=case.end_frame
                     for body in bodies.values() if (body.namespace,body.original_id)==case.role_keys[2]}
            if classes!={case.target_class}:raise ValueError('已验收 PB 原始目标类别与候选表不符。')
        else:
            raw=record.raw_metadata
            if raw['vehicle',case.observer_id].get('CrossType')!='LeftTurn':
                raise ValueError('观察者原始 LeftTurn 标签不符，停止身份匹配。')
            if raw[case.target_namespace,case.target_id].get('class')!=case.target_class:
                raise ValueError('原始目标类别与候选表不符。')
            for key in case.role_keys:
                if key not in record._track_indices:raise ValueError('元数据有编号，但原始 CSV 没有状态：'+str(key))
                s,ii,_=record._track_indices[key]
                if set(s.agent_types[ii])!={raw[key]['class']}:
                    raise ValueError('原始 CSV 类别与同片段元数据冲突：'+str(key))


def current_visibility(record,case,frame,config,compute=False):
    saved=record.visibility.setdefault(case.uid,{})
    if frame in saved:return saved[frame]
    if not compute:return None
    bodies=record.bodies(frame,config)
    lookup={(b.namespace,b.original_id):b for b in bodies.values()}
    observer=lookup.get(('vehicle',case.observer_id));target=lookup.get((case.target_namespace,case.target_id))
    if observer is None or target is None:
        result=dict(occlusion_class='participants_absent_or_missing',samples=[],visible_samples=None,
            eligible_samples=None,visible_sample_fraction=None,complete_contour_in_coverage=False,
            occluder_original_ids=[],result_source='本帧计算：三方关系缺席/缺帧')
    else:
        result=analyse_pair(observer,target,bodies,config)
        result.update(result_source='本帧 Shapely 计算（固定既有协议）',
                      range_clipped=result['in_range_samples']<result['total_contour_samples'],
                      fov_clipped=result['in_fov_samples']<result['total_contour_samples'])
    saved[frame]=result
    return result
