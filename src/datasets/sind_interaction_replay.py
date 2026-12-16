"""Identity-checked adapters for the existing Tk replay and human overrides."""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from shapely.geometry import shape

from datasets.sind_case_visibility import read_case_pb
from datasets.sind_manual_replay import MapLayer, Recording, atomic_json, csv_rows, load_catalog
from datasets.sind_native_commonroad import read_json, sha256
from datasets.visibility_2d import bodies_at_time

ROOT=Path(__file__).resolve().parents[1]


class InteractionRegistry:
    def __init__(self,directory):
        self.directory=Path(directory).resolve()
        self.registry=read_json(self.directory/'replay_registry.json')
        if self.registry['visibility_config_sha256']!=sha256(ROOT/'configs/sind_visibility_2d.json'):
            raise ValueError('Audit visibility protocol differs from the replay protocol.')
        self.cases=load_catalog(self.directory/'replay_cases.csv')
        self.entries={r['case_uid']:r for r in self.registry['relations']}
        if len(self.entries)!=6 or {c.uid for c in self.cases}!=set(self.entries):
            raise ValueError('Expected six complete, uniquely identified audit relationships; partial results cannot masquerade as a full audit.')
        self.records=OrderedDict();self.region_cache={};self.links={}
        for case in self.cases:
            r=self.entries[case.uid]
            if (r['scene'],r['observer'],r['occluder'],r['target'],r['anchor'])!=(case.source_scene_name,case.observer_id,case.occluder_id,case.target_id,[case.start_frame,case.end_frame]):
                raise ValueError('Audit/replay full relationship identity mismatch.')
            directory=self.safe_path(r['directory'])
            features=read_json(directory/'intersection_regions.geojson')['features']
            if any(f['properties']['relationship_id']!=r['relationship_id'] for f in features):
                raise ValueError('Intersection geometry belongs to another relationship.')
            self.region_cache[case.uid]=[(f['properties']['region_id'],shape(f['geometry'])) for f in features]
            self.links[case.uid]=csv_rows(directory/'event_region_associations.csv')
        self.association_entries={v['association_id']:v for rows in self.links.values() for v in rows}

    def safe_path(self,relative):
        result=(self.directory/relative).resolve()
        if not result.is_relative_to(self.directory):raise ValueError('Audit file path escapes its output directory.')
        return result

    def load_record(self,case,repository,progress):
        r=self.entries[case.uid];scene=r['scene_uid']
        if scene not in self.records:
            raw=repository.load(case,force_raw=True,progress=progress)
            directory=self.safe_path(r['reconstruction_dir'])
            config=read_json(directory/'reconstruction_config.json')
            for name,key in [('native_sind_map.pb','native_map_sha256'),('native_sind_dynamic.pb','native_dynamic_sha256')]:
                if sha256(directory/name)!=config[key]:raise ValueError('Audit PB hash changed: '+name)
            mappings=csv_rows(directory/'participant_id_mapping.csv')
            for m in mappings:
                for key in ('commonroad_id','initial_time_step','final_time_step','source_first_frame','source_last_frame'):
                    m[key]=int(m[key])
            progress('读取本轮已重建并验收的 PB 全场景…')
            scenario=read_case_pb(directory/'native_sind_map.pb',directory/'native_sind_dynamic.pb',mappings,raw.dt)
            record=Recording(raw.name,raw.dt,raw.origin,r['first_frame'],r['last_frame'],
                MapLayer(scenario,raw.map_layer.native,raw.map_layer.reason),
                '关联核查 PB 全场景 / 原始时间网格 / 身份和PB哈希核对',
                metadata=raw.metadata,is_accepted=True,frame_times=raw.frame_times)
            lookup={m['commonroad_id']:m for m in mappings}
            for f in range(record.first_frame,record.last_frame+1):
                record.frames[f]=bodies_at_time(scenario,lookup,f-record.first_frame,repository.config)
            self.records[scene]=record
            while len(self.records)>2:self.records.popitem(last=False)
        record=self.records[scene];self.records.move_to_end(scene)
        if case.uid not in record.visibility:
            import json
            saved={}
            with (self.safe_path(r['directory'])/'rays.jsonl').open(encoding='utf-8') as stream:
                for line in stream:
                    row=json.loads(line)
                    if row['relationship_id']!=r['relationship_id']:raise ValueError('Ray record identity mismatch.')
                    pair=row['analysis'];pair['result_source']='本轮PB重读后的固定二维模型'
                    pair['range_clipped']=pair['in_range_samples']<pair['total_contour_samples']
                    pair['fov_clipped']=pair['in_fov_samples']<pair['total_contour_samples']
                    saved[int(row['source_frame_id'])]=pair
            for f in range(record.first_frame,record.last_frame+1):
                saved.setdefault(f,dict(eligible_samples=None,result_source='本轮已计算：参与者缺席/缺帧，不能判为遮挡'))
            record.visibility[case.uid]=saved
        record.model_intervals=r['model_intervals']
        return record

    def key_moment_labels(self,case):
        return {f"{m['frame']} | {m['time_s']:.6f}s | {m['kind']} | {index+1}":m
                for index,m in enumerate(self.entries[case.uid]['moments'])}


class AssociationReviewStore:
    """Human corrections never mutate model associations or previous reviews."""
    def __init__(self,directory,entries):
        self.directory=Path(directory).resolve()
        if not self.directory.is_relative_to(ROOT/'outputs/sind_manual_review'):
            raise ValueError('Human association corrections belong in the independent manual-review tree.')
        self.entries=entries;self.path=self.directory/'association_reviews.json'
        self.records=read_json(self.path).get('records',{}) if self.path.exists() else {}
        for key,record in self.records.items():
            if key not in entries or record['relationship_id']!=entries[key]['relationship_id']:
                raise ValueError('Saved association identity mismatch; do not assign it to a different process.')

    def save(self,association_id,judgment,notes,frame):
        if judgment not in ('CLEAR','WEAK','UNKNOWN','UNREVIEWED'):raise ValueError('Unknown association judgment.')
        source=self.entries[association_id]
        row=dict(association_id=association_id,scene_uid=source['scene_uid'],relationship_id=source['relationship_id'],
                 event_id=source['event_id'],region_id=source['region_id'],human_association=judgment,
                 original_model_suggestion=source['association_suggestion'],notes=str(notes),viewed_source_frame=int(frame),
                 updated_utc=datetime.now(timezone.utc).isoformat(),automatic_experiment_qualification=False)
        self.records[association_id]=row
        atomic_json(self.path,dict(schema_version=1,semantics='Human association correction only, model suggestions unchanged',records=self.records))
        return row
