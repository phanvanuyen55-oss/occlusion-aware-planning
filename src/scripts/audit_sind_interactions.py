"""Reconstruct four SinD recordings and audit six hidden/reveal interactions."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import io
import json
import math
from pathlib import Path
import sys
import traceback
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

import numpy as np
from shapely.geometry import mapping as geo_mapping

from datasets.occlusion_screening import classify_turn, track_from_stream
from datasets.sind_case_visibility import (compare_scope, convertible_native_map, presence_status,
    read_case_pb, time_mapping)
from datasets.sind_dynamic_commonroad import (build_dynamic_obstacles, export_dynamic_and_reread,
    export_observation_sidecars, verify_replay)
from datasets.sind_interaction_audit import (actor_key, actual_regions, association, event_prediction_anchors,
    extended_occlusion_events, motion_facts, predict_pair, simultaneous_distance)
from datasets.sind_interaction_visualization import region_figure, timeline_figure, snapshot
from datasets.sind_manual_replay import Case, MapLayer, Recording, ReplayRepository, csv_rows, load_catalog
from datasets.sind_native_commonroad import (build_road_network, environment_inventory, export_and_reread,
    read_json, semantic_inventory, sha256)
from datasets.sind_v2_csv_archive import checksums, checksum_name, digest_member, exact_manifest_entry, json_scenarios, resolve_member
from datasets.visibility_2d import analyse_pair, bodies_at_time, probe_backend


def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list,set)):return [clean(v) for v in value]
    return value


def save_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def save_csv(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row)) or ['event_id','reason']
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(clean(row.get(k)),ensure_ascii=False,allow_nan=False)
                             if isinstance(row.get(k),(dict,list,tuple,set,np.ndarray)) else clean(row.get(k)) for k in fields})


def protected_inventory(output):
    folders=['sind_dynamic_scene','sind_native_commonroad','sind_visibility_2d','sind_occlusion_screening',
             'sind_left_turn_shielding','sind_v2_case_169_160_170']
    paths={p for folder in folders for p in (ROOT/'outputs'/folder).rglob('*') if p.is_file()}
    paths.update(p for p in (ROOT/'data/sind').rglob('*') if p.is_file())
    paths.update(p for folder in ['user_selected_cases','role_confirmation']
                 for p in (ROOT/'outputs/sind_manual_review'/folder).rglob('*') if p.is_file())
    paths.update(p for p in (ROOT/'outputs/sind_manual_review').glob('*') if p.is_file())
    paths.update(ROOT/'configs'/name for name in ['sind_visibility_2d.json','sind_occlusion_screening.json','sind_native_tianjin.json'])
    return {str(p):sha256(p) for p in sorted(paths) if not p.is_relative_to(output)}


def preflight(output):
    names=['tests.test_sind_interaction_audit','tests.test_sind_case_visibility','tests.test_visibility_2d',
           'tests.test_sind_native_commonroad','tests.test_sind_dynamic_commonroad','tests.test_sind_v2_csv_archive',
           'tests.test_occlusion_screening','tests.test_sind_manual_replay']
    log=io.StringIO();result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    (output/'tests.txt').write_text(log.getvalue(),encoding='utf-8')
    if not result.wasSuccessful():raise RuntimeError('Geometry/time/causality/IO regressions failed; real analysis not started.')
    return dict(passed=True,tests_run=result.testsRun,suites=names)


def source_labels(repo,relations,output):
    """Scan the actual final label archive, including negative triplet matches."""
    prefix='SinD_v2.0_CSV_Dataset/'
    expected=read_json(ROOT/'outputs/sind_left_turn_shielding/mining_summary.json')['archive_sha256']
    print('Verify the original archive SHA-256 and scan canonical labels...',flush=True)
    if sha256(repo.archive)!=expected:raise ValueError('Original archive version changed.')
    repo._archive_verified=True
    selected=[];count=0
    requested={(r['scene'],r['observer'],r['occluder'],r['target']) for r in relations}
    with zipfile.ZipFile(repo.archive) as z:
        table=checksums(z,prefix);member=prefix+'Semantic_labels/scenarios.json'
        digest=digest_member(z,member)
        if digest!=table[checksum_name(member.removeprefix(prefix),table)]:raise ValueError('Canonical label checksum mismatch.')
        with z.open(member) as stream:
            for label in json_scenarios(stream):
                count+=1;agents=label.get('agents',{})
                key=(label.get('source_scene_name'),str(agents.get('ego_id')),str(agents.get('shielding_id')),str(agents.get('shielded_id')))
                if key in requested and 'visual_shielding' in label.get('semantic_tags',[]):selected.append(label)
        manifest_member=resolve_member(set(z.namelist()),prefix+'Conversion_Tools/scene_manifest.csv')
        with z.open(manifest_member) as stream:manifest=list(csv.DictReader(io.TextIOWrapper(stream,encoding='utf-8-sig')))
        sources=[]
        for scene in dict.fromkeys(r['scene'] for r in relations):
            entry=exact_manifest_entry(manifest,dict(location='tj',source_scene_name=scene))
            for name in ['Veh_smoothed_tracks.csv','Ped_smoothed_tracks.csv','Veh_tracks_meta.csv','Ped_tracks_meta.csv','recoding_metas.csv']:
                path=resolve_member(set(z.namelist()),prefix+'Data/'+entry['record_dir'].strip('/')+'/'+name)
                actual=digest_member(z,path);expected_member=table[checksum_name(path.removeprefix(prefix),table)]
                if actual!=expected_member:raise ValueError('Raw recording checksum mismatch: '+path)
                sources.append(dict(source_scene_name=scene,archive_member=path,sha256=actual,bytes=z.getinfo(path).file_size,
                                    manifest_entry=entry,verified_against_release_checksums=True))
        for relative in ['Maps/lanelet2/lanelet2_tj.osm','Maps/json/tj_map.json','Conversion_Tools/sind_csv_to_pkl.py','Conversion_Tools/README.md']:
            path=resolve_member(set(z.namelist()),prefix+relative);actual=digest_member(z,path)
            if actual!=table[checksum_name(path.removeprefix(prefix),table)]:raise ValueError('Shared source checksum mismatch.')
            sources.append(dict(archive_member=path,sha256=actual,bytes=z.getinfo(path).file_size))
    save_json(output/'official_label_matches.json',dict(labels_scanned=count,matching_labels=selected,
        archive=str(repo.archive),archive_sha256=expected,canonical_labels_sha256=digest,
        absent_exact_triplet_semantics='NO exact canonical triplet match in this release; not a denial of 2D geometry'))
    accepted_coordinates=repo.accepted_config['coordinates']
    coordinate_reference=dict(inherited_from=str(repo.accepted_dir/'actual_config.json'),
        inherited_config_sha256=sha256(repo.accepted_dir/'actual_config.json'),
        reference_recording=accepted_coordinates['profile']['recording'],
        reference_use='Native-map projection/origin validation evidence only; current recording CSV identities/hashes are in sources and each reconstruction_config',
        projection_parameters={k:accepted_coordinates['profile'][k] for k in
            ('map_sha256','map_coordinates','projection','origin_latitude','origin_longitude','local_to_commonroad','georeference_warning')},
        projection_audit=accepted_coordinates['projection_audit'],internal_map_check=accepted_coordinates['internal_map_check'])
    save_json(output/'source_manifest.json',dict(archive=str(repo.archive),archive_sha256=expected,
        sources=sources,coordinate_reference=coordinate_reference,source_frame_mapping='CSV frame_id preserved by supplied conversion tool, exact manifest scene; no PKL execution',
        interpolation_in_playback=False,trajectory_projection_repeated=False))
    return selected


def get_track(record,raw):
    key=actor_key(raw);stream,_,_=record._track_indices[key]
    return track_from_stream(stream,raw,record.raw_metadata[key])


def rebuild(record,relations,repo,output,config):
    role_ids=set(raw for r in relations for raw in (r['observer'],r['occluder'],r['target']))
    lives=[record.metadata[actor_key(raw)] for raw in role_ids]
    pad=int(math.ceil(config['initial_context_padding_s']/record.dt))
    initial=[min(r['anchor'][0] for r in relations)-pad,max(r['anchor'][1] for r in relations)+pad]
    first=max(record.first_frame,min(initial[0],min(v[0] for v in lives)))
    last=min(record.last_frame,max(initial[1],max(v[1] for v in lives)))
    scene_id=record.name.replace(' ','_')+f'__raw{first}_{last}'
    directory=output/'scenes'/scene_id;directory.mkdir(parents=True,exist_ok=True)
    native=record.map_layer.native
    if native is None:raise ValueError('Native map unavailable for PB reconstruction: '+record.map_layer.reason)
    usable,omitted=convertible_native_map(native)
    # Inherit only the validated map/projection. Bind every recording/hash to
    # THIS exact manifest scene; the reference 169 CSV is never a new input.
    profile={k:v for k,v in repo.accepted_config['coordinates']['profile'].items() if k not in
        ('recording','tracks_sha256','pedestrian_tracks_sha256','recording_metadata_identity')}
    sources=read_json(output/'source_manifest.json')['sources']
    own={Path(s['archive_member']).name:s for s in sources if s.get('source_scene_name')==record.name}
    profile.update(profile='SinD_2.0_Tianjin_'+record.name.replace(' ','_'),recording=record.name,
        tracks_sha256=own['Veh_smoothed_tracks.csv']['sha256'],
        pedestrian_tracks_sha256=own['Ped_smoothed_tracks.csv']['sha256'],
        recording_metadata_sha256=own['recoding_metas.csv']['sha256'],
        source_manifest_entry=own['recoding_metas.csv']['manifest_entry'],
        coordinate_reference_config=str(repo.accepted_dir/'actual_config.json'),
        coordinate_reference_scope='Identical native map/projection/origin only; current source data hashes independently bound above')
    road,lane_mapping,network_checks=build_road_network(usable,record.dt,profile)
    road,map_checks=export_and_reread(road,directory/'native_sind_map.xml')
    mappings,observations,counts=build_dynamic_obstacles(road,record.streams,first,last,recording=record.name,pedestrian_size=.6)
    export_observation_sidecars(directory,mappings,observations)
    _,_,serialization=export_dynamic_and_reread(road,directory)
    scenario=read_case_pb(directory/'native_sind_map.pb',directory/'native_sind_dynamic.pb',mappings,record.dt)
    replay_checks=verify_replay(scenario,mappings,observations,first,last,record.dt)
    activity=replay_checks.pop('activity');save_csv(directory/'participant_activity.csv',activity)
    temporal=time_mapping(record.streams,first,last,min(r['anchor'][0] for r in relations),max(r['anchor'][1] for r in relations),record.dt,record.origin)
    for row in temporal:
        row['scene_uid']=scene_id
        row['anchor_frame_id']=row.pop('label_frame_id');row.pop('in_official_window')
        row['official_label_windows']=[r['anchor'] for r in relations if r['official_label_support'] and r['anchor'][0]<=row['source_frame_id']<=r['anchor'][1]]
        row['label_frame_mapping']=row.pop('label_frame_mapping').replace('label','source')
    save_csv(directory/'time_mapping.csv',temporal)
    save_json(directory/'native_map_semantics.json',semantic_inventory(native,lane_mapping))
    save_json(directory/'reconstruction_config.json',dict(scene_uid=scene_id,source_scene_name=record.name,
        source_frame_range=[first,last],source_time_range_s=[record.source_time(first),record.source_time(last)],dt_s=record.dt,
        effective_sample_rate_hz=1/record.dt,initial_anchor_padding_frame_range=initial,
        expansion_basis='Complete lifetimes of selected observers, designated blockers and VRUs; all context participants retained',
        full_source_role_lifetimes={raw:list(record.metadata[actor_key(raw)]) for raw in sorted(role_ids)},
        window_censor_reason='Relevant actor tracks start/end in the available recording; no unobserved pre-entry/post-exit states invented',
        coordinate_profile=profile,source_counts=counts,pedestrian_geometry='Explicit model 0.6 m square, orientation 0',
        omitted_unreferenced_empty_lanelets=omitted,network_checks=network_checks,map_roundtrip=map_checks,
        dynamic_serialization=serialization,replay_checks=replay_checks,
        native_map_sha256=sha256(directory/'native_sind_map.pb'),native_dynamic_sha256=sha256(directory/'native_sind_dynamic.pb')))
    # All subsequent visibility and key frames use actual PB world occupancies.
    lookup={m['commonroad_id']:m for m in mappings}
    pb_record=Recording(record.name,record.dt,record.origin,first,last,MapLayer(scenario,native,record.map_layer.reason),
        'Audit native PB map + dynamic re-read, verified against every source observation',
        metadata=record.metadata,is_accepted=True,frame_times=record.frame_times)
    for f in range(first,last+1):pb_record.frames[f]=bodies_at_time(scenario,lookup,f-first,repo.config)
    summary=dict(scene_uid=scene_id,source_scene_name=record.name,first_frame=first,last_frame=last,
        first_time_s=record.source_time(first),last_time_s=record.source_time(last),dt_s=record.dt,
        sample_rate_hz=1/record.dt,frames=last-first+1,
        participants=len({(m['source_namespace'],m['original_id']) for m in mappings}),pb_dynamic_objects=len(mappings),
        observations=len(observations),pb_roundtrip_passed=replay_checks['passed'],map_available=True,
        pb_geometry_error_m=replay_checks['max_position_error_m'],reconstruction_dir=str(directory.relative_to(output)))
    for stream in record.streams:stream.raw_rows.clear()
    return pb_record,summary,mappings


def per_frame(pb,relation,config,vis_config):
    rows=[];rays={};contributions=[]
    for f in range(pb.first_frame,pb.last_frame+1):
        bodies=pb.bodies(f,vis_config);lookup={(b.namespace,b.original_id):b for b in bodies.values()}
        obs=lookup.get(actor_key(relation['observer']));target=lookup.get(actor_key(relation['target']));blocker=lookup.get(actor_key(relation['occluder']))
        pres={role:presence_status(f,pb.metadata[actor_key(raw)],body is not None)
              for role,raw,body in [('observer',relation['observer'],obs),('target',relation['target'],target),('designated_occluder',relation['occluder'],blocker)]}
        pair=analyse_pair(obs,target,bodies,vis_config) if obs and target else None
        row=dict(scene_uid=relation['scene_uid'],relationship_id=relation['relationship_id'],source_scene_name=relation['scene'],
            observer_original_id=relation['observer'],target_original_id=relation['target'],target_namespace=actor_key(relation['target'])[0],
            designated_occluder_original_id=relation['occluder'],source_frame_id=f,global_time_s=pb.source_time(f),
            source_timestamp_observed=f in pb.frame_times,cr_time_step=f-pb.first_frame,
            label_frame_id=f if relation['official_label_support'] and relation['anchor'][0]<=f<=relation['anchor'][1] else None,
            in_anchor_window=relation['anchor'][0]<=f<=relation['anchor'][1],anchor_kind=relation['anchor_kind'],
            observer_presence=pres['observer'],target_presence=pres['target'],designated_occluder_presence=pres['designated_occluder'],
            observer_geometry_valid=obs is not None,target_geometry_valid=target is not None,designated_occluder_geometry_valid=blocker is not None,
            observer_commonroad_id=obs.commonroad_id if obs else None,target_commonroad_id=target.commonroad_id if target else None,
            observer_xy_m=obs.center.tolist() if obs else None,observer_yaw_rad=obs.yaw if obs else None,
            target_xy_m=target.center.tolist() if target else None,all_context_participants=len(bodies),
            target_source_first_frame=pb.metadata[actor_key(relation['target'])][0],
            occlusion_class=pair['occlusion_class'] if pair else 'participants_absent_or_missing',
            range_clipped=bool(pair and pair['in_range_samples']<pair['total_contour_samples']),
            fov_clipped=bool(pair and pair['in_fov_samples']<pair['total_contour_samples']))
        fields=['total_contour_samples','in_range_samples','in_fov_samples','eligible_samples','visible_samples','blocked_samples',
                'visible_sample_fraction','complete_contour_in_coverage','center_in_range','center_in_fov','center_los_blocked',
                'occluder_commonroad_ids','occluder_original_ids']
        row.update({k:pair[k] if pair else ([] if k.startswith('occluder_') else None) for k in fields})
        row['all_target_samples_visible']=bool(pair and pair['complete_contour_in_coverage'] and pair['visible_samples']==pair['total_contour_samples'])
        row['strict_sampled_full_occlusion']=bool(pair and pair['occlusion_class']=='full_occlusion' and pair['complete_contour_in_coverage'])
        row['partial_visible_with_complete_coverage']=bool(pair and pair['complete_contour_in_coverage'] and 0<pair['visible_samples']<pair['total_contour_samples'])
        row['clipped_eligible_visibility_only']=bool(pair and pair['eligible_samples']>0 and not pair['complete_contour_in_coverage'])
        rows.append(row)
        if pair:
            rays[f]=pair
            for oid,counts in pair['contributions'].items():
                body=bodies[oid];indices=[s['sample_index'] for s in pair['samples'] if any(hit['commonroad_id']==oid for hit in s['hits'])]
                assert len(indices)==counts['blocked_sample_hits']
                contributions.append(dict(scene_uid=relation['scene_uid'],relationship_id=relation['relationship_id'],source_scene_name=pb.name,
                    source_frame_id=f,global_time_s=pb.source_time(f),cr_time_step=f-pb.first_frame,
                    occluder_namespace=body.namespace,occluder_original_id=body.original_id,occluder_commonroad_id=oid,
                    occluder_original_class=body.agent_type,designated=body.original_id==relation['occluder'],
                    blocked_sample_indices=indices,**counts))
    return rows,rays,contributions


def analyze_relation(record,pb,r,config,vis_config,output):
    directory=output/'relations'/r['relationship_id'];directory.mkdir(parents=True,exist_ok=True)
    observer,target=get_track(record,r['observer']),get_track(record,r['target'])
    if target.classes!=[r['target_class']]:raise ValueError('Original namespace/class identity mismatch.')
    rows,rays,contributions=per_frame(pb,r,config,vis_config)
    save_csv(directory/'visibility_frames.csv',rows);save_csv(directory/'occluder_contributions.csv',contributions)
    with (directory/'rays.jsonl').open('w',encoding='utf-8') as stream:
        for f,pair in rays.items():stream.write(json.dumps(clean(dict(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],source_frame_id=f,global_time_s=pb.source_time(f),analysis=pair)),ensure_ascii=False,allow_nan=False)+'\n')
    events=extended_occlusion_events(rows,pb.dt,r['relationship_id'],config['emergence']['confirmation_frames'])
    for e in events:e.update(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],source_scene_name=r['scene'],observer_original_id=r['observer'],target_original_id=r['target'])
    save_csv(directory/'occlusion_emergence_events.csv',events)
    regions,_,_=actual_regions(observer,target,pb.dt,config['sweep'])
    region_rows=[];visits=[];features=[]
    for region in regions:
        rid=r['relationship_id']+f"_REGION_{region['region_index']:02d}";region['region_id']=rid
        region_rows.append(dict(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],region_id=rid,
            **{k:v for k,v in region.items() if k not in ('geometry','region_id')},geometry_wkt=region['geometry'].wkt))
        features.append(dict(type='Feature',geometry=geo_mapping(region['geometry']),properties=dict(region_id=rid,scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],area_m2=region['area_m2'],margin_m=0.0)))
        for role in ('observer','target'):
            for index,v in enumerate(region[role+'_visits'],1):
                visits.append(dict(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],region_id=rid,role=role,
                    original_id=r[role],visit_id=rid+f'_{role}_VISIT_{index:02d}',**v,
                    endpoint_uncertainty_s=pb.dt/config['sweep']['substeps_per_source_interval'],
                    time_definition='Positive-area intersection of finite adjacent OBB sub-sweeps; entry/exit bracket, not PET'))
    save_json(directory/'intersection_regions.geojson',dict(type='FeatureCollection',features=features,coordinate_system='Original local metric meters, not geographic GeoJSON longitude/latitude'))
    save_csv(directory/'intersection_regions.csv',region_rows);save_csv(directory/'region_occupancy_visits.csv',visits)
    distance,distance_rows=simultaneous_distance(observer,target,pb.dt,config['sweep'])
    for row in distance_rows:row.update(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'])
    save_csv(directory/'simultaneous_obb_distances.csv',distance_rows)
    predictions=[];links=[];facts=[]
    for role,track in [('observer',observer),('target',target)]:
        for fact in motion_facts(track,pb.dt,config['sweep']):facts.append(dict(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],role=role,original_id=track.original_id,**fact))
    save_csv(directory/'observed_motion_facts.csv',facts)
    for event in events:
        pred=[]
        for frame,kind,relative in event_prediction_anchors(event,rows,config['prediction']['anchor_offsets_before_reveal_s']):
            p=predict_pair(observer,target,frame,pb.dt,config['sweep'],config['prediction'])
            p.update(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],event_id=event['event_id'],anchor_kind=kind,relative_to_observed_reveal_s=relative)
            predictions.append(p);pred.append(p)
        for region in regions:
            link=association(event,region,observer,target,pred,pb.dt,config)
            for role in ('observer','target'):
                changes=[f for f in facts if f['role']==role and event['start_time_s']-5<=f['time_s']<= (event['raw_first_visible_time_s'] or event['end_time_s'])+5]
                strongest=min(changes,key=lambda f:f['speed_change_rate_mps2'],default=None)
                link[role+'_local_strongest_observed_speed_decrease']=strongest
                link[role+'_decrease_time_relative_to_reveal_s']=(strongest['time_s']-event['raw_first_visible_time_s'] if strongest and event['raw_first_visible_time_s'] is not None else None)
                course=max((f for f in changes if f['motion_course_rate_rad_s'] is not None),key=lambda f:abs(f['motion_course_rate_rad_s']),default=None)
                link[role+'_local_largest_motion_course_rate']=course
                link[role+'_course_rate_time_relative_to_reveal_s']=(course['time_s']-event['raw_first_visible_time_s'] if course and event['raw_first_visible_time_s'] is not None else None)
            link.update(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],event_id=event['event_id'],region_id=region['region_id'],
                association_id=event['event_id']+'__'+region['region_id'].rsplit('_REGION_',1)[-1],
                start_source_frame=event['start_source_frame'],end_source_frame=event['end_source_frame'],
                reveal_source_frame=event['raw_first_visible_source_frame'],reveal_time_s=event['raw_first_visible_time_s'])
            links.append(link)
    save_csv(directory/'pre_reveal_predictions.csv',predictions);save_csv(directory/'event_region_associations.csv',links)
    if not regions:
        conclusion='WEAK';reason='No intersection of finite actually observed raw OBB sweeps; predicted diagnostics retained separately'
    elif any(a['association_suggestion']=='CLEAR' for a in links):
        conclusion='CLEAR';reason='At least one supported event/region association meets the frozen exploratory rule'
    elif not links or any(a['association_suggestion']=='UNKNOWN' for a in links):
        conclusion='UNKNOWN';reason='No confirmed associated process; missing/censored reveal or region support remains'
    else:conclusion='WEAK';reason='All supported event/region links are weak under the frozen rule'
    turning=classify_turn(observer,read_json(ROOT/'configs/sind_occlusion_screening.json')['turn'])
    scope=compare_scope(rows,[dict(e,interval_id=e['event_id']) for e in events],r['relationship_id'])
    blocked_by={raw:sum(x['blocked_sample_hits'] for x in contributions if x['occluder_original_id']==raw)
                for raw in sorted({x['occluder_original_id'] for x in contributions})}
    summary=dict(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],source_scene_name=r['scene'],
        observer_original_id=r['observer'],designated_occluder_original_id=r['occluder'],target_original_id=r['target'],
        target_namespace=target.namespace,target_original_class=target.classes[0],official_exact_triplet=r['official_label_support'],
        anchor_source=r['anchor_kind'],anchor_frames=r['anchor'],reconstructed_frame_range=[pb.first_frame,pb.last_frame],
        observer_complete_frames=[int(observer.frames[0]),int(observer.frames[-1])],target_complete_frames=[int(target.frames[0]),int(target.frames[-1])],
        observer_maneuver=turning['maneuver'],turn_evidence=turning,target_quality=target.quality,
        **scope,intersection_components=len(regions),positive_area_regions=sum(x['area_m2']>0 for x in regions),
        region_areas_m2=[x['area_m2'] for x in regions],region_minimum_occupancy_gap_s=min((x['closest_visit_pair']['gap_s'] for x in regions if x['closest_visit_pair']),default=None),
        actual_region_passage_orders=[x['closest_visit_pair']['occupancy_order'] if x['closest_visit_pair'] else 'UNKNOWN' for x in regions],
        observed_emergence_event_count=sum(e['emergence_observed'] for e in events),
        first_visible_frames=[e['raw_first_visible_source_frame'] for e in events],
        first_all_visible_frames=[e['first_fully_visible_source_frame'] for e in events],
        stable_any_visible_confirmation_frames=[e['stable_visible_confirmation_source_frame'] for e in events],
        full_hidden_intervals=[[e['start_source_frame'],e['end_source_frame']] for e in events],
        blocker_sample_frame_contributions=blocked_by,**distance,prediction_anchor_count=len(predictions),
        prediction_minimum_obb_distance_m=min((p['minimum_predicted_obb_distance_m'] for p in predictions),default=None),
        prediction_positive_obb_overlap_anchor_count=sum(p['predicted_positive_obb_overlap'] for p in predictions),
        event_region_association_counts=dict(Counter(a['association_suggestion'] for a in links)),
        association_suggestion=conclusion,association_suggestion_zh={'CLEAR':'关联明确','WEAK':'关联较弱','UNKNOWN':'无法确认'}[conclusion],
        recommendation_reason=reason,signal_protection='UNKNOWN',right_of_way='UNKNOWN',special_note=r.get('special_note',''),
        scene_group_is_independence_unit=True,automatic_experiment_qualification=False)
    save_json(directory/'relationship_summary.json',summary)
    region_figure(directory/'intersection_regions.png',pb,r,observer,target,regions,events,pb.dt,config)
    timeline_figure(directory/'shared_timeline.png',r,rows,regions,events,pb.dt)
    moments=[]
    for e in events:
        for field,label in [('start_source_frame','full hidden start'),('end_source_frame','full hidden end'),
            ('raw_first_visible_source_frame','first visible sample'),('first_fully_visible_source_frame','all samples visible'),
            ('stable_visible_confirmation_source_frame','3-frame ANY-visible confirmation')]:
            f=e[field]
            if f is not None:moments.append(dict(event_id=e['event_id'],frame=f,time_s=pb.source_time(f),kind=label))
    if distance['minimum_distance_time_s'] is not None:
        desired=distance['minimum_distance_time_s'];f=min(pb.frame_times,key=lambda f:abs(pb.frame_times[f]-desired))
        moments.append(dict(event_id=None,frame=f,time_s=pb.source_time(f),kind='nearest raw frame to offline minimum simultaneous OBB distance',diagnostic_time_s=desired))
    for region in regions:
        for role in ('observer','target'):
            for visit in region[role+'_visits']:
                for key,label in [('enter_time_s','entry'),('exit_time_s','exit')]:
                    desired=visit[key];f=min(pb.frame_times,key=lambda f:abs(pb.frame_times[f]-desired))
                    moments.append(dict(event_id=None,region_id=region['region_id'],frame=f,time_s=pb.source_time(f),diagnostic_time_s=desired,kind=role+' '+label+' nearest raw frame (offline sweep endpoint)'))
    longest=max(events,key=lambda e:(e['sampled_frame_count'],-e['start_source_frame']),default=None)
    selected=({longest[k] for k in ['end_source_frame','raw_first_visible_source_frame','first_fully_visible_source_frame','stable_visible_confirmation_source_frame']} if longest else set())
    for event in events:
        selected.add(event['end_source_frame'])
        if event['end_source_frame']+1<=pb.last_frame:selected.add(event['end_source_frame']+1)
    if moments:selected.add(moments[-1]['frame'])
    for f in sorted(selected-{None}):snapshot(directory/f'keyframe_{f}.png',pb,r,f,rays.get(f),pb.bodies(f,vis_config),regions,vis_config)
    save_json(directory/'key_moments.json',dict(scene_uid=r['scene_uid'],relationship_id=r['relationship_id'],moments=moments,
        representative_rule='Every interval last hidden + next raw frame (including coverage-loss censoring); longest interval first all-visible and online confirmation; final region exit context'))
    return summary,rows,contributions,events,region_rows,visits,predictions,links,moments


def write_report(output,summaries,scenes,failures,tests,integrity):
    lines=['# 遮挡—显现—时空交互关联核查', '',
        f'实际完成 {len(scenes)} 个原始场景、{len(summaries)} 条观察关系；失败 {len(failures)} 条。四个片段为共享场景分组，六条关系不作为六个独立交通样本。',
        f'测试 {tests["tests_run"]} 项通过；原始输入、旧125事件、候选表、人工标记及既有PB的 {len(integrity)} 个受保护文件哈希未变。',
        '所有逐帧判定与关键帧均来自本轮重新读取的 CommonRoad 原生PB占用几何，并与每条真实观测核对。', '',
        '|片段|重建原始帧|参与者|原始观测|Hz|PB重读|','|---|---|---:|---:|---:|---|']
    for s in scenes:lines.append(f"|{s['source_scene_name']}|{s['first_frame']}–{s['last_frame']}|{s['participants']}|{s['observations']}|{s['sample_rate_hz']:.6f}|{s['pb_roundtrip_passed']}|")
    lines+=['','|关系|完全遮挡子段（原始帧）|首次可见帧|全部可见帧|3帧在线确认|区域占用最小间隔s|实际OBB最小间距m|建议|','|---|---|---|---|---|---:|---:|---|']
    for s in summaries:
        gap=s['region_minimum_occupancy_gap_s'];mind=s['minimum_obb_distance_m']
        lines.append(f"|{s['source_scene_name']} {s['observer_original_id']}→{s['target_original_id']}|{s['full_hidden_intervals']}|{s['first_visible_frames']}|{s['first_all_visible_frames']}|{s['stable_any_visible_confirmation_frames']}|{f'{gap:.6f}' if gap is not None else '未确定'}|{f'{mind:.6f}' if mind is not None else '未确定'}|{s['association_suggestion_zh']}|")
    lines+=['','## 各关系的证据与复核入口','']
    for s in summaries:
        folder='relations/'+s['relationship_id']
        lines += [f"### {s['source_scene_name']} / {s['observer_original_id']}—{s['designated_occluder_original_id']}—{s['target_original_id']}", '',
            f"{s['association_suggestion_zh']}：{s['recommendation_reason']}。逐事件—区域建议统计 {s['event_region_association_counts']}。", '',
            f"原始类别 {s['target_original_class']}，完整轨迹左转证据 {s['observer_maneuver']}；官方完全相同三方标签支持 {s['official_exact_triplet']}。",
            f"全覆盖完全遮挡 {s['model_full_occlusion_frames']} 帧、部分遮挡 {s['model_partial_occlusion_frames_unclipped']} 帧；有裁切 {s['clipped_with_eligible_samples_frames']} 帧，另表记录。",
            f"区域面积 {s['region_areas_m2']} m²；通过顺序 {s['actual_region_passage_orders']}；实际原始帧OBB正面积重叠 {s['observed_source_positive_obb_overlap']}；插值细分重叠 {s['interpolated_positive_obb_overlap']}。",
            f"显现前离线预测 {s['prediction_anchor_count']} 个锚点，预测最小OBB间距 {s['prediction_minimum_obb_distance_m']} m，其中 {s['prediction_positive_obb_overlap_anchor_count']} 个锚点预测正面积重叠。使用被遮挡目标的真值，不能视为观察车已感知。",
            f"全体实际遮挡者的采样点×帧贡献 {s['blocker_sample_frame_contributions']}；贡献允许重叠，不归一化。",
            f"[交汇区域图]({folder}/intersection_regions.png) · [共享时间轴]({folder}/shared_timeline.png) · [关键帧/跳转]({folder}/key_moments.json) · [逐事件关联]({folder}/event_region_associations.csv)",
            f"需人工复核的显现帧 {s['first_visible_frames']}、确认帧 {s['stable_any_visible_confirmation_frames']}，以及区域进入/离开前后画面；信号相位、保护状态及通行权 UNKNOWN。{s['special_note']}", '']
        event_rows=csv_rows(output/folder/'occlusion_emergence_events.csv')
        lines+=['|完全遮挡原始帧|原始时刻s|N/跨度s/覆盖s|首次可见 帧/时刻s|全部可见帧|在线确认帧|历史与再遮挡|截断/终止原因|',
                '|---|---|---|---|---|---|---|---|']
        for e in event_rows:
            lines.append(f"|{e['start_source_frame']}–{e['end_source_frame']}|{float(e['start_time_s']):.6f}–{float(e['end_time_s']):.6f}|{e['sampled_frame_count']} / {float(e['sample_time_span_s']):.6f} / {float(e['discrete_coverage_duration_s']):.6f}|{e['raw_first_visible_source_frame'] or '未确认'} / {e['raw_first_visible_time_s'] or '—'}|{e['first_fully_visible_source_frame'] or '未确认'}|{e['stable_visible_confirmation_source_frame'] or '未确认'}|{e['visibility_history']}；再次遮挡 {e['reocclusion_observed']}|{e['left_censor_reasons']}；{e['right_censor_reasons']}；{e['emergence_reason']}|")
        lines+=['','|交汇区域|角色|进入–离开 原始时刻s|访问编号|截断|','|---|---|---|---|---|']
        for v in csv_rows(output/folder/'region_occupancy_visits.csv'):
            lines.append(f"|{v['region_id'].rsplit('_',1)[-1]}|{v['role']} {v['original_id']}|{float(v['enter_time_s']):.6f}–{float(v['exit_time_s']):.6f}|{v['visit_id'].rsplit('_',1)[-1]}|左 {v['left_censored']} / 右 {v['right_censored']}|")
        lines+=['','显现时的距离/剩余到达时间均为**利用真实未来轨迹的离线描述**。','']
        for link in csv_rows(output/folder/'event_region_associations.csv'):
            phases=json.loads(link['phases']);a=phases['observer_reveal'];b=phases['target_reveal']
            lines.append(f"- 遮挡 {link['start_source_frame']}–{link['end_source_frame']} → 区域{link['region_id'].rsplit('_',1)[-1]}：{link['association_suggestion_zh']}，{link['reasons']}。显现时观察车 {a['phase']}，距进入约 {a['offline_along_observed_path_distance_m']} m / {a['actual_remaining_arrival_s']} s；目标 {b['phase']}，约 {b['offline_along_observed_path_distance_m']} m / {b['actual_remaining_arrival_s']} s。")
            for role,zh in [('observer','观察车'),('target','目标')]:
                decrease=json.loads(link[role+'_local_strongest_observed_speed_decrease'])
                course=json.loads(link[role+'_local_largest_motion_course_rate'])
                if decrease and decrease['speed_change_rate_mps2']<0:
                    lines.append(f"  {zh}在此过程前后5s内最强观测速率下降：帧 {decrease['source_frame']}，{decrease['time_s']:.6f}s，速度差分 {decrease['speed_change_rate_mps2']:.3f}m/s²，相对显现 {link[role+'_decrease_time_relative_to_reveal_s'] or '未确定'}s。该数值不等同于制动踏板或避让因果。")
                if course:lines.append(f"  {zh}局部最大运动方向角速度：帧 {course['source_frame']}，{course['time_s']:.6f}s，{course['motion_course_rate_rad_s']:.3f}rad/s；完整时间序列见 observed_motion_facts.csv。")
        lines+=['']
    lines+=['## 口径与限制','',
        '- 50m、120°、OBB中心观察点，边界最大0.5m间距；视场/量程裁切与完全遮挡分开。可见比例为离散边界采样点比例，不是面积比例。二维不透明OBB不能证明真实相机视野或驾驶员注意状态。',
        '- 完全遮挡段不得跨缺帧、缺席或覆盖丢失。稳定可见确认指连续3帧至少一个可见点，确认时间为第3帧；不要求连续全部可见。历史不足与再次显现分开。采样跨度=(N−1)dt，离散覆盖=Ndt。',
        '- 轨迹与原始时间不插值补齐；仅离线扫掠和同时刻距离以相邻OBB进行4段细分，最大允许时间间隔=1.5×实测dt并要求时间网格一致。最短区域访问可为瞬时。占用端点误差不超过一个细分间隔约0.025025s，区域边界为几何近似而非精确连续旋转扫掠。',
        '- 所有交集分量均保存，含极小面积和零面积接触。安全裕度为0m，没有混用额外缓冲区。多次访问保留全部区间；区域同时占用不等于同时刻OBB碰撞。报告“交汇区域占用间隔”，不称PET。',
        '- 关联建议沿用既有2s时间接近和事件前后5s访问关联范围；仅为探索性工程设置。没有新增按本轮案例调节的风险阈值。未与显现过程对应的其他区域仍保留。',
        '- 预测采用因果过去0.5s恒运动转率/恒速，独立拟合运动方向与车身朝向变化，行人CV。过去低于0.5m/s的样本不参与航向变化拟合；移动历史不足3帧时退化为CV并标记。4s长转弯预测有误差；未建模让行、信号、再加速或道路约束。最小距离连续值与正面积重叠均保存，未校准风险等级。',
        '- 沿真实轨迹距离、实际剩余到达时间、区域定义及真实速度/路径变化时间是离线描述，不冒充在线可得信息。减速与VRU出现的时序不能证明避让因果。',
        '- 364仅作为周围小汽车保留，未预设遮挡；355、P38等实际参与者照常纳入射线。229为自行车遮挡自行车，论文若需要可见小汽车制动证据，应另核查。',
        '- 169—160—170遵照人工意见排除主候选，历史成果未修改。本轮关联建议不自动赋予任何主实验资格。',
        '- 图表已从实际CSV对应结果绘制并检查；新增GUI跳转/区域叠加须见 gui_validation.json，未实测的交互操作不能称为通过。', '',
        '## 复现','', '从项目根目录：', '',
        '```powershell', r'.\.venv-sind-commonroad\Scripts\python.exe scripts\audit_sind_interactions.py',
        r'.\.venv-sind-commonroad\Scripts\python.exe scripts\validate_sind_interaction_audit.py --check-tk',
        r'.\.venv-sind-commonroad\Scripts\python.exe scripts\replay_sind_manual.py --interaction-audit outputs\sind_interaction_audit', '```',
        '', '在回放器中选择关系/关键时刻后跳转，切换“交汇区域”；人工关联修订独立保存，不改自动建议与原有标记。']
    if failures:lines+=['','## 失败诊断',json.dumps(failures,ensure_ascii=False,indent=2)]
    (output/'acceptance_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(args):
    output=args.output_dir.resolve()
    if not output.is_relative_to(ROOT/'outputs/sind_interaction_audit'):
        raise ValueError('Use the independent outputs/sind_interaction_audit directory (or a subdirectory).')
    output.mkdir(parents=True,exist_ok=True);config=read_json(args.config)
    tests=preflight(output);protected=protected_inventory(output)
    save_json(output/'protected_inputs_before.json',protected)
    frozen=dict(utc=datetime.now(timezone.utc).isoformat(),config=config,
        config_sha256=sha256(args.config),visibility_config_sha256=sha256(ROOT/config['visibility_config']),
        implementation_scope='Same six fixed relationships; no outcome-based parameter adjustment')
    frozen_path=output/'rules_frozen_before_results.json'
    if frozen_path.exists():
        old=read_json(frozen_path)
        if old['config_sha256']!=frozen['config_sha256'] or old['visibility_config_sha256']!=frozen['visibility_config_sha256']:
            raise ValueError('Frozen parameters changed; use a new independent audit subdirectory and document the new rules.')
    else:save_json(frozen_path,frozen)
    repo=ReplayRepository(ROOT/'outputs/sind_manual_review',retain_raw_rows=True)
    labels=source_labels(repo,config['relations'],output);relations=[];catalog=[]
    for r in config['relations']:
        r=dict(r);matching=[l for l in labels if l['source_scene_name']==r['scene'] and
            str(l['agents']['ego_id'])==r['observer'] and str(l['agents']['shielding_id'])==r['occluder'] and str(l['agents']['shielded_id'])==r['target']]
        if r['anchor_kind']=='official':
            if len(matching)!=1:raise ValueError('Expected one exact official anchor: '+str(r))
            label=matching[0];r['anchor']=[label['time_window']['start_frame'],label['time_window']['end_frame']]
        r['official_label_support']=bool(matching)
        case=Case('AUDIT_'+r['scene'].replace(' ','_')+'_'+r['observer']+'_'+r['occluder']+'_'+r['target'],
            r['scene'],r['observer'],r['occluder'],r['target'],actor_key(r['target'])[0],r['target_class'],*r['anchor'],
            matching[0]['semantics']['shielding_frame_length'] if matching else 0,'YES')
        r['case_uid']=case.uid
        r['relationship_id']=r['scene'].replace(' ','_')+f"__{r['observer']}_{r['target']}__anchor{r['anchor'][0]}_{r['anchor'][1]}"
        relations.append(r)
        catalog.append(dict(scenario_id=case.scenario_id,**case.identity,target_class=case.target_class,
            label_shielding_frames=case.official_shielding_frames,metadata_support=case.metadata_support,
            case_uid=case.uid,anchor_kind=r['anchor_kind'],official_label_support=bool(matching),relationship_id=r['relationship_id']))
    save_csv(output/'replay_cases.csv',catalog)
    actual=dict(utc=datetime.now(timezone.utc).isoformat(),rules=config,environment=environment_inventory(),backend=probe_backend(),
                visibility_parameters=asdict(repo.config),relations=relations,tests=tests,protected_file_count=len(protected))
    actual['implementation_sha256']={str(ROOT/name):sha256(ROOT/name) for name in [
        'datasets/sind_interaction_audit.py','datasets/sind_interaction_visualization.py','datasets/sind_interaction_replay.py',
        'datasets/sind_manual_replay.py','scripts/audit_sind_interactions.py','scripts/replay_sind_manual.py',
        'datasets/visibility_2d.py','datasets/occlusion_screening.py','datasets/sind_case_visibility.py']}
    save_json(output/'actual_config.json',actual)
    old_cases=load_catalog(ROOT/'outputs/sind_left_turn_shielding/left_turn_vru_label_candidates.csv')
    summaries=[];scenes=[];failures=[];all_rows=[];all_contributions=[];all_events=[];all_regions=[];all_visits=[];all_predictions=[];all_links=[];registry=[]
    for scene in dict.fromkeys(r['scene'] for r in relations):
        rr=[r for r in relations if r['scene']==scene]
        try:
            anchor=next(c for c in old_cases if c.source_scene_name==scene and c.observer_id==rr[0]['observer'])
            record=repo.load(anchor,force_raw=True,progress=lambda m:print(m,flush=True))
            print('Reconstruct, export and re-read all-context PB: '+scene,flush=True)
            pb,scene_summary,mappings=rebuild(record,rr,repo,output,config);scenes.append(scene_summary)
            for r in rr:
                r['scene_uid']=scene_summary['scene_uid'];print('Analyze '+r['relationship_id'],flush=True)
                try:
                    s,rows,contributions,events,regions,visits,predictions,links,moments=analyze_relation(record,pb,r,config,repo.config,output)
                    summaries.append(s);all_rows.extend(rows);all_contributions.extend(contributions);all_events.extend(events)
                    all_regions.extend(regions);all_visits.extend(visits);all_predictions.extend(predictions);all_links.extend(links)
                    registry.append(dict(**r,first_frame=pb.first_frame,last_frame=pb.last_frame,
                        directory='relations/'+r['relationship_id'],reconstruction_dir=scene_summary['reconstruction_dir'],
                        moments=moments,model_intervals=events,association_suggestion=s['association_suggestion']))
                    print(f"  full hidden {s['full_hidden_intervals']}; reveal {s['first_visible_frames']}; regions {s['intersection_components']}; {s['association_suggestion']}",flush=True)
                except Exception as exc:
                    failures.append(dict(scene=scene,relationship_id=r['relationship_id'],error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
                    print(failures[-1]['traceback'],flush=True)
        except Exception as exc:
            failures.append(dict(scene=scene,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
            print(failures[-1]['traceback'],flush=True)
        save_json(output/'failures.json',failures)
    for name,rows in [('scene_summary',scenes),('relationship_summary',summaries),('visibility_frames',all_rows),
        ('occluder_contributions',all_contributions),('occlusion_emergence_events',all_events),('intersection_regions',all_regions),
        ('region_occupancy_visits',all_visits),('pre_reveal_predictions',all_predictions),('event_region_associations',all_links)]:save_csv(output/(name+'.csv'),rows)
    save_json(output/'replay_registry.json',dict(schema_version=1,relations=registry,config_sha256=sha256(args.config),visibility_config_sha256=sha256(ROOT/config['visibility_config'])))
    assert len({r['relationship_id'] for r in summaries})==len(summaries)
    assert len({(r['relationship_id'],r['source_frame_id']) for r in all_rows})==len(all_rows)
    changed=[p for p,h in protected.items() if not Path(p).is_file() or sha256(Path(p))!=h]
    if changed:raise ValueError('Protected original/previous output changed: '+str(changed))
    save_json(output/'validation_checks.json',dict(completed=len(summaries)==6 and len(scenes)==4 and not failures,
        tests=tests,scene_count=len(scenes),unique_observer_target_pairs=len(summaries),independent_source_scene_groups=len(scenes),
        relationship_frames=len(all_rows),full_hidden_events=len(all_events),event_region_links=len(all_links),
        prediction_anchors=len(all_predictions),association_counts=dict(Counter(s['association_suggestion'] for s in summaries)),
        all_protected_files_unchanged=True,protected_sha256=protected,failures=failures))
    save_json(output/'gui_validation.json',dict(native_interactive_tested=False,
        status='Pending native GUI operation checks; source-time, identity, data attachment and keyed manual override tests are separate',
        untested_operations=['native key-moment selection and jump','native intersection overlay toggle','native association override save/reload'],
        existing_replay_operations='Existing replay framework reused; previous GUI validation is not claimed for these new controls'))
    write_report(output,summaries,scenes,failures,tests,protected)
    print(json.dumps(clean(dict(scene_count=len(scenes),relationship_count=len(summaries),events=len(all_events),
        associations=dict(Counter(s['association_suggestion'] for s in summaries)),failures=len(failures))),ensure_ascii=False),flush=True)
    if failures:raise RuntimeError('Partial audit: inspect failures.json; no failed relation substituted.')


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/sind_interaction_audit.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/sind_interaction_audit')
    return parser.parse_args(argv)


if __name__=='__main__':run(parse_args())
