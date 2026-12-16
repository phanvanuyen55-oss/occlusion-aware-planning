"""Read an approved SinD v2 CSV release, with exact scene and role identity.

This intake checks actual raw observations. It does not infer physical visibility
from semantic labels, reinterpret frame IDs as video frames, or claim a CommonRoad
export. Model weights are unrelated to this data check and are never opened.
"""
from __future__ import annotations

import codecs
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import zipfile

# Observed packaging relocations, checked against the delivery's own checksum
# names. Recording names and participant IDs are never rewritten.
DELIVERY_LAYOUT_ALIASES = (
    ('Data/tianjin/SinD_master/', 'Data/tianjin/'),
    ('Data/Changchun_Pudong/', 'Data/Changchun/'),
    ("Data/Xi'an_shanglin/", "Data/Xi'an/"),
)


def json_scenarios(binary, chunk_size=65536):
    """Incrementally decode the top-level scenarios array, including UTF-8 splits."""
    utf8=codecs.getincrementaldecoder('utf-8-sig')()
    decoder=json.JSONDecoder()
    buffer=''
    eof=False
    def append():
        nonlocal buffer,eof
        block=binary.read(chunk_size)
        eof=not block
        buffer+=utf8.decode(block,final=eof)
    while '"scenarios"' not in buffer:
        append()
        if eof:
            raise ValueError('Canonical semantic JSON lacks a scenarios array.')
    position=buffer.index('"scenarios"')+len('"scenarios"')
    while '[' not in buffer[position:]:
        append()
        if eof:
            raise ValueError('Incomplete scenarios array header.')
    buffer=buffer[buffer.index('[',position)+1:]
    while True:
        buffer=buffer.lstrip()
        if buffer.startswith(','):
            buffer=buffer[1:].lstrip()
        if buffer.startswith(']'):
            # Drain the ZIP stream: reading the whole member checks its CRC.
            while binary.read(chunk_size):
                pass
            return
        try:
            value,end=decoder.raw_decode(buffer)
        except json.JSONDecodeError as error:
            if eof:
                raise ValueError('Truncated or invalid semantic scenario JSON.') from error
            append()
            continue
        if not isinstance(value,dict):
            raise ValueError('Semantic scenarios must contain objects.')
        yield value
        buffer=buffer[end:]


def resolve_member(names, canonical):
    """Only observed, explicitly enumerated delivery relocations are allowed."""
    candidates=[canonical]
    for old,new in DELIVERY_LAYOUT_ALIASES:
        if '/'+old in canonical:
            candidates.append(canonical.replace('/'+old,'/'+new,1))
    found=[n for n in candidates if n in names]
    if len(found)!=1:
        raise ValueError(f'Expected one exact member for {canonical}; found {found}.')
    return found[0]


def safe_member_target(root, member):
    path=PurePosixPath(member)
    if path.is_absolute() or '..' in path.parts or '\\' in member or ':' in member:
        raise ValueError('Unsafe ZIP member path.')
    destination=(root/Path(*path.parts)).resolve()
    if not destination.is_relative_to(root.resolve()):
        raise ValueError('ZIP member escapes the selected extraction directory.')
    return destination


def checksums(z, prefix):
    result={}
    for line in z.read(prefix+'SHA256SUMS').decode('utf-8-sig').splitlines():
        if not line.strip():
            continue
        digest,name=line.split(None,1)
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest.lower()):
            raise ValueError('Invalid release SHA256SUMS entry.')
        result[name.lstrip('*').removeprefix('./')]=digest.lower()
    return result


def checksum_name(relative, table):
    candidates=[relative]
    for old,new in DELIVERY_LAYOUT_ALIASES:
        if relative.startswith(new) and not relative.startswith(old):
            candidates.append(relative.replace(new,old,1))
    found=[n for n in candidates if n in table]
    if len(found)!=1:
        raise ValueError(f'Expected one release checksum for {relative}; found {found}.')
    return found[0]


def digest_member(z,name):
    with z.open(name) as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def extract_checked(z, member, prefix, checksum_table, root):
    relative=member.removeprefix(prefix)
    canonical=checksum_name(relative,checksum_table)
    expected=checksum_table[canonical]
    destination=safe_member_target(root,member)
    if destination.exists():
        with destination.open('rb') as file:
            if hashlib.file_digest(file,'sha256').hexdigest()!=expected:
                raise ValueError('Existing selected source differs; refusing overwrite: '+str(destination))
    else:
        destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_name(destination.name+'.intake-tmp')
        if temporary.exists():
            raise ValueError('Previous temporary intake file exists: '+str(temporary))
        digest=hashlib.sha256()
        with z.open(member) as source,temporary.open('xb') as target:
            while block:=source.read(1024*1024):
                target.write(block)
                digest.update(block)
        if digest.hexdigest()!=expected:
            raise ValueError('Delivery checksum mismatch: '+member)
        temporary.replace(destination)
    return dict(archive_member=member,checksum_entry=canonical,sha256=expected,
                selected_local_path=str(destination),bytes=destination.stat().st_size,
                known_layout_relocation=relative!=canonical,release_checksum_verified=True)


def exact_manifest_entry(rows, case):
    scene=case['source_scene_name']
    prefix=case['location']+'_'
    if not scene.startswith(prefix):
        raise ValueError('Source scene does not start with its exact location prefix.')
    scene_id=scene[len(prefix):]
    found=[r for r in rows if r['location']==case['location'] and r['scene_id']==scene_id]
    if len(found)!=1 or found[0]['status']!='ok':
        raise ValueError('Cannot resolve exact canonical manifest scene: '+scene)
    return found[0]


def select_canonical_labels(z,prefix,cases):
    selected=defaultdict(list)
    count=0
    tags=Counter()
    with z.open(prefix+'Semantic_labels/scenarios.json') as file:
        for label in json_scenarios(file):
            count+=1
            tags.update(label.get('semantic_tags',[]))
            if 'visual_shielding' not in label.get('semantic_tags',[]):
                continue
            for case in cases:
                if label.get('source_scene_name')!=case['source_scene_name'] or label.get('location')!=case['location']:
                    continue
                agents=label.get('agents',{})
                if any(str(agents.get(k))!=case[k] for k in ('ego_id','shielding_id','shielded_id')):
                    continue
                window=label.get('time_window',{})
                if window.get('start_frame')==case['start_frame'] and window.get('end_frame')==case['end_frame']:
                    if label.get('semantics',{}).get('shielded_vehicle_type')!=case['shielded_vehicle_type']:
                        raise ValueError('Final label original VRU category differs from the requested case.')
                    selected[case['source_scene_name']].append(label)
    if any(len(selected[c['source_scene_name']])!=1 for c in cases):
        raise ValueError('A requested case does not have exactly one canonical final-label match.')
    return [selected[c['source_scene_name']][0] for c in cases],count,dict(tags)


def audit_raw_case(case, member_records, directory):
    """Stream complete CSVs; export the unchanged common-window background."""
    paths={Path(r['selected_local_path']).name:Path(r['selected_local_path']) for r in member_records}
    role_keys={('vehicle',case['ego_id']):'observer',('vehicle',case['shielding_id']):'occluder',
               ('pedestrian' if case['shielded_vehicle_type']=='pedestrian' else 'vehicle',case['shielded_id']):'shielded_vru'}
    role_stats={role:dict(original_id=key[1],source_namespace=key[0],classes=set(),frames=[],times=[],row_count=0,
                          xy=[],velocity=[])
                for key,role in role_keys.items()}
    frame_times={}
    background=defaultdict(set)
    participants=set()
    track_ranges={}
    track_classes=defaultdict(set)
    track_counts=Counter()
    maximum_shared_frame_time_error=0.
    duplicate_count=0
    window_rows=[]
    headers=[]
    source_row_counts={}
    for namespace,name in [('vehicle','Veh_smoothed_tracks.csv'),('pedestrian','Ped_smoothed_tracks.csv')]:
        seen=set()
        count=0
        with paths[name].open(encoding='utf-8-sig',newline='') as file:
            reader=csv.DictReader(file)
            for field in reader.fieldnames or []:
                if field not in headers:
                    headers.append(field)
            required={'track_id','frame_id','timestamp_ms','agent_type','x','y','vx','vy'}
            if required-set(reader.fieldnames or []):
                raise ValueError('CSV lacks the original coordinate/time fields: '+name)
            for row in reader:
                count+=1
                raw_id=row['track_id']
                frame_float=float(row['frame_id']); frame=int(frame_float)
                if frame!=frame_float or frame<0:
                    raise ValueError('Noninteger or negative original source frame.')
                time=float(row['timestamp_ms'])/1000.
                if not all(math.isfinite(float(row[k])) for k in required-{'track_id','agent_type'}):
                    raise ValueError('Nonfinite required source state.')
                if (raw_id,frame) in seen:
                    duplicate_count+=1
                seen.add((raw_id,frame))
                key=(namespace,raw_id)
                participants.add(key)
                track_classes[key].add(row['agent_type'])
                track_counts[key]+=1
                interval=track_ranges.setdefault(key,[frame,frame])
                interval[0],interval[1]=min(interval[0],frame),max(interval[1],frame)
                if frame in frame_times:
                    maximum_shared_frame_time_error=max(maximum_shared_frame_time_error,abs(frame_times[frame]-time))
                else:
                    frame_times[frame]=time
                if key in role_keys:
                    stat=role_stats[role_keys[key]]
                    stat['row_count']+=1
                    stat['frames'].append(frame);stat['times'].append(time);stat['classes'].add(row['agent_type'])
                    stat['xy'].append([float(row['x']),float(row['y'])])
                    stat['velocity'].append([float(row['vx']),float(row['vy'])])
                if case['start_frame']<=frame<=case['end_frame']:
                    background[frame].add(key)
                    window_rows.append(dict(source_scene_name=case['source_scene_name'],source_namespace=namespace,
                        role=role_keys.get(key,'background'),**row))
        source_row_counts[namespace]=count
    frames=sorted(frame_times)
    slopes=[(frame_times[b]-frame_times[a])/(b-a) for a,b in zip(frames,frames[1:])]
    dt=statistics.median(slopes)
    origin=statistics.median(frame_times[f]-f*dt for f in frames)
    max_grid_error=max(abs(frame_times[f]-(origin+f*dt)) for f in frames)
    if duplicate_count or maximum_shared_frame_time_error>1e-6 or max_grid_error>1e-5:
        raise ValueError('Source common time grid or unique sample integrity failed.')
    target_frames=set(range(case['start_frame'],case['end_frame']+1))
    summaries=[]
    identity_errors=[]
    for role,stat in role_stats.items():
        observations=set(stat['frames'])
        if not observations:
            reason='label_original_ID_not_present_in_manifest_record_CSV'
            identity_errors.append(dict(role=role,original_id=stat['original_id'],reason=reason))
            summaries.append(dict(source_scene_name=case['source_scene_name'],role=role,
                original_id=stat['original_id'],source_namespace=stat['source_namespace'],original_classes=[],
                full_first_source_frame=None,full_last_source_frame=None,full_samples=0,first_original_time_s=None,
                last_original_time_s=None,labeled_window_samples=0,labeled_window_missing_frames=sorted(target_frames),
                metadata_available=False,original_cross_type='UNKNOWN',original_signal_violation='UNKNOWN',
                source_identity_verified=False,identity_reason=reason,maneuver='UNKNOWN',maneuver_basis=reason))
            continue
        classes=sorted(stat['classes'])
        if role=='shielded_vru' and classes!=[case['shielded_vehicle_type']]:
            raise ValueError('Raw target category differs from the canonical semantic label.')
        present=sorted(target_frames&observations)
        metadata_name='Ped_tracks_meta.csv' if stat['source_namespace']=='pedestrian' else 'Veh_tracks_meta.csv'
        meta={}
        if metadata_name in paths:
            with paths[metadata_name].open(encoding='utf-8-sig',newline='') as file:
                matches=[r for r in csv.DictReader(file) if r.get('trackId')==stat['original_id']]
            if len(matches)!=1:
                raise ValueError('Expected one exact participant metadata ID.')
            meta=matches[0]
            if (int(meta['initialFrame'])!=min(observations) or int(meta['finalFrame'])!=max(observations)
                    or int(meta['Frame_nums'])!=stat['row_count'] or [meta['class']]!=classes):
                raise ValueError('Role original metadata and source observations disagree.')
        turn=role_maneuver_evidence(stat,meta)
        summaries.append(dict(source_scene_name=case['source_scene_name'],role=role,
            original_id=stat['original_id'],source_namespace=stat['source_namespace'],original_classes=classes,
            full_first_source_frame=min(observations),full_last_source_frame=max(observations),full_samples=stat['row_count'],
            first_original_time_s=min(stat['times']),last_original_time_s=max(stat['times']),
            labeled_window_samples=len(present),labeled_window_missing_frames=sorted(target_frames-observations),
            metadata_available=bool(meta),original_cross_type=meta.get('CrossType','UNKNOWN'),
            original_signal_violation=meta.get('Signal_Violation_Behavior','UNKNOWN'),
            source_identity_verified=True,identity_reason='exact_original_ID_namespace_and_class_checked',**turn))
    ordered=sorted(window_rows,key=lambda r:(int(r['frame_id']),r['source_namespace'],r['track_id']))
    fields=['source_scene_name','source_namespace','role']+headers
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'original_window_observations.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fields);writer.writeheader();writer.writerows(ordered)
    catalog=[]
    for key,span in sorted(track_ranges.items()):
        catalog.append(dict(source_namespace=key[0],csv_track_id=key[1],classes=sorted(track_classes[key]),
                            first_frame=span[0],last_frame=span[1],samples=track_counts[key]))
    with (directory/'source_participant_catalog.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,['source_namespace','csv_track_id','classes','first_frame','last_frame','samples'])
        writer.writeheader()
        writer.writerows({**r,'classes':json.dumps(r['classes'])} for r in catalog)
    id_summary={}
    for namespace in ('vehicle','pedestrian'):
        ids=sorted(raw for ns,raw in participants if ns==namespace)
        numeric=sorted(int(raw) for raw in ids if raw.isdigit())
        id_summary[namespace]=dict(unique_ids=len(ids),first_lexical_ids=ids[:10],
                                  numeric_id_range=[numeric[0],numeric[-1]] if numeric else None)
    # All original columns are copied as strings; no recentering or time reset.
    return dict(source_scene_name=case['source_scene_name'],location=case['location'],
        start_frame=case['start_frame'],end_frame=case['end_frame'],inclusive_frame_count=len(target_frames),
        source_first_time_s=frame_times[case['start_frame']],source_last_time_s=frame_times[case['end_frame']],
        observed_first_last_span_s=frame_times[case['end_frame']]-frame_times[case['start_frame']],
        actual_dt_s=dt,actual_time_origin_s=origin,max_grid_error_s=max_grid_error,
        maximum_shared_frame_timestamp_error_s=maximum_shared_frame_time_error,duplicate_samples=duplicate_count,
        source_frame_range=[min(frames),max(frames)],source_row_counts=source_row_counts,
        source_participant_count=len(participants),window_observations=len(window_rows),
        window_participants=len(set().union(*background.values())),
        window_frame_count=len(background),roles=summaries,
        source_triplet_verified=not identity_errors,source_identity_errors=identity_errors,
        source_id_summary=id_summary,case_identity_status='YES' if not identity_errors else 'UNKNOWN',
        all_roles_cover_labeled_window=all(not r['labeled_window_missing_frames'] for r in summaries),
        frame_mapping_basis='Supplied CSV-to-PKL converter preserves frame_id and timestamp_ms; canonical manifest resolves exact scene name; no raw video frame mapping inferred',
        commonroad_export_verified=False,coordinate_alignment_verified=False,
        geometric_occlusion_verified=False,per_frame_occlusion_mask_known=False)


def role_maneuver_evidence(stat, metadata):
    """Separate original labels from supported full-track motion inference."""
    import numpy as np
    from datasets.occlusion_screening import Track,heading_turn
    from datasets.sind_native_commonroad import read_json
    if stat['source_namespace']!='vehicle':
        return dict(maneuver='UNKNOWN',maneuver_basis='not_a_vehicle_turn_classification')
    order=np.argsort(stat['frames'],kind='stable')
    frames=np.asarray(stat['frames'])[order]
    n=len(frames)
    quality=['source_track_has_gaps'] if np.any(np.diff(frames)!=1) else []
    track=Track(stat['source_namespace'],stat['original_id'],frames,np.asarray(stat['times'])[order],
        np.asarray(stat['xy'])[order],np.asarray(stat['velocity'])[order],np.zeros(n),np.ones(n),np.ones(n),
        sorted(stat['classes']),metadata,quality)
    config_path=Path(__file__).resolve().parents[1]/'configs/sind_occlusion_screening.json'
    cfg=read_json(config_path)['turn']
    geometry=heading_turn(track,cfg)
    labeled=cfg['label_map'].get(metadata.get('CrossType'),'UNKNOWN')
    if labeled!='UNKNOWN':
        if geometry['geometry_turn'] not in ('UNKNOWN',labeled):
            result,basis='UNKNOWN','original_label_and_supported_motion_geometry_disagree'
        else:
            result,basis=labeled,'validated_original_CrossType'
    else:
        result,basis=geometry['geometry_turn'],'full_source_motion_geometry_only_original_turn_label_missing'
    return dict(maneuver=result,maneuver_basis=basis,**geometry)
