"""Independent saved-table and sampled-footprint checks, without changing rules."""
from __future__ import annotations

from collections import Counter
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union


def _measured_rectangles(track):
    # Independent corner construction (does not call screening sweep helpers).
    result=[]
    for xy,yaw,length,width in zip(track.xy,track.yaw,track.length,track.width):
        c,s=math.cos(yaw),math.sin(yaw)
        forward=np.array([c,s])*length/2
        left=np.array([-s,c])*width/2
        result.append(Polygon([xy+forward+left,xy+forward-left,xy-forward-left,xy-forward+left]))
    return result


def _finite_path(track):
    parts=[]
    cuts=np.flatnonzero(np.diff(track.frames)!=1)+1
    for indices in np.split(np.arange(len(track.frames)),cuts):
        xy=track.xy[indices]
        if len(xy)==1 or np.max(np.linalg.norm(xy-xy[0],axis=1)) < 1e-12:
            parts.append(Point(xy[0]))
        else:
            parts.append(LineString(xy))
    return unary_union(parts)


def audit_screening(rows, tracks, cfg):
    """Check a necessary subset of the sweep result by another construction.

    Full-source centerlines are a descriptive scope diagnostic, not a second
    tuned filter or a footprint/PET substitute. They expose crossing paths
    outside the predeclared local context rather than hide the limitation.
    """
    full_paths={oid:_finite_path(t) for oid,t in tracks.items()}
    sampled_cache={}
    pair_full_cache={}
    audit_rows=[]
    for row in rows:
        pair=(row['observer_commonroad_id'],row['target_commonroad_id'])
        lo,hi=row['context_requested_start_s'],row['context_requested_end_s']
        sampled=[]
        for oid in pair:
            track=tracks[oid].subset(lo,hi)
            key=(oid,int(track.frames[0]),int(track.frames[-1])) if len(track.frames) else (oid,None,None)
            if key not in sampled_cache:
                sampled_cache[key]=unary_union(_measured_rectangles(track))
            sampled.append(sampled_cache[key])
        sampled_intersection=float(sampled[0].intersection(sampled[1]).area)
        if row['spatial_conflict']=='NO' and sampled_intersection >= cfg['minimum_region_area_m2']:
            raise ValueError('Independent measured-rectangle union contradicts a NO sweep result.')
        if pair not in pair_full_cache:
            pair_full_cache[pair]=dict(full_source_center_paths_intersect=bool(full_paths[pair[0]].intersects(full_paths[pair[1]])),
                full_source_center_path_minimum_distance_m=float(full_paths[pair[0]].distance(full_paths[pair[1]])))
        audit_rows.append(dict(event_id=row['event_id'],independent_context_measured_union_intersection_area_m2=sampled_intersection,
            independent_context_measured_union_distance_m=float(sampled[0].distance(sampled[1])),**pair_full_cache[pair]))
    if len({r['event_id'] for r in rows})!=125 or len(rows)!=125:
        raise ValueError('Audit did not receive 125 unique fixed events.')
    for row in rows:
        if row['left_turn_closed_loop_candidate']=='YES':
            if any(row[k]!='YES' for k in ('left_turn','vru','spatial_conflict','temporal_close','conflict_in_event_context','local_emergence')):
                raise ValueError('A main candidate lacks positive core evidence.')
        for t in row['emergence_transitions']:
            if t['online_confirmation_time_s'] is not None and t['online_confirmation_time_s'] < t['raw_visible_time_s']:
                raise ValueError('Online confirmation was backdated.')
        if row['local_emergence']=='YES' and not row['emergence_transitions']:
            raise ValueError('Local emergence YES lacks a raw transition.')
    return audit_rows,dict(independent_sampled_footprint_check_passed=True,event_count=125,
        full_source_centerline_crossing_events=sum(r['full_source_center_paths_intersect'] for r in audit_rows),
        full_source_centerline_crossing_pairs=sum(v['full_source_center_paths_intersect'] for v in pair_full_cache.values()),
        note='Independent measured-footprint unions test primary complete-source sweep NO. Centerlines are auxiliary; a complete-source path conflict and event +/-5 s association are separate criteria.',
        confirmation_not_backdated=True,positive_candidates_have_all_required_evidence=True)


def audit_saved_tables(output, expected_rows, condition_counts):
    import csv
    with (output/'screened_events.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    if [r['event_id'] for r in rows]!=[r['event_id'] for r in expected_rows]:
        raise ValueError('Saved-table ID order differs from the source event set.')
    for stat in condition_counts:
        counts=Counter(r[stat['condition']] for r in rows)
        if any(counts[value]!=stat[value] for value in ('YES','NO','UNKNOWN')):
            raise ValueError('Saved-table condition counts disagree with the report.')
    for filename,category in [('main_candidates.csv','主实验候选'),('insufficient_evidence.csv','证据不足'),
                              ('confirmed_non_candidates.csv','已确认不满足条件')]:
        with (output/filename).open(encoding='utf-8-sig',newline='') as stream:
            actual=list(csv.DictReader(stream))
        if [r['event_id'] for r in actual]!=[r['event_id'] for r in rows if r['candidate_category']==category]:
            raise ValueError('Saved category table does not partition the master table correctly.')
    return dict(saved_master_and_subset_tables_verified=True,condition_counts_rebuilt_from_saved_csv=True)
