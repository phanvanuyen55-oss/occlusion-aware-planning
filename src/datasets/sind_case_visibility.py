"""Auditable single-source case diagnostics on re-read CommonRoad geometry.

Official semantic counts never enter any per-frame visibility predicate.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import math

import numpy as np

from datasets.visibility_2d import analyse_pair


def convertible_native_map(native):
    """Exclude only unreferenced EMPTY lanelet stubs; retain source semantics.

    A missing one-sided/nonempty boundary is still an error in the unchanged
    converter. No new points, lane boundaries or routing edges are invented.
    """
    empty = {key: value for key, value in native.relations.items()
             if value['tags'].get('type')=='lanelet' and not value['members']}
    references = [(key, member['ref']) for key, relation in native.relations.items()
                  for member in relation['members'] if member['type']=='relation' and member['ref'] in empty]
    if references:
        raise ValueError('An empty lanelet is referenced by another relation; cannot omit without losing a link.')
    result = replace(native, relations={k:v for k,v in native.relations.items() if k not in empty})
    return result, [dict(source_relation_id=key, source_name=value['tags'].get('name'),
                        reason='Empty unreferenced lanelet relation has no geometry; cannot represent as a CommonRoad lanelet',
                        original_relation_retained_in='native_map_semantics.json', geometry_invented=False)
                    for key,value in sorted(empty.items())]


def time_mapping(streams, first, last, label_first, label_last, dt, origin, tolerance=1e-6):
    """Source frame IDs are keys, never row offsets. Keep observed timestamps."""
    if dt <= 0 or last < first or not first <= label_first <= label_last <= last:
        raise ValueError('Invalid common source time window.')
    times = {}
    for stream in streams:
        for frame, time in zip(stream.frames, stream.time_s):
            frame, time = int(frame), float(time)
            if abs(time - (origin + frame * dt)) > tolerance:
                raise ValueError('Source frame/timestamp disagrees with the verified common grid.')
            if frame in times and abs(times[frame] - time) > tolerance:
                raise ValueError('Participants disagree on a common-frame timestamp.')
            times[frame] = time
    missing_label_frames = set(range(label_first, label_last + 1)) - times.keys()
    if missing_label_frames:
        raise ValueError('Label grid has no observed source timestamp: ' + str(sorted(missing_label_frames)))
    return [dict(cr_time_step=f - first, source_frame_id=f,
                 label_frame_id=f if label_first <= f <= label_last else None,
                 in_official_window=label_first <= f <= label_last,
                 source_timestamp_observed=f in times,
                 source_timestamp_ms=times[f] * 1000 if f in times else None,
                 global_time_s=times.get(f, origin + f * dt),
                 scene_time_s=(f - first) * dt,
                 label_to_source_frame_offset=0,
                 label_frame_mapping='identity verified by exact scene manifest and supplied CSV-to-PKL frame preservation',
                 resampling_performed=False) for f in range(first, last + 1)]


def read_case_pb(map_path: Path, dynamic_path: Path, mappings, expected_dt):
    """Read BOTH native files and reject another window's mapping/time base."""
    from commonroad.common.file_reader import CommonRoadFileReader
    if not map_path.is_file() or not dynamic_path.is_file():
        raise FileNotFoundError('Both map and dynamic PB files are required.')
    scene = CommonRoadFileReader(filename_map=str(map_path), filename_dynamic=str(dynamic_path)).open_map_dynamic()
    ids = [int(m['commonroad_id']) for m in mappings]
    keys = [(m['recording'], m['source_namespace'], m['original_id'], int(m['segment_index'])) for m in mappings]
    if len(set(ids)) != len(ids) or len(set(keys)) != len(keys):
        raise ValueError('Duplicate CommonRoad ID or original participant segment mapping.')
    if set(ids) != {o.obstacle_id for o in scene.dynamic_obstacles}:
        raise ValueError('Original ID mapping differs from the re-read dynamic PB.')
    if not math.isclose(scene.dt, expected_dt, rel_tol=0, abs_tol=1e-12):
        raise ValueError('Re-read PB dt differs from the measured source dt.')
    return scene


def presence_status(frame, lifetime, observed):
    if observed:
        return 'observed'
    if lifetime is None:
        return 'source_lifetime_unknown'
    if frame < lifetime[0]:
        return 'not_yet_entered'
    if frame > lifetime[1]:
        return 'source_trajectory_ended'
    return 'missing_observation'


def contribution_diagnostic(pair, observer, target, bodies, remove_id, config):
    """Per-object ray sets and a fixed-state removal; shared counts overlap."""
    sets = defaultdict(set)
    nearest = defaultdict(set)
    unique = defaultdict(set)
    groups = defaultdict(list)
    for sample in pair['samples']:
        if not sample['eligible']:
            continue
        ids = tuple(sorted({h['commonroad_id'] for h in sample['hits']}))
        if ids:
            groups[ids].append(sample['sample_index'])
            nearest[sample['hits'][0]['commonroad_id']].add(sample['sample_index'])
        for oid in ids:
            sets[oid].add(sample['sample_index'])
            if len(ids) == 1:
                unique[oid].add(sample['sample_index'])
    removed = {k: v for k, v in bodies.items() if k != remove_id}
    after = analyse_pair(observer, target, removed, config)
    restored = []
    for a, b in zip(pair['samples'], after['samples'], strict=True):
        if a['sample_index'] != b['sample_index'] or a['eligible'] != b['eligible'] or not np.array_equal(a['point'], b['point']):
            raise ValueError('Removal diagnostic changed target sampling or sensor coverage.')
        if a['blocked'] is True and b['blocked'] is False:
            restored.append(a['sample_index'])
    if set(restored) != unique.get(remove_id, set()):
        raise ValueError('Removal result differs from uniquely blocked sample set.')
    if after['visible_samples'] < pair['visible_samples']:
        raise ValueError('Removing an occluder decreased geometric visibility.')
    ids = set(sets) | set(pair['center_los_blockers']) | {remove_id}
    rows = []
    for oid in sorted(ids):
        body = bodies.get(oid)
        rows.append(dict(occluder_commonroad_id=oid, occluder_original_id=body.original_id if body else None,
                         occluder_namespace=body.namespace if body else 'vehicle',
                         occluder_class=body.agent_type if body else None,
                         occluder_present=body is not None, designated_occluder=oid == remove_id,
                         blocked_sample_count=len(sets[oid]), blocked_sample_indices=sorted(sets[oid]),
                         nearest_hit_sample_count=len(nearest[oid]), nearest_hit_sample_indices=sorted(nearest[oid]),
                         uniquely_blocked_sample_count=len(unique[oid]), uniquely_blocked_sample_indices=sorted(unique[oid]),
                         jointly_blocked_sample_indices=sorted(sets[oid] - unique[oid]),
                         center_los_blocked_by_this_actor=oid in pair['center_los_blockers'],
                         center_within_sensor_range_fov=pair['center_in_range'] and pair['center_in_fov'],
                         center_blocked_by_actor_within_sensor_coverage=(oid in pair['center_los_blockers'] and
                                                                      pair['center_in_range'] and pair['center_in_fov'])))
    joint = [dict(occluder_commonroad_ids=list(ids), occluder_original_ids=[bodies[i].original_id for i in ids],
                  sample_indices=indices, sample_count=len(indices), shared_by_multiple_occluders=len(ids) > 1)
             for ids, indices in sorted(groups.items())]
    return dict(before_visible_sample_fraction=pair['visible_sample_fraction'],
                without_designated_visible_sample_fraction=after['visible_sample_fraction'],
                before_visible_samples=pair['visible_samples'], without_designated_visible_samples=after['visible_samples'],
                recovered_visible_sample_count=len(restored), recovered_visible_sample_indices=restored,
                designated_occluder_present=remove_id in bodies), rows, joint


def is_complete(row):
    return bool(row.get('complete_contour_in_coverage')) and row.get('eligible_samples', 0) > 0


def is_full(row):
    return is_complete(row) and row.get('occlusion_class') == 'full_occlusion'


def adjacent(a, b, dt, tolerance=1e-6):
    return (b['source_frame_id'] == a['source_frame_id'] + 1 and
            abs(b['global_time_s'] - a['global_time_s'] - dt) <= tolerance)


def boundary_reason(row, previous, dt, side):
    if previous is None:
        return [side + '_scope_boundary']
    a, b = (previous, row) if side == 'left' else (row, previous)
    if not adjacent(a, b, dt):
        return ['source_frame_or_timestamp_gap']
    if not is_complete(previous):
        reasons = [f"{role}_{previous.get(role + '_presence')}" for role in ('observer', 'target')
                   if previous.get(role + '_presence', 'observed') != 'observed']
        if previous.get('range_clipped'):
            reasons.append('range_coverage_lost')
        if previous.get('fov_clipped'):
            reasons.append('fov_coverage_lost')
        return reasons or ['relation_not_fully_observable']
    return []


def emergence_after(rows, start_index, end_index, dt, confirmation_frames=3):
    """Never equate re-entry/coverage recovery with an observed reveal."""
    if confirmation_frames < 1:
        raise ValueError('Visible confirmation requires positive consecutive frames.')
    end = rows[end_index]
    history = []
    cursor = start_index - 1
    next_row = rows[start_index]
    while cursor >= 0 and adjacent(rows[cursor], next_row, dt) and is_complete(rows[cursor]):
        history.append(rows[cursor])
        next_row = rows[cursor]
        cursor -= 1
    previous_visible = [r for r in history if r['visible_samples'] > 0]
    # A first appearance can be claimed only within the fully observed source
    # lifetime, never beyond the available source video/trajectory history.
    first_lifetime = end.get('target_source_first_frame')
    earliest = history[-1]['source_frame_id'] if history else rows[start_index]['source_frame_id']
    historical = ('REAPPEARANCE' if previous_visible else
                  'FIRST_VISIBLE_IN_OBSERVED_TARGET_LIFETIME' if first_lifetime is not None and earliest == first_lifetime
                  else 'HISTORY_INSUFFICIENT')
    result = dict(previously_visible='YES' if previous_visible else
                  'NO_WITHIN_OBSERVED_TARGET_LIFETIME' if historical.startswith('FIRST_') else 'UNKNOWN',
                  visibility_history=historical, pre_hidden_continuous_history_frames=len(history),
                  history_claim_scope='Observed contiguous covered source track only; real visibility before source entry is UNKNOWN',
                  first_previous_visible_source_frame=min((r['source_frame_id'] for r in previous_visible), default=None),
                  raw_first_visible_source_frame=None, raw_first_visible_time_s=None,
                  first_partial_visible_source_frame=None, first_partial_visible_time_s=None,
                  first_fully_visible_source_frame=None, first_fully_visible_time_s=None,
                  stable_visible_onset_source_frame=None, stable_visible_onset_time_s=None,
                  stable_visible_confirmation_source_frame=None, stable_visible_confirmation_time_s=None,
                  emergence_observed=False, stable_visibility_confirmed=False,
                  emergence_reason=None, fully_visible_reason=None, confirmation_reason=None)
    previous = end
    visible_run = []
    for row in rows[end_index + 1:]:
        if not adjacent(previous, row, dt):
            stop = 'source_frame_or_timestamp_gap'; break
        if not is_complete(row):
            stop = ';'.join(boundary_reason(previous, row, dt, 'right')); break
        if is_full(row):
            stop = 'reoccluded_before_requested_followup'; break
        if row.get('visible_samples', 0) <= 0:
            stop = 'no_valid_visible_samples'; break
        visible_run.append(row)
        if result['raw_first_visible_source_frame'] is None:
            result.update(raw_first_visible_source_frame=row['source_frame_id'], raw_first_visible_time_s=row['global_time_s'],
                          emergence_observed=True, emergence_reason='adjacent_full_coverage_hidden_to_visible')
        if 0 < row['visible_samples'] < row['total_contour_samples'] and result['first_partial_visible_source_frame'] is None and result['first_fully_visible_source_frame'] is None:
            result.update(first_partial_visible_source_frame=row['source_frame_id'], first_partial_visible_time_s=row['global_time_s'])
        if row['visible_samples'] == row['total_contour_samples'] and result['first_fully_visible_source_frame'] is None:
            result.update(first_fully_visible_source_frame=row['source_frame_id'], first_fully_visible_time_s=row['global_time_s'])
        if len(visible_run) >= confirmation_frames and not result['stable_visibility_confirmed']:
            result.update(stable_visible_onset_source_frame=visible_run[-confirmation_frames]['source_frame_id'],
                          stable_visible_onset_time_s=visible_run[-confirmation_frames]['global_time_s'],
                          stable_visible_confirmation_source_frame=row['source_frame_id'],
                          stable_visible_confirmation_time_s=row['global_time_s'], stable_visibility_confirmed=True)
        if result['stable_visibility_confirmed'] and result['first_fully_visible_source_frame'] is not None:
            stop = 'requested_followup_observed'; break
        previous = row
    else:
        stop = 'scope_end'
    result['emergence_reason'] = result['emergence_reason'] or stop
    result['fully_visible_reason'] = 'observed' if result['first_fully_visible_source_frame'] is not None else stop
    result['confirmation_reason'] = 'confirmed_at_final_sample_not_backdated' if result['stable_visibility_confirmed'] else stop
    return result


def full_occlusion_intervals(rows, dt, scope_name, confirmation_frames=3):
    """Strictly sampled full-hidden subintervals, not any-blocked events."""
    if dt <= 0:
        raise ValueError('Positive dt required.')
    if any(b['source_frame_id'] <= a['source_frame_id'] or b['global_time_s'] <= a['global_time_s']
           for a, b in zip(rows, rows[1:])):
        raise ValueError('Duplicate or nonmonotonic source frames/timestamps.')
    runs = []
    for i, row in enumerate(rows):
        if not is_full(row):
            continue
        if runs and i == runs[-1][-1] + 1 and adjacent(rows[runs[-1][-1]], row, dt):
            runs[-1].append(i)
        else:
            runs.append([i])
    output = []
    for index, run in enumerate(runs, 1):
        a, b = run[0], run[-1]
        first, last = rows[a], rows[b]
        left = boundary_reason(first, rows[a-1] if a else None, dt, 'left')
        right = boundary_reason(last, rows[b+1] if b+1 < len(rows) else None, dt, 'right')
        changes = []
        for i in run:
            row = rows[i]
            ids = row['occluder_commonroad_ids']
            if not changes or ids != changes[-1]['commonroad_ids']:
                changes.append(dict(source_frame_id=row['source_frame_id'], global_time_s=row['global_time_s'],
                                    commonroad_ids=ids, original_ids=row['occluder_original_ids']))
        emergence = emergence_after(rows, a, b, dt, confirmation_frames)
        output.append(dict(interval_id=f'{scope_name}_FULL_{index:03d}', scope=scope_name,
                           start_source_frame=first['source_frame_id'], end_source_frame=last['source_frame_id'],
                           start_cr_time_step=first['cr_time_step'], end_cr_time_step=last['cr_time_step'],
                           start_time_s=first['global_time_s'], end_time_s=last['global_time_s'],
                           sampled_frame_count=len(run), sample_time_span_s=last['global_time_s']-first['global_time_s'],
                           discrete_coverage_duration_s=len(run)*dt,
                           occluder_commonroad_ids=sorted({oid for i in run for oid in rows[i]['occluder_commonroad_ids']}),
                           occluder_original_ids=sorted({oid for i in run for oid in rows[i]['occluder_original_ids']}),
                           occluder_set_changes=changes,
                           left_censored=bool(left), left_censor_reasons=left,
                           right_censored=bool(right), right_censor_reasons=right,
                           missing_frame_boundary=any('gap' in reason or 'missing' in reason for reason in left+right),
                           end_reason=';'.join(right) if right else 'adjacent_full_coverage_visible_sample',
                           **emergence))
    return output


def compare_scope(rows, intervals, scope):
    complete = [r for r in rows if is_complete(r)]
    clipped = [r for r in rows if r.get('eligible_samples', 0) and not is_complete(r)]
    longest = max(intervals, key=lambda r: (r['sampled_frame_count'], -r['start_source_frame']), default=None)
    return dict(scope=scope, total_frames=len(rows), eligible_relation_frames=sum(bool(r.get('eligible_samples')) for r in rows),
                fully_in_coverage_valid_frames=len(complete),
                model_any_blocked_eligible_frames=sum(bool(r.get('blocked_samples')) for r in rows),
                center_los_blocked_frames=sum(bool(r.get('center_los_blocked')) for r in rows),
                center_los_blocked_frames_within_sensor_coverage=sum(bool(r.get('center_los_blocked')) and
                    bool(r.get('center_in_range')) and bool(r.get('center_in_fov')) for r in rows),
                model_full_occlusion_frames=sum(is_full(r) for r in rows),
                model_partial_occlusion_frames_unclipped=sum(r['occlusion_class']=='partial_occlusion' for r in complete),
                model_clear_frames_unclipped=sum(r['blocked_samples']==0 for r in complete),
                indeterminate_full_contour_frames=len(rows)-len(complete),
                clipped_with_eligible_samples_frames=len(clipped),
                clipped_all_eligible_blocked_frames=sum(r['visible_samples']==0 for r in clipped),
                clipped_partial_occlusion_frames=sum(r['visible_samples']>0 and r['blocked_samples']>0 for r in clipped),
                clipped_clear_frames=sum(r['blocked_samples']==0 for r in clipped),
                no_eligible_samples_frames=sum(r.get('eligible_samples')==0 for r in rows),
                participants_absent_or_missing_frames=sum(r.get('eligible_samples') is None for r in rows),
                full_subinterval_count=len(intervals),
                longest_full_interval_id=longest['interval_id'] if longest else None,
                longest_full_sampled_frames=longest['sampled_frame_count'] if longest else 0,
                longest_full_sample_time_span_s=longest['sample_time_span_s'] if longest else None,
                longest_full_discrete_coverage_s=longest['discrete_coverage_duration_s'] if longest else None)
