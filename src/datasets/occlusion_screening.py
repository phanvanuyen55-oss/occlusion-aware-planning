"""Evidence-based screening of fixed SinD occlusion IDs (three-valued logic).

The visibility input is not re-segmented. Full same-recording tracks support
maneuvers and finite, explicitly bounded conflict geometry, not invented vision
history. None of the outputs is a causal yielding or physical collision label.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from datasets.sind_native_validation import vehicle_corners


@dataclass
class Track:
    namespace: str
    original_id: str
    frames: np.ndarray
    times: np.ndarray
    xy: np.ndarray
    velocity: np.ndarray
    yaw: np.ndarray
    length: np.ndarray
    width: np.ndarray
    classes: list[str]
    metadata: dict
    quality: list[str]

    def subset(self, lo, hi):
        mask = (self.times >= lo - 1e-8) & (self.times <= hi + 1e-8)
        return Track(self.namespace, self.original_id, self.frames[mask], self.times[mask],
                     self.xy[mask], self.velocity[mask], self.yaw[mask], self.length[mask],
                     self.width[mask], self.classes, self.metadata, self.quality)


def track_from_stream(stream, raw_id, metadata, pedestrian_size=0.6):
    indices = np.flatnonzero(stream.track_ids == raw_id)
    indices = indices[np.argsort(stream.frames[indices], kind='stable')]
    if not len(indices):
        raise ValueError(f'No same-recording track for {stream.namespace}:{raw_id}')
    n = len(indices)
    frames = stream.frames[indices]
    classes = sorted(set(str(v) for v in stream.agent_types[indices]))
    flags = []
    if metadata is None:
        flags.append('source_metadata_missing')
        metadata = {}
    else:
        if (int(metadata['initialFrame']) != int(frames[0]) or
                int(metadata['finalFrame']) != int(frames[-1]) or
                int(metadata['Frame_nums']) != n):
            flags.append('source_metadata_lifetime_count_conflict')
        if classes != [metadata.get('class')]:
            flags.append('source_metadata_class_conflict')
    if len(classes) != 1:
        flags.append('source_class_not_unique')
    if np.any(np.diff(frames) != 1):
        flags.append('source_track_has_gaps')
    return Track(stream.namespace, raw_id, frames, stream.time_s[indices], stream.xy[indices],
                 stream.velocity[indices], np.zeros(n) if stream.yaw is None else stream.yaw[indices],
                 np.full(n, pedestrian_size) if stream.length is None else stream.length[indices],
                 np.full(n, pedestrian_size) if stream.width is None else stream.width[indices],
                 classes, metadata, flags)


def resolve_vru(event, mapping_rows, track, vru_classes):
    entries = [r for r in mapping_rows if int(r['commonroad_id']) == event['target_commonroad_id']]
    reasons = []
    if len(entries) != 1:
        reasons.append('CommonRoad_ID_mapping_missing_or_duplicated')
    else:
        entry = entries[0]
        if (entry['original_id'] != event['target_original_id'] or
                entry['source_namespace'] != event['target_namespace'] or
                track.original_id != entry['original_id'] or track.namespace != entry['source_namespace']):
            reasons.append('original_ID_namespace_mapping_conflict')
        if track.classes != [entry.get('original_agent_type')]:
            reasons.append('mapping_and_raw_class_conflict')
    if len(track.classes) != 1 or track.classes[0].lower() in ('', 'unknown', 'nan'):
        reasons.append('raw_class_missing_or_ambiguous')
    if 'source_metadata_class_conflict' in track.quality:
        reasons.append('source_metadata_class_conflict')
    status = 'UNKNOWN' if reasons else ('YES' if track.classes[0] in vru_classes else 'NO')
    return dict(vru=status, vru_reason=';'.join(reasons) if reasons else 'unmerged_original_SinD_class',
                target_original_classes=track.classes,
                target_commonroad_class=entries[0].get('commonroad_type') if len(entries) == 1 else None,
                target_class_was_reduced_in_CommonRoad=bool(len(entries) == 1 and
                    entries[0].get('commonroad_type') == 'unknown' and track.classes != ['unknown']))


def heading_turn(track, cfg):
    """Net endpoint motion headings, unwrapped after low-speed rejection."""
    speed = np.linalg.norm(track.velocity, axis=1)
    moving = speed >= cfg['minimum_speed_mps']
    path_length = float(np.linalg.norm(np.diff(track.xy, axis=0), axis=1).sum())
    span = float(track.times[-1] - track.times[0]) if len(track.times) else 0.
    detail = dict(geometry_turn='UNKNOWN', moving_samples=int(moving.sum()),
                  path_length_m=path_length, source_observed_span_s=span,
                  net_motion_heading_change_deg=None, total_motion_heading_variation_deg=None)
    if (moving.sum() < cfg['minimum_moving_samples'] or span < cfg['minimum_duration_s']
            or path_length < cfg['minimum_path_length_m'] or 'source_track_has_gaps' in track.quality):
        detail['geometry_turn_reason'] = 'insufficient_full_track_motion_or_gaps'
        return detail
    headings = np.unwrap(np.arctan2(track.velocity[moving, 1], track.velocity[moving, 0]))
    k = cfg['endpoint_moving_samples']
    delta = float(np.rad2deg(np.median(headings[-k:]) - np.median(headings[:k])))
    variation = float(np.rad2deg(np.abs(np.diff(headings)).sum()))
    detail.update(net_motion_heading_change_deg=delta, total_motion_heading_variation_deg=variation)
    if variation > max(cfg['heading_variation_floor_deg'], abs(delta) + cfg['maximum_extra_heading_variation_deg']):
        result, reason = 'UNKNOWN', 'oscillatory_motion_heading_not_one_complete_turn'
    elif abs(delta) <= cfg['straight_max_abs_deg']:
        result, reason = 'STRAIGHT', 'stable_full_track_endpoint_motion_headings'
    elif cfg['turn_min_abs_deg'] <= abs(delta) <= cfg['turn_max_abs_deg']:
        result, reason = ('LEFT' if delta > 0 else 'RIGHT'), 'stable_full_track_endpoint_motion_headings'
    elif cfg['u_turn_min_abs_deg'] <= abs(delta) <= cfg['u_turn_max_abs_deg']:
        result, reason = 'U_TURN', 'stable_full_track_endpoint_motion_headings'
    else:
        result, reason = 'UNKNOWN', 'angle_in_predeclared_ambiguity_band'
    detail.update(geometry_turn=result, geometry_turn_reason=reason)
    return detail


def classify_turn(track, cfg):
    geometry = heading_turn(track, cfg)
    label = track.metadata.get('CrossType')
    annotated = cfg['label_map'].get(label, 'UNKNOWN')
    flags = list(track.quality)
    if any(v.startswith('source_metadata_') for v in flags):
        maneuver, reason = 'UNKNOWN', 'source_metadata_not_validated'
    elif annotated != 'UNKNOWN':
        if geometry['geometry_turn'] not in ('UNKNOWN', annotated):
            maneuver, reason = 'UNKNOWN', 'source_label_and_supported_motion_heading_disagree'
            flags.append('maneuver_evidence_conflict')
        else:
            maneuver, reason = annotated, 'original_CrossType_label_on_validated_complete_source_track'
    else:
        maneuver, reason = geometry['geometry_turn'], geometry['geometry_turn_reason']
    return dict(maneuver=maneuver, left_turn=('UNKNOWN' if maneuver == 'UNKNOWN' else
                'YES' if maneuver == 'LEFT' else 'NO'), maneuver_reason=reason,
                original_cross_type=label, original_signal_violation_label=track.metadata.get('Signal_Violation_Behavior'),
                maneuver_source_first_frame=int(track.frames[0]), maneuver_source_last_frame=int(track.frames[-1]),
                maneuver_first_time_s=float(track.times[0]), maneuver_last_time_s=float(track.times[-1]),
                maneuver_sample_count=len(track.frames), maneuver_quality_flags=flags,
                protection_state='UNKNOWN', unprotected_left_turn='UNKNOWN',
                protection_reason='no_time_aligned_protected_turn_signal_or_permission_evidence', **geometry)


def rectangles(track):
    return [Polygon(vehicle_corners(p, float(l), float(w), float(a)))
            for p, l, w, a in zip(track.xy, track.length, track.width, track.yaw)]


def sweep_segments(track, substeps):
    """Finite approximate sweep pieces, with original time and no gap bridging.

    Convex hulls connect adjacent sampled rectangles. This is not an exact
    continuous rotational sweep, and no rigorous conservative bound is claimed.
    """
    measured = rectangles(track)
    segments = []
    for i in range(len(track.frames) - 1):
        if track.frames[i+1] != track.frames[i] + 1:
            continue
        delta_yaw = math.atan2(math.sin(track.yaw[i+1] - track.yaw[i]),
                               math.cos(track.yaw[i+1] - track.yaw[i]))
        previous = measured[i]
        for j in range(1, substeps + 1):
            alpha = j / substeps
            center = (1-alpha) * track.xy[i] + alpha * track.xy[i+1]
            length = (1-alpha) * track.length[i] + alpha * track.length[i+1]
            width = (1-alpha) * track.width[i] + alpha * track.width[i+1]
            following = Polygon(vehicle_corners(center, float(length), float(width), float(track.yaw[i] + alpha * delta_yaw)))
            shape = unary_union([previous, following]).convex_hull
            t0 = float(track.times[i] + (j-1)/substeps * (track.times[i+1]-track.times[i]))
            t1 = float(track.times[i] + alpha * (track.times[i+1]-track.times[i]))
            segments.append((t0, t1, shape))
            previous = following
    return measured, segments, unary_union(measured + [s[2] for s in segments])


def merge_intervals(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1] + 1e-8:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([float(start), float(end)])
    return result


def region_gap(a, b):
    if not a or not b:
        return None
    visits = []
    for aa in a:
        for bb in b:
            overlap = max(0., min(aa[1], bb[1]) - max(aa[0], bb[0]))
            gap = max(aa[0] - bb[1], bb[0] - aa[1], 0.)
            order = 'OVERLAPPING_REGION_OCCUPANCY' if overlap > 0 else ('OBSERVER_THEN_TARGET' if aa[1] <= bb[0] else 'TARGET_THEN_OBSERVER')
            visits.append(dict(gap_s=float(gap), region_time_overlap_s=float(overlap),
                               observer_visit=aa, target_visit=bb, occupancy_order=order))
    return min(visits, key=lambda v: (v['gap_s'], v['observer_visit'][0], v['target_visit'][0]))


def _polygons(shape):
    if shape.geom_type == 'Polygon':
        return [shape]
    return [p for child in getattr(shape, 'geoms', []) for p in _polygons(child)]


def _support(track, cfg):
    if len(track.frames) < cfg['minimum_samples_per_actor']:
        return 'too_few_observed_samples'
    if track.times[-1] - track.times[0] < cfg['minimum_observed_span_s']:
        return 'observed_track_too_short'
    fraction = 1 - len(track.frames) / (int(track.frames[-1] - track.frames[0]) + 1)
    return 'too_many_missing_samples' if fraction > cfg['maximum_missing_fraction'] else None


def _heading_at(track, time, min_speed=0.5):
    indices = np.argsort(np.abs(track.times-time), kind='stable')
    for i in indices:
        if np.linalg.norm(track.velocity[i]) >= min_speed:
            return math.atan2(track.velocity[i, 1], track.velocity[i, 0])
    return None


def conflict_for_event(observer, target, event, cfg, *, complete_source=False, sweep_cache=None):
    lo = event['start_global_time_s'] - cfg['event_context_padding_s']
    hi = event['end_global_time_s'] + cfg['event_context_padding_s']
    if complete_source:
        a, b = observer, target
        lo, hi = float(min(a.times[0],b.times[0])), float(max(a.times[-1],b.times[-1]))
    else:
        a, b = observer.subset(lo, hi), target.subset(lo, hi)
    result = dict(spatial_conflict='UNKNOWN', temporal_close='UNKNOWN', spatial_reason='', temporal_reason='',
                  conflict_evidence_scope='complete_same_recording_observations' if complete_source else 'event_plus_minus_fixed_padding',
                  spatial_relation='UNKNOWN', context_requested_start_s=lo, context_requested_end_s=hi,
                  observer_context_samples=len(a.frames), target_context_samples=len(b.frames),
                  observer_context_time_range_s=[float(a.times[0]), float(a.times[-1])] if len(a.times) else [],
                  target_context_time_range_s=[float(b.times[0]), float(b.times[-1])] if len(b.times) else [],
                  observer_context_source_frames=[int(a.frames[0]), int(a.frames[-1])] if len(a.frames) else [],
                  target_context_source_frames=[int(b.frames[0]), int(b.frames[-1])] if len(b.frames) else [],
                  observer_context_source_start_clipped=bool(len(a.times) and a.frames[0] == observer.frames[0] and a.times[0] > lo+1e-8),
                  target_context_source_start_clipped=bool(len(b.times) and b.frames[0] == target.frames[0] and b.times[0] > lo+1e-8),
                  observer_context_source_end_clipped=bool(len(a.times) and a.frames[-1] == observer.frames[-1] and a.times[-1] < hi-1e-8),
                  target_context_source_end_clipped=bool(len(b.times) and b.frames[-1] == target.frames[-1] and b.times[-1] < hi-1e-8),
                  conflict_region_count=0, conflict_regions=[], selected_region_id=None,
                  region_gap_s=None, region_time_overlap_s=None, occupancy_order=None,
                  time_close_threshold_s=cfg['time_close_gap_threshold_s'],
                  minimum_simultaneous_obb_distance_m=None, positive_sampled_obb_overlap_frames=0,
                  maximum_sampled_obb_overlap_area_m2=0., center_paths_intersect=None,
                  region_heading_angle_deg=None, temporal_resolution_s=None)
    issues = [f'{role}:{v}' for role, t in [('observer', a), ('target', b)] if (v := _support(t, cfg))]
    if issues:
        result.update(spatial_reason=';'.join(issues), temporal_reason='insufficient_finite_trajectory_support')
        return result, None
    def cached_sweep(t):
        key=(t.namespace,t.original_id,int(t.frames[0]),int(t.frames[-1]))
        if sweep_cache is None:
            return sweep_segments(t,cfg['sweep_substeps_per_source_interval'])
        if key not in sweep_cache:
            sweep_cache[key]=sweep_segments(t,cfg['sweep_substeps_per_source_interval'])
        return sweep_cache[key]
    polys_a, seg_a, sweep_a = cached_sweep(a)
    polys_b, seg_b, sweep_b = cached_sweep(b)
    result['temporal_resolution_s'] = float(max(y-x for x, y, _ in seg_a+seg_b))
    index_b = {int(f): i for i, f in enumerate(b.frames)}
    distances, overlaps = [], []
    for i, frame in enumerate(a.frames):
        if (j := index_b.get(int(frame))) is not None:
            distances.append(polys_a[i].distance(polys_b[j]))
            overlaps.append(polys_a[i].intersection(polys_b[j]).area)
    result.update(minimum_simultaneous_obb_distance_m=float(min(distances)) if distances else None,
                  positive_sampled_obb_overlap_frames=sum(v > cfg['positive_intersection_area_m2'] for v in overlaps),
                  maximum_sampled_obb_overlap_area_m2=float(max(overlaps)) if overlaps else 0.)
    # A missing frame breaks both centerline and sweep continuity.
    def finite_lines(t):
        return unary_union([LineString([p, q]) for i, (p, q) in enumerate(zip(t.xy, t.xy[1:]))
                            if t.frames[i+1] == t.frames[i]+1])
    line_a, line_b = finite_lines(a), finite_lines(b)
    result['center_paths_intersect'] = bool(line_a.intersects(line_b))
    regions = sorted([p for p in _polygons(sweep_a.intersection(sweep_b)) if p.area >= cfg['minimum_region_area_m2']],
                     key=lambda p: (*p.bounds, p.area))
    result['conflict_region_count'] = len(regions)
    if not regions:
        result.update(spatial_conflict='NO', temporal_close='NO', spatial_relation='DISJOINT_OBSERVED_SWEEPS',
                      spatial_reason='no_positive_area_intersection_of_finite_supported_OBB_sweeps',
                      temporal_reason='no_shared_spatial_region_in_observed_context')
        return result, dict(observer=a, target=b, regions=[], sweeps=(sweep_a, sweep_b))
    area_tol = cfg['positive_intersection_area_m2']
    zone_details = []
    for i, region in enumerate(regions, 1):
        visits_a = merge_intervals([(x, y) for x, y, p in seg_a if p.intersection(region).area > area_tol])
        visits_b = merge_intervals([(x, y) for x, y, p in seg_b if p.intersection(region).area > area_tol])
        gap = region_gap(visits_a, visits_b)
        zone_details.append(dict(region_id=f'R{i:03d}', area_m2=float(region.area),
                                 bounds_m=list(region.bounds), observer_occupancy_intervals_s=visits_a,
                                 target_occupancy_intervals_s=visits_b, **(gap or {})))
    result.update(spatial_conflict='YES', spatial_reason='positive_area_intersection_of_finite_supported_OBB_sweeps',
                  conflict_regions=zone_details)
    valid = [z for z in zone_details if 'gap_s' in z]
    if not valid:
        result['temporal_reason'] = 'region_present_but_time_occupancy_not_supported_above_area_tolerance'
        return result, dict(observer=a, target=b, regions=regions, sweeps=(sweep_a, sweep_b))
    selected = min(valid, key=lambda z: (z['gap_s'], z['region_id']))
    result.update(selected_region_id=selected['region_id'], region_gap_s=selected['gap_s'],
                  region_time_overlap_s=selected['region_time_overlap_s'], occupancy_order=selected['occupancy_order'],
                  temporal_close='YES' if selected['gap_s'] <= cfg['time_close_gap_threshold_s']+1e-9 else 'NO',
                  temporal_reason='minimum_observed_same_region_interval_gap_compared_to_fixed_threshold')
    ta = sum(selected['observer_visit'])/2
    tb = sum(selected['target_visit'])/2
    ha, hb = _heading_at(a, ta, cfg['minimum_motion_heading_speed_mps']), _heading_at(b, tb, cfg['minimum_motion_heading_speed_mps'])
    if ha is not None and hb is not None:
        angle = abs(math.degrees(math.atan2(math.sin(ha-hb), math.cos(ha-hb))))
        result['region_heading_angle_deg'] = angle
        if cfg['crossing_min_heading_angle_deg'] <= angle <= cfg['crossing_max_heading_angle_deg']:
            relation = 'CROSSING'
        elif angle > cfg['crossing_max_heading_angle_deg']:
            relation = 'OPPOSING'
        else:
            entry_a = _heading_at(a, a.times[0], cfg['minimum_motion_heading_speed_mps'])
            entry_b = _heading_at(b, b.times[0], cfg['minimum_motion_heading_speed_mps'])
            approach = abs(math.degrees(math.atan2(math.sin(entry_a-entry_b), math.cos(entry_a-entry_b))))
            relation = 'MERGING' if approach >= cfg['crossing_min_heading_angle_deg'] else 'FOLLOWING'
        result['spatial_relation'] = relation
    else:
        result['spatial_relation'] = 'OTHER_STATIONARY_OR_UNSTABLE_MOTION'
    return result, dict(observer=a, target=b, regions=regions, sweeps=(sweep_a, sweep_b))


def visibility_state(row, missing_reason='STATE_MISSING'):
    if row is None:
        return missing_reason
    if row['eligible_samples'] == 0:
        return {'out_of_range':'OUT_OF_RANGE', 'out_of_fov':'OUT_OF_FOV',
                'outside_joint_range_fov':'OUTSIDE_JOINT_RANGE_FOV'}.get(row['occlusion_class'], 'OUTSIDE_COVERAGE')
    if row['visible_samples'] == 0:
        return 'FULL_HIDDEN' if row['complete_contour_in_coverage'] else 'BLOCKED_PARTIAL_COVERAGE'
    return 'PARTIAL_VISIBLE' if row['blocked_samples'] else 'GEOMETRICALLY_VISIBLE'


def emergence_for_event(event, observations, *, frame_count, times, source_first_frame,
                        observer_lifetime, target_lifetime, missing_reasons, cfg):
    """Only adjacent fully covered hidden->visible samples establish release."""
    start, end = event['start_time_step'], event['end_time_step']
    states = [visibility_state(observations.get(s), missing_reasons.get(s, 'STATE_MISSING')) for s in range(frame_count)]
    is_visible = lambda s: 0 <= s < frame_count and states[s] in ('PARTIAL_VISIBLE', 'GEOMETRICALLY_VISIBLE')
    covered = lambda s: observations.get(s) is not None and observations[s]['complete_contour_in_coverage']
    transitions, full_runs = [], []
    for step in range(start, end+1):
        if states[step] == 'FULL_HIDDEN':
            if full_runs and full_runs[-1][-1] == step-1:
                full_runs[-1].append(step)
            else:
                full_runs.append([step])
    detailed_runs = []
    for run in full_runs:
        a, b = run[0], run[-1]
        before_visible = is_visible(a-1) and covered(a-1)
        after_visible = is_visible(b+1) and covered(b+1)
        detailed_runs.append(dict(first_step=a, last_step=b, first_time_s=times[a], last_time_s=times[b],
                                  sampled_hidden_span_s=times[b]-times[a], complete_both_boundaries=bool(before_visible and after_visible),
                                  before_state=states[a-1] if a > 0 else 'WINDOW_START',
                                  after_state=states[b+1] if b+1 < frame_count else 'WINDOW_END'))
    for step in range(max(start, 1), min(end+1, frame_count-1)+1):
        if states[step-1] != 'FULL_HIDDEN' or not is_visible(step) or not covered(step):
            continue
        # The hidden frame must belong to this original event.
        if not start <= step-1 <= end:
            continue
        earlier_visible = [s for s in range(step) if is_visible(s)]
        joint_start = max(observer_lifetime[0], target_lifetime[0]) - source_first_frame
        if earlier_visible:
            history = 'REAPPEARANCE_AFTER_PREVIOUS_VISIBILITY'
        elif joint_start < 0:
            history = 'FIRST_VISIBLE_IN_WINDOW_PRIOR_HISTORY_UNKNOWN'
        elif any(states[s] != 'FULL_HIDDEN' for s in range(joint_start, step)):
            history = 'FIRST_OBSERVED_VISIBLE_COVERAGE_OR_STATE_HISTORY_INCOMPLETE'
        else:
            history = 'FIRST_OBSERVED_VISIBLE_COMPLETE_JOINT_SOURCE_HISTORY'
        hidden_start = step-1
        while hidden_start > 0 and states[hidden_start-1] == 'FULL_HIDDEN':
            hidden_start -= 1
        confirm = step + cfg['visible_confirmation_frames'] - 1
        confirmed = (confirm < frame_count and all(is_visible(s) and covered(s) for s in range(step, confirm+1)))
        transitions.append(dict(raw_visible_step=step, raw_visible_source_frame=source_first_frame+step,
                                raw_visible_time_s=times[step], preceding_hidden_step=step-1,
                                confirmed_visible_step=confirm if confirmed else None,
                                online_confirmation_time_s=times[confirm] if confirmed else None,
                                observed_hidden_precontext_s=times[step-1]-times[hidden_start],
                                previous_visible_step=earlier_visible[-1] if earlier_visible else None,
                                visibility_history=history,
                                confirmation_failure_reason=None if confirmed else
                                ('window_end_before_confirmation' if confirm >= frame_count else 'visibility_coverage_or_state_not_continuous')))
    first = transitions[0] if transitions else None
    confirmed = next((t for t in transitions if t['confirmed_visible_step'] is not None), None)
    hidden_count = sum(states[s] == 'FULL_HIDDEN' for s in range(start,end+1))
    partial_at_start = is_visible(start)
    if first:
        local, local_reason = 'YES', 'adjacent_fully_covered_full_hidden_to_visible_samples_observed'
    elif not hidden_count:
        local, local_reason = 'NO', 'no_fully_hidden_sample_in_event_partial_or_partial_coverage_is_not_hidden'
    else:
        local, local_reason = 'UNKNOWN', 'no_release_observed_before_window_coverage_or_source_track_boundary'
    if not first:
        warning, warning_reason = ('UNKNOWN' if local == 'UNKNOWN' else 'NO'), local_reason
    elif first['visibility_history'] == 'REAPPEARANCE_AFTER_PREVIOUS_VISIBILITY':
        warning, warning_reason = 'NO', 'target_previously_visible_not_first_emergence'
    elif first['visibility_history'] != 'FIRST_OBSERVED_VISIBLE_COMPLETE_JOINT_SOURCE_HISTORY':
        warning, warning_reason = 'UNKNOWN', 'pre_window_or_coverage_history_insufficient_to_establish_first_emergence'
    elif not confirmed or confirmed['raw_visible_step'] != first['raw_visible_step']:
        warning, warning_reason = 'UNKNOWN', 'first_raw_visibility_not_continuously_confirmed'
    elif first['observed_hidden_precontext_s'] < cfg['minimum_observed_hidden_precontext_s']:
        warning, warning_reason = 'NO', 'observed_hidden_precontext_below_fixed_minimum'
    else:
        warning, warning_reason = 'YES', 'first_observed_source_history_release_with_hidden_context_and_causal_confirmation_no_algorithm_result'
    complete_runs = sum(r['complete_both_boundaries'] for r in detailed_runs)
    duration = 'YES' if complete_runs else ('UNKNOWN' if full_runs else 'NO')
    return dict(event_definition='any_blocked_eligible_contour_sample_full_and_partial_combined',
                event_starts_with_visible_samples=partial_at_start,
                screened_full_hidden_frames=hidden_count,
                screened_visible_frames_inside_event=sum(is_visible(s) for s in range(start,end+1)),
                full_hidden_runs=detailed_runs, complete_full_hidden_run_count=complete_runs,
                raw_emergence_count=len(transitions), emergence_transitions=transitions,
                first_raw_visible_time_s=first['raw_visible_time_s'] if first else None,
                first_raw_visible_source_frame=first['raw_visible_source_frame'] if first else None,
                first_confirmed_transition_raw_time_s=confirmed['raw_visible_time_s'] if confirmed else None,
                first_online_confirmation_time_s=confirmed['online_confirmation_time_s'] if confirmed else None,
                first_visibility_history=first['visibility_history'] if first else 'NO_OBSERVED_HIDDEN_TO_VISIBLE_TRANSITION',
                confirmed_hidden_precontext_s=confirmed['observed_hidden_precontext_s'] if confirmed else None,
                geometry_display='YES', geometry_display_reason='original_positive_blocked_sample_evidence_retained',
                complete_duration=duration,
                complete_duration_reason='at_least_one_full_hidden_run_bounded_by_observed_visibility' if complete_runs else
                    'only_censored_full_hidden_runs' if full_runs else 'no_full_hidden_interval',
                original_mixed_event_duration_complete='NO' if event['left_censored'] or event['right_censored'] else 'YES',
                local_emergence=local, local_emergence_reason=local_reason,
                first_emergence_warning_data=warning, first_emergence_warning_reason=warning_reason,
                event_left_boundary_state=states[start-1] if start > 0 else 'WINDOW_START',
                event_right_boundary_state=states[end+1] if end+1 < frame_count else 'WINDOW_END')


def classify_eligibility(row, minimum_hidden_context_s):
    core = ['left_turn', 'vru', 'spatial_conflict', 'temporal_close', 'conflict_in_event_context']
    failed = [name for name in core if row[name] == 'NO']
    unknown = [name for name in core if row[name] == 'UNKNOWN']
    if failed:
        result, category, reason = 'NO', '已确认不满足条件', 'confirmed_core_rejection:'+','.join(failed)
    elif unknown:
        result, category, reason = 'UNKNOWN', '证据不足', 'core_evidence_unknown:'+','.join(unknown)
    elif row['local_emergence'] == 'NO':
        result, category, reason = 'NO', '已确认不满足条件', 'no_full_hidden_to_visible_process'
    elif row['local_emergence'] == 'UNKNOWN' or row['first_online_confirmation_time_s'] is None:
        result, category, reason = 'UNKNOWN', '辅助或截断案例', 'emergence_or_causal_confirmation_not_observed'
    elif row['confirmed_hidden_precontext_s'] < minimum_hidden_context_s:
        result, category, reason = 'NO', '辅助或截断案例', 'confirmed_release_but_hidden_precontext_below_fixed_minimum'
    else:
        result, category, reason = 'YES', '主实验候选', 'all_core_conditions_and_confirmed_local_emergence_with_sufficient_observed_context'
    return dict(left_turn_closed_loop_candidate=result, candidate_category=category, candidate_reason=reason)


def conflict_event_association(result, event, cfg):
    """Do not attach a distant crossing elsewhere in a long record to occlusion."""
    if result['spatial_conflict']=='UNKNOWN' or result['temporal_close']=='UNKNOWN':
        return dict(conflict_in_event_context='UNKNOWN',conflict_event_context_reason='insufficient_full_source_conflict_evidence')
    lo=event['start_global_time_s']-cfg['event_context_padding_s']
    hi=event['end_global_time_s']+cfg['event_context_padding_s']
    associated=[]
    for region in result['conflict_regions']:
        for a in region['observer_occupancy_intervals_s']:
            for b in region['target_occupancy_intervals_s']:
                gap=max(a[0]-b[1],b[0]-a[1],0.)
                if (gap<=cfg['time_close_gap_threshold_s']+1e-9 and
                    a[1]>=lo and a[0]<=hi and b[1]>=lo and b[0]<=hi):
                    associated.append(dict(region_id=region['region_id'],observer_visit=a,target_visit=b,gap_s=gap))
    return dict(conflict_in_event_context='YES' if associated else 'NO',
                conflict_event_context_reason='same_region_close_visits_both_intersect_fixed_event_context' if associated else
                    'no_same_region_time_close_visit_pair_in_fixed_event_context',
                event_associated_region_visits=associated)


def group_processes(rows, maximum_gap_s):
    """Stable within-pair episode proxy; never claim cross-pair ground truth."""
    grouped = {}
    for row in rows:
        key = (row['recording'], row['observer_namespace'], row['observer_original_id'],
               row['target_namespace'], row['target_original_id'])
        grouped.setdefault(key, []).append(row)
    groups = []
    for key in sorted(grouped):
        for row in sorted(grouped[key], key=lambda r:(r['start_global_time_s'], r['event_id'])):
            if (groups and groups[-1]['pair'] == key and
                    row['start_global_time_s'] - groups[-1]['last_time_s'] <= maximum_gap_s + 1e-9):
                groups[-1]['event_ids'].append(row['event_id'])
                groups[-1]['last_time_s'] = max(groups[-1]['last_time_s'], row['end_global_time_s'])
            else:
                groups.append(dict(pair=key, event_ids=[row['event_id']], first_time_s=row['start_global_time_s'],
                                   last_time_s=row['end_global_time_s']))
    for i, group in enumerate(groups, 1):
        group['process_proxy_id'] = f'PROC{i:04d}'
    by_event = {e:g['process_proxy_id'] for g in groups for e in g['event_ids']}
    for row in rows:
        row['process_proxy_id'] = by_event[row['event_id']]
    return groups
