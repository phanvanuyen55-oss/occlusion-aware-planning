"""Sampled occlusion episodes with explicit entry/exit/coverage censoring."""

from __future__ import annotations

from collections import defaultdict


def merge_events(rows: list[dict], *, frame_count: int, dt: float, source_first_frame: int,
                 mapping: dict[int, dict], presence: dict[int, set[int]], lifetimes: dict[tuple[str, str], tuple[int, int]]) -> list[dict]:
    series = defaultdict(dict)
    for row in rows:
        key = row['observer_commonroad_id'], row['target_commonroad_id']
        if row['cr_time_step'] in series[key]:
            raise ValueError('Duplicate pair/time observation.')
        series[key][row['cr_time_step']] = row

    def missing_reasons(oid, step, role):
        if oid in presence.get(step, set()):
            return []
        entry = mapping[oid]
        source_frame = source_first_frame + step
        lifetime = lifetimes.get((entry['source_namespace'], entry['original_id']))
        if lifetime is not None:
            if source_frame < lifetime[0]:
                return [f'{role}_trajectory_not_entered']
            if source_frame > lifetime[1]:
                return [f'{role}_trajectory_ended']
            return [f'{role}_missing_sample_inside_source_lifetime']
        return [f'{role}_observed_segment_absent_source_lifetime_unknown']

    episodes = []
    for (observer, target), observations in series.items():
        occluded_steps = sorted(step for step, row in observations.items() if row['raw_occluded'])
        runs = []
        for step in occluded_steps:
            if runs and step == runs[-1][-1] + 1:
                runs[-1].append(step)
            else:
                runs.append([step])
        for run in runs:
            start, end = run[0], run[-1]
            before, after = observations.get(start - 1), observations.get(end + 1)
            left_reasons = []
            if start == 0:
                left_reasons.append('window_start')
            elif before is None:
                left_reasons += missing_reasons(observer, start - 1, 'observer') + missing_reasons(target, start - 1, 'target')
                if not left_reasons:
                    left_reasons.append('missing_previous_relation')
            elif not before['eligible_samples']:
                left_reasons.append('previous_outside_range_or_fov')
            right_reasons = []
            if end == frame_count - 1:
                right_reasons.append('window_end')
            elif after is None:
                right_reasons += missing_reasons(observer, end + 1, 'observer') + missing_reasons(target, end + 1, 'target')
                if not right_reasons:
                    right_reasons.append('missing_next_relation')
            elif not after['eligible_samples']:
                right_reasons.append(after['occlusion_class'])
            rows_run = [observations[step] for step in run]
            all_blockers = sorted({oid for row in rows_run for oid in row['occluder_commonroad_ids']})
            changes = []
            last_set = None
            hit_totals = defaultdict(lambda: dict(blocked_sample_hits=0, first_hit_samples=0, uniquely_blocked_samples=0))
            for row in rows_run:
                blocker_set = tuple(row['occluder_commonroad_ids'])
                if blocker_set != last_set:
                    changes.append(dict(cr_time_step=row['cr_time_step'], source_frame_id=row['source_frame_id'],
                                        global_time_s=row['global_time_s'], commonroad_ids=list(blocker_set),
                                        original_ids=[mapping[oid]['original_id'] for oid in blocker_set]))
                    last_set = blocker_set
                for oid, counts in row.get('contributions', {}).items():
                    for name, count in counts.items():
                        hit_totals[oid][name] += count
            first_visible = first_clear = None
            # A source gap, trajectory departure, window edge or loss of coverage
            # censors the episode. Never call a later re-entry an observed reveal.
            if not right_reasons:
                for step in range(end + 1, frame_count):
                    future = observations.get(step)
                    if future is None or not future['eligible_samples']:
                        break
                    if first_visible is None and future['visible_samples'] > 0:
                        first_visible = future
                    if not future['blocked_samples'] and future.get('complete_contour_in_coverage', False):
                        first_clear = future
                        break
            first_partial_visible = next((row for row in rows_run if row['visible_samples'] > 0), None)
            target_lifetime = lifetimes.get((mapping[target]['source_namespace'], mapping[target]['original_id']))
            observer_lifetime = lifetimes.get((mapping[observer]['source_namespace'], mapping[observer]['original_id']))
            target_end = bool(target_lifetime and target_lifetime[1] == rows_run[-1]['source_frame_id'])
            observer_end = bool(observer_lifetime and observer_lifetime[1] == rows_run[-1]['source_frame_id'])
            episodes.append(dict(recording=rows_run[0]['recording'], observer_commonroad_id=observer,
                                 observer_original_id=mapping[observer]['original_id'],
                                 observer_namespace=mapping[observer]['source_namespace'],
                                 target_commonroad_id=target, target_original_id=mapping[target]['original_id'],
                                 target_namespace=mapping[target]['source_namespace'],
                                 target_class=mapping[target]['original_agent_type'],
                                 start_time_step=start, end_time_step=end,
                                 start_source_frame=rows_run[0]['source_frame_id'], end_source_frame=rows_run[-1]['source_frame_id'],
                                 start_global_time_s=rows_run[0]['global_time_s'], end_global_time_s=rows_run[-1]['global_time_s'],
                                 observed_frame_count=len(run),
                                 sampled_duration_s=rows_run[-1]['global_time_s'] - rows_run[0]['global_time_s'],
                                 sample_bin_duration_s=len(run) * dt,
                                 first_last_sample_span_s=rows_run[-1]['global_time_s'] - rows_run[0]['global_time_s'],
                                 mean_blocked_sample_fraction=sum(r['blocked_sample_fraction'] for r in rows_run) / len(run),
                                 full_occlusion_frames=sum(r['occlusion_class'] == 'full_occlusion' for r in rows_run),
                                 partial_occlusion_frames=sum(r['occlusion_class'] == 'partial_occlusion' for r in rows_run),
                                 partial_coverage_frames=sum(not r['complete_contour_in_coverage'] for r in rows_run),
                                 occluder_commonroad_ids=all_blockers,
                                 occluder_original_ids=[mapping[oid]['original_id'] for oid in all_blockers],
                                 occluder_set_changes=changes,
                                 per_occluder_contributions=[dict(commonroad_id=oid, original_id=mapping[oid]['original_id'],
                                                                  source_namespace=mapping[oid]['source_namespace'], **hit_totals[oid]) for oid in sorted(hit_totals)],
                                 left_censored=bool(left_reasons), left_censor_reasons=left_reasons,
                                 right_censored=bool(right_reasons), right_censor_reasons=right_reasons,
                                 target_source_trajectory_ends_at_event_end=target_end,
                                 observer_source_trajectory_ends_at_event_end=observer_end,
                                 event_end_reason=';'.join(right_reasons) if right_reasons else 'next_observed_in_coverage_frame_not_occluded',
                                 first_visible_within_event_time_s=first_partial_visible['global_time_s'] if first_partial_visible else None,
                                 first_post_event_visible_time_s=first_visible['global_time_s'] if first_visible else None,
                                 first_post_event_visible_source_frame=first_visible['source_frame_id'] if first_visible else None,
                                 first_post_event_all_samples_clear_time_s=first_clear['global_time_s'] if first_clear else None,
                                 reappearance_observed=first_visible is not None,
                                 duration_is_censored_lower_bound=bool(left_reasons or right_reasons)))
    episodes.sort(key=lambda e: (e['start_time_step'], e['observer_commonroad_id'], e['target_commonroad_id']))
    for index, event in enumerate(episodes, 1):
        event['event_id'] = f'OCC{index:04d}'
    return episodes
