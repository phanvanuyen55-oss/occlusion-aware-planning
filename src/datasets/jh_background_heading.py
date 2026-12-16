"""Opt-in, actor-scoped correction of low-speed JH heading proxies.

Only derived background headings change. Source positions, velocity vectors,
timestamps, raw Angle and all controlled-ego states remain untouched. This is
an environment geometry policy, not a planner or a body-yaw measurement.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math

import numpy as np


VERSION = 'BACKGROUND_LOW_SPEED_HEADING_HOLD_V1'
SCHEMA = dict(enabled=bool, version=str, actor_ids=[str])


def resolve_heading(config, case, orientation):
    if config is None:
        return None
    if config['version'] != VERSION:
        raise ValueError('Unsupported background heading correction version')
    ids = config['actor_ids']
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Background heading actor_ids must be nonempty and unique')
    if case['case']['adapter'] != 'jh_package_v1':
        raise ValueError('Background heading correction supports JH proxies only')
    if case['roles']['ego_id'] in ids:
        raise ValueError('Background heading correction cannot alter controlled ego')
    if set(ids) & set(case['background']['excluded_ids']):
        raise ValueError('Background heading correction cannot target excluded actors')
    if case['geometry']['policy']['orientation_mode'] != 'legacy':
        raise ValueError('Background heading correction requires legacy base headings')
    speed = float(orientation['minimum_velocity_speed'])
    gap = float(orientation['maximum_position_difference_gap_s'])
    if not all(math.isfinite(x) and x > 0 for x in (speed, gap)):
        raise ValueError('Background heading thresholds must be finite and positive')
    if not config['enabled']:
        return None
    return dict(version=VERSION, actor_ids=list(ids), minimum_reliable_speed_mps=speed,
                maximum_history_gap_s=gap, threshold_source='UNCHANGED_RESOLVED_LEGACY_ORIENTATION',
                low_speed_rule='HOLD_LAST_PAST_RELIABLE_VELOCITY_COURSE',
                initial_fallback='CURRENT_RAW_ANGLE_THEN_HOLD_UNTIL_RELIABLE',
                gap_rule='RESET_HELD_HEADING_ON_SOURCE_GAP', future_samples_used=False)


def correct_rows(rows, policy):
    """Return copies in source order using current/past samples only.

    At >= the existing reliable-speed threshold, preserve the legacy heading
    exactly. Below it, never derive direction from adjacent tiny displacements.
    With no reliable history, seed once from current raw Angle and label it as
    low confidence. A source gap resets that history; no future sample seeds it.
    """
    result, diagnostics = [], []
    held = held_time = previous_time = None
    reliable = False
    actor_id = None
    for original in rows:
        row = dict(original)
        if actor_id is None:
            actor_id = row['original_id']
        if row['original_id'] != actor_id:
            raise ValueError('Heading correction requires one source actor at a time')
        time = float(row['original_time_s'])
        vx, vy = float(row['vx']), float(row['vy'])
        before = float(row['yaw_proxy_rad'])
        if not all(math.isfinite(x) for x in (time, vx, vy, before)):
            raise ValueError('Invalid source heading/velocity; no invented replacement')
        if previous_time is not None:
            if time <= previous_time:
                raise ValueError('Heading source timestamps must increase strictly')
            if time - previous_time > policy['maximum_history_gap_s'] + 1e-9:
                held = held_time = None
                reliable = False
        speed = math.hypot(vx, vy)
        if speed >= policy['minimum_reliable_speed_mps']:
            # from_group's legacy branch already produced this velocity course.
            course = math.atan2(vy, vx)
            if abs(math.atan2(math.sin(before - course), math.cos(before - course))) > 1e-8:
                raise ValueError('Reliable-speed source heading differs from legacy velocity course')
            held, held_time, reliable = before, time, True
        elif held is None:
            angle = float(row['Angle'])
            if not math.isfinite(angle):
                raise ValueError('No causal initial heading: raw Angle is unavailable')
            held, held_time = math.atan2(math.sin(angle), math.cos(angle)), time
            row['yaw_proxy_rad'] = held
            row['orientation_source'] = 'low_speed_initial_Angle_fallback_proxy'
        else:
            row['yaw_proxy_rad'] = held
            row['orientation_source'] = ('low_speed_held_past_velocity_course_proxy' if reliable
                                         else 'low_speed_held_initial_Angle_proxy')
        after = float(row['yaw_proxy_rad'])
        delta = math.atan2(math.sin(after - before), math.cos(after - before))
        assert held_time <= time
        diagnostics.append(dict(original_id=actor_id, original_time_s=time, speed_mps=speed,
                                yaw_before_rad=before, yaw_after_rad=after,
                                angular_change_rad=delta, low_speed=speed < policy['minimum_reliable_speed_mps'],
                                heading_changed=abs(delta) > 1e-12,
                                source_before=original['orientation_source'], source_after=row['orientation_source'],
                                held_from_source_time_s=held_time, held_source_is_reliable=reliable))
        result.append(row)
        previous_time = time
    return result, diagnostics


def apply_heading(scene, policy):
    """Update the shared frame/sample/track geometry before any environment exists."""
    if policy is None:
        return None
    if hasattr(scene, 'continuation_last_states') or hasattr(scene, 'background_heading_manifest'):
        raise ValueError('Apply background heading correction once, before extending the scene clock')
    missing = set(policy['actor_ids']) - set(scene.tracks)
    if missing:
        raise ValueError('Background heading actors absent from source scene: ' + str(sorted(missing)))
    if scene.group['observer'] in policy['actor_ids']:
        raise ValueError('Background heading correction cannot alter source observer')
    prepared, diagnostics = {}, []
    for oid in policy['actor_ids']:
        rows = sorted((r for r in scene.samples if r['original_id'] == oid), key=lambda r: r['original_time_s'])
        corrected, details = correct_rows(rows, policy)
        track = scene.tracks[oid]
        if not np.array_equal(track.times, np.array([r['original_time_s'] for r in rows])):
            raise ValueError('Background frame/track clocks disagree')
        for row in rows:
            if scene.frames[row['analysis_sample_index']][oid] is not row:
                raise ValueError('Background frames and samples do not share source geometry')
        prepared[oid] = (rows, corrected)
        diagnostics.extend(details)
    source_uid = scene.uid
    scene.uid += '__' + VERSION + '_IDS' + '_'.join(sorted(policy['actor_ids']))
    for oid, (rows, corrected) in prepared.items():
        for original, changed in zip(rows, corrected):
            original['yaw_proxy_rad'] = changed['yaw_proxy_rad']
            original['orientation_source'] = changed['orientation_source']
        scene.tracks[oid].yaw = np.array([r['yaw_proxy_rad'] for r in rows])
        scene.tracks[oid].metadata = dict(scene.tracks[oid].metadata, background_heading_correction=deepcopy(policy))
    for row in scene.samples:
        row['scene_uid'] = scene.uid
    scene.background_heading_diagnostics = diagnostics
    scene.background_heading_manifest = dict(
        source_scene_uid=source_uid, corrected_scene_uid=scene.uid, policy=deepcopy(policy),
        changed_heading_samples_by_actor=dict(Counter(r['original_id'] for r in diagnostics if r['heading_changed'])),
        modified_fields=['yaw_proxy_rad', 'orientation_source'], new_scene_identity=True,
        raw_source_fields_preserved=True, coordinates_velocities_sizes_and_times_preserved=True,
        controlled_ego_unchanged=True, future_samples_used=False,
        consumers='Shared source rows and track yaw: sensing/occlusion, lawful Detection/CV, actual background OBB and rendering',
        interpretation='CAUSAL_HEADING_PROXY_NOT_MEASURED_BODY_YAW')
    return scene.background_heading_manifest
