"""Environment/initialization adapter for a fixed-state ego starting later/earlier.

Only the experiment clock and ego's relative historical sensor poses are
translated. Background source knots, absolute support and heading policy stay
unchanged. Existing lawful sensing, CV, risk, planner and executor are reused.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import asdict
import hashlib
import math
import numpy as np

from datasets.jh_background_ablation import FixedIdAblationEnvironment
from datasets.sind_interaction_audit import state_at

VERSION = 'FIXED_EGO_STATE_RANDOM_SOURCE_START_V1'
BACKGROUND_IDS = ('715', '722', '702', '718')


class StartInitializationDataError(ValueError):
    pass


def make_environment(scene):
    # All four actors have finite original support and source-end departures.
    # This is the same guarded-track OBB environment under the frozen wrapper.
    return FixedIdAblationEnvironment(scene, '700', [])


def adapt_start(loaded, baseline_build, delta_time_s):
    delta = float(delta_time_s)
    if not math.isfinite(delta) or abs(delta) > 2.:
        raise StartInitializationDataError('Expected a finite startup offset within +/-2s')
    result = dict(baseline_build)
    baseline_scene = baseline_build['scene']
    config = deepcopy(loaded['config'])
    reference_start = float(baseline_build['task']['start_time_s'])
    reference_history_start = float(config['history']['start_time_s'])
    start = reference_start + delta
    deadline = start + float(config['time']['maximum_duration_s'])
    start_step = baseline_build['start_step']
    history_steps = [s for s in sorted(baseline_scene.times) if s < start_step
                     and baseline_scene.times[s] >= reference_history_start-1e-8
                     and '700' in baseline_scene.frames.get(s, {})]
    if len(history_steps) != 52 or not history_steps:
        raise StartInitializationDataError('Frozen52-frame relative ego history is missing')
    scene = copy(baseline_scene)
    token = hashlib.sha256(f'{start:.17g}'.encode()).hexdigest()[:12]
    scene.uid = baseline_scene.uid+'__'+VERSION+'_'+token
    scene.times = {s: float(t+delta) for s, t in baseline_scene.times.items()}
    scene.frames = {s: {} for s in scene.times}
    rows_by_actor = {oid: sorted((r for r in baseline_scene.samples if r['original_id'] == oid),
                                 key=lambda r: r['original_time_s']) for oid in BACKGROUND_IDS}
    for step, now in scene.times.items():
        for oid in BACKGROUND_IDS:
            track = baseline_scene.tracks[oid]
            value = state_at(track, now, scene.dt, scene.config['sweep'])
            if value is None:
                continue
            j = int(np.searchsorted(track.times, now))
            exact = j < len(track.times) and abs(float(track.times[j])-now) <= 1e-7
            source_index = j if exact else j-1
            row = dict(rows_by_actor[oid][source_index], scene_uid=scene.uid,
                       original_time_s=now, analysis_sample_index=step, cr_time_step=step,
                       x=float(value['xy'][0]), y=float(value['xy'][1]),
                       vx=float(value['velocity'][0]), vy=float(value['velocity'][1]),
                       yaw_proxy_rad=value['yaw'], length=value['length'], width=value['width'],
                       truth_source='UNSHIFTED_BACKGROUND_GUARDED_INTERPOLATION_ON_EGO_CLOCK')
            scene.frames[step][oid] = row
    history = []
    for step in history_steps:
        old = baseline_scene.frames[step]['700']
        row = dict(old, scene_uid=scene.uid, original_time_s=scene.times[step],
                   baseline_history_source_time_s=baseline_scene.times[step],
                   relative_history_time_s=baseline_scene.times[step]-reference_start,
                   history_policy='FROZEN_EGO_RELATIVE_SENSOR_POSE_REPLAYED_AT_SHIFTED_ABSOLUTE_TIME')
        scene.frames[step]['700'] = row
        history.append(row)
    # Fixed initial state is copied from the frozen initialized bicycle state,
    # never initialized from original700's pose at the new source timestamp.
    old = baseline_scene.frames[start_step]['700']
    scene.frames[start_step]['700'] = dict(old, scene_uid=scene.uid, original_time_s=start,
                                          baseline_history_source_time_s=reference_start)
    scene.ego_relative_history = history
    scene.start_time_manifest = dict(version=VERSION, baseline_start_source_time_s=reference_start,
        delta_time_s=delta, actual_start_source_time_s=start, actual_deadline_source_time_s=deadline,
        history_start_source_time_s=reference_history_start+delta, history_frames=len(history),
        history_lead_to_start_s=reference_start-reference_history_start,
        history_relative_times_s=[baseline_scene.times[s]-reference_start for s in history_steps],
        background_source_times_shifted=False, target722_shift_s=0., sind_baseline_offset_applied_s=0.,
        background_ids=list(BACKGROUND_IDS), background_departure_times=dict(scene.departure_times),
        initial_state=asdict(baseline_build['initial']), initial_state_source='FROZEN_BASELINE_INITIALIZED_BICYCLE_STATE',
        original700_at_new_timestamp_used=False,
        source_frame_index_note='Sample-clock indices remain relative to the shifted experiment clock; not original acquisition frame IDs',
        raw700_future_used_for_execution=False, online_background_future_or_departure_schedule=False,
        truth_forced_memory_or_risk_clear=False,
        label='固定自车初态与相对历史、自车启动时刻平移的合成时序实验；背景真实轨迹及绝对离场时刻固定')
    # Track/source/lifetime objects are deliberately shared read-only; no data
    # knot, background lifetime, heading or static spatial guide is rewritten.
    scene.continuation_manifest = deepcopy(baseline_scene.continuation_manifest)
    scene.continuation_manifest.update(scene_uid=scene.uid,
        simulation_clock_range_s=[min(scene.times.values()), max(scene.times.values())],
        ego_start_time_shift_s=delta, background_source_times_shifted=False)
    result['scene'] = scene
    result['env'] = make_environment(scene)
    result['task'] = dict(baseline_build['task'], scene_uid=scene.uid,
                          start_time_s=start, task_deadline_original_time_s=deadline)
    result['base'] = deepcopy(baseline_build['base'])
    result['base']['baseline']['takeover']['source_time_s'] = start
    config['time']['takeover_s'] = start
    config['time']['deadline_s'] = deadline
    config['history']['start_time_s'] = reference_history_start+delta
    effective_loaded = dict(loaded, config=config)
    return effective_loaded, result


def validate_start(baseline_build, build, loaded):
    original, scene = baseline_build['scene'], build['scene']
    manifest = scene.start_time_manifest
    delta, start = manifest['delta_time_s'], build['task']['start_time_s']
    assert asdict(build['initial']) == asdict(baseline_build['initial'])
    assert build['route'] is baseline_build['route']
    assert scene.tracks is original.tracks and scene.lifetimes is original.lifetimes
    assert scene.departure_times == original.departure_times
    assert build['task']['goal'] == baseline_build['task']['goal']
    assert build['task']['assumed_corridor'] == baseline_build['task']['assumed_corridor']
    assert build['base']['request'] == baseline_build['base']['request']
    assert build['base']['worker_initialization'] == baseline_build['base']['worker_initialization']
    assert scene.times[build['start_step']] == start
    assert abs(max(scene.times.values())-start-60.) < 1e-9
    assert abs(loaded['config']['history']['start_time_s']-start+2.08) < 1e-9
    assert len(scene.ego_relative_history) == 52
    for row in scene.ego_relative_history:
        old = original.frames[row['analysis_sample_index']]['700']
        assert all(row[k] == old[k] for k in ('x', 'y', 'vx', 'vy', 'yaw_proxy_rad', 'length', 'width'))
        assert abs(row['original_time_s']-start-row['relative_history_time_s']) < 1e-9
    for oid in BACKGROUND_IDS:
        track = original.tracks[oid]
        assert scene.tracks[oid] is track
        for now, expected in [(float(track.times[0])-1e-5, False), (float(track.times[0]), True),
                              (float(track.times[-1]), True), (float(track.times[-1])+1e-5, False)]:
            assert (oid in {v[0] for v in build['env'].collision_background(now)}) == expected
    maximum_error = 0.
    for step, now in scene.times.items():
        for oid in BACKGROUND_IDS:
            value = state_at(original.tracks[oid], now, scene.dt, scene.config['sweep'])
            row = scene.frames[step].get(oid)
            assert (row is None) == (value is None)
            if row is not None:
                error = max(abs(row['x']-value['xy'][0]), abs(row['y']-value['xy'][1]),
                            abs(row['vx']-value['velocity'][0]), abs(row['vy']-value['velocity'][1]))
                maximum_error = max(maximum_error, float(error))
    assert maximum_error < 1e-12
    nearest, hits = build['env'].evaluate(build['initial'], start,
        loaded['config']['evaluation']['collision_area_tolerance_m2'])
    return dict(passed=True, fixed_initial_state_exact=True, fixed_relative_history_frames=52,
        history_and_online_clock_translation_s=delta, source_start_s=start,
        background_source_knots_and_lifetimes_unchanged=True, background_ends_not_shifted=True,
        maximum_background_frame_interpolation_error=maximum_error,
        task_goal_route_corridor_and_request_parameters_unchanged=True,
        initial_overlap=bool(hits), initial_overlap_objects=[h['original_id'] for h in hits],
        initial_nearest=nearest, initial_data_problem=None, solver_calls=0, integration_steps=0)
