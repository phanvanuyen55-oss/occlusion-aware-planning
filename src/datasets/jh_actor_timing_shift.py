"""Truth-only JH source-clock translation; the controller interface is unchanged.

Source knots are translated without rounding. Sensor frames are sampled on the
unchanged common clock using the existing guarded linear / shortest-yaw
interpolator. No extrapolation or actor response is introduced.
"""
from __future__ import annotations

from copy import copy, deepcopy
import hashlib
import math
import numpy as np

from datasets.jh_background_ablation import FixedIdAblationEnvironment
from datasets.sind_interaction_audit import state_at

VERSION = 'JH_SINGLE_ACTOR_SOURCE_TIME_SHIFT_V1'


def shift_actor(scene, actor_id, delta_time_s, *, range_mode='DEFAULT_1S'):
    actor_id = str(actor_id)
    delta = float(delta_time_s)
    if actor_id == scene.group['observer'] or actor_id not in scene.tracks:
        raise ValueError('Translate one existing background only')
    limits = {'DEFAULT_1S': 1., 'JH700_VRU722_1P5S': 1.5}
    if range_mode not in limits:
        raise ValueError('Unknown bounded timing-shift mode')
    if range_mode == 'JH700_VRU722_1P5S' and actor_id != '722':
        raise ValueError('The explicit 1.5s experiment mode is restricted to actor722')
    if not math.isfinite(delta) or abs(delta) > limits[range_mode]:
        raise ValueError('This experiment requires a finite shift within +/-'+str(limits[range_mode])+'s')
    if set(scene.departure_times) != set(scene.tracks) - {scene.group['observer']}:
        raise ValueError('This adapter preserves source-end departure for every background')
    original = scene.tracks[actor_id]
    shifted = copy(original)
    shifted.times = original.times.copy() + delta
    shifted.metadata = deepcopy(original.metadata)
    shifted.metadata.update(source_time_shift_s=delta, timing_shift_version=VERSION)
    for key in ('first_time_s', 'last_time_s'):
        if key in shifted.metadata:
            shifted.metadata[key] += delta
    result = copy(scene)
    timing_token = hashlib.sha256(f'{actor_id}:{delta:.17g}'.encode()).hexdigest()[:12]
    result.uid = scene.uid + '__' + VERSION + '_' + actor_id + '_' + timing_token
    result.tracks = dict(scene.tracks, **{actor_id: shifted})
    result.lifetimes = deepcopy(scene.lifetimes)
    for key in ('first_time_s', 'last_time_s'):
        result.lifetimes[actor_id][key] += delta
    result.departure_times = dict(scene.departure_times)
    result.departure_times[actor_id] = float(shifted.times[-1])
    source_rows = sorted((r for r in scene.samples if r['original_id'] == actor_id),
                         key=lambda r: r['original_time_s'])
    retimed_rows = [dict(r, scene_uid=result.uid,
                        unshifted_source_time_s=r['original_time_s'],
                        original_time_s=float(r['original_time_s'] + delta))
                    for r in source_rows]
    result.samples = [r for r in scene.samples if r['original_id'] != actor_id] + retimed_rows
    result.frames = {step: {oid: r for oid, r in frame.items() if oid != actor_id}
                     for step, frame in scene.frames.items()}
    for step, now in scene.times.items():
        value = state_at(shifted, now, scene.dt, scene.config['sweep'])
        if value is None:
            continue
        index = max(0, min(len(source_rows)-1, int(np.searchsorted(shifted.times, now))-1))
        row = dict(source_rows[index], scene_uid=result.uid, original_time_s=now,
                   unshifted_source_time_s=now-delta, analysis_sample_index=step, cr_time_step=step,
                   x=float(value['xy'][0]), y=float(value['xy'][1]),
                   vx=float(value['velocity'][0]), vy=float(value['velocity'][1]),
                   yaw_proxy_rad=value['yaw'], length=value['length'], width=value['width'],
                   truth_source='SOURCE_TIME_SHIFT_EXISTING_GUARDED_INTERPOLATION')
        result.frames[step][actor_id] = row
    result.continuation_last_states = dict(scene.continuation_last_states)
    result.continuation_last_states[actor_id] = dict(retimed_rows[-1])
    result.continuation_manifest = deepcopy(scene.continuation_manifest)
    result.continuation_manifest.update(scene_uid=result.uid, timing_shift_actor_id=actor_id,
                                        timing_shift_s=delta, raw_records_unchanged=True)
    for departure in result.continuation_manifest['departures']:
        if departure['original_id'] == actor_id:
            departure['after_time_s'] = float(shifted.times[-1])
    for endpoint in result.continuation_manifest['endpoints']:
        if endpoint['original_id'] == actor_id:
            endpoint.update(last_real_time_s=float(shifted.times[-1]),
                            departure_after_time_s=float(shifted.times[-1]),
                            first_absent_control_time_s=None, first_absent_sensor_time_s=None)
    result.timing_shift_manifest = dict(version=VERSION, actor_id=actor_id, delta_time_s=delta,
        original_support_s=[float(original.times[0]), float(original.times[-1])],
        shifted_support_s=[float(shifted.times[0]), float(shifted.times[-1])],
        sind_offset_applied_s=0., knot_rounding=False, simulation_clock_changed=False,
        spatial_path_and_velocity_sequence_unchanged=True,
        original_knot_count=len(original.times), sensor_resampling='EXISTING_GUARDED_LINEAR_SHORTEST_YAW',
        outside_shifted_support='ABSENT_NO_EXTRAPOLATION',
        background_future_or_departure_schedule_provided_to_controller=False,
        forced_memory_or_risk_clearing=False)
    if range_mode != 'DEFAULT_1S':
        result.timing_shift_manifest.update(range_mode=range_mode, maximum_absolute_shift_s=limits[range_mode])
    return result


def make_shifted_environment(scene, ego_id, excluded_ids):
    # All retained actors have source-end departures. The existing guarded-track
    # environment gives their simultaneous poses and exact finite support;
    # no constant-velocity tail or rounded departure comparison is needed.
    return FixedIdAblationEnvironment(scene, ego_id, excluded_ids)


def validate_shift(original_scene, shifted_scene, actor_id, delta):
    original, shifted = original_scene.tracks[actor_id], shifted_scene.tracks[actor_id]
    assert original_scene.times == shifted_scene.times
    assert np.array_equal(shifted.times, original.times + delta)
    for field in ('xy', 'velocity', 'yaw', 'length', 'width', 'frames'):
        assert np.array_equal(getattr(original, field), getattr(shifted, field))
    for oid in original_scene.tracks:
        if oid != actor_id:
            assert shifted_scene.tracks[oid] is original_scene.tracks[oid]
    errors = []
    for now in shifted_scene.times.values():
        value = state_at(shifted, now, shifted_scene.dt, shifted_scene.config['sweep'])
        reference = state_at(original, now-delta, original_scene.dt, original_scene.config['sweep'])
        assert (value is None) == (reference is None)
        if value is not None:
            errors.append(float(np.max(np.abs(value['xy']-reference['xy']))))
            assert np.allclose(value['velocity'], reference['velocity'], atol=1e-10, rtol=0)
    assert max(errors, default=0.) < 1e-9
    env = make_shifted_environment(shifted_scene, original_scene.group['observer'], [])
    start, end = float(shifted.times[0]), float(shifted.times[-1])
    for now, expected in [(start-1e-5, False), (start, True), (end, True), (end+1e-5, False)]:
        assert (actor_id in {oid for oid, _, _ in env.collision_background(now)}) == expected
    sensor_count = 0
    for step, now in shifted_scene.times.items():
        expected = state_at(shifted, now, shifted_scene.dt, shifted_scene.config['sweep'])
        row = shifted_scene.frames[step].get(actor_id)
        assert (row is None) == (expected is None)
        if row is not None:
            assert np.allclose([row['x'], row['y']], expected['xy'], atol=1e-12, rtol=0)
            sensor_count += 1
    return dict(passed=True, solver_calls=0, integration_steps=0,
                maximum_shift_formula_position_error_m=max(errors, default=0.),
                sensor_frames_with_actor=sensor_count, exact_support_boundaries_passed=True,
                common_clock_unchanged=True, other_actor_tracks_unchanged=True,
                knot_values_and_velocity_sequence_unchanged=True)
