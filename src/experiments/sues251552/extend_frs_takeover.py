"""Resume the saved SUES diagnostic takeover with constant-velocity backgrounds to 60 s."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import gzip
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.sues251552.continue_frs import (
    ContinuationController, FrozenPlanningRequest, collision_audit, jsonlines, native, observe, table,
)
from experiments.frs_sixian_continuation_extended import ExtendedDiagnosticSettings
from experiments.frs_sixian_occlusion.controller import state_error
from experiments.frs_sixian_occlusion.trajectory import DensePlan


def extend_background(env, limit):
    anchor_time = env.end
    anchors = env.frames[-1]
    profile = []
    for tick in range(round(anchor_time * 100) + 1, round(limit * 100) + 1):
        stamp = tick * .01
        elapsed = stamp - anchor_time
        frame = {actor: dict(row, x=row['x'] + elapsed * row['vx'], y=row['y'] + elapsed * row['vy'],
                             s_m=row['s_m'] + elapsed * row['speed'], source='CONSTANT_VELOCITY_AFTER_20S')
                 for actor, row in anchors.items()}
        env.frames.append(frame)
        white = env.body(frame['5003']).polygon
        bicycle = env.body(frame['5002']).polygon
        profile.append({'time_s': stamp, 'speed': frame['5003']['speed'], 'acceleration_mps2': 0.0,
                        'gap_to_vru_m': float(white.distance(bicycle))})
    env.end = limit
    return {'step_s': .01, 'extension_anchor_s': anchor_time, 'maximum_time_s': limit,
            'terminal_background_anchors': anchors, 'frames': env.frames, 'white_profile_extension': profile}


def restore_controller(env, controller, memory, uid, prefix, records, expected_visibility):
    state_fields = tuple(asdict(native.EgoState(0, 0, 0, 0)))
    records_by_tick = {round(record['time_s'] * 100): record for record in records}
    visibility = []
    for tick, row in enumerate(prefix[:-1]):
        assert abs(float(row['time_s']) - tick * .01) < 1e-9
        state = native.EgoState(**{key: float(row[key]) for key in state_fields})
        packet = observe(env, memory, state, tick, uid, visibility)
        snapshot = controller.observe(packet)
        record = records_by_tick.get(tick)
        if record is not None:
            request = FrozenPlanningRequest(controller.scene, snapshot, controller.world.current_packet, controller.config)
            assert request.snapshot_sha256 == record['snapshot_sha256'], tick
            assert request.vehicle_prediction.state_sha256 == record['vehicle_state_sha256'], tick
    assert len(visibility) == len(expected_visibility)
    for actual, expected in zip(visibility, expected_visibility):
        assert abs(actual['time_s'] - float(expected['time_s'])) < 1e-9
        assert all(str(actual[key]) == expected[key] for key in expected if key != 'time_s')

    record = records[-1]
    state = native.EgoState(**{key: float(prefix[-1][key]) for key in state_fields})
    prior_plan = record['selected_plan']
    selected = DensePlan(**{key: tuple(tuple(item) if isinstance(item, list) else item for item in values)
                            for key, values in prior_plan.items()})
    record_time = record['time_s']
    controller.last_plan = selected
    controller._mode = record['mode']
    controller._initial_time = record_time
    controller._next_replan = record_time + controller.scene.settings.replanning_period_s
    controller._normal_rollout = controller.tracker.rollout(native.EgoState(**record['actual_initial_state']),
                                                           record_time, selected.times[-1], selected)
    resume = float(prefix[-1]['time_s'])
    index = round((resume - record_time) * 100)
    residual = state_error(controller._normal_rollout[0][index], state)
    assert residual <= 1e-9 and abs(controller._next_replan - resume) <= 1e-9
    return state, {'restored_planning_snapshots': len(records), 'restored_visibility_rows': len(visibility),
                   'last_plan_time_s': record_time, 'next_scheduled_replan_s': controller._next_replan,
                   'terminal_state_residual': residual}


def run(previous, output, limit):
    previous = previous.resolve()
    output = output.resolve()
    initialization = native.read(previous / 'initialization.json')
    source = Path(initialization['source_run']).resolve()
    prior = native.read(previous / 'summary.json')
    native_status = native.read(source / 'status.json')
    assert native_status['workflow_audit_passed'] and native_status['termination_reason'] == 'FRS_NO_CERTIFIED_ACTION'
    assert prior['termination_reason'] == 'TIME_LIMIT' and prior['end_time_s'] == 20.0
    assert not output.is_relative_to(previous) and not output.is_relative_to(source.parent)
    native.FULL = Path(native.read(source.parent / 'stage_status.json')['source_full'])
    scene, _, task, vehicle = native.context(source)
    settings = ExtendedDiagnosticSettings(**dict(asdict(scene.settings), duration_s=limit))
    scene = replace(scene, settings=settings)
    controller = ContinuationController(scene)
    memory = native.ObservationMemory(4.)
    uid = task['scene_uid']
    env = native.Environment(source)
    resume = env.end
    native_rows, prior_rows = table(source / 'states.csv'), table(previous / 'states.csv')
    native_visibility, prior_visibility = table(source / 'visibility.csv'), table(previous / 'visibility.csv')
    assert native_rows[-1] == prior_rows[0] and float(prior_rows[-1]['time_s']) == resume
    native_plans = list(jsonlines(source / 'plans.jsonl.gz'))
    prior_plans = list(jsonlines(previous / 'plans.jsonl.gz'))
    sources = {str(path): native.sha(path) for folder in (source, previous)
               for path in folder.iterdir() if path.is_file()}
    with native.bind_case_body(scene.settings):
        state, proof = restore_controller(env, controller, memory, uid, native_rows[:-1] + prior_rows,
                                           native_plans[:-1] + prior_plans, native_visibility + prior_visibility)
    # The two methods requested a plan at the 7.88 s join from the same observation.
    assert native_plans[-1]['snapshot_sha256'] == prior_plans[0]['snapshot_sha256']
    assert native_plans[-1]['vehicle_state_sha256'] == prior_plans[0]['vehicle_state_sha256']
    proof['original_requests_verified'] = len(native_plans) + len(prior_plans)
    output.mkdir(parents=True, exist_ok=False)
    native.save(output / 'initialization.json', dict(initialization, previous_takeover_run=str(previous),
        extension_resume_time_s=resume, maximum_scene_time_s=limit, extension_restore=proof,
        extension_background_model='TERMINAL_CONSTANT_VELOCITY_AND_HEADING', extension_source_sha256=sources))
    print(f'RESUME_VERIFIED t={resume:.2f} {proof}', flush=True)
    native.save(output / 'background_states.json', extend_background(env, limit))

    rows, visibility, controls = [], [], []
    written_plans = 0
    max_residual = 0.0
    last_braking = prior_rows[-1]['recovery_active'] == 'True'
    first_tick, last_tick = round(resume * 100), round(limit * 100)
    started = time.perf_counter()
    with native.bind_case_body(settings), \
            gzip.open(output / 'plans.jsonl.gz', 'wt', encoding='utf-8') as plans, \
            gzip.open(output / 'controls.jsonl.gz', 'wt', encoding='utf-8') as commands:
        for plan in prior_plans:
            native.line(plans, plan)
        for control in jsonlines(previous / 'controls.jsonl.gz'):
            native.line(commands, control)
        for tick in range(first_tick, last_tick + 1):
            row, terminal = native.evaluate(env, state, tick, task, scene.corridor, scene.interaction_region, last_braking)
            rows.append(row)
            termination = terminal or 'TIME_LIMIT'
            if terminal or tick == last_tick:
                break
            packet = observe(env, memory, state, tick, uid, visibility)
            decision = controller.command(packet)
            assert not decision.certified and not decision.jerk_exception
            assert decision.observation_cutoff_s <= row['time_s'] + 1e-9
            for plan in controller.plans[written_plans:]:
                native.line(plans, plan)
                native.save(output / 'progress.json', {'status': 'RUNNING', 'time_s': row['time_s'],
                    'speed_mps': state.v, 'goal_distance_m': row['goal_distance_m'], 'mode': decision.mode})
                print(f'EXTEND t={row["time_s"]:.2f} v={state.v:.3f} {decision.mode} {plan["wall_s"]:.2f}s', flush=True)
            written_plans = len(controller.plans)
            moved = native.propagate(state, decision.control, .01, vehicle, scene.route)
            numeric = native.rollout_bicycle(state, [[moved.a, moved.steering]], .01, .01, vehicle)['states'][-1]
            residual = max(abs(a - b) for a, b in zip(numeric,
                (moved.x, moved.y, moved.v, moved.phi, moved.steering, moved.slip_angle, moved.a)))
            max_residual = max(max_residual, float(residual))
            assert residual <= 1e-6 and abs(moved.a - state.a) <= .05 + 1e-9
            last_braking = decision.mode == 'DIAGNOSTIC_BRAKE'
            control = {'time_s': row['time_s'], 'before': asdict(state), 'after': asdict(moved),
                       'decision': asdict(decision), 'mode': decision.mode, 'diagnostic_execution': True}
            native.line(commands, control)
            controls.append(control)
            state = moved

    assert all(str(rows[0][key]) == value for key, value in prior_rows[-1].items())
    native.csvwrite(output / 'states.csv', prior_rows[:-1] + rows)
    native.csvwrite(output / 'visibility.csv', prior_visibility + visibility)
    native.save(output / 'revalidations.json', native.read(previous / 'revalidations.json') + controller.revalidations)
    audit = collision_audit(env, scene.corridor, rows)
    assert len(controls) == round((rows[-1]['time_s'] - resume) * 100)
    old_audit = native.read(previous / 'audit.json')
    audit.update(source_files_unchanged=all(native.sha(path) == sha for path, sha in sources.items()),
                 maximum_dynamics_residual=max(max_residual, old_audit['maximum_dynamics_residual']),
                 future_observation_calls=sum(plan['forbidden_future_observation_calls'] for plan in controller.plans),
                 diagnostic_controls_only=True, extension_start_s=resume)
    assert audit['source_files_unchanged'] and not audit['future_observation_calls']
    native.save(output / 'audit.json', audit)
    combined_counts = Counter(prior['diagnostic_control_step_counts']) + Counter(item['mode'] for item in controls)
    min_white = min(row['white_car_gap_m'] for row in rows)
    min_vru = min(row['vru_gap_m'] for row in rows)
    summary = dict(prior, end_time_s=rows[-1]['time_s'], task_completed=rows[-1]['task_completed'],
        termination_reason=termination, final_speed_mps=rows[-1]['v'], final_goal_distance_m=rows[-1]['goal_distance_m'],
        collision_ids=rows[-1]['collision_ids'].split(';') if rows[-1]['collision_ids'] else [],
        minimum_white_car_gap_m=min(prior['minimum_white_car_gap_m'], min_white),
        minimum_vru_gap_m=min(prior['minimum_vru_gap_m'], min_vru),
        diagnostic_minimum_white_gap_m=min(prior['diagnostic_minimum_white_gap_m'], min_white),
        diagnostic_minimum_vru_gap_m=min(prior['diagnostic_minimum_vru_gap_m'], min_vru),
        diagnostic_control_step_counts=dict(combined_counts), diagnostic_plans=prior['diagnostic_plans'] + len(controller.plans),
        formal_policy_would_stop_requests=prior['formal_policy_would_stop_requests'] +
                                        sum(plan['formal_policy_would_stop'] for plan in controller.plans),
        interpolated_first_collision=audit['first_sampled_overlap'],
        maximum_substep_outside_area_m2=audit['maximum_sampled_outside_area_m2'],
        extension_resume_time_s=resume, maximum_scene_time_s=limit, extension_wall_elapsed_s=time.perf_counter() - started)
    native.save(output / 'summary.json', summary)
    native.save(output / 'progress.json', {'status': 'COMPLETE', 'time_s': rows[-1]['time_s'],
                                          'termination_reason': termination})
    print('EXTENDED_FINISHED', json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=float, default=60.0)
    args = parser.parse_args()
    run(args.previous, args.output, args.limit)
