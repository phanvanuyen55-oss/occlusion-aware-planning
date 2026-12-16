"""Continue an SUES FRS stop with the existing offline diagnostic controller."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.sues251552 import run_frs as native
from experiments.frs_sixian_continuation import ContinuationController, jsonlines
from experiments.frs_sixian_occlusion.planning_request import FrozenPlanningRequest


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def observe(env, memory, state, tick, uid, visibility):
    stamp = tick * .01
    detections = ()
    if tick % 4 == 0:
        diagnostics, free_space = {}, {}
        detections, _ = native.sensed_detections(
            env.ego_body(state), env.background(stamp), env.cfg, uid, tick // 4, stamp, '5002',
            namespace_prefix='SUES251552_', diagnostics=diagnostics, free_space_output=free_space)
        memory.update(detections, free_space=free_space['observation'])
        for actor, detail in diagnostics.items():
            visibility.append({'time_s': stamp, 'id': actor,
                'measurement_received': any(item.original_id == actor for item in detections),
                **{key: detail[key] for key in ('occlusion_class', 'visible_samples',
                    'center_los_blocked', 'center_in_range')}})
    return memory.packet(scene_uid=uid, ego=state, source_time_s=stamp, sim_time_s=stamp,
                         source_left_frame=tick // 4, measurements=detections)


def restore(source, env, controller, memory, uid, prefix):
    fields = tuple(asdict(native.EgoState(0, 0, 0, 0)))
    plan_records = list(jsonlines(source / 'plans.jsonl.gz'))
    plan_at_tick = {round(plan['time_s'] / .01): plan for plan in plan_records}
    visibility = []
    for tick, row in enumerate(prefix):
        assert abs(float(row['time_s']) - tick * .01) < 1e-9
        state = native.EgoState(**{key: float(row[key]) for key in fields})
        packet = observe(env, memory, state, tick, uid, visibility)
        snapshot = controller.observe(packet)
        if tick in plan_at_tick:
            request = FrozenPlanningRequest(controller.scene, snapshot, controller.world.current_packet, controller.config)
            expected = plan_at_tick[tick]
            assert request.snapshot_sha256 == expected['snapshot_sha256'], tick
            assert request.vehicle_prediction.state_sha256 == expected['vehicle_state_sha256'], tick
    logged_visibility = table(source / 'visibility.csv')
    reconstructed = {(round(row['time_s'], 8), row['id']): row for row in visibility}
    assert len(reconstructed) == len(logged_visibility)
    for row in logged_visibility:
        restored = reconstructed[(round(float(row['time_s']), 8), row['id'])]
        assert all(str(restored[key]) == row[key] for key in row if key != 'time_s')
    assert packet.source_time_s == plan_records[-1]['time_s']
    assert plan_records[-1]['mode'] == 'EMERGENCY_UNCERTIFIED'
    return packet, {'prefix_states_restored': len(prefix),
                    'reproduced_planning_snapshot_hashes': len(plan_records),
                    'reproduced_visibility_rows': len(logged_visibility),
                    'terminal_snapshot_sha256': request.snapshot_sha256}


def collision_audit(env, corridor, rows):
    initial_fields = tuple(asdict(native.EgoState(0, 0, 0, 0)))
    overlap = None
    max_outside = 0.0
    for left, right in zip(rows, rows[1:]):
        heading = right['phi'] - left['phi']
        angle_change = math.atan2(math.sin(heading), math.cos(heading))
        for fraction in (.25, .5, .75, 1.):
            stamp = left['time_s'] + fraction * (right['time_s'] - left['time_s'])
            values = {key: left[key] + fraction * (right[key] - left[key]) for key in initial_fields}
            values['phi'] = left['phi'] + fraction * angle_change
            body = env.ego_body(native.EgoState(**values)).polygon
            max_outside = max(max_outside, float(body.difference(corridor).area))
            for actor, polygon in env.collision_background(stamp):
                area = body.intersection(polygon).area
                if area > 1e-6 and overlap is None:
                    overlap = {'time_s': stamp, 'id': actor, 'area_m2': area}
    return {'audit_step_s': .0025, 'first_sampled_overlap': overlap,
            'maximum_sampled_outside_area_m2': max_outside}


def run(source, output):
    source = source.resolve()
    output = output.resolve()
    assert not output.is_relative_to(source.parent)
    source_status = native.read(source / 'status.json')
    assert source_status['status'] == 'COMPLETE' and source_status['workflow_audit_passed']
    assert source_status['termination_reason'] == 'FRS_NO_CERTIFIED_ACTION'
    native.FULL = Path(native.read(source.parent / 'stage_status.json')['source_full'])
    shared = [source / name for name in native.SHARED]
    assert all(native.sha(path) == native.sha(native.FULL / path.name) for path in shared)
    sources = dict((str(path), native.sha(path)) for path in source.iterdir() if path.is_file())
    scene, _, task, vehicle = native.context(source)
    manifest = native.read(source / 'manifest.json')
    env = native.Environment(source)
    uid = task['scene_uid']
    original_config = native.read(source / 'config.json')
    hidden_config = native.HiddenFRSConfig()
    planning_config = native.PlanningConfig()
    assert json.loads(json.dumps(asdict(hidden_config))) == original_config['hidden_reachability']
    assert json.loads(json.dumps(asdict(planning_config))) == original_config['planning']
    controller = ContinuationController(scene, hidden_config=hidden_config, planning_config=planning_config)
    memory = native.ObservationMemory(4.)
    prefix = table(source / 'states.csv')
    with native.bind_case_body(scene.settings):
        packet, proof = restore(source, env, controller, memory, uid, prefix)
    start = packet.source_time_s
    state = packet.ego
    first_tick = round(start / .01)
    last_tick = round(manifest['duration_s'] / .01)
    assert first_tick == len(prefix) - 1 and last_tick * .01 == env.end
    output.mkdir(parents=True, exist_ok=False)
    native.save(output / 'initialization.json', {'method': 'FRS_WITH_DIAGNOSTIC_TAKEOVER',
        'source_run': str(source), 'takeover_time_s': start, 'takeover_state': asdict(state),
        'frozen_scene_duration_s': env.end, 'source_sha256': sources, 'prefix_restore': proof})
    print(f'PREFIX_VERIFIED t={start:.2f} {proof}', flush=True)

    rows, visibility, controls = [], [], []
    written_plans = 0
    last_braking = prefix[-1]['recovery_active'] == 'True'
    max_residual = 0.0
    started = time.perf_counter()
    with native.bind_case_body(scene.settings), \
            gzip.open(output / 'plans.jsonl.gz', 'wt', encoding='utf-8') as plans, \
            gzip.open(output / 'controls.jsonl.gz', 'wt', encoding='utf-8') as commands:
        for tick in range(first_tick, last_tick + 1):
            row, terminal = native.evaluate(env, state, tick, task, scene.corridor, scene.interaction_region, last_braking)
            rows.append(row)
            termination = terminal or 'TIME_LIMIT'
            if terminal or tick == last_tick:
                break
            if tick > first_tick:
                packet = observe(env, memory, state, tick, uid, visibility)
            decision = controller.command(packet)
            assert not decision.certified and not decision.jerk_exception
            assert decision.observation_cutoff_s <= row['time_s'] + 1e-9
            for plan in controller.plans[written_plans:]:
                native.line(plans, plan)
                native.save(output / 'progress.json', {'time_s': row['time_s'], 'speed_mps': state.v,
                                                       'mode': decision.mode})
                print(f'DIAGNOSTIC t={row["time_s"]:.2f} v={state.v:.3f} {decision.mode} {plan["wall_s"]:.2f}s', flush=True)
            written_plans = len(controller.plans)
            moved = native.propagate(state, decision.control, .01, vehicle, scene.route)
            numeric = native.rollout_bicycle(state, [[moved.a, moved.steering]], .01, .01, vehicle)['states'][-1]
            residual = max(abs(a - b) for a, b in zip(numeric,
                (moved.x, moved.y, moved.v, moved.phi, moved.steering, moved.slip_angle, moved.a)))
            max_residual = max(max_residual, float(residual))
            assert residual <= 1e-6
            last_braking = decision.mode == 'DIAGNOSTIC_BRAKE'
            control = {'time_s': row['time_s'], 'before': asdict(state), 'after': asdict(moved),
                       'decision': asdict(decision), 'mode': decision.mode, 'diagnostic_execution': True}
            native.line(commands, control)
            controls.append(control)
            state = moved

    native.csvwrite(output / 'states.csv', rows)
    native.csvwrite(output / 'visibility.csv', visibility)
    native.save(output / 'revalidations.json', controller.revalidations)
    audit = collision_audit(env, scene.corridor, rows)
    assert len(controls) == round((rows[-1]['time_s'] - start) / .01)
    audit.update(source_files_unchanged=all(native.sha(path) == sha for path, sha in sources.items()),
                 maximum_dynamics_residual=max_residual,
                 future_observation_calls=sum(plan['forbidden_future_observation_calls'] for plan in controller.plans),
                 diagnostic_controls_only=all(not control['decision']['certified'] for control in controls))
    assert audit['source_files_unchanged'] and not audit['future_observation_calls'] and audit['diagnostic_controls_only']
    native.save(output / 'audit.json', audit)
    summary = {'method': 'FRS_WITH_DIAGNOSTIC_TAKEOVER', 'takeover_time_s': start,
        'end_time_s': rows[-1]['time_s'], 'task_completed': rows[-1]['task_completed'],
        'termination_reason': termination, 'final_speed_mps': rows[-1]['v'],
        'final_goal_distance_m': rows[-1]['goal_distance_m'],
        'collision_ids': rows[-1]['collision_ids'].split(';') if rows[-1]['collision_ids'] else [],
        'minimum_white_car_gap_m': min(float(row['white_car_gap_m']) for row in [*prefix, *rows]),
        'minimum_vru_gap_m': min(float(row['vru_gap_m']) for row in [*prefix, *rows]),
        'diagnostic_minimum_white_gap_m': min(row['white_car_gap_m'] for row in rows),
        'diagnostic_minimum_vru_gap_m': min(row['vru_gap_m'] for row in rows),
        'diagnostic_control_step_counts': dict(Counter(item['mode'] for item in controls)),
        'diagnostic_plans': len(controller.plans),
        'formal_policy_would_stop_requests': sum(plan['formal_policy_would_stop'] for plan in controller.plans),
        'interpolated_first_collision': audit['first_sampled_overlap'],
        'maximum_substep_outside_area_m2': audit['maximum_sampled_outside_area_m2'],
        'wall_elapsed_s': time.perf_counter() - started}
    native.save(output / 'summary.json', summary)
    native.save(output / 'progress.json', {'status': 'COMPLETE', 'time_s': rows[-1]['time_s'],
                                          'termination_reason': termination})
    print('DIAGNOSTIC_FINISHED', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.source, arguments.output)
