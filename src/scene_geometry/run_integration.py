"""Sixian interface preflight and one independent full-method closed-loop run."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
import gzip
import json
import math
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]

import numpy as np
from shapely.geometry import Point
from scene_adapter import construct, read_json, digest, body_for, EGO, TARGET, OCCLUDER, METHOD_KEYS
from planning_control.controlled_ego_336 import EgoState, ObservationMemory
from planning_control.paper_risk_inference import frozen_crossings
from planning_control.jh_four_method_risk import MethodRiskInference
from datasets.jh_closed_loop_scene import sensed_detections, visibility_row
from scripts.run_jh01_legacy_planner_integration import PlannerWorker, run
from planning_control.jh_original_hocbf import OriginalHOCBFExecution
from planning_control.jh_four_method_recovery_adapter import hocbf_recovery_wiring


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def source_manifest(build):
    files = list(build['scene'].paths.values())
    files += [build['template']/name for name in ('frozen_config.json', 'hocbf_request.json', 'worker_initialization_sent.json')]
    files += list((ROOT/'planning_control').glob('*.py')) + list((ROOT/'four').glob('*.py'))
    files += [ROOT/'scripts'/name for name in ('jh_legacy_hocbf_worker.py', 'run_jh01_legacy_planner_integration.py')]
    files += [HERE/'scene_adapter.py', HERE/'run_integration.py']
    files += [Path(build['method_definition']['definition_source'])]
    return {str(p): digest(p) for p in files}


def warm_history(build, config):
    scene, env = build['scene'], build['env']
    memory, measurements, history = ObservationMemory(4.), [], []
    method = config.get('method', 'full')
    if method=='reactive_only':paths=[]
    else:
        all_paths = frozen_crossings(build['route'], build['risk_config'])
        network = scene.source_scenario.lanelet_network
        approach = network.find_lanelet_by_id(1101).center_vertices[0]
        exit_start = network.find_lanelet_by_id(1201).center_vertices[0]
        lo = build['route'].line.project(Point(approach))-6.
        hi = build['route'].line.project(Point(exit_start))+6.
        # Fixed map-based hypothetical region; the VRU trajectory is never read here.
        paths = [p for p in all_paths if lo <= p['guide_station_m'] <= hi]
        if not paths:
            raise ValueError('No static junction crossing hypotheses')
    engine = MethodRiskInference(build['risk_config'], paths, scene.visibility_config, method,
        export_conflict_validity=bool(build['cfg'].get('backup_speed_policy',{}).get('enabled')))
    first = config['takeover_s']-config['history_duration_s']
    for step, now in scene.times.items():
        if not first-1e-8 <= now < config['takeover_s']-1e-8:
            continue
        row = scene.frames[step][EGO]
        state = EgoState(row['x'], row['y'], row['speed'], row['yaw_proxy_rad'], length=row['length'], width=row['width'])
        ds, pair = sensed_detections(env.ego_body(state), env.background(step), scene.visibility_config,
            scene.uid, step, now, TARGET, namespace_prefix=scene.sensor_namespace_prefix)
        memory.update(ds)
        engine.update(memory.packet(scene_uid=scene.uid, ego=state, source_time_s=now,
            sim_time_s=now-config['takeover_s'], source_left_frame=step, measurements=ds), phase='history')
        measurements.extend(asdict(d) for d in ds)
        history.append(visibility_row(scene, step, state, pair, TARGET, method, 'history', config['takeover_s'],
                                      relation=(EGO, OCCLUDER, TARGET)))
    return memory, measurements, history, engine, paths


def export_planning_scene(build, config, path):
    from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
    from commonroad.common.util import FileFormat, Interval, AngleInterval
    from commonroad.geometry.occupancy.rect_occupancy import RectOccupancy
    from commonroad.planning.goal import GoalRegion
    from commonroad.planning.planning_problem import PlanningProblem, PlanningProblemSet
    from commonroad.scenario.state import InitialState, CustomState
    state, goal = build['initial'], build['task']['goal']
    initial = InitialState(time_step=build['start_step'], position=np.array([state.x, state.y]),
        velocity=state.v, orientation=state.phi, acceleration=state.a, yaw_rate=state.omega, slip_angle=state.slip_angle)
    goal_region = GoalRegion([CustomState(time_step=Interval(build['start_step'], round(config['deadline_s']/.04)),
        position=RectOccupancy(Point(goal['center_x_m'], goal['center_y_m']), width=2., length=2., orientation=goal['heading_rad']),
        orientation=AngleInterval(goal['heading_rad']-goal['heading_tolerance_rad'], goal['heading_rad']+goal['heading_tolerance_rad']),
        velocity=Interval(goal['minimum_arrival_speed_mps'], goal['maximum_arrival_speed_mps']))])
    pps = PlanningProblemSet([PlanningProblem(9002, initial, goal_region)])
    CommonRoadFileWriter(build['scene'].planning_scenario, pps, author='Sixian integration',
        source='MODEL CANDIDATE: no actor5001; new B04 goal9002; finite recording does not guarantee reachability',
        decimal_precision=9, file_format=FileFormat.XML).write_to_file(str(path), OverwriteExistingFile.ALWAYS, check_validity=True)
    from commonroad.common.file_reader import CommonRoadFileReader
    s, ps = CommonRoadFileReader(str(path)).open()
    assert {o.obstacle_id for o in s.dynamic_obstacles} == {5002, 5003, 5004}
    assert set(ps.planning_problem_dict) == {9002}
    for obstacle in s.dynamic_obstacles:
        assert obstacle.prediction.trajectory.final_state.time_step == max(build['scene'].times)
    return dict(background_ids=[o.obstacle_id for o in s.dynamic_obstacles], goal_id=9002,
                goal_kind='B04_EXIT_NOT_COLLISION_POINT', initial_time_step=initial.time_step,
                background_final_time_step=max(build['scene'].times))


def preflight(build, config, out):
    checks = dict(build['scene'].adapter_checks)
    env, scene = build['env'], build['scene']
    for step in scene.times:
        bg = env.background(step)
        assert {a.body.original_id for a in bg.values()} == {TARGET, OCCLUDER, '5004'}
        for agent in bg.values():
            row = scene.frames[step][agent.body.original_id]
            assert np.linalg.norm(agent.body.center-[row['x'], row['y']]) == 0
    for t in (-.01, max(scene.times.values())+.01):
        try:
            env.collision_background(t)
        except ValueError:
            pass
        else:
            raise AssertionError('Background extrapolated outside finite record')
    baseline_contacts = []
    # Independent diagnostic, same <=0.01s collision sampling as the executor.
    for i in range(913):
        now = i*.01
        er = scene.row_at(EGO, now)
        state = EgoState(er['x'], er['y'], er['speed'], er['yaw_proxy_rad'])
        _, hits = env.evaluate(state, now, 1e-6)
        if hits:
            baseline_contacts.append(dict(time_s=now, hits=hits)); break
    checks.update(source_background_replay_exact=True, no_ego_duplication=True,
        no_background_extrapolation=not scene.continuation_manifest['enabled'],
        no_unconfigured_background_extrapolation=True,
        baseline_first_sampled_overlap=baseline_contacts[0] if baseline_contacts else None,
        baseline_collision_semantics='Interpolated OBB positive area>1e-6m2 at0.01s; no continuous sweep proof',
        initial_speed_preserved_mps=build['initial'].v, original_JH_speed_domain_mps=10.,
        new_engineering_speed_domain_mps=build['vehicle']['maximum_speed_mps'],
        control_step_s=config['control_step_s'], planning_period_s=config['planning_period_s'],
        inherited_horizon_s=build['wi']['planner_parameters']['N']*build['wi']['planner_parameters']['dt'],
        scene_specific_wait_schedule_removed='wait_boundary_schedule' not in build['cfg'],
        goal_full_vehicle_inside_corridor=None, passed=True, solver_started=False)
    goal = build['task']['goal']
    grow = dict(original_id=EGO, x=goal['center_x_m'], y=goal['center_y_m'], yaw_proxy_rad=goal['heading_rad'],
                length=4.8, width=1.8, **{'class': 'car'})
    area = body_for(grow, scene.visibility_config).polygon.difference(build['corridor']).area
    if area > 1e-6:
        raise ValueError('B04 goal vehicle footprint outside lanelet corridor')
    checks['goal_full_vehicle_inside_corridor'] = True
    checks['planning_scene_roundtrip'] = export_planning_scene(build, config, out/'planning_scene.xml')
    save(out/'preflight.json', checks)
    save(out/'baseline_collision_check.json', dict(first_sampled_overlap=baseline_contacts,
        terminal_contact_in_source='INHERITED_FITTING_CONDITION_NOT_INDEPENDENT_ACCURACY_EVIDENCE'))
    return checks


def audit_result(build, config, result, out):
    from planning_control.jh_bicycle_planner import rollout_bicycle
    from planning_control.jh_legacy_planner import legal_predictions
    maximum_dynamics_error = 0.
    with gzip.open(out/'controller_inputs.jsonl.gz', 'rt', encoding='utf-8') as f:
        packets = [json.loads(line) for line in f]
    assert len(packets) == len(result['controls'])
    for packet in packets:
        now = packet['source_time_s']
        for d in packet['current_measurements']:
            assert d['measurement_time_s'] <= now+1e-8 and d['original_id'] != EGO
        for track in packet['tracks']:
            assert track['last_measurement']['measurement_time_s'] <= now+1e-8
            assert track['last_measurement']['original_id'] != EGO
        assert set(packet) == {'control_index', 'scene_uid', 'ego', 'source_time_s', 'sim_time_s',
                               'source_left_frame', 'current_measurements', 'tracks'}
    for c in result['controls']:
        before, after = EgoState(**c['before_state']), EgoState(**c['after_state'])
        # Single substep independent numeric bicycle kernel, no source ego route/states.
        numeric = rollout_bicycle(before, [[after.a, after.steering]], c['dt_s'], c['dt_s'], build['vehicle'])['states'][-1]
        actual = [after.x, after.y, after.v, after.phi, after.steering, after.slip_angle, after.a]
        maximum_dynamics_error = max(maximum_dynamics_error, float(np.max(abs(np.array(numeric)-actual))))
    if maximum_dynamics_error > 1e-6:
        raise AssertionError('Independent bicycle propagation mismatch')
    assert all(p['forbidden_call_count'] == 0 for p in result['plans'])
    assert result['summary']['background_unchanged']
    assert result['summary']['control_steps'] > 0
    has_plans=result['summary']['planning_cycles']>0
    if not has_plans:
        # A genuine all-reference-failure recovery test is recordable, but must
        # not be labelled as a successful normal NLP closed loop.
        assert build['cfg'].get('failure_recovery',{}).get('enabled')
        assert result['summary'].get('planning_transport_errors',0)>0
        assert all(c.get('recovery_active') and c.get('recovery_trigger',{}).get('kind')=='PLANNING_FAILURE'
            for c in result['controls'])
    first = result['states'][0]
    assert abs(first['speed_mps']-build['initial'].v) < 1e-10
    return dict(passed=True, real_nlp_closed_loop=has_plans, recovery_only=not has_plans,
        normal_planning_cycles=result['summary']['planning_cycles'],
        failed_planning_requests=result['summary'].get('planning_transport_errors',0),
        methods_run=[config.get('method', 'full')],
        source_ego_not_used_as_controller_reference=build['task'].get('soft_reference_route') is None,
        R0_spatial_route_is_explicit_offline_scenario_input=build['task'].get('soft_reference_route') is not None,
        source_ego_timed_trajectory_not_tracking_reference=True,
        legal_observation_packet_whitelist=True, no_future_measurements=True,
        maximum_independent_dynamics_residual=maximum_dynamics_error, background_unchanged=True,
        initial_speed_not_clipped=True, control_packets_audited=len(packets),
        task_success=bool(result['summary']['task_completed']),
        no_effectiveness_or_safety_claim=True, accuracy_validated=False)


def draw(build, result, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 6))
    for lane in build['scene'].source_scenario.lanelet_network.lanelets:
        for edge in (lane.left_vertices, lane.right_vertices):
            ax.plot(edge[:, 0], edge[:, 1], color='.65', lw=.6)
    for oid, color, label in [(EGO, '.4', 'Original EGO (model)'), (TARGET, '#d97706', 'Bicycle5002'),
                               (OCCLUDER, '#64748b', 'BG5003'), ('5004', '#a78bfa', 'BG5004')]:
        track = build['scene'].tracks[oid]
        mask = track.times >= build['task']['start_time_s']-1e-8
        ax.plot(track.xy[mask, 0], track.xy[mask, 1], color=color, lw=1., label=label)
    ax.plot([s['x_m'] for s in result['states']], [s['y_m'] for s in result['states']],
            color='#0284c7', lw=2., label='Controlled EGO / '+build['method_definition']['method_key'])
    for s in (result['states'][0], result['states'][-1]):
        row = dict(original_id=EGO, x=s['x_m'], y=s['y_m'], yaw_proxy_rad=s['body_yaw_model_rad'],
                   length=4.8, width=1.8, **{'class': 'car'})
        xy = np.array(body_for(row, build['scene'].visibility_config).polygon.exterior.coords)
        ax.plot(xy[:, 0], xy[:, 1], color='#0284c7', lw=1.)
    controlled_x = [s['x_m'] for s in result['states']]
    ax.set(xlim=(-2, max(75., max(controlled_x)+8.)), ylim=(-20, max(25., result['states'][0]['y_m']+8.)),
           xlabel='Local x / m', ylabel='Local y / m',
           title='Sixian finite-horizon integration (model candidate, not ground truth)')
    ax.set_aspect('equal'); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out/'trajectory_check.png', dpi=160); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'config.json')
    parser.add_argument('--method', choices=METHOD_KEYS)
    parser.add_argument('--output', type=Path, help='Fresh directory inside scene_geometry/runs')
    parser.add_argument('--run', action='store_true', help='Start ONE real selected-method NLP loop; default preflight only')
    args = parser.parse_args(argv)
    config = read_json(args.config)
    config['method'] = args.method or config.get('method', 'full')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    out = HERE/'runs'/('closed_loop_' if args.run else 'preflight_')
    out = args.output.resolve() if args.output else out.with_name(out.name+stamp)
    if not out.resolve().is_relative_to(HERE/'runs'):
        raise ValueError('Output must be a fresh directory inside scene_geometry/runs')
    out.mkdir(parents=True, exist_ok=False)
    print('OUTPUT='+str(out), flush=True)
    worker = bridge = None
    try:
        build = construct(config)
        protected = source_manifest(build); save(out/'protected_inputs_before.json', protected)
        save(out/'config.json', config); save(out/'worker_initialization_sent.json', build['wi'])
        save(out/'frozen_task.json', build['task'])
        save(out/'method_definition.json', build['method_definition'])
        save(out/'background_continuation.json', build['scene'].continuation_manifest)
        snapshot = out/'integration_source_snapshot'; snapshot.mkdir()
        snapshot_files = ['scene_adapter.py', 'run_integration.py', 'test_adapter.py', 'summarize_run.py']
        for name in snapshot_files:
            (snapshot/name).write_bytes((HERE/name).read_bytes())
        if build['cfg'].get('route_speed_profile',{}).get('enabled'):
            for name in ('route_speed_reference.py','jh_bicycle_planner.py','jh_legacy_planner.py','paper_risk_inference.py'):
                (snapshot/('planning_control__'+name)).write_bytes((ROOT/'planning_control'/name).read_bytes())
        if build['cfg'].get('explicit_clearance_release',{}).get('enabled'):
            (snapshot/'planning_control__explicit_clearance_release.py').write_bytes((ROOT/'planning_control/explicit_clearance_release.py').read_bytes())
        if build['cfg'].get('backup_speed_policy',{}).get('enabled'):
            for name in ('backup_speed_policy.py','jh_four_method_risk.py'):
                (snapshot/('planning_control__'+name)).write_bytes((ROOT/'planning_control'/name).read_bytes())
        save(snapshot/'config.json', config)
        save(out/'integration_source_fingerprints.json', {p.name: digest(p) for p in snapshot.iterdir()})
        preflight(build, config, out)
        memory, measurements, history, engine, paths = warm_history(build, config)
        save(out/'hypothetical_paths.json', paths)
        save(out/'history_measurements.json', measurements); save(out/'history_visibility.json', history)
        save(out/'fresh_initial_risk.json', engine.planner_context() if engine.latest is not None else
            dict(status='AWAIT_FIRST_CURRENT_SENSOR_UPDATE', initial_path_beliefs=engine.previous,
                 fabricated_history=False, history_frames=0))
        if args.run:
            worker = PlannerWorker(build['cfg'], out, build['wi'])
            save(out/'planner_worker_identity.json', worker.identity)
            assert worker.identity['actual_classes']['optimizer'] == 'JHBicycleSolver'
            enabled = build['cfg']['enable_hocbf']
            if enabled:
                for op in ('initialize_hocbf', 'initialize_hocbf_forecast'):
                    save(out/(op+'.json'), worker.request(dict(op=op, parameters=build['hocbf_request']['parameters'])))
                bridge = OriginalHOCBFExecution(worker, build['vehicle'], build['hocbf_request'])
            with hocbf_recovery_wiring(enabled):
                result = run(build['scene'], build['route'], build['env'], {}, build['jh'], build['cfg'],
                    build['vehicle'], build['task'], build['initial'], build['start_step'], memory, history, out,
                    worker, build['legacy_policy'], risk_engine=engine, execution_filter=bridge,
                    case_context=dict(ego_id=EGO, target_id=TARGET, occluder_id=OCCLUDER,
                                      case_id='Sixian finite-horizon integration', source_gap_tolerance_s=1e-8))
            save(out/'hocbf_backend_counts.json', worker.request(dict(op='hocbf_statistics')))
            save(out/'integration_validation.json', audit_result(build, config, result, out))
            if config.get('generate_figures',True):
                draw(build, result, out)
        changed = [p for p, old in protected.items() if digest(p) != old]
        save(out/'protected_inputs_after.json', dict(changed=changed, checked=len(protected), passed=not changed))
        if changed:
            raise AssertionError('Protected source/input changed')
        save(out/'status.json', dict(status='COMPLETE', solver_started=args.run, integration_run=args.run,
            history_frames=len(history), hypothetical_paths=len(paths),
            requested_window_s=[config['takeover_s'], config['deadline_s']],
            background_continuation=build['scene'].continuation_manifest['enabled'],
            method_key=config['method'],
            summary_file='summary.json' if args.run else None, accuracy_validated=False))
        print('COMPLETE '+str(out), flush=True)
    except Exception as exc:
        (out/'exception.txt').write_text(traceback.format_exc(), encoding='utf-8')
        save(out/'status.json', dict(status='FAILED', error=repr(exc), solver_requested=args.run))
        raise
    finally:
        with gzip.open(out/'hocbf_events.jsonl.gz', 'wt', encoding='utf-8') as f:
            for event in ([] if bridge is None else bridge.events):
                f.write(json.dumps(event, ensure_ascii=False, allow_nan=False)+'\n')
        if worker is not None:
            worker.close()
    return out


if __name__ == '__main__':
    main()
