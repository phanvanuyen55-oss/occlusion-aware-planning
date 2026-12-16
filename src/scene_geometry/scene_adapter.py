"""Read-only Sixian input bridge; algorithm modules remain in the parent project."""
from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely.geometry import LineString, Point, shape
from shapely.ops import unary_union
from commonroad.common.file_reader import CommonRoadFileReader

from datasets.visibility_2d import Body, VisibilityConfig
from datasets.jh_closed_loop_scene import ReplayEnvironment
from planning_control.controlled_ego_336 import SpatialRoute, initialize_ego, wrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EGO, TARGET, OCCLUDER = '5001', '5002', '5003'
METHOD_KEYS = ('reactive_only', 'worst_case_hidden', 'no_hocbf', 'full')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def method_definition(config):
    key = config.get('method', 'full')
    if key not in METHOD_KEYS:
        raise ValueError('Unknown four-method key: '+str(key))
    template = ROOT/config['template']
    path = template.parents[2]/'method_definitions.json'
    definition = next(d for d in read_json(path) if d['method_key'] == key)
    result=dict(definition, definition_source=str(path), definition_sha256=digest(path),scene_target_original_id=TARGET)
    if key=='reactive_only':
        result.update(implementation='REACTIVE_NORMAL_ONLY_V2',exploration_backup='ONE_NORMAL_BRANCH_NO_HIDDEN_BACKUP',
            hidden_inference_called=False,hidden_implicit_cost_enabled=False,extra_visible_policy_enabled=False,
            call_chain='Neutral risk clock -> normal-only bicycle CV/OBB NLP -> common tracker -> common execution checks/recovery -> propagate',
            adaptation_notes='One common normal branch; no hidden hypotheses/evidence/cost/backup or legacy visible-VRU policy override. Lawful observation memory and CV/OBB avoidance retained.')
    return result


def body_for(row, visibility):
    return Body.rectangle(int(row['original_id']), (row['x'], row['y']),
                          row['yaw_proxy_rad'], row['length'], row['width'], visibility,
                          original_id=row['original_id'], namespace='vehicle', agent_type=row['class'])


def frozen_soft_route(specification, scene, default_route):
    """Load an explicitly selected timeless XY guide without editing the map."""
    fields = {'mode', 'geometry', 'provenance', 'expected_sha256'}
    if (set(specification) != fields or
            specification['mode'] != 'FROZEN_XY_REFERENCE_V1' or
            set(specification['expected_sha256']) != {'geometry', 'provenance'}):
        raise ValueError('Unsupported frozen soft-reference specification')
    paths = {}
    for name in ('geometry', 'provenance'):
        path = (HERE/specification[name]).resolve()
        if not path.is_relative_to(HERE) or digest(path) != specification['expected_sha256'][name]:
            raise ValueError('Soft-reference path/hash mismatch: '+name)
        paths[name] = path
    geometry = read_json(paths['geometry'])
    if (set(geometry) != {'schema_version', 'coordinate_reference', 'points_xy_m'} or
            geometry['schema_version'] != 'SIXIAN_SOFT_REFERENCE_XY_V1' or
            geometry['coordinate_reference'] != 'EXISTING_LOCAL_METRE_COORDINATES'):
        raise ValueError('Soft reference must contain only declared spatial XY geometry')
    route = SpatialRoute(geometry['points_xy_m'])
    if (not route.line.is_simple or
            np.linalg.norm(np.array(route.points[0])-default_route.points[0]) > 1e-6 or
            np.linalg.norm(np.array(route.points[-1])-default_route.points[-1]) > 1e-6):
        raise ValueError('Soft reference must be simple and preserve route endpoints')
    provenance = read_json(paths['provenance'])
    if (provenance['source_xml_sha256'] != scene.adapter_checks['input_sha256']['xml'] or
            provenance['source_csv_sha256'] != scene.adapter_checks['input_sha256']['csv'] or
            provenance['VRU_used_for_construction'] is not False or
            provenance['source_times_or_speeds_in_route'] is not False):
        raise ValueError('Soft-reference source/provenance mismatch')
    scene.paths.update({'soft_route_'+name: path for name, path in paths.items()})
    return route, dict(mode=specification['mode'], geometry=str(paths['geometry']),
        provenance=str(paths['provenance']), input_sha256=specification['expected_sha256'],
        basis=provenance['basis'], geometry_has_source_times_or_speeds=False,
        diagnostics=route.diagnostics)


class SixianScene:
    """Truth-side records only. Controller receives sensed Detection packets."""
    sensor_namespace_prefix = 'Sixian_'
    first_frame = 0

    def __init__(self, config, visibility):
        self.cfg = config
        self.visibility_config = visibility
        self.paths = {key: Path(config['scene_root']) / config[key] for key in ('xml', 'csv', 'ancillary')}
        for key, wanted in config['expected_sha256'].items():
            if digest(self.paths[key]) != wanted:
                raise ValueError(f'{key} input fingerprint changed')
        self.source_scenario, self.old_planning_problems = CommonRoadFileReader(str(self.paths['xml'])).open()
        self.dt = float(self.source_scenario.dt)
        if abs(self.dt - config['source_dt_s']) > 1e-12:
            raise ValueError('Unexpected source time step')
        if {o.obstacle_id for o in self.source_scenario.dynamic_obstacles} != {5001, 5002, 5003, 5004}:
            raise ValueError('Wrong scene actor set')
        expected_lanelets=config.get('expected_lanelet_count',7)
        if len(self.source_scenario.lanelet_network.lanelets) != expected_lanelets:
            raise ValueError('Wrong lanelet count')
        self.uid = str(self.source_scenario.scenario_id)+'__MODEL_CANDIDATE_NOT_GROUND_TRUTH'
        self.ids = {str(i): i for i in (5001, 5002, 5003, 5004)}
        self.frames, self.times = {}, {}
        maximum = dict(position_m=0., speed_mps=0., heading_rad=0., velocity_speed_mps=0.)
        sources = {}
        with self.paths['csv'].open(encoding='utf-8-sig', newline='') as f:
            source_rows = list(csv.DictReader(f))
        for r in source_rows:
            step, oid, now = int(r['frame']), r['obstacle_id'], float(r['time_s'])
            if abs(now - step*self.dt) > 1e-9 or not 0 <= step <= 228:
                raise ValueError('Unexpected source time mapping')
            if oid not in self.ids or oid in self.frames.get(step, {}):
                raise ValueError('Duplicate or unexpected actor record')
            obstacle = self.source_scenario.obstacle_by_id(int(oid))
            st = obstacle.state_at_time(step)
            if st is None:
                raise ValueError('Missing XML actor state')
            x, y, vx, vy, yaw, speed = [float(r[k]) for k in
                ('x_m', 'y_m', 'vx_mps', 'vy_mps', 'orientation_rad', 'speed_mps')]
            if not np.isfinite([x, y, vx, vy, yaw, speed]).all() or speed < 0:
                raise ValueError('Invalid state')
            maximum['position_m'] = max(maximum['position_m'], float(np.linalg.norm(st.position-[x, y])))
            maximum['speed_mps'] = max(maximum['speed_mps'], abs(float(st.velocity)-speed))
            maximum['heading_rad'] = max(maximum['heading_rad'], abs(wrap(float(st.orientation)-yaw)))
            maximum['velocity_speed_mps'] = max(maximum['velocity_speed_mps'], abs(math.hypot(vx, vy)-speed))
            if r['is_new_observation'].lower() != 'false':
                raise ValueError('Input provenance contract changed')
            row = dict(original_id=oid, x=x, y=y, vx=vx, vy=vy, yaw_proxy_rad=yaw,
                       speed=speed, length=float(obstacle.obstacle_shape.length),
                       width=float(obstacle.obstacle_shape.width),
                       **{'class': 'bicycle' if oid == TARGET else 'car'},
                       state_source=r['state_source'], is_new_observation=False)
            self.frames.setdefault(step, {})[oid] = row
            self.times[step] = now
            sources[r['state_source']] = sources.get(r['state_source'], 0) + 1
        if len(source_rows) != 916 or set(self.frames) != set(range(229)) or any(set(v) != set(self.ids) for v in self.frames.values()):
            raise ValueError('Expected four complete 229-state trajectories')
        if max(maximum.values()) > config['xml_rounding_tolerance']:
            raise ValueError(f'CSV/XML mismatch beyond serialization tolerance: {maximum}')
        self.tracks = {oid: SimpleNamespace(times=np.array(list(self.times.values())),
            frames=np.arange(229), xy=np.array([[self.frames[k][oid]['x'], self.frames[k][oid]['y']] for k in range(229)]))
            for oid in self.ids}
        self.lifetimes = {oid: dict(first_time_s=0., last_time_s=9.12, classes=self.frames[0][oid]['class']) for oid in self.ids}
        self.planning_scenario = deepcopy(self.source_scenario)
        self.planning_scenario.remove_obstacle(self.planning_scenario.obstacle_by_id(5001))
        ancillary = read_json(self.paths['ancillary'])['features']
        self.green_belt = shape(next(f['geometry'] for f in ancillary if
            f['properties'].get('id') == 'E08' and f['properties'].get('role') == 'non_drivable_green_belt'))
        self.adapter_checks = dict(rows=916, actors=4, lanelets=expected_lanelets, steps=229, dt_s=self.dt,
            maximum_csv_xml_residual=maximum, source_counts=sources, coordinate_transform='IDENTITY_ALREADY_METRES',
            velocity_units='m/s', orientation_units='rad', reference_point='GEOMETRY_CENTER',
            planning_background_ids=[o.obstacle_id for o in self.planning_scenario.dynamic_obstacles],
            input_sha256={k: digest(v) for k, v in self.paths.items()}, accuracy_validated=False)
        self.continuation_manifest = self.extend_background(config.get('background_continuation'))
        self.adapter_checks.update(background_continuation=self.continuation_manifest,
            simulation_steps=len(self.times), simulation_end_s=max(self.times.values()))

    def extend_background(self, policy):
        """Optional finite, explicitly synthetic continuation; source EGO ends9.12s."""
        source_end = 228*self.dt
        if policy is None:
            return dict(enabled=False, source_end_s=source_end, simulation_end_s=source_end)
        if (set(policy) != {'model', 'end_time_s', 'basis'} or
            policy['model'] != 'LAST_RECORDED_STATE_CV_FIXED_YAW' or not policy['basis'].strip()):
            raise ValueError('Unsupported or undocumented background continuation')
        end = float(policy['end_time_s'])
        last_step = round(end/self.dt)
        if not source_end < end <= 20. + 1e-9 or abs(last_step*self.dt-end) > 1e-9:
            raise ValueError('Finite continuation must be grid aligned and end no later than20s')
        from commonroad.scenario.state import CustomState
        from commonroad.scenario.trajectory import Trajectory
        from commonroad.prediction.prediction import TrajectoryPrediction
        anchors = {oid: dict(self.frames[228][oid]) for oid in (TARGET, OCCLUDER, '5004')}
        for step in range(229, last_step+1):
            now = step*self.dt
            self.times[step], self.frames[step] = now, {}
            for oid, anchor in anchors.items():
                row = dict(anchor)
                row.update(x=anchor['x']+anchor['vx']*(now-source_end),
                           y=anchor['y']+anchor['vy']*(now-source_end),
                           state_source='synthetic_last_state_cv_fixed_yaw', is_new_observation=False)
                self.frames[step][oid] = row
        for oid in anchors:
            obstacle = self.planning_scenario.obstacle_by_id(int(oid))
            states = list(obstacle.prediction.trajectory.state_list)
            states += [CustomState(time_step=k, position=np.array([self.frames[k][oid]['x'], self.frames[k][oid]['y']]),
                orientation=self.frames[k][oid]['yaw_proxy_rad'], velocity=self.frames[k][oid]['speed'])
                for k in range(229, last_step+1)]
            obstacle.prediction = TrajectoryPrediction(Trajectory(1, states), obstacle.obstacle_shape)
            steps = [k for k in self.times if oid in self.frames[k]]
            self.tracks[oid] = SimpleNamespace(times=np.array([self.times[k] for k in steps]),
                frames=np.array(steps), xy=np.array([[self.frames[k][oid]['x'], self.frames[k][oid]['y']] for k in steps]))
            self.lifetimes[oid]['last_time_s'] = end
        self.uid += f'__SYNTHETIC_BACKGROUND_CV_TO_{end:g}S'
        return dict(enabled=True, model=policy['model'], basis=policy['basis'],
            source_end_s=source_end, simulation_end_s=end, actor_ids=list(anchors),
            synthetic_frames_per_actor=last_step-228, ego_reference_extended=False,
            velocity_rule='Hold last recorded vx/vy, x=x_end+vx*elapsed, y=y_end+vy*elapsed',
            orientation_rule='Hold last recorded body/model yaw; no inferred future turn',
            anchors=anchors, independent_accuracy_validated=False)

    def original_frame_id(self, step):
        return int(step)

    def presence(self, oid, step):
        return 'observed' if oid in self.frames.get(step, {}) else 'absent'

    def background(self, step, excluded=()):
        return {int(oid): SimpleNamespace(body=body_for(row, self.visibility_config), vx=row['vx'], vy=row['vy'])
                for oid, row in self.frames[step].items() if oid not in excluded}

    def row_at(self, oid, time_s):
        final_step = int(self.tracks[oid].frames[-1])
        if time_s < -1e-9 or time_s > final_step*self.dt + 1e-9:
            raise ValueError('No background continuation, hold-last or extrapolation is defined')
        value = min(float(final_step), max(0., time_s/self.dt))
        lo = min(final_step-1, int(math.floor(value))); alpha = value-lo
        a, b = self.frames[lo][oid], self.frames[lo+1][oid]
        row = dict(a)
        for name in ('x', 'y', 'vx', 'vy', 'speed'):
            row[name] = a[name]*(1-alpha)+b[name]*alpha
        row['yaw_proxy_rad'] = a['yaw_proxy_rad']+alpha*wrap(b['yaw_proxy_rad']-a['yaw_proxy_rad'])
        return row


class SixianEnvironment(ReplayEnvironment):
    @lru_cache(maxsize=96)
    def collision_background(self, time_s):
        return [(oid, body_for(self.scene.row_at(oid, time_s), self.cfg).polygon,
                 abs(time_s/self.scene.dt-round(time_s/self.scene.dt)) > 1e-7)
                for oid in (TARGET, OCCLUDER, '5004')]


def construct(config):
    """Clone numeric algorithm options, replace all scene-specific bindings."""
    visible_weight = None
    if 'w_vis' in config:
        value = config['w_vis']
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('w_vis must be a finite nonnegative number')
        visible_weight = float(value)
    template = ROOT / config['template']
    frozen = read_json(template / 'frozen_config.json')
    definition = method_definition(config)
    visibility = VisibilityConfig.from_dict(frozen['visibility_config'])
    scene = SixianScene(config, visibility)
    route_ids = config['route_lanelet_ids']
    lanes = [scene.source_scenario.lanelet_network.find_lanelet_by_id(i) for i in route_ids]
    for a, b in zip(lanes[:-1], lanes[1:]):
        if b.lanelet_id not in a.successor or np.linalg.norm(a.center_vertices[-1]-b.center_vertices[0]) > 1e-5:
            raise ValueError('Disconnected static lanelet route')
    route = SpatialRoute(np.vstack([l.center_vertices for l in lanes]))
    soft_route_manifest = None
    if config.get('soft_reference_route') is not None:
        route, soft_route_manifest = frozen_soft_route(config['soft_reference_route'], scene, route)
    corridor = unary_union([l.polygon.shapely_object for l in lanes]).difference(scene.green_belt).buffer(0)
    corridor_basis='Union of declared ego lanelets minus E08; local/inferred map, not complete surveyed road'
    corridor_inputs={}
    if config.get('hard_corridor') is not None:
        hard=config['hard_corridor']
        if set(hard)!={'mode','geometry','junction','provenance','expected_sha256'} or hard['mode']!='CAD_JUNCTION_AND_CONFIRMED_ARMS_V1':
            raise ValueError('Unsupported static hard-corridor specification')
        for name in ('geometry','junction','provenance'):
            path=(HERE/hard[name]).resolve()
            if not path.is_relative_to(HERE) or digest(path)!=hard['expected_sha256'][name]:
                raise ValueError('Hard-corridor path/hash mismatch: '+name)
            corridor_inputs['hard_corridor_'+name]=path
        corridor=shape(read_json(corridor_inputs['hard_corridor_geometry'])['features'][0]['geometry'])
        provenance=read_json(corridor_inputs['hard_corridor_provenance'])
        if not provenance['no_R0_or_VRU_trajectory_read']:raise ValueError('Hard domain must come from static CAD inputs')
        for path,expected in provenance['static_source_sha256'].items():
            source=(HERE/Path(path)).resolve()
            if not source.is_relative_to(HERE) or digest(source)!=expected:raise ValueError('CAD corridor source changed')
            corridor_inputs['hard_source_'+source.name]=source
        scene.paths.update(corridor_inputs)
        corridor_basis='CAD central shared junction plus confirmed E06 inlet/B04 outlet; virtual1101 is a soft guide only'
    if not corridor.is_valid:
        raise ValueError('Invalid drivable corridor')
    vehicle = deepcopy(frozen['vehicle'])
    vehicle['maximum_speed_mps'] = config['ego_speed_domain_mps']
    vehicle['model'] = 'GEOMETRY_CENTRE_BICYCLE; inherited L=2.8m, lr/L=0.5 are unmeasured assumptions'
    matches = [k for k, t in scene.times.items() if abs(t-config['takeover_s']) < 1e-8]
    if (len(matches) != 1 or EGO not in scene.frames[matches[0]] or
        not config['takeover_s'] < config['deadline_s'] <= max(scene.times.values()) + 1e-9 or
        abs(config['deadline_s']/scene.dt-round(config['deadline_s']/scene.dt)) > 1e-8):
        raise ValueError('Takeover/deadline must lie on finite source window')
    start = matches[0]
    row = scene.frames[start][EGO]
    initial = initialize_ego(row['x'], row['y'], row['vx'], row['vy'], row['yaw_proxy_rad'],
                             row['length'], row['width'], route, vehicle)
    if initial.v > vehicle['maximum_speed_mps']:
        raise ValueError('Source initial speed exceeds configured physical model domain; never clip it')
    if body_for(row, visibility).polygon.difference(corridor).area > 1e-6:
        raise ValueError('Initial ego OBB outside lanelet corridor')
    exit_line = LineString(lanes[-1].center_vertices)
    goal_station = float(config['goal_distance_into_exit_m'])
    if not 3. < goal_station < exit_line.length-3.:
        raise ValueError('Goal must be inside the B04 exit')
    gp = exit_line.interpolate(goal_station)
    ga, gb = exit_line.interpolate(goal_station-.5), exit_line.interpolate(goal_station+.5)
    heading = math.atan2(gb.y-ga.y, gb.x-ga.x)
    from experiments.sixian_pass_through import task_mode, PASS_THROUGH_MODE
    pass_through = task_mode(config) == PASS_THROUGH_MODE
    arrival_speed = config.get('goal_max_arrival_speed_mps',config['reference_speed_mps'])
    if pass_through:
        if abs(arrival_speed-vehicle['maximum_speed_mps']) > 1e-10:
            raise ValueError('Pass-through task uses the physical speed domain; no lower arrival-speed cap')
    goal = dict(center_x_m=gp.x, center_y_m=gp.y, heading_rad=heading, radius_m=1.0,
                heading_tolerance_rad=math.radians(20), minimum_arrival_speed_mps=.5,
                maximum_arrival_speed_mps=arrival_speed, reference_point='MODEL_GEOMETRY_CENTER',
                source='STATIC_B04_LANELET_1201_15M_INSIDE_EXIT_NOT_ACCIDENT_ENDPOINT')
    if pass_through:
        goal.update(evaluation_mode=PASS_THROUGH_MODE,
            position_rule='CENTRE_CROSSES_B04_SECTION_WITHIN_LATERAL_TOLERANCE',
            speed_rule='FORWARD_MOTION_WITHIN_PHYSICAL_DOMAIN; no terminal slowdown')
    task = dict(goal=goal, assumed_corridor=dict(wkt=corridor.wkt, lanelet_ids=route_ids,
                basis=corridor_basis),
                offline_interaction_region_wkt=lanes[-2].polygon.shapely_object.wkt,
                scene_uid=scene.uid, initial_state=asdict(initial), start_time_s=config['takeover_s'],
                task_deadline_original_time_s=config['deadline_s'],
                goal_reachability_within_recording='NOT_REQUIRED_OR_ASSERTED; finite horizon integration only')
    if corridor_inputs:
        task['assumed_corridor']['static_input_sha256']={str(p):digest(p) for p in corridor_inputs.values()}
    if soft_route_manifest is not None:
        task['soft_reference_route'] = soft_route_manifest
    cfg = deepcopy(frozen['request'])
    for key in ('jh_config', 'accepted_task', 'legacy_parameters', 'legacy_frozen_config', 'override_basis',
                'selection', 'task_scope', 'wait_boundary_schedule', 'legacy_planner_overrides'):
        cfg.pop(key, None)
    cfg.update(name='Sixian '+definition['method']+' / finite horizon integration',
               enable_hocbf=definition['enable_hocbf'], reactive_only=definition['reactive_only'],
               worst_case_hidden_risk=definition['worst_case_hidden_risk'],
               enable_occluder_abnormal_evidence=definition['enable_occluder_abnormal_evidence'],
               planning_period_s=config['planning_period_s'],
               worker_transport_timeout_s=120., worker_script=str(ROOT/'scripts/jh_legacy_hocbf_worker.py'),
               visibility_config=asdict(visibility))
    cfg['strategy']['legacy_explicit_target_original_id'] = TARGET
    cfg['strategy']['single_target_interface_basis'] = 'Designated bicycle5002 from lawful observations only'
    cfg['strategy']['basis'] = 'Inherited selected-trajectory tracker, explicit strategy and jerk; no reference-ego trajectory tracking'
    cfg['nlp_actor_selection'].update(ego_original_id=EGO, ego_namespace='Sixian_vehicle')
    cfg['background_ablation'] = dict(label='Sixian three unmodified open-loop background actors',
        excluded_original_ids=[], source_scene_uid=scene.uid, selection_rule='KEEP_ALL_THREE_BACKGROUND_ACTORS')
    cfg['prediction_occupancy_metadata'] = dict(adapter='sixian_commonroad_csv_v1', reference_point='GEOMETRY_CENTER',
        dimension_source='USER_SPECIFIED_XML_RECTANGLES', heading_source='CURRENT_LAST_LAWFUL_DETECTION',
        angle_semantics='MODELLED_BODY_YAW_RADIANS; not measured truth')
    for key in ('baseline_output', 'baseline_source_snapshot', 'equivalence_tolerances'):
        cfg['performance'].pop(key, None)
    cfg['performance']['basis'] = 'Inherited eight-slot NLP; only lawful observations enter slots'
    cfg['speed_constraint_policy'].update(reference_speed_mps=config['reference_speed_mps'],
        policy_speed_limit_mps=config['ego_speed_domain_mps'], physical_speed_limit_mps=config['ego_speed_domain_mps'])
    cfg['speed_constraint_policy']['sources'] = dict(reference=f"Explicit scene reference speed {config['reference_speed_mps']:g}m/s; not initial speed or a forced executed speed",
        policy='22m/s engineering model domain; no verified scene speed restriction available',
        physical='22m/s explicit NEW integration assumption; JH10m/s incompatible with source14m/s',
        initial_acceleration='0m/s2 initialization assumption, not measured or back-differenced truth',
        previous_control='NO_PREVIOUS_EXECUTED_CONTROL; zero initial acceleration assumption')
    cfg['kinematic_consistency']['integration_step_s'] = config['control_step_s']
    cfg['candidate_validation']['sampling_step_s'] = config['control_step_s']
    cfg['execution_validation']['horizon_s'] = config['planning_period_s']
    risk_config = deepcopy(frozen['risk_inference_config'])
    risk_config.update(initialization_rule='Fresh zero memory; process legal synthetic visible history in timestamp order',
        history_rule='Only current visible synthetic observations; backwards differences, original0.06s gap rule',
        geometry_rule_source='Artificial transverse strips of static lanelet route; no VRU truth/path or event times')
    if soft_route_manifest is not None:
        risk_config['geometry_rule_source'] = ('Artificial transverse strips of the frozen R0-based spatial guide; '
            'R0 XY is an offline route-design input, no source times/speeds or VRU future path enters the hypotheses')
    planner = deepcopy(frozen['planner']); planner['v_limit'] = config['reference_speed_mps']
    if visible_weight is not None:
        # The existing normal/backup explicit cost is 10*w_exp*sum(exp(...)).
        # Expose its effective amplitude directly, preserving all other terms.
        planner['w_exp'] = visible_weight / 10.0
        cfg['w_vis'] = visible_weight
    if config.get('explicit_clearance_release',{}).get('enabled'):
        from planning_control.explicit_clearance_release import resolve as resolve_clearance
        cfg['explicit_clearance_release']=resolve_clearance(config['explicit_clearance_release'],cfg)
    if config.get('route_speed_profile',{}).get('enabled'):
        from planning_control.route_speed_reference import resolve as resolve_route_speed,USER_FIELDS
        from types import SimpleNamespace
        if set(config['route_speed_profile'])!=USER_FIELDS:
            raise ValueError('Use only declared route-speed profile options; goal is derived from the frozen task')
        options=dict(config['route_speed_profile'],goal_station_m=float(route.line.project(gp)),
                     goal_speed_mps=config['reference_speed_mps'] if pass_through else goal['maximum_arrival_speed_mps'])
        if pass_through:options['goal_terminal_mode']='PASS_THROUGH_V1'
        cfg['route_speed_profile']=resolve_route_speed(options,vehicle,SimpleNamespace(**planner),cfg)
    if config.get('backup_speed_policy',{}).get('enabled'):
        from planning_control.backup_speed_policy import resolve as resolve_backup_speed
        cfg['backup_speed_policy']=resolve_backup_speed(config['backup_speed_policy'],cfg)
    wi = dict(route_points=route.points, corridor_wkt=corridor.wkt, vehicle=vehicle,
              planner_parameters=planner, explicit_parameters=frozen['worker_initialization']['explicit_parameters'], config=cfg)
    jh = dict(task=dict(maximum_duration_s=config['deadline_s']-config['takeover_s'],
        collision_area_tolerance_m2=1e-6, control_step_s=config['control_step_s'], visible_confirmation_frames=3),
        goal=dict(minimum_obb_clearance_from_intersection_m=.1), corridor=dict(containment_tolerance_m2=1e-6))
    return dict(scene=scene, env=SixianEnvironment(scene, EGO), route=route, corridor=corridor,
        initial=initial, start_step=start, vehicle=vehicle, task=task, cfg=cfg, wi=wi, jh=jh,
        risk_config=risk_config, hocbf_request=dict(read_json(template/'hocbf_request.json'), designated_original_id=TARGET),
        legacy_policy=frozen['legacy_policy'], template=template, method_definition=definition)
