"""Observed SinD background traffic on one shared CommonRoad time grid.

The replay uses observations, not a dynamics model. Missing observations are
never interpolated: a gap creates another segment/ID in the mapping sidecar.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from datasets.sind_native_commonroad import RecordingTracks, RigidTransform, reject_lfs_pointer, write_json


@dataclass
class SampleStream:
    namespace: str
    header: list[str]
    raw_rows: list[dict[str, str]]
    track_ids: np.ndarray
    frames: np.ndarray
    time_s: np.ndarray
    xy: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    agent_types: np.ndarray
    yaw: np.ndarray | None = None
    heading: np.ndarray | None = None
    length: np.ndarray | None = None
    width: np.ndarray | None = None


def vehicle_stream(tracks: RecordingTracks) -> SampleStream:
    return SampleStream('vehicle', tracks.header, tracks.raw_rows, tracks.track_ids,
                        tracks.frames, tracks.time_s, tracks.xy, tracks.velocity,
                        tracks.acceleration, tracks.agent_types, tracks.yaw,
                        tracks.heading, tracks.length, tracks.width)


def load_pedestrians(path: Path, transform: RigidTransform, reference: RecordingTracks) -> SampleStream:
    """Check pedestrian timestamps against the vehicle recording, without resetting IDs/time."""
    reject_lfs_pointer(path)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header, rows = reader.fieldnames or [], list(reader)
    required = {'track_id', 'frame_id', 'timestamp_ms', 'agent_type', 'x', 'y', 'vx', 'vy', 'ax', 'ay'}
    if required - set(header) or not rows:
        raise ValueError('Pedestrian CSV is empty or lacks the original SinD point-state columns.')
    numeric = {k: np.array([float(r[k]) for r in rows]) for k in required - {'track_id', 'agent_type'}}
    if not all(np.isfinite(v).all() for v in numeric.values()):
        raise ValueError('Non-finite pedestrian states; no observations were removed.')
    frames = numeric['frame_id'].astype(np.int64)
    if not np.array_equal(frames, numeric['frame_id']) or (frames < 0).any():
        raise ValueError('Pedestrian frame_id must be a nonnegative integer.')
    ids = np.array([r['track_id'] for r in rows])
    if len(set(zip(ids, frames))) != len(rows):
        raise ValueError('Duplicate pedestrian (track_id, frame_id).')
    time_s = numeric['timestamp_ms'] / 1000
    grid = reference.audit['global_time_origin_s'] + frames * reference.dt
    if np.max(np.abs(time_s - grid)) > 1e-6:
        raise ValueError('Pedestrian and vehicle timestamps do not share the same recording time grid.')
    frame_times = dict(zip(reference.frames, reference.time_s))
    if any(abs(float(t) - frame_times[int(f)]) > 1e-8 for f, t in zip(frames, time_s) if int(f) in frame_times):
        raise ValueError('Same-frame pedestrian and vehicle timestamps disagree.')
    if any(r['agent_type'] != 'pedestrian' for r in rows):
        raise ValueError('Unexpected class in pedestrian input.')
    return SampleStream('pedestrian', header, rows, ids, frames, time_s,
                        transform.positions(np.column_stack((numeric['x'], numeric['y']))),
                        transform.vectors(np.column_stack((numeric['vx'], numeric['vy']))),
                        transform.vectors(np.column_stack((numeric['ax'], numeric['ay']))),
                        np.array([r['agent_type'] for r in rows]))


def _angle(value: float) -> float:
    return float(np.arctan2(np.sin(value), np.cos(value)))


def state_values(stream: SampleStream, index: int, start_frame: int) -> dict[str, Any]:
    """CommonRoad scalar speed/slip are separate from measured body orientation.

    Full measured vx/vy/ax/ay, heading and all original columns are kept in the
    sample sidecar. Scalar acceleration is the velocity-direction component;
    at zero speed it is left absent because that direction is undefined.
    """
    vx, vy = stream.velocity[index]
    speed = float(np.hypot(vx, vy))
    yaw = _angle(float(stream.yaw[index])) if stream.yaw is not None else 0.0
    result = dict(time_step=int(stream.frames[index]) - start_frame,
                  position=stream.xy[index].copy(), orientation=yaw, velocity=speed,
                  slip_angle=_angle(float(np.arctan2(vy, vx)) - yaw) if speed > 0 else 0.0)
    if speed > 0:
        result['acceleration'] = float(stream.acceleration[index] @ stream.velocity[index] / speed)
    return result


def _id_sort(value: str):
    return (0, int(value)) if value.isdecimal() else (1, value)


def build_dynamic_obstacles(scenario, streams: list[SampleStream], start_frame: int,
                            end_frame: int, *, recording: str, pedestrian_size: float = 0.6):
    from commonroad.geometry.obstacle_shapes.rect_obstacle_shape import RectObstacleShape
    from commonroad.prediction.prediction import TrajectoryPrediction
    from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
    from commonroad.scenario.state import CustomState, InitialState
    from commonroad.scenario.scenario import ScenarioID
    from commonroad.scenario.trajectory import Trajectory

    if start_frame < 0 or end_frame < start_frame:
        raise ValueError('Invalid inclusive shared frame window.')
    if not np.isfinite(pedestrian_size) or pedestrian_size <= 0:
        raise ValueError('Pedestrian model size must be a finite positive value.')
    if scenario.dynamic_obstacles:
        raise ValueError('Input scenario already has dynamic obstacles; refusing duplicate import.')
    # IO 2026.1's dynamic protobuf writer assigns configuration_id unconditionally;
    # the map-only ScenarioID legitimately has None, so give this recording window
    # its own concrete configuration ID. This is metadata, not a road transform.
    old_id = scenario.scenario_id
    scenario.scenario_id = ScenarioID(country_id=old_id.country_id, map_name=old_id.map_name,
                                      map_id=old_id.map_id, configuration_id=start_frame + 1)
    namespaces = [s.namespace for s in streams]
    if len(namespaces) != len(set(namespaces)):
        raise ValueError('Input streams must have distinct ID namespaces.')
    mappings, observations = [], []
    source_counts = {}
    for stream in streams:
        selected = (stream.frames >= start_frame) & (stream.frames <= end_frame)
        source_counts[stream.namespace] = {'recording_participants': len(set(stream.track_ids)),
                                          'window_participants': len(set(stream.track_ids[selected])),
                                          'window_samples': int(selected.sum())}
        for source_id in sorted(set(stream.track_ids[selected]), key=_id_sort):
            indices = np.flatnonzero(selected & (stream.track_ids == source_id))
            indices = indices[np.argsort(stream.frames[indices], kind='stable')]
            if len(set(stream.agent_types[indices])) != 1:
                raise ValueError(f'{source_id}: participant class changes in the selected window.')
            # Trajectory.state_at_time_step indexes by t - initial_time_step.
            # Explicit segmentation prevents a missing frame from shifting time.
            segments = np.split(indices, np.flatnonzero(np.diff(stream.frames[indices]) != 1) + 1)
            kind = str(stream.agent_types[indices[0]])
            for segment_index, segment in enumerate(segments):
                if stream.length is not None:
                    lengths, widths = stream.length[segment], stream.width[segment]
                    if not np.all(lengths == lengths[0]) or not np.all(widths == widths[0]):
                        raise ValueError(f'{source_id}: varying measured size cannot be represented by one fixed obstacle shape.')
                    length, width = float(lengths[0]), float(widths[0])
                    shape_source = 'measured vehicle length/width; body yaw_rad'
                else:
                    length = width = pedestrian_size
                    shape_source = 'model square; raw pedestrian is a point with no measured dimensions/orientation'
                shape = RectObstacleShape(width=width, length=length)
                values = [state_values(stream, int(i), start_frame) for i in segment]
                # IO 2026.1 readers stop filling InitialState at the first absent
                # attribute, then default later attributes (including slip_angle)
                # to zero. Explicit schema defaults retain measured lateral motion.
                # yaw_rate is not measured by this CSV; zero is a documented
                # initial-state placeholder, not an estimated angular velocity.
                initial = InitialState(**{'acceleration': 0.0, 'yaw_rate': 0.0, **values[0]})
                # A common attribute set is required even if one sample stops.
                prediction_fields = set.intersection(*(set(v) for v in values[1:])) if len(values) > 1 else set()
                states = [CustomState(**{k: v[k] for k in prediction_fields}) for v in values[1:]]
                prediction = (TrajectoryPrediction(Trajectory(states[0].time_step, states), shape)
                              if states else None)
                obstacle_id = scenario.generate_object_id()
                obstacle_type = ObstacleType(kind) if kind in {t.value for t in ObstacleType} else ObstacleType.UNKNOWN
                obstacle = DynamicObstacle(obstacle_id, obstacle_type, shape, initial, prediction)
                scenario.add_objects(obstacle)
                first, last = int(segment[0]), int(segment[-1])
                mapping = dict(recording=recording, source_namespace=stream.namespace,
                               original_id=str(source_id), segment_index=segment_index,
                               commonroad_id=obstacle_id, original_agent_type=kind,
                               commonroad_type=obstacle_type.value,
                               source_first_frame=int(stream.frames[first]), source_last_frame=int(stream.frames[last]),
                               first_global_time_s=float(stream.time_s[first]), last_global_time_s=float(stream.time_s[last]),
                               initial_time_step=initial.time_step, final_time_step=values[-1]['time_step'],
                               sample_count=len(segment), length_m=length, width_m=width, shape_source=shape_source)
                mappings.append(mapping)
                for index in segment:
                    i = int(index)
                    observations.append(dict(stream=stream, index=i, commonroad_id=obstacle_id,
                                             cr_time_step=int(stream.frames[i]) - start_frame))
    if not observations:
        raise ValueError('No observed participants in the selected shared window.')
    observations.sort(key=lambda v: (v['cr_time_step'], v['commonroad_id']))
    return mappings, observations, source_counts


def export_observation_sidecars(output: Path, mappings: list[dict], observations: list[dict]) -> None:
    with (output / 'participant_id_mapping.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(mappings[0]))
        writer.writeheader()
        writer.writerows(mappings)
    write_json(output / 'participant_id_mapping.json', {'key': ['recording', 'source_namespace', 'original_id', 'segment_index'],
                                                       'participants': mappings})
    original_fields = list(dict.fromkeys(k for item in observations for k in item['stream'].header))
    added = ['recording', 'source_namespace', 'original_id', 'commonroad_id', 'cr_time_step',
             'global_time_s', 'cr_x', 'cr_y', 'cr_vx', 'cr_vy', 'cr_ax', 'cr_ay', 'cr_body_yaw_rad', 'cr_motion_heading_rad']
    if set(added) & set(original_fields):
        raise ValueError('Input already contains converted replay columns.')
    lookup = {m['commonroad_id']: m for m in mappings}
    with (output / 'dynamic_samples.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, [*original_fields, *added])
        writer.writeheader()
        for item in observations:
            s, i = item['stream'], item['index']
            m = lookup[item['commonroad_id']]
            writer.writerow({**s.raw_rows[i], 'recording': m['recording'], 'source_namespace': s.namespace,
                             'original_id': str(s.track_ids[i]), 'commonroad_id': item['commonroad_id'],
                             'cr_time_step': item['cr_time_step'], 'global_time_s': float(s.time_s[i]),
                             **dict(zip(['cr_x', 'cr_y', 'cr_vx', 'cr_vy', 'cr_ax', 'cr_ay'],
                                        np.r_[s.xy[i], s.velocity[i], s.acceleration[i]])),
                             'cr_body_yaw_rad': float(s.yaw[i]) if s.yaw is not None else '',
                             'cr_motion_heading_rad': float(s.heading[i]) if s.heading is not None else ''})


def verify_replay(scenario, mappings: list[dict], observations: list[dict],
                  start_frame: int, end_frame: int, expected_dt: float) -> dict[str, Any]:
    """Compare every exported state/occupancy and every frame's active-ID set to raw observations."""
    if abs(scenario.dt - expected_dt) > 1e-12:
        raise ValueError('Roundtrip changed recording dt.')
    actual_ids = {o.obstacle_id for o in scenario.dynamic_obstacles}
    if actual_ids != {m['commonroad_id'] for m in mappings}:
        raise ValueError('Dynamic obstacle IDs/count changed.')
    max_position_error = max_yaw_error = max_velocity_error = max_shape_error = 0.0
    expected_active = {step: set() for step in range(end_frame - start_frame + 1)}
    lookup = {m['commonroad_id']: m for m in mappings}
    checked_acceleration = 0
    for item in observations:
        s, i, oid, step = item['stream'], item['index'], item['commonroad_id'], item['cr_time_step']
        expected_active[step].add(oid)
        obstacle = scenario.obstacle_by_id(oid)
        state, occupancy = obstacle.state_at_time(step), obstacle.occupancy_at_time(step)
        if state is None or occupancy is None or state.time_step != step:
            raise ValueError(f'Missing/mistimed exported observation: {oid}, {step}.')
        max_position_error = max(max_position_error, float(np.linalg.norm(state.position - s.xy[i])),
                                 float(np.linalg.norm(np.array(occupancy.center.coords[0]) - s.xy[i])))
        expected_yaw = _angle(float(s.yaw[i])) if s.yaw is not None else 0.0
        max_yaw_error = max(max_yaw_error, abs(_angle(float(state.orientation) - expected_yaw)))
        reconstructed_velocity = state.velocity * np.array([np.cos(state.orientation + state.slip_angle),
                                                            np.sin(state.orientation + state.slip_angle)])
        max_velocity_error = max(max_velocity_error, float(np.linalg.norm(reconstructed_velocity - s.velocity[i])))
        m = lookup[oid]
        max_shape_error = max(max_shape_error, abs(obstacle.obstacle_shape.length - m['length_m']),
                              abs(obstacle.obstacle_shape.width - m['width_m']))
        expected_values = state_values(s, i, start_frame)
        if 'acceleration' in expected_values and getattr(state, 'acceleration', None) is not None:
            if abs(state.acceleration - expected_values['acceleration']) > 1e-8:
                raise ValueError('Scalar tangential acceleration changed.')
            checked_acceleration += 1
        if obstacle.obstacle_type.value != m['commonroad_type']:
            raise ValueError('Participant class changed.')
    activity = []
    for step, expected in expected_active.items():
        actual = {o.obstacle_id for o in scenario.dynamic_obstacles if o.state_at_time(step) is not None}
        occupied = {o.obstacle_id for o in scenario.dynamic_obstacles if o.occupancy_at_time(step) is not None}
        if actual != expected or occupied != expected:
            raise ValueError(f'Active actors/occupancies differ from observations at shared step {step}.')
        activity.append(dict(cr_time_step=step, source_frame_id=start_frame + step,
                             vehicle_count=sum(lookup[i]['source_namespace'] == 'vehicle' for i in actual),
                             pedestrian_count=sum(lookup[i]['source_namespace'] == 'pedestrian' for i in actual),
                             actor_count=len(actual), commonroad_ids=';'.join(map(str, sorted(actual)))))
    for obstacle in scenario.dynamic_obstacles:
        m = lookup[obstacle.obstacle_id]
        for step in (m['initial_time_step'] - 1, m['final_time_step'] + 1):
            if step >= 0 and (obstacle.state_at_time(step) is not None or obstacle.occupancy_at_time(step) is not None):
                raise ValueError('Obstacle is extrapolated beyond its observed lifetime.')
    if max(max_position_error, max_yaw_error, max_velocity_error, max_shape_error) > 1e-8:
        raise ValueError(f'Dynamic roundtrip errors exceed tolerance: position={max_position_error}, '
                         f'yaw={max_yaw_error}, velocity={max_velocity_error}, shape={max_shape_error}.')
    return dict(passed=True, dt_s=scenario.dt, dynamic_obstacle_count=len(actual_ids),
                compared_observations=len(observations), compared_frames=len(activity),
                max_position_error_m=max_position_error, max_body_yaw_error_rad=max_yaw_error,
                max_reconstructed_velocity_error_mps=max_velocity_error, max_shape_error_m=max_shape_error,
                checked_tangential_accelerations=checked_acceleration,
                every_frame_active_ids_and_occupancies_match=True,
                absence_before_entry_and_after_exit_checked=True, activity=activity)


def export_dynamic_and_reread(scenario, output: Path):
    from copy import deepcopy
    from commonroad.common.file_reader import CommonRoadFileReader
    from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
    from commonroad.common.util import FileFormat
    from commonroad.planning.planning_problem import PlanningProblemSet

    dynamic_path, xml_path = output / 'native_sind_dynamic.pb', output / 'native_sind_scene.xml'
    CommonRoadFileWriter(scenario, PlanningProblemSet(), file_format=FileFormat.PROTOBUF).write_dynamic_to_file(
        str(dynamic_path), overwrite_existing_file=OverwriteExistingFile.ALWAYS)
    native = CommonRoadFileReader(filename_map=str(output / 'native_sind_map.pb'),
                                 filename_dynamic=str(dynamic_path)).open_map_dynamic()
    # Native Map intentionally omits cycles for inactive signals; the legacy
    # XML reader nevertheless requires a cycle node. Restore only the inactive
    # compatibility sentinel on a copy, never fabricate an active phase series.
    from commonroad.scenario.traffic_light import TrafficLightCycle, TrafficLightCycleElement, TrafficLightState
    xml_scenario = deepcopy(scenario)
    sentinel_count = 0
    for light in xml_scenario.lanelet_network.traffic_lights:
        if not light.active and light.traffic_light_cycle is None:
            light.traffic_light_cycle = TrafficLightCycle([TrafficLightCycleElement(TrafficLightState.INACTIVE, 1)], active=False)
            sentinel_count += 1
    CommonRoadFileWriter(xml_scenario, PlanningProblemSet(), file_format=FileFormat.XML, decimal_precision=10).write_scenario_to_file(
        str(xml_path), overwrite_existing_file=OverwriteExistingFile.ALWAYS)
    legacy, planning = CommonRoadFileReader(str(xml_path)).open()
    if planning.planning_problem_dict:
        raise ValueError('Unexpected planning problem: this recording contains only background participants.')
    # The old full-scene XSD additionally forces initial times to zero and a
    # prediction after every initial sample. Preserve real entry times and
    # singleton lifetimes instead; admit only these narrowly identified errors.
    from lxml import etree
    import commonroad
    schema = etree.XMLSchema(etree.parse(str(Path(commonroad.__file__).parent / 'common/xml_definition_files/XML_commonRoad_XSD.xsd')))
    xml_tree = etree.parse(str(xml_path))
    valid = schema.validate(xml_tree)
    errors = [str(e) for e in schema.error_log]
    def known_legacy_limitation(error):
        nodes = xml_tree.xpath(error.path) if error.path else []
        node = nodes[0] if nodes else None
        if error.type_name == 'SCHEMAV_ELEMENT_CONTENT' and node is not None:
            if node.tag == 'commonRoad' and 'planningProblem' in error.message:
                return True
            if node.tag == 'dynamicObstacle' and 'trajectory' in error.message:
                obstacle = scenario.obstacle_by_id(int(node.attrib['id']))
                return obstacle.prediction is None and node.find('trajectory') is None and node.find('occupancySet') is None
        return (error.type_name == 'SCHEMAV_CVC_MAXINCLUSIVE_VALID' and node is not None
                and node.tag == 'exact' and node.getparent().tag == 'time'
                and node.getparent().getparent().tag == 'initialState' and int(node.text) > 0)
    if not valid and not all(known_legacy_limitation(e) for e in schema.error_log):
        raise ValueError(f'Unexpected dynamic XML schema errors: {errors}')
    return native, legacy, dict(native_map_dynamic_reread_success=True, legacy_xml_reread_success=True,
                                 xml_full_scene_schema_valid=valid, xml_schema_errors=errors,
                                 xml_inactive_signal_sentinels=sentinel_count,
                                 xml_schema_limitation='Full 2020a XSD requires a planningProblem, forces initial time=0 and requires a prediction even for a singleton. IO re-read preserves actual entry times/lifetimes; no planning problem or observations are invented.')


def render_replay(output: Path, scenario, native_map, tracks: RecordingTracks,
                  mappings: list[dict], activity: list[dict], start_frame: int,
                  *, highlight_original_ids: tuple[str, ...] = ()) -> dict:
    """Render only the re-read CommonRoad objects, querying their shared steps."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    from PIL import Image
    from datasets.sind_native_validation import TYPE_COLORS, draw_map, map_extent, vehicle_corners

    colors = {**TYPE_COLORS, 'pedestrian': '#D64174'}
    lookup = {m['commonroad_id']: m for m in mappings}
    highlighted = set(highlight_original_ids)
    extent = map_extent(native_map, tracks)
    points = [o.initial_state.position for o in scenario.dynamic_obstacles]
    for obstacle in scenario.dynamic_obstacles:
        if obstacle.prediction:
            points.extend(s.position for s in obstacle.prediction.trajectory.state_list)
    xy = np.asarray(points)
    extent = (np.minimum(extent[0], xy.min(axis=0) - 4), np.maximum(extent[1], xy.max(axis=0) + 4))
    frame_times = dict(zip(tracks.frames, tracks.time_s))

    def decorate(ax, step: int, *, labels: bool):
        draw_map(ax, scenario, native_map, extent)
        for obstacle in scenario.dynamic_obstacles:
            m = lookup[obstacle.obstacle_id]
            if m['source_namespace'] == 'vehicle' and m['original_id'] in highlighted:
                states = [obstacle.initial_state]
                if obstacle.prediction:
                    states += obstacle.prediction.trajectory.state_list
                path = np.array([s.position for s in states])
                ax.plot(*path.T, color='#CB1748', lw=1.6, alpha=0.6, linestyle='--', zorder=10)
        for obstacle in scenario.dynamic_obstacles:
            state = obstacle.state_at_time(step)
            if state is None:
                continue
            m = lookup[obstacle.obstacle_id]
            color = colors.get(m['original_agent_type'], '#555555')
            is_target = m['source_namespace'] == 'vehicle' and m['original_id'] in highlighted
            vertices = vehicle_corners(state.position, obstacle.obstacle_shape.length,
                                       obstacle.obstacle_shape.width, state.orientation)
            ax.add_patch(Polygon(vertices, facecolor='#CB1748' if is_target else color,
                                 edgecolor='#CB1748' if is_target else 'black',
                                 lw=2 if is_target else 0.6, alpha=0.95 if is_target else 0.85, zorder=15 if is_target else 12))
            if m['source_namespace'] == 'vehicle':
                size = obstacle.obstacle_shape.length / 2
                ax.plot([state.position[0], state.position[0] + size * np.cos(state.orientation)],
                        [state.position[1], state.position[1] + size * np.sin(state.orientation)],
                        color='white', lw=1.2, zorder=16)
            if labels:
                ax.text(state.position[0] + 0.3, state.position[1] + 0.3,
                        f"{'*' if is_target else ''}{m['original_id']} [{obstacle.obstacle_id}]", fontsize=6, zorder=17)
        row = activity[step]
        global_time = float(frame_times.get(start_frame + step,
                            tracks.audit['global_time_origin_s'] + (start_frame + step) * tracks.dt))
        prefix = f"Target raw ID {', '.join(sorted(highlighted))} | " if highlighted else ''
        ax.set_title(prefix + f'CR step {step} | frame {start_frame + step} | recording {global_time:.3f} s\n'
                     f"{row['vehicle_count']} vehicles + {row['pedestrian_count']} pedestrians", fontsize=10)

    snapshots = sorted(set(np.linspace(0, len(activity) - 1, 5).round().astype(int).tolist()))
    panel, axes = plt.subplots(2, 3, figsize=(17, 10), layout='constrained')
    for ax, step in zip(axes.flat, snapshots):
        decorate(ax, step, labels=True)
    for ax in list(axes.flat)[len(snapshots):]:
        ax.axis('off')
    axes.flat[5].legend(handles=[Line2D([0], [0], color=c, lw=5, label=k) for k, c in colors.items()],
                        loc='center', frameon=False)
    panel.suptitle('Re-read CommonRoad dynamic scene | raw ID [CR ID] | one shared time grid\n'
                   'Vehicle shapes: measured dimensions/body yaw; pedestrians: assumed 0.6 m square by default', fontsize=12)
    panel.savefig(output / 'dynamic_scene_shared_window.png', dpi=150)
    plt.close(panel)

    images = []
    figure, ax = plt.subplots(figsize=(10, 7), layout='constrained', dpi=100)
    for step in range(len(activity)):
        ax.clear()
        decorate(ax, step, labels=False)
        figure.canvas.draw()
        pixels = np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy()
        images.append(Image.fromarray(pixels).convert('P', palette=Image.Palette.ADAPTIVE))
    plt.close(figure)
    # GIF stores centiseconds; round cumulative frame edges, not each dt, so
    # the preview drifts by at most 5 ms. CommonRoad retains the full dt.
    edges_ms = np.rint(np.arange(len(images) + 1) * scenario.dt * 100).astype(int) * 10
    durations = np.diff(edges_ms).tolist()
    images[0].save(output / 'dynamic_scene_replay.gif', save_all=True, append_images=images[1:],
                   duration=durations, loop=0, optimize=False, disposal=2)
    with Image.open(output / 'dynamic_scene_replay.gif') as gif:
        if gif.n_frames != len(activity):
            raise ValueError('Replay GIF dropped/merged a source frame.')
        actual_durations = []
        for index in range(gif.n_frames):
            gif.seek(index)
            actual_durations.append(gif.info.get('duration', 0))
    if actual_durations != durations:
        raise ValueError('Replay GIF changed the preview frame timing.')
    return dict(source='Re-read native CommonRoad map + dynamic protobuf; state_at_time(shared_step)',
                gif_frame_count=len(images), gif_frame_durations_ms=durations,
                gif_max_cumulative_timing_error_ms=float(np.max(np.abs(edges_ms - np.arange(len(images) + 1) * scenario.dt * 1000))),
                gif_holds_last_frame_for_one_dt=True, equal_axes=True, fixed_extent_m=[v.tolist() for v in extent],
                snapshot_steps=snapshots)


def create_dynamic_scene(output: Path, scenario, native_map, tracks: RecordingTracks,
                         pedestrians: SampleStream | None, start_frame: int, end_frame: int,
                         *, profile: dict, pedestrian_size: float = 0.6,
                         highlight_original_ids: tuple[str, ...] = ()) -> dict:
    streams = [vehicle_stream(tracks), *([pedestrians] if pedestrians is not None else [])]
    mappings, observations, counts = build_dynamic_obstacles(
        scenario, streams, start_frame, end_frame, recording=profile['recording'], pedestrian_size=pedestrian_size)
    export_observation_sidecars(output, mappings, observations)
    native, legacy, serialization = export_dynamic_and_reread(scenario, output)
    pb_check = verify_replay(native, mappings, observations, start_frame, end_frame, tracks.dt)
    xml_check = verify_replay(legacy, mappings, observations, start_frame, end_frame, tracks.dt)
    activity = pb_check.pop('activity')
    xml_check.pop('activity')
    # This also checks that the map supplied to the dynamic reader was not replaced.
    for lane in scenario.lanelet_network.lanelets:
        other = native.lanelet_network.find_lanelet_by_id(lane.lanelet_id)
        if any(not np.array_equal(getattr(lane, field), getattr(other, field))
               for field in ('left_vertices', 'right_vertices', 'center_vertices')):
            raise ValueError('Dynamic-scene read changed the already verified map.')
    frame_times = dict(zip(tracks.frames, tracks.time_s))
    for row in activity:
        row['global_time_s'] = float(frame_times.get(row['source_frame_id'],
                                   tracks.audit['global_time_origin_s'] + row['source_frame_id'] * tracks.dt))
        row['scene_time_s'] = row['cr_time_step'] * tracks.dt
    with (output / 'replay_timeline.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(activity[0]))
        writer.writeheader()
        writer.writerows(activity)
    visual = render_replay(output, native, native_map, tracks, mappings, activity, start_frame,
                           highlight_original_ids=highlight_original_ids)
    config = dict(recording=profile['recording'], source_first_frame=start_frame, source_last_frame=end_frame,
                  window_inclusive=True, source_global_time_s=[activity[0]['global_time_s'], activity[-1]['global_time_s']],
                  dt_s=tracks.dt, frame_count=end_frame - start_frame + 1,
                  highlighted_original_vehicle_ids=list(highlight_original_ids),
                  cr_time_step='source_frame_id - source_first_frame (common for every participant)',
                  global_time_reconstruction='source_global_time_s[0] + cr_time_step * dt_s; exact source timestamps retained per sample',
                  interpolation=False, extrapolation=False, participant_time_reset=False,
                  gaps='split contiguous observations into segments; one mapping row per segment; no gap filling',
                  vehicle_shape='measured length/width; orientation = transformed yaw_rad modulo 2*pi',
                  pedestrian_shape={'model': 'square', 'side_m': pedestrian_size, 'orientation_placeholder_rad': 0,
                                    'measured_dimensions_or_body_yaw': False},
                  state_velocity='speed=hypot(transformed vx,vy); slip_angle=atan2(vy,vx)-body_yaw; heading_rad remains independent',
                  state_acceleration='tangential component dot(a,v)/speed when speed>0; full measured vector kept in dynamic_samples.csv',
                  initial_state_defaults={'yaw_rate': '0 placeholder, not measured; required so IO 2026.1 does not discard slip_angle',
                                          'acceleration_at_zero_speed': '0 placeholder, no measured tangential direction'},
                  raw_vectors_and_fields='dynamic_samples.csv retains every original field and transformed Cartesian vectors',
                  class_mapping={'tricycle': 'unknown; original type retained in mapping/sample sidecars'},
                  planning_problem=None, ego=None,
                  traffic_lights='static inactive geometry only; measured phase replay is not implemented')
    write_json(output / 'dynamic_scene_config.json', config)
    report = dict(status='exported_reread_and_every_frame_compared_to_raw_observations',
                  source_counts=counts, dynamic_obstacle_count=len(mappings), selected_sample_count=len(observations),
                  source_class_participants=dict(Counter(m['original_agent_type'] for m in mappings)),
                  late_entry_segments=sum(m['initial_time_step'] > 0 for m in mappings),
                  early_exit_segments=sum(m['final_time_step'] < end_frame - start_frame for m in mappings),
                  discontinuous_track_extra_segments=sum(m['segment_index'] > 0 for m in mappings),
                  single_sample_segments=sum(m['sample_count'] == 1 for m in mappings),
                  serialization=serialization, native_roundtrip=pb_check, xml_roundtrip=xml_check, visual_replay=visual,
                  full_recording_participants_including_pedestrians=sum(c['recording_participants'] for c in counts.values()),
                  window=config,
                  limitations=['Pedestrian input represents points; square dimensions and zero orientation are explicit model assumptions.',
                               'Raw heading_rad and velocity direction may disagree; body yaw, motion heading and Cartesian vectors remain separate.',
                               'Independent surveyed landmark alignment remains unverified; inherited native-map semantic issues remain in validation_report.json.',
                               serialization['xml_schema_limitation'],
                               'No ego, planning problem or measured traffic-light cycle has been added.'])
    write_json(output / 'dynamic_scene_checks.json', report)
    lines = ['# SinD 共同时间窗动态场景检查', '',
             f"天津 `{profile['recording']}`，原始帧 {start_frame}–{end_frame}（两端包含），"
             f"全局时间 {activity[0]['global_time_s']:.12f}–{activity[-1]['global_time_s']:.12f} s。",
             f"共同 dt={tracks.dt:.12f} s，共 {len(activity)} 帧；{len(mappings)} 个动态对象、{len(observations)} 条原始观测。", '',
             '| 数据流 | 完整录制参与者 | 窗口参与者 | 窗口观测 |', '| --- | ---: | ---: | ---: |',
             *[f"| {name} | {c['recording_participants']} | {c['window_participants']} | {c['window_samples']} |" for name, c in counts.items()], '',
             '## 时间和 ID', '',
             '- 所有参与者共用 `cr_time_step = source_frame_id - source_first_frame`；晚出现的对象 initial_state.time_step 大于零，离开后没有占据区域。',
             f"- 晚进入片段 {report['late_entry_segments']}，提前离开片段 {report['early_exit_segments']}，观测断档产生的额外片段 {report['discontinuous_track_extra_segments']}。",
             '- `participant_id_mapping.csv/json` 使用录制、vehicle/pedestrian 命名空间、原始 ID、片段序号作为键。ID 为字符串，P2 等原始值不改写。',
             '- `dynamic_samples.csv` 保留窗口内所有原字段及共同步号、转换后位置/速度/加速度；`replay_timeline.csv` 保存每帧实际出现的 CommonRoad ID 集合。', '',
             '## 重新读取验收', '',
             '| 格式 | 对象数 | 对比状态数 | 最大位置误差 m | 最大车身角误差 rad | 速度重建误差 m/s |',
             '| --- | ---: | ---: | ---: | ---: | ---: |',
             *[f"| {name} | {c['dynamic_obstacle_count']} | {c['compared_observations']} | {c['max_position_error_m']:.3g} | {c['max_body_yaw_error_rad']:.3g} | {c['max_reconstructed_velocity_error_mps']:.3g} |"
               for name, c in [('native PB map+dynamic', pb_check), ('compatible XML', xml_check)]], '',
             '- 两种格式均逐帧比较动态对象及 occupancy 集合，核对进入前/离开后的缺席、原始尺寸、类型与共同 dt。回放与五帧叠加图由重新读取的 PB 场景生成。',
             f"- GIF 有 {visual['gif_frame_count']} 帧；GIF 百分之一秒格式使累计时间误差最多 {visual['gif_max_cumulative_timing_error_ms']:.3f} ms。CommonRoad 文件与时间表保留完整 dt。GIF 最后一帧显示一个 dt 后循环。", '',
             '## 状态与形状', '',
             '- 车辆轮廓使用原长宽和车身 yaw_rad；CommonRoad velocity 为速度模长，slip_angle 为实际速度方向减车身 yaw，保留横向运动。原 heading_rad 独立保存在样本表。',
             '- CommonRoad acceleration 存速度方向上的加速度分量；完整 ax/ay 原值及统一旋转后的矢量见样本表。零速方向未定义时不提供该测量分量（IO 可能填默认值）。',
             '- IO 2026.1 InitialState reader 在遇到缺省字段后会将后续 slip_angle 填零；为保留真实速度矢量，initial yaw_rate 显式置 0（未测量的占位值），零速初始 acceleration 同样以 0 占位。未将这些默认值宣称为原始测量。',
             f'- SinD 行人原始数据是没有尺寸、没有朝向的点。导出使用 {pedestrian_size:g} m 方形占据模型、零朝向占位；不是测量长宽/车身朝向。',
             '- CommonRoad 类型没有 tricycle，使用 UNKNOWN，并在两份旁表中保留 tricycle。未剔除越线、静止或异常运动参与者。', '',
             '## 交付与范围', '',
             '- `native_sind_map.pb` + `native_sind_dynamic.pb`：IO 2026.1 原生完整背景场景。用 open_map_dynamic() 一起读取。',
             '- `native_sind_scene.xml`：可被 IO 重新读取；完整 2020a XSD 要求规划任务、initial time=0、单帧对象也必须有预测。本场景保留真实晚进入时刻，不编造 ego/规划任务/额外预测，因此不通过该完整 XSD。具体错误保存在检查 JSON。',
             '- `dynamic_scene_replay.gif`、`dynamic_scene_shared_window.png`：背景回放与固定窗口轮廓图。',
             '- `dynamic_scene_config.json`、`dynamic_scene_checks.json`：共同时间、模型假设、验收数值与问题。输入哈希、坐标依据见 conversion_config.json。',
             '- 信号灯仍为 inactive 静态要素；没有将背景轨迹回放宣称为闭环仿真或已验证的信号灯控制。原路网语义限制、缺少独立地标验证仍见主检查报告。', '']
    (output / 'dynamic_scene_report.md').write_text('\n'.join(lines), encoding='utf-8')
    return report
