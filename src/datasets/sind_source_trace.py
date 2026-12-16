"""Trace original SinD IDs and measure simultaneous context, without causal labels."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon

from datasets.sind_dynamic_commonroad import SampleStream, vehicle_stream
from datasets.sind_native_commonroad import RecordingTracks, reject_lfs_pointer, write_json
from datasets.sind_native_validation import vehicle_corners


def read_vehicle_labels(path: Path) -> dict[str, dict[str, str]]:
    reject_lfs_pointer(path)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any('trackId' not in r for r in rows):
        raise ValueError('Vehicle metadata must be the original Veh_tracks_meta.csv.')
    if len({r['trackId'] for r in rows}) != len(rows):
        raise ValueError('Duplicate vehicle IDs in recording metadata.')
    return {r['trackId']: r for r in rows}


def target_indices(tracks: RecordingTracks, original_id: str) -> np.ndarray:
    indices = np.flatnonzero(tracks.track_ids == original_id)
    if not len(indices):
        raise ValueError(f'Original vehicle ID {original_id!r} is absent from this recording.')
    return indices[np.argsort(tracks.frames[indices], kind='stable')]


def target_summary(tracks: RecordingTracks, original_id: str, labels: dict[str, dict],
                   previous_window: tuple[int, int] | None = None) -> dict[str, Any]:
    indices = target_indices(tracks, original_id)
    first, last = int(indices[0]), int(indices[-1])
    if len(set(tracks.agent_types[indices])) != 1:
        raise ValueError('Target class changes during the recording.')
    label = labels.get(original_id)
    if label is None:
        raise ValueError(f'No recording metadata for original vehicle ID {original_id}.')
    if (int(label['initialFrame']) != int(tracks.frames[first])
            or int(label['finalFrame']) != int(tracks.frames[last])
            or int(label['Frame_nums']) != len(indices)
            or label['class'] != str(tracks.agent_types[first])):
        raise ValueError(f'Target {original_id}: trajectory and Veh_tracks_meta disagree.')
    speed = np.linalg.norm(tracks.velocity[indices], axis=1)
    moving = speed > 0.5
    tangential = np.full(len(indices), np.nan)
    tangential[moving] = np.sum(tracks.acceleration[indices][moving] * tracks.velocity[indices][moving], axis=1) / speed[moving]
    min_acc_index = int(np.nanargmin(tangential)) if moving.any() else None
    return dict(original_id=original_id, agent_type=str(tracks.agent_types[first]),
                source_first_frame=int(tracks.frames[first]), source_last_frame=int(tracks.frames[last]),
                raw_video_first_frame_derived=int(tracks.frames[first]) * 3,
                raw_video_last_frame_derived=int(tracks.frames[last]) * 3,
                raw_video_frame_basis='SinD Format.md: raw video frame = trajectory frame * 3; timestamp is the canonical time reference',
                first_global_time_s=float(tracks.time_s[first]), last_global_time_s=float(tracks.time_s[last]),
                duration_between_first_last_s=float(tracks.time_s[last] - tracks.time_s[first]),
                original_sample_count=len(indices), missing_frame_count=int(np.sum(np.maximum(np.diff(tracks.frames[indices]) - 1, 0))),
                previous_window_samples=int(np.sum((tracks.frames[indices] >= previous_window[0]) &
                                                  (tracks.frames[indices] <= previous_window[1]))) if previous_window else None,
                original_metadata=label, speed_min_mps=float(speed.min()), speed_max_mps=float(speed.max()),
                minimum_tangential_acceleration_mps2=float(tangential[min_acc_index]) if min_acc_index is not None else None,
                minimum_tangential_acceleration_global_time_s=float(tracks.time_s[indices[min_acc_index]]) if min_acc_index is not None else None,
                acceleration_check_minimum_speed_mps=0.5,
                yaw_change_unwrapped_rad=float(np.unwrap(tracks.yaw[indices])[-1] - np.unwrap(tracks.yaw[indices])[0]),
                avoidance_causality='not established: kinematic deceleration and proximity alone do not prove an evasive response')


def write_target_raw(output: Path, tracks: RecordingTracks, original_id: str) -> None:
    with (output / 'target_raw_track.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, tracks.header)
        writer.writeheader()
        writer.writerows(tracks.raw_rows[int(i)] for i in target_indices(tracks, original_id))


def _sample_geometry(stream: SampleStream, index: int):
    if stream.yaw is None:
        # Distances to a pedestrian use its measured point, not the assumed
        # square used for the CommonRoad obstacle representation.
        return Point(stream.xy[index])
    return Polygon(vehicle_corners(stream.xy[index], float(stream.length[index]),
                                   float(stream.width[index]), float(stream.yaw[index])))


def analyse_neighbours(output: Path, tracks: RecordingTracks, pedestrians: SampleStream,
                        original_id: str, labels: dict[str, dict], *, radius_m: float = 10.0) -> dict:
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError('Nearby radius must be a finite positive distance.')
    target = target_indices(tracks, original_id)
    by_frame = {int(tracks.frames[i]): int(i) for i in target}
    vehicle = vehicle_stream(tracks)
    target_geometry = {frame: _sample_geometry(vehicle, i) for frame, i in by_frame.items()}
    observations = []
    grouped: dict[tuple[str, str], list[dict]] = {}
    for stream in (vehicle, pedestrians):
        for j in np.flatnonzero((stream.frames >= min(by_frame)) & (stream.frames <= max(by_frame))):
            index, frame = int(j), int(stream.frames[j])
            if frame not in by_frame or (stream.namespace == 'vehicle' and stream.track_ids[index] == original_id):
                continue
            i = by_frame[frame]
            if abs(float(stream.time_s[index] - tracks.time_s[i])) > 1e-8:
                raise ValueError('Neighbour timestamps differ at the same original frame.')
            shape = _sample_geometry(stream, index)
            center_distance = float(np.linalg.norm(stream.xy[index] - tracks.xy[i]))
            distance = float(target_geometry[frame].distance(shape))
            overlap_area = float(target_geometry[frame].intersection(shape).area)
            row = dict(target_original_id=original_id, source_frame_id=frame,
                       global_time_s=float(tracks.time_s[i]), neighbour_namespace=stream.namespace,
                       neighbour_original_id=str(stream.track_ids[index]), neighbour_type=str(stream.agent_types[index]),
                       target_x_m=float(tracks.xy[i, 0]), target_y_m=float(tracks.xy[i, 1]),
                       neighbour_x_m=float(stream.xy[index, 0]), neighbour_y_m=float(stream.xy[index, 1]),
                       center_distance_m=center_distance, measured_geometry_distance_m=distance,
                       measured_rectangle_overlap_area_m2=overlap_area,
                       target_speed_mps=float(np.linalg.norm(tracks.velocity[i])),
                       neighbour_speed_mps=float(np.linalg.norm(stream.velocity[index])),
                       geometry_basis='measured vehicle rectangles' if stream.yaw is not None else 'measured target rectangle vs pedestrian point')
            observations.append(row)
            grouped.setdefault((stream.namespace, str(stream.track_ids[index])), []).append(row)
    summaries = []
    for (namespace, raw_id), rows in grouped.items():
        closest = min(rows, key=lambda r: r['measured_geometry_distance_m'])
        label = labels.get(raw_id, {}) if namespace == 'vehicle' else {}
        summaries.append(dict(neighbour_namespace=namespace, neighbour_original_id=raw_id,
                              neighbour_type=closest['neighbour_type'], dataset_cross_type=label.get('CrossType', ''),
                              dataset_signal_behaviour=label.get('Signal_Violation_Behavior', ''),
                              coobserved_frame_count=len(rows),
                              first_coobserved_time_s=min(r['global_time_s'] for r in rows),
                              last_coobserved_time_s=max(r['global_time_s'] for r in rows),
                              minimum_center_distance_m=min(r['center_distance_m'] for r in rows),
                              minimum_measured_geometry_distance_m=closest['measured_geometry_distance_m'],
                              closest_geometry_global_time_s=closest['global_time_s'], closest_geometry_frame=closest['source_frame_id'],
                              frames_within_center_radius=sum(r['center_distance_m'] <= radius_m for r in rows),
                              positive_rectangle_overlap_frames=sum(r['measured_rectangle_overlap_area_m2'] > 1e-8 for r in rows),
                              maximum_measured_rectangle_overlap_area_m2=max(r['measured_rectangle_overlap_area_m2'] for r in rows)))
    summaries.sort(key=lambda r: (r['minimum_measured_geometry_distance_m'], r['neighbour_namespace'], r['neighbour_original_id']))
    for filename, rows in [('same_frame_neighbour_observations.csv', observations), ('neighbour_summary.csv', summaries)]:
        with (output / filename).open('w', encoding='utf-8-sig', newline='') as stream:
            # A valid target can have no simultaneous neighbours.
            writer = csv.DictWriter(stream, list(rows[0]) if rows else ['target_original_id'])
            writer.writeheader()
            writer.writerows(rows)
    nearby = [r for r in summaries if r['frames_within_center_radius']]
    result = dict(original_id=original_id, radius_m=radius_m, radius_definition='simultaneous center distance; reporting only, never a trajectory filter',
                  same_frame_pair_observations=len(observations), coobserved_neighbour_count=len(summaries),
                  nearby_neighbour_count=len(nearby), nearest_neighbours=summaries[:10],
                  nearby_dataset_left_turn_vehicles=[r for r in nearby if r['dataset_cross_type'] == 'LeftTurn'],
                  annotation_overlap_pairs=[r for r in summaries if r['positive_rectangle_overlap_frames']],
                  occlusion_verified=False, causal_avoidance_verified=False,
                  limitations=['Distances compare only simultaneous source frames; vehicle geometry uses original length, width and yaw.',
                               'Pedestrian geometry is the measured point; no model body size is used for these distances.',
                               'Dataset LeftTurn/signal labels are reported as annotations, not independently verified legal conclusions.',
                               'Annotated rectangle overlap is not a verified physical collision.',
                               'Occlusion needs a specified observer/sensor position and height, object heights or original video evidence.',
                               'Deceleration/proximity do not establish who yielded to whom; no causal evasive-action label is assigned.'])
    write_json(output / 'neighbour_checks.json', result)
    return result
