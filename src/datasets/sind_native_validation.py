"""Plots and diagnostics from the re-read CommonRoad network and raw states."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
import math
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as PolygonPatch
import numpy as np
import shapely
from shapely.geometry import Polygon

from datasets.sind_native_commonroad import NativeMap, RecordingTracks, write_json


SIDE_COLORS = {'N': '#7A4FB5', 'E': '#E27626', 'S': '#009E89', 'W': '#2A6FBB', 'inside': '#808080'}
TYPE_COLORS = {'car': '#2A6FBB', 'truck': '#8C5C27', 'bus': '#8C4BA5', 'motorcycle': '#D66B13', 'bicycle': '#159568', 'tricycle': '#B64C67'}


def vehicle_corners(center: np.ndarray, length: float, width: float, yaw: float) -> np.ndarray:
    local = np.array([[length / 2, width / 2], [length / 2, -width / 2], [-length / 2, -width / 2], [-length / 2, width / 2]])
    c, s = math.cos(yaw), math.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + center


def entry_sides(tracks: RecordingTracks) -> dict[str, str]:
    minimum, maximum = tracks.xy.min(axis=0), tracks.xy.max(axis=0)
    center, half = (minimum + maximum) / 2, np.maximum((maximum - minimum) / 2, 1.0)
    sides = {}
    for track_id in np.unique(tracks.track_ids):
        indices = np.flatnonzero(tracks.track_ids == track_id)
        index = indices[np.argmin(tracks.frames[indices])]
        relative = (tracks.xy[index] - center) / half
        if abs(relative).max() < 0.5:
            side = 'inside'
        elif abs(relative[0]) >= abs(relative[1]):
            side = 'E' if relative[0] >= 0 else 'W'
        else:
            side = 'N' if relative[1] >= 0 else 'S'
        sides[str(track_id)] = side
    return sides


def map_extent(native: NativeMap, tracks: RecordingTracks) -> tuple[np.ndarray, np.ndarray]:
    xy = np.vstack([*native.nodes.values(), tracks.xy.min(axis=0), tracks.xy.max(axis=0)])
    return xy.min(axis=0) - 4, xy.max(axis=0) + 4


def draw_map(ax, scenario, native: NativeMap, extent, *, labels=False) -> None:
    from commonroad.scenario.lanelet import LaneletType
    for lane in scenario.lanelet_network.lanelets:
        polygon = np.vstack((lane.left_vertices, lane.right_vertices[::-1]))
        crosswalk = LaneletType.CROSSWALK in lane.lanelet_type
        ax.add_patch(PolygonPatch(polygon, facecolor='#DDEADF' if crosswalk else '#F0F2F4',
                                 edgecolor='none', alpha=0.55 if crosswalk else 0.25, zorder=0,
                                 hatch='///' if crosswalk else None))
        ax.plot(*lane.left_vertices.T, color='#9DA7B1', lw=0.5, alpha=0.65, zorder=1)
        ax.plot(*lane.right_vertices.T, color='#9DA7B1', lw=0.5, alpha=0.65, zorder=1)
        if labels:
            center = lane.center_vertices[len(lane.center_vertices) // 2]
            ax.text(*center, str(lane.lanelet_id), fontsize=6, color='#40556C', zorder=8)
    # Preserve the original standalone line semantics as an additional layer.
    for way in native.ways.values():
        kind = way['tags'].get('type')
        style = {'curbstone': ('#465360', 1.2), 'stop_line': ('#D33C32', 2.0),
                 'zebra_marking': ('#4A966A', 0.9), 'line_thin': ('#737D87', 0.7)}.get(kind)
        if style:
            ax.plot(*way['xy'].T, color=style[0], lw=style[1], zorder=2,
                    linestyle='--' if way['tags'].get('subtype') == 'dashed' else '-')
    for light in scenario.lanelet_network.traffic_lights:
        ax.scatter(*light.position, marker='s', color='#D33C32', s=18, zorder=9)
    ax.scatter(0, 0, marker='+', s=45, color='black', zorder=10)
    ax.set(xlim=(extent[0][0], extent[1][0]), ylim=(extent[0][1], extent[1][1]), xlabel='SinD local x / m', ylabel='SinD local y / m')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=0.12)


def plot_network(path: Path, scenario, native: NativeMap, mapping: dict[int, dict], extent) -> None:
    fig, ax = plt.subplots(figsize=(16, 11), layout='constrained')
    draw_map(ax, scenario, native, extent, labels=True)
    for lane in scenario.lanelet_network.lanelets:
        center = lane.center_vertices
        i = max(0, len(center) // 2 - 1)
        j = min(i + 1, len(center) - 1)
        delta = center[j] - center[i]
        norm = np.linalg.norm(delta)
        if norm > 1e-9:
            end = center[i] + delta / norm * min(1.5, norm)
            ax.annotate('', end, center[i], arrowprops={'arrowstyle': '->', 'color': '#397091', 'lw': 0.9}, zorder=6)
        for following in lane.successor:
            other = scenario.lanelet_network.find_lanelet_by_id(following)
            start = center[max(0, len(center) - 3)]
            finish = other.center_vertices[min(2, len(other.center_vertices) - 1)]
            ax.annotate('', finish, start, arrowprops={'arrowstyle': '->', 'color': '#9359AD', 'alpha': 0.45, 'lw': 0.8}, zorder=5)
    ax.set_title(f'Native SinD road network re-read with CommonRoad IO\n{len(mapping)} lanelets; purple arrows = endpoint-derived successors; red = stop lines/signals')
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_trajectories(path: Path, scenario, native: NativeMap, tracks: RecordingTracks, extent, sides: dict[str, str]) -> None:
    fig, ax = plt.subplots(figsize=(14, 10), layout='constrained')
    draw_map(ax, scenario, native, extent)
    groups: dict[str, list[np.ndarray]] = {key: [] for key in SIDE_COLORS}
    for track_id in np.unique(tracks.track_ids):
        indices = np.flatnonzero(tracks.track_ids == track_id)
        indices = indices[np.argsort(tracks.frames[indices], kind='stable')]
        groups[sides[str(track_id)]].append(tracks.xy[indices])
    for side, lines in groups.items():
        if lines:
            ax.add_collection(LineCollection(lines, colors=SIDE_COLORS[side], linewidths=0.7, alpha=0.27, zorder=4))
    handles = [Line2D([0], [0], color=SIDE_COLORS[s], lw=2, label=f'{s}: {len(groups[s])} tracks') for s in groups if groups[s]]
    ax.legend(handles=handles, loc='upper right', fontsize=9, title='First-observed side (geometric)')
    ax.set_title(f'Native SinD map + all {tracks.audit["track_count"]} original vehicle tracks\nNo trajectory fitting, clipping, snapping or per-agent time reset')
    fig.savefig(path, dpi=180)
    plt.close(fig)


def choose_snapshot_frames(tracks: RecordingTracks, count: int, window_s: float, start_s: float | None, sides: dict[str, str]) -> list[int]:
    if not 3 <= count <= 5:
        raise ValueError('snapshot-count must be between 3 and 5.')
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError('time-window must be positive and finite.')
    frames = np.unique(tracks.frames)
    span = int(round(window_s / tracks.dt))
    if span < count - 1 or span > int(frames[-1] - frames[0]):
        raise ValueError('Requested common time window is too short or exceeds the recording.')
    offsets = np.rint(np.linspace(0, span, count)).astype(int)
    if start_s is not None:
        if not np.isfinite(start_s):
            raise ValueError('time-start must be finite.')
        first = int(round((start_s - tracks.audit['global_time_origin_s']) / tracks.dt))
        selected = first + offsets
        if not set(selected) <= set(frames.tolist()):
            raise ValueError('Requested snapshot times are outside the observed global frame grid.')
        return selected.tolist()
    # Choose a busy shared window for legibility, never by minimizing map/track
    # distance. The selection does not adjust geometry or drop any input rows.
    counts = Counter(tracks.frames.tolist())
    car_sides: dict[int, set[str]] = {}
    car_mask = np.isin(tracks.agent_types, ['car', 'truck', 'bus'])
    for frame, track_id in zip(tracks.frames[car_mask], tracks.track_ids[car_mask]):
        car_sides.setdefault(int(frame), set()).add(sides[str(track_id)])
    best, best_score = None, None
    available = set(frames.tolist())
    stride = max(1, int(round(1 / tracks.dt)))
    for first in range(int(frames[0]), int(frames[-1]) - span + 1, stride):
        selected = first + offsets
        if not set(selected) <= available:
            continue
        represented = set().union(*(car_sides.get(int(f), set()) for f in selected)) - {'inside'}
        score = (len(represented), sum(counts[int(f)] for f in selected), -first)
        if best_score is None or score > best_score:
            best, best_score = selected, score
    if best is None:
        raise ValueError('No complete shared snapshot window found.')
    return best.tolist()


def plot_snapshot(ax, scenario, native, tracks, frame, extent) -> dict[str, Any]:
    draw_map(ax, scenario, native, extent)
    indices = np.flatnonzero(tracks.frames == frame)
    for index in indices:
        center, yaw = tracks.xy[index], tracks.yaw[index]
        corners = vehicle_corners(center, tracks.length[index], tracks.width[index], yaw)
        color = TYPE_COLORS.get(str(tracks.agent_types[index]), '#606060')
        ax.add_patch(PolygonPatch(corners, facecolor=color, edgecolor='#182431', linewidth=0.4, alpha=0.8, zorder=15))
        body_arrow = 0.45 * tracks.length[index] * np.array([math.cos(yaw), math.sin(yaw)])
        ax.annotate('', center + body_arrow, center, arrowprops={'arrowstyle': '->', 'color': 'white', 'lw': 0.7}, zorder=17)
        speed = np.linalg.norm(tracks.velocity[index])
        if speed > 0.5:
            arrow = tracks.velocity[index] / speed * min(3.0, speed * 0.4)
            ax.annotate('', center + arrow, center, arrowprops={'arrowstyle': '->', 'color': '#E09418', 'lw': 0.8}, zorder=18)
    actual_time = float(tracks.time_s[indices[0]])
    ax.set_title(f'frame {frame} | t = {actual_time:.4f} s | {len(indices)} actors\nBody outline: yaw_rad; orange arrow: measured velocity', fontsize=10)
    return {'frame_id': frame, 'timestamp_s': actual_time, 'actor_count': len(indices), 'track_ids': tracks.track_ids[indices].tolist()}


def overlay_diagnostics(scenario, tracks: RecordingTracks, sides: dict[str, str]) -> dict[str, Any]:
    polygons = [Polygon(np.vstack((lane.left_vertices, lane.right_vertices[::-1]))) for lane in scenario.lanelet_network.lanelets]
    valid = [p for p in polygons if p.is_valid and not p.is_empty]
    if not valid:
        raise ValueError('No valid re-read lane polygons for the overlay check.')
    union = shapely.union_all(valid)
    points = shapely.points(tracks.xy)
    distances = shapely.distance(points, union)
    covered = shapely.covers(union, points)
    by_type = {}
    for kind in sorted(set(tracks.agent_types)):
        select = tracks.agent_types == kind
        by_type[str(kind)] = {'samples': int(select.sum()), 'center_inside_lane_union_fraction': float(covered[select].mean()),
                              'outside_distance_p95_m': float(np.quantile(distances[select], 0.95)), 'outside_distance_max_m': float(distances[select].max())}
    numeric_diff = float(np.max(np.abs(tracks.xy - np.array([[float(r['x']), float(r['y'])] for r in tracks.raw_rows]))))
    speed = np.linalg.norm(tracks.velocity, axis=1)
    motion = np.arctan2(tracks.velocity[:, 1], tracks.velocity[:, 0])
    angle_error = np.abs(np.arctan2(np.sin(tracks.heading - motion), np.cos(tracks.heading - motion)))
    flagged = np.flatnonzero((speed > 0.5) & (angle_error > 0.2))
    examples = [{'track_id': str(tracks.track_ids[i]), 'frame_id': int(tracks.frames[i]), 'timestamp_s': float(tracks.time_s[i]),
                 'speed_mps': float(speed[i]), 'yaw_rad': float(tracks.yaw[i]), 'heading_rad': float(tracks.heading[i]),
                 'velocity_direction_rad': float(motion[i]), 'heading_velocity_error_rad': float(angle_error[i])} for i in flagged]
    return {'plotted_from_reread_commonroad': True, 'all_original_rows_retained': len(tracks.raw_rows),
            'first_observed_side_track_counts': dict(Counter(sides.values())), 'per_type_lane_union_diagnostics': by_type,
            'diagnostic_excludes_invalid_lane_polygons': len(polygons) - len(valid),
            'max_coordinate_change_from_raw_xy_m': numeric_diff,
            'motion_heading_check': {'speed_threshold_mps': 0.5, 'angle_difference_threshold_rad': 0.2,
                                     'flagged_sample_count': len(examples), 'flagged_states': examples,
                                     'interpretation': 'Raw heading and measured velocity may disagree; these are flagged, never overwritten or used to rotate the vehicle body.'},
            'distance_interpretation': 'Lane-union distances are descriptive coverage diagnostics, NOT landmark registration error. Raw violations, observation-area edges and nonmotorized paths remain unchanged.',
            'independent_landmark_registration': {'performed': False, 'reason': 'No surveyed or independently identified matching landmarks were supplied; no quantitative registration accuracy is claimed.'}}


def create_validation_artifacts(output: Path, scenario, native: NativeMap, tracks: RecordingTracks,
                                mapping: dict[int, dict], *, snapshot_count=5, window_s=8.0, start_s=None) -> dict[str, Any]:
    extent = map_extent(native, tracks)
    sides = entry_sides(tracks)
    plot_network(output / 'road_network_connections.png', scenario, native, mapping, extent)
    plot_trajectories(output / 'map_raw_tracks_overlay.png', scenario, native, tracks, extent, sides)
    frames = choose_snapshot_frames(tracks, snapshot_count, window_s, start_s, sides)
    snapshots = []
    panel, axes = plt.subplots(2, 3, figsize=(17, 10), layout='constrained')
    for index, frame in enumerate(frames):
        figure, ax = plt.subplots(figsize=(12, 9), layout='constrained')
        item = plot_snapshot(ax, scenario, native, tracks, frame, extent)
        item['filename'] = f'footprints_{index + 1:02d}_frame_{frame}.png'
        figure.savefig(output / item['filename'], dpi=160)
        plt.close(figure)
        plot_snapshot(axes.flat[index], scenario, native, tracks, frame, extent)
        snapshots.append(item)
    axes.flat[5].axis('off')
    if snapshot_count < 5:
        for index in range(snapshot_count, 5):
            axes.flat[index].axis('off')
    legend = [Line2D([0], [0], color=color, lw=5, label=kind) for kind, color in TYPE_COLORS.items()]
    axes.flat[5].legend(handles=legend, loc='center', frameon=False)
    panel.suptitle('One shared recording window; identical axes and original dimensions/body yaw', fontsize=14)
    panel.savefig(output / 'footprints_shared_window.png', dpi=170)
    plt.close(panel)
    diagnostics = overlay_diagnostics(scenario, tracks, sides)
    with (output / 'heading_velocity_flags.csv').open('w', encoding='utf-8', newline='') as stream:
        fields = ['track_id', 'frame_id', 'timestamp_s', 'speed_mps', 'yaw_rad', 'heading_rad', 'velocity_direction_rad', 'heading_velocity_error_rad']
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(diagnostics['motion_heading_check']['flagged_states'])
    diagnostics['motion_heading_check'].pop('flagged_states')
    diagnostics['motion_heading_check']['flagged_states_file'] = 'heading_velocity_flags.csv'
    diagnostics['snapshots'] = snapshots
    diagnostics['snapshot_window_s'] = [snapshots[0]['timestamp_s'], snapshots[-1]['timestamp_s']]
    diagnostics['snapshot_selection'] = 'Explicit recording start time' if start_s is not None else 'Maximize approach coverage and observed actor count on a shared window; no geometry-based fitting'
    write_json(output / 'overlay_checks.json', diagnostics)
    with (output / 'snapshot_frames.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, ['frame_id', 'timestamp_s', 'actor_count', 'filename'])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in snapshots)
    return diagnostics
