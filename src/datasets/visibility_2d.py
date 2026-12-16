"""Finite-ray visibility of current CommonRoad OBB occupancies using Shapely.

No ray is extended past its target sample. Intervals are kept per object, so
joint occlusion does not destroy source-ID attribution.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import importlib.metadata
import json
import math
import traceback
from typing import Any

import numpy as np
from shapely.geometry import LineString, Polygon

from datasets.sind_native_validation import vehicle_corners
from planning_control.occluder_policy import dynamic_occluder_allowed
from planning_control.perception_coverage import angle_in_union


@dataclass(frozen=True)
class VisibilityConfig:
    sensor_range_m: float = 50.0
    sensor_fov_deg: float = 120.0
    observer_longitudinal_offset_m: float = 0.0
    boundary_sample_spacing_m: float = 0.5
    geometry_tolerance_m: float = 1e-7
    ray_endpoint_tolerance_m: float = 1e-6
    minimum_interior_intersection_length_m: float = 1e-6
    angular_tolerance_rad: float = 1e-9
    minimum_blocked_samples_for_event: int = 1
    minimum_blocked_fraction_for_event: float = 0.0
    observer_classes: tuple[str, ...] = ('car', 'truck', 'bus', 'motorcycle', 'tricycle')
    target_classes: tuple[str, ...] = ('bicycle', 'motorcycle', 'tricycle', 'pedestrian')
    occluder_classes: tuple[str, ...] = ('car', 'truck', 'bus', 'bicycle', 'motorcycle', 'tricycle', 'pedestrian')
    sensor_coverage_mode: str = 'single_sector'
    sensor_sectors: tuple[tuple[float, float], ...] = ()
    coverage_polygon_tolerance_m: float = .001

    @classmethod
    def from_dict(cls, values: dict):
        fields = cls.__dataclass_fields__
        kwargs = {key: value for key, value in values.items() if key in fields}
        for key in ('observer_classes', 'target_classes', 'occluder_classes'):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        if 'sensor_sectors' in kwargs:
            kwargs['sensor_sectors'] = tuple(tuple(s) for s in kwargs['sensor_sectors'])
        instance = cls(**kwargs)
        for key in ('sensor_range_m', 'boundary_sample_spacing_m', 'geometry_tolerance_m',
                    'ray_endpoint_tolerance_m', 'minimum_interior_intersection_length_m'):
            if not math.isfinite(getattr(instance, key)) or getattr(instance, key) <= 0:
                raise ValueError(f'{key} must be finite and positive.')
        if not 0 < instance.sensor_fov_deg <= 360 or not math.isfinite(instance.observer_longitudinal_offset_m):
            raise ValueError('Invalid observer field of view or offset.')
        if instance.minimum_blocked_samples_for_event < 1 or not 0 <= instance.minimum_blocked_fraction_for_event <= 1:
            raise ValueError('Invalid event threshold.')
        if not math.isfinite(instance.angular_tolerance_rad) or instance.angular_tolerance_rad < 0:
            raise ValueError('Invalid angle tolerance.')
        if instance.sensor_coverage_mode not in ('single_sector', 'sector_union'):
            raise ValueError('Invalid sensor coverage mode.')
        if not math.isfinite(instance.coverage_polygon_tolerance_m) or not 0 < instance.coverage_polygon_tolerance_m < instance.sensor_range_m:
            raise ValueError('Invalid coverage polygon radial tolerance.')
        if instance.sensor_coverage_mode == 'sector_union':
            if not instance.sensor_sectors or any(len(s) != 2 or not np.isfinite(s).all() or
                not -180 <= s[0] <= 180 or not 0 < s[1] <= 360 for s in instance.sensor_sectors):
                raise ValueError('Invalid sensor sector union.')
        return instance


@dataclass
class Body:
    commonroad_id: int
    original_id: str
    namespace: str
    agent_type: str
    center: np.ndarray
    yaw: float
    length: float
    width: float
    polygon: Polygon
    interior: Any

    @classmethod
    def rectangle(cls, oid: int, xy, yaw: float, length: float, width: float,
                  config: VisibilityConfig, *, original_id=None, namespace='vehicle', agent_type='car'):
        if length <= 0 or width <= 0 or not np.isfinite([*xy, yaw, length, width]).all():
            raise ValueError('Non-finite or nonpositive OBB geometry.')
        center = np.asarray(xy, dtype=float)
        polygon = Polygon(vehicle_corners(center, length, width, yaw))
        return cls(int(oid), str(oid) if original_id is None else str(original_id), namespace,
                   agent_type, center, float(yaw), float(length), float(width), polygon,
                   polygon.buffer(-config.geometry_tolerance_m, join_style=2))


def probe_backend() -> dict:
    result = {'selected_backend': 'shapely_obb_finite_ray', 'pycrcc_used': False}
    try:
        import commonroad_dc.pycrcc as pycrcc
        result.update(pycrcc_import_success=True, pycrcc_module=str(pycrcc.__file__),
                      rectobb_runtime_doc=pycrcc.RectOBB.__doc__,
                      raytrace_runtime_doc=pycrcc.CollisionChecker.raytrace.__doc__)
        # This module implements the explicitly selected Shapely fallback only;
        # an available pycrcc is reported, never silently presented as used.
        result['reason'] = 'Shapely implementation selected explicitly; optional pycrcc import is available.'
    except Exception as exc:
        result.update(pycrcc_import_success=False, import_error_type=type(exc).__name__,
                      import_error=str(exc), import_traceback=traceback.format_exc(),
                      reason='commonroad_dc import failed; use the existing Shapely environment without upgrading installed dependencies.')
    for name in ('commonroad-io', 'commonroad-drivability-checker', 'numpy', 'shapely', 'matplotlib', 'pillow'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    result['reference_api'] = {'RectOBB': 'r_x=length/2, r_y=width/2, orientation_rad, center_x, center_y',
                               'attribution': 'One geometry intersection per occluder; intervals are not merged across IDs.'}
    return result


def bodies_at_time(scenario, mapping: dict[int, dict], step: int, config: VisibilityConfig) -> dict[int, Body]:
    bodies = {}
    for obstacle in scenario.dynamic_obstacles:
        state = obstacle.state_at_time(step)
        occupancy = obstacle.occupancy_at_time(step)
        if state is None:
            if occupancy is not None:
                raise ValueError('Occupancy exists without an observed state.')
            continue
        if occupancy is None:
            raise ValueError('Observed state has no occupancy.')
        if not all(hasattr(occupancy, key) for key in ('length', 'width', 'orientation', 'center')):
            raise ValueError('Current scene requires rectangular OBB occupancies; no size template is silently invented.')
        entry = mapping[obstacle.obstacle_id]
        # The occupancy is already placed/rotated by CommonRoad, including any
        # shape-origin shift. Use its center/yaw once, not state.position twice.
        center = np.array(occupancy.center.coords[0])
        body = Body.rectangle(obstacle.obstacle_id, center, occupancy.orientation, occupancy.length,
                              occupancy.width, config, original_id=entry['original_id'],
                              namespace=entry['source_namespace'], agent_type=entry['original_agent_type'])
        if body.polygon.hausdorff_distance(occupancy.shapely_object) > 1e-8:
            raise ValueError('OBB differs from the CommonRoad world occupancy (possible duplicate pose transform).')
        bodies[body.commonroad_id] = body
    return bodies


def boundary_samples(body: Body, spacing: float) -> np.ndarray:
    vertices = np.asarray(body.polygon.exterior.coords)[:-1]
    points = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        segments = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / spacing)))
        points.extend(a + (b - a) * index / segments for index in range(segments))
    # Every corner appears exactly once; an edge's end is the next edge's start.
    return np.asarray(points)


def observer_point(body: Body, config: VisibilityConfig) -> np.ndarray:
    return body.center + config.observer_longitudinal_offset_m * np.array([math.cos(body.yaw), math.sin(body.yaw)])


def coverage(origin: np.ndarray, point: np.ndarray, yaw: float, config: VisibilityConfig):
    delta = point - origin
    distance = float(np.linalg.norm(delta))
    angle = math.atan2(delta[1], delta[0]) - yaw if distance > config.ray_endpoint_tolerance_m else 0.0
    angle = math.atan2(math.sin(angle), math.cos(angle))
    in_range = distance <= config.sensor_range_m + config.geometry_tolerance_m
    in_fov = (angle_in_union(angle, config) if config.sensor_coverage_mode == 'sector_union' else
              abs(angle) <= math.radians(config.sensor_fov_deg) / 2 + config.angular_tolerance_rad)
    return distance, angle, bool(in_range), bool(in_fov)


def ray_intervals(origin: np.ndarray, endpoint: np.ndarray, bodies: dict[int, Body],
                  exclude: set[int], config: VisibilityConfig) -> list[dict]:
    delta = endpoint - origin
    distance = float(np.linalg.norm(delta))
    if distance <= 2 * config.ray_endpoint_tolerance_m:
        return []
    direction = delta / distance
    ray = LineString([origin, endpoint])
    bounds = ray.bounds
    intervals = []
    for oid, body in bodies.items():
        if oid in exclude or not dynamic_occluder_allowed(body.agent_type,config) or body.interior.is_empty:
            continue
        box = body.interior.bounds
        if box[2] < bounds[0] or box[0] > bounds[2] or box[3] < bounds[1] or box[1] > bounds[3]:
            continue
        intersection = ray.intersection(body.interior)
        parts = list(intersection.geoms) if hasattr(intersection, 'geoms') else [intersection]
        for part in parts:
            if part.is_empty or part.geom_type not in ('LineString', 'LinearRing'):
                continue
            coordinates = np.asarray(part.coords)
            projection = (coordinates - origin) @ direction
            start = max(float(projection.min()), config.ray_endpoint_tolerance_m)
            end = min(float(projection.max()), distance - config.ray_endpoint_tolerance_m)
            if end - start <= config.minimum_interior_intersection_length_m:
                continue
            intervals.append(dict(commonroad_id=oid, original_id=body.original_id, source_namespace=body.namespace,
                                  agent_type=body.agent_type, entry_distance_m=start, exit_distance_m=end,
                                  entry_xy=(origin + start * direction).tolist(), exit_xy=(origin + end * direction).tolist()))
    return sorted(intervals, key=lambda value: (value['entry_distance_m'], value['commonroad_id']))


def analyse_pair(observer: Body, target: Body, bodies: dict[int, Body], config: VisibilityConfig) -> dict:
    if observer.commonroad_id == target.commonroad_id:
        raise ValueError('Observer cannot be its own target.')
    origin = observer_point(observer, config)
    exclude = {observer.commonroad_id, target.commonroad_id}
    points = boundary_samples(target, config.boundary_sample_spacing_m)
    samples = []
    contributions: dict[int, dict] = {}
    center_hits = ray_intervals(origin, target.center, bodies, exclude, config)
    center_distance, center_angle, center_range, center_fov = coverage(origin, target.center, observer.yaw, config)
    for index, point in enumerate(points):
        distance, angle, in_range, in_fov = coverage(origin, point, observer.yaw, config)
        eligible = in_range and in_fov
        hits = ray_intervals(origin, point, bodies, exclude, config) if eligible else []
        hit_ids = sorted({hit['commonroad_id'] for hit in hits})
        for oid in hit_ids:
            count = contributions.setdefault(oid, dict(blocked_sample_hits=0, first_hit_samples=0, uniquely_blocked_samples=0))
            count['blocked_sample_hits'] += 1
            count['first_hit_samples'] += int(oid == hits[0]['commonroad_id'])
            count['uniquely_blocked_samples'] += int(len(hit_ids) == 1)
        samples.append(dict(sample_index=index, point=point.tolist(), distance_m=distance,
                            relative_angle_rad=angle, in_range=in_range, in_fov=in_fov, eligible=eligible,
                            blocked=bool(hits) if eligible else None, hits=hits))
    valid = sum(s['eligible'] for s in samples)
    blocked = sum(s['blocked'] is True for s in samples)
    visible = valid - blocked
    in_range_count = sum(s['in_range'] for s in samples)
    in_fov_count = sum(s['in_fov'] for s in samples)
    if not valid:
        status = ('out_of_range' if not in_range_count else 'out_of_fov' if not in_fov_count else 'outside_joint_range_fov')
    elif not blocked:
        status = 'geometrically_clear'
    elif visible:
        status = 'partial_occlusion'
    else:
        status = 'full_occlusion' if valid == len(samples) else 'all_eligible_samples_blocked_partial_coverage'
    occluded = bool(valid and blocked >= config.minimum_blocked_samples_for_event
                    and blocked / valid >= config.minimum_blocked_fraction_for_event)
    return dict(observer_commonroad_id=observer.commonroad_id, observer_original_id=observer.original_id,
                observer_namespace=observer.namespace, observer_class=observer.agent_type,
                target_commonroad_id=target.commonroad_id, target_original_id=target.original_id,
                target_namespace=target.namespace, target_class=target.agent_type,
                observer_x_m=float(origin[0]), observer_y_m=float(origin[1]), observer_yaw_rad=observer.yaw,
                target_center_x_m=float(target.center[0]), target_center_y_m=float(target.center[1]),
                center_distance_m=center_distance, center_relative_angle_rad=center_angle,
                center_in_range=center_range, center_in_fov=center_fov,
                center_los_blocked=bool(center_hits), center_los_blockers=sorted({h['commonroad_id'] for h in center_hits}),
                center_los_blocker_original_ids=[bodies[oid].original_id for oid in sorted({h['commonroad_id'] for h in center_hits})],
                total_contour_samples=len(samples), in_range_samples=in_range_count, in_fov_samples=in_fov_count,
                eligible_samples=valid, visible_samples=visible, blocked_samples=blocked,
                visible_sample_fraction=visible / valid if valid else None,
                blocked_sample_fraction=blocked / valid if valid else None,
                complete_contour_in_coverage=valid == len(samples), occlusion_class=status,
                raw_occluded=occluded, confirmed_occluded=occluded,
                occluder_commonroad_ids=sorted(contributions),
                occluder_original_ids=[bodies[oid].original_id for oid in sorted(contributions)],
                observer_target_annotation_overlap_area_m2=float(observer.polygon.intersection(target.polygon).area),
                samples=samples, center_hits=center_hits, contributions=contributions)


def interval_union_length(intervals: list[dict]) -> float:
    merged = []
    for start, end in sorted((h['entry_distance_m'], h['exit_distance_m']) for h in intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)
