from __future__ import annotations

import warnings
from dataclasses import dataclass
from math import atan2, cos, pi, sin
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.image import AxesImage
from matplotlib.transforms import Affine2D
import numpy as np
from shapely.geometry import GeometryCollection, LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring, unary_union

from chinese_intersection_map import (
    RoadMapGeometry,
    ScenarioConfig,
    build_chinese_intersection_geometry,
    draw_motion_arrow,
    plot_chinese_intersection_map,
)


EGO_FACE_COLOR = "#1F77B4"
EGO_EDGE_COLOR = "#0B2E59"
TRUCK_FACE_COLOR = "#D62728"
TRUCK_EDGE_COLOR = "#7F0000"
VRU_FACE_COLOR = "white"
VRU_EDGE_COLOR = "black"

ASSET_DIR = Path(__file__).resolve().parent / "picture"
EGO_ICON_PATH = ASSET_DIR / "ego_blue_car.png"
TRUCK_ICON_PATH = ASSET_DIR / "occluding_truck_orange.png"
VRU_ICON_PATH = ASSET_DIR / "vru_ebike.png"

SCENE_EGO_CENTER = (2.0, -22.0)
SCENE_EGO_HEADING = pi / 2.0
DEFAULT_EGO_APPROACH_EXTENSION_LENGTH = 15.0
SCENE_TRUCK_CENTER = (6.0, -20.0)
SCENE_TRUCK_HEADING = pi / 2.0
SCENE_TRUCK_LENGTH = 10.0
SCENE_TRUCK_WIDTH = 2.5
SCENE_VRU_CENTER = (14.0, -8.5)
SCENE_VRU_HEADING = pi
SCENE_VRU_LENGTH = 1.8
SCENE_VRU_WIDTH = 1.2

EGO_ICON_SOURCE_HEADING = pi
TRUCK_ICON_SOURCE_HEADING = 0.0
VRU_ICON_SOURCE_HEADING = pi / 2.0


@dataclass(frozen=True)
class IconPlacement:
    center: Tuple[float, float]
    length: float
    width: float
    heading: float
    image_path: Path


@dataclass(frozen=True)
class State2D:
    x: float
    y: float
    heading: float
    speed: float = 0.0

    @property
    def point(self) -> Point:
        return Point(self.x, self.y)


@dataclass(frozen=True)
class Path2D:
    points: Tuple[Tuple[float, float], ...]
    arc_lengths: Tuple[float, ...]
    headings: Tuple[float, ...]
    total_length: float
    metadata: Optional[Mapping[str, Any]] = None

    @property
    def line(self) -> LineString:
        return LineString(self.points)


@dataclass(frozen=True)
class VRUPathSourceConfig:
    source: str = "synthetic"
    sind_csv_path: str | None = None
    max_sind_paths: int = 5
    fallback_to_synthetic: bool = True

    def __post_init__(self) -> None:
        if self.source not in {"synthetic", "sind"}:
            raise ValueError("source must be 'synthetic' or 'sind'.")
        if self.max_sind_paths < 1:
            raise ValueError("max_sind_paths must be at least 1.")


@dataclass(frozen=True)
class ScenarioSnapshot:
    road_map: RoadMapGeometry
    ego_initial_state: State2D
    ego_left_turn_path: Path2D
    ego_forward_corridor: BaseGeometry
    vru_path_set: Tuple[Path2D, ...]
    vru_corridors: Tuple[BaseGeometry, ...]
    occluder: Polygon
    visible_region: BaseGeometry
    blind_region: BaseGeometry
    collision_corridors: Tuple[BaseGeometry, ...]
    active_path_indices: Tuple[int, ...]
    risk_support_domains: Tuple[BaseGeometry, ...]
    total_risk_support_domain: BaseGeometry
    emergence_boundary: BaseGeometry
    config: Optional[ScenarioConfig] = None


def _normalize_angle(angle: float) -> float:
    return atan2(sin(angle), cos(angle))


def _deduplicate_points(points: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    deduped: List[Tuple[float, float]] = []
    for point in points:
        p = (float(point[0]), float(point[1]))
        if not deduped or np.linalg.norm(np.subtract(p, deduped[-1])) > 1e-9:
            deduped.append(p)
    return deduped


def _make_path(points: Sequence[Tuple[float, float]]) -> Path2D:
    deduped = _deduplicate_points(points)
    if len(deduped) < 2:
        raise ValueError("A Path2D requires at least two distinct points.")

    arc_lengths = [0.0]
    segment_headings: List[float] = []
    for start, end in zip(deduped[:-1], deduped[1:]):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        ds = float(np.hypot(dx, dy))
        if ds <= 0:
            continue
        arc_lengths.append(arc_lengths[-1] + ds)
        segment_headings.append(float(atan2(dy, dx)))

    headings = segment_headings + [segment_headings[-1]]
    return Path2D(
        points=tuple(deduped),
        arc_lengths=tuple(arc_lengths),
        headings=tuple(headings),
        total_length=arc_lengths[-1],
    )


def _sample_cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    num: int = 50,
) -> List[Tuple[float, float]]:
    if num < 2:
        raise ValueError("num must be at least 2.")
    p0_array = np.array(p0, dtype=float)
    p1_array = np.array(p1, dtype=float)
    p2_array = np.array(p2, dtype=float)
    p3_array = np.array(p3, dtype=float)
    samples: List[Tuple[float, float]] = []
    for t in np.linspace(0.0, 1.0, num):
        point = (
            (1.0 - t) ** 3 * p0_array
            + 3.0 * (1.0 - t) ** 2 * t * p1_array
            + 3.0 * (1.0 - t) * t**2 * p2_array
            + t**3 * p3_array
        )
        samples.append((float(point[0]), float(point[1])))
    return samples


def _regularize(geometry: BaseGeometry) -> BaseGeometry:
    if geometry.is_empty:
        return geometry
    fixed = geometry.buffer(0)
    return fixed if not fixed.is_empty else geometry


def _difference(lhs: BaseGeometry, rhs: BaseGeometry) -> BaseGeometry:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="divide by zero encountered in difference",
            category=RuntimeWarning,
        )
        return lhs.difference(rhs)


def _oriented_rectangle_polygon(
    center: Tuple[float, float], length: float, width: float, heading: float
) -> Polygon:
    center_array = np.array(center, dtype=float)
    forward = np.array([cos(heading), sin(heading)], dtype=float)
    left = np.array([-sin(heading), cos(heading)], dtype=float)
    corners = [
        center_array + sf * 0.5 * length * forward + sl * 0.5 * width * left
        for sf, sl in ((1, 1), (1, -1), (-1, -1), (-1, 1))
    ]
    return Polygon([tuple(corner) for corner in corners])


def _load_icon(image_path: Path) -> np.ndarray:
    if not image_path.exists():
        raise FileNotFoundError(f"Missing scenario icon: {image_path}")
    image = mpimg.imread(image_path)
    if image.ndim == 3 and image.shape[-1] == 4:
        alpha = image[:, :, 3]
        ys, xs = np.where(alpha > 0.01)
        if len(xs) > 0 and len(ys) > 0:
            image = image[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return image


def draw_oriented_icon(
    ax: plt.Axes,
    image_path: Path,
    center: Tuple[float, float],
    length: float,
    width: float,
    heading: float,
    source_heading: float,
    length_axis: str = "x",
    zorder: int = 8,
) -> AxesImage:
    image = _load_icon(image_path)
    if length_axis == "x":
        extent = (-0.5 * length, 0.5 * length, -0.5 * width, 0.5 * width)
    elif length_axis == "y":
        extent = (-0.5 * width, 0.5 * width, -0.5 * length, 0.5 * length)
    else:
        raise ValueError("length_axis must be 'x' or 'y'.")

    transform = (
        Affine2D()
        .rotate(heading - source_heading)
        .translate(center[0], center[1])
        + ax.transData
    )
    artist = ax.imshow(
        image,
        extent=extent,
        origin="upper",
        interpolation="antialiased",
        transform=transform,
        zorder=zorder,
    )
    artist.scenario_icon = IconPlacement(
        center=center,
        length=length,
        width=width,
        heading=heading,
        image_path=image_path,
    )
    return artist


def build_scene_occluding_truck_polygon() -> Polygon:
    return _oriented_rectangle_polygon(
        SCENE_TRUCK_CENTER,
        SCENE_TRUCK_LENGTH,
        SCENE_TRUCK_WIDTH,
        SCENE_TRUCK_HEADING,
    )


def _resolve_approach_extension_length(
    config: Optional[ScenarioConfig] = None,
    approach_extension_length: Optional[float] = None,
) -> float:
    value = (
        getattr(config, "approach_extension_length", DEFAULT_EGO_APPROACH_EXTENSION_LENGTH)
        if approach_extension_length is None
        else approach_extension_length
    )
    numeric_value = float(value)
    if not np.isfinite(numeric_value) or numeric_value < 0.0:
        raise ValueError("approach_extension_length must be a finite non-negative number.")
    return numeric_value


def build_scene_ego_state(
    approach_extension_length: float = DEFAULT_EGO_APPROACH_EXTENSION_LENGTH,
) -> State2D:
    extension = _resolve_approach_extension_length(
        approach_extension_length=approach_extension_length
    )
    return State2D(
        x=SCENE_EGO_CENTER[0],
        y=SCENE_EGO_CENTER[1] - extension,
        heading=SCENE_EGO_HEADING,
        speed=0.0,
    )


def build_ego_left_turn_path(
    config: ScenarioConfig,
    road_map: RoadMapGeometry,
    approach_extension_length: Optional[float] = None,
) -> Path2D:
    """Build the ego path from the south approach into the west exit."""
    del road_map

    total_side = config.total_side_width
    extension = _resolve_approach_extension_length(config, approach_extension_length)
    start_x, start_y = SCENE_EGO_CENTER
    approach_x = start_x
    exit_y = 0.5 * config.lane_width
    radius = total_side + exit_y
    turn_center = (approach_x - radius, exit_y - radius)

    extended_approach_y = np.linspace(start_y - extension, start_y, 16)
    extended_approach = [(approach_x, y) for y in extended_approach_y]
    approach_y = np.linspace(start_y, turn_center[1], 18)
    approach = [(approach_x, y) for y in approach_y]

    arc_angles = np.linspace(0.0, pi / 2.0, 36)
    arc = [
        (
            turn_center[0] + radius * cos(theta),
            turn_center[1] + radius * sin(theta),
        )
        for theta in arc_angles
    ]

    exit_x = np.linspace(turn_center[0], -0.6 * config.map_size, 34)
    exit_leg = [(x, exit_y) for x in exit_x]

    return _make_path([*extended_approach, *approach, *arc, *exit_leg])


def build_vru_ghost_probing_paths(
    config: ScenarioConfig, road_map: RoadMapGeometry
) -> Tuple[Path2D, ...]:
    """Generate a deterministic finite set of smooth hidden VRU candidate paths."""
    total_side = config.total_side_width
    _cw_minx, cw_miny, _cw_maxx, cw_maxy = road_map.crosswalks[
        "south_crosswalk"
    ].bounds
    crosswalk_center_y = 0.5 * (cw_miny + cw_maxy)
    start = SCENE_VRU_CENTER
    candidate_specs = [
        # Slight upward arc into the left-turn conflict area.
        (start, (10.5, -7.6), (4.0, -5.8), (-5.0, -4.5)),
        # Near east-to-west crossing, used as the primary ghost-probing trend.
        (start, (9.5, -8.6), (3.0, -8.3), (-6.0, -8.0)),
        # Slight downward arc through the southern crossing region.
        (start, (9.8, -9.7), (3.5, -10.8), (-5.5, -11.4)),
        # Diagonal conflict entry toward the ego left-turn corridor.
        (start, (10.8, -7.8), (6.8, -4.8), (1.0, -2.6)),
        # Smooth crosswalk-like path, without a hard vertical kink.
        (
            start,
            (11.0, -10.8),
            (4.0, crosswalk_center_y),
            (-0.8 * total_side, crosswalk_center_y),
        ),
    ]

    paths = tuple(
        _make_path(_sample_cubic_bezier(*spec, num=50)) for spec in candidate_specs
    )
    usable_paths = tuple(
        path
        for path in paths
        if path.line.intersects(road_map.omega_vru) or path.line.intersects(road_map.omega)
    )
    if len(usable_paths) != len(paths):
        raise ValueError("All VRU candidate paths must intersect the benchmark map.")
    return paths


def build_vru_paths_from_source(
    config: ScenarioConfig,
    road_map: RoadMapGeometry,
    path_source_config: VRUPathSourceConfig | None = None,
) -> Tuple[Path2D, ...]:
    """Build synthetic paths by default, or load aligned SIND e-bike paths."""
    source_config = (
        VRUPathSourceConfig() if path_source_config is None else path_source_config
    )
    if source_config.source == "synthetic":
        return build_vru_ghost_probing_paths(config, road_map)

    try:
        if not source_config.sind_csv_path:
            raise ValueError("sind_csv_path is required when source='sind'.")

        from adapters.sind_to_path2d import build_path2d_set_from_sind_segments
        from datasets.coordinate_alignment import (
            TrajectoryAlignmentConfig,
            transform_sind_segment_to_scene,
        )
        from datasets.sind_ebike_loader import load_sind_ebike_trajectories
        from datasets.sind_path_library import (
            SINDPathLibraryConfig,
            extract_candidate_ebike_segments,
        )

        trajectories = load_sind_ebike_trajectories(source_config.sind_csv_path)
        segments = extract_candidate_ebike_segments(
            trajectories,
            SINDPathLibraryConfig(max_paths=source_config.max_sind_paths),
        )
        alignment_config = TrajectoryAlignmentConfig(
            target_start=SCENE_VRU_CENTER,
            target_heading=SCENE_VRU_HEADING,
        )
        aligned_segments = [
            transform_sind_segment_to_scene(segment, alignment_config)
            for segment in segments
        ]
        paths = build_path2d_set_from_sind_segments(
            aligned_segments,
            max_paths=source_config.max_sind_paths,
        )
        if not paths:
            raise ValueError("No usable SIND e-bike candidate paths were produced.")
        return paths
    except Exception as exc:
        if not source_config.fallback_to_synthetic:
            raise
        warnings.warn(
            f"Failed to build SIND VRU candidate paths; falling back to synthetic paths: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return build_vru_ghost_probing_paths(config, road_map)


def build_ego_corridor(path: Path2D, config: ScenarioConfig) -> BaseGeometry:
    radius = 0.5 * config.vehicle_width + config.ego_safety_buffer
    return _regularize(path.line.buffer(radius, cap_style=2, join_style=1))


def build_vru_corridor(path: Path2D, config: ScenarioConfig) -> BaseGeometry:
    radius = config.vru_radius + config.vru_safety_buffer
    return _regularize(path.line.buffer(radius, cap_style=2, join_style=1))


def compute_collision_corridors(
    ego_forward_corridor: BaseGeometry, vru_corridors: Sequence[BaseGeometry]
) -> Tuple[BaseGeometry, ...]:
    return tuple(
        _regularize(ego_forward_corridor.intersection(vru_corridor))
        for vru_corridor in vru_corridors
    )


def _build_sensor_sector(ego_pose: State2D, road_map: RoadMapGeometry, config: ScenarioConfig) -> BaseGeometry:
    half_fov = np.deg2rad(config.sensor_fov_deg) / 2.0
    angles = np.linspace(ego_pose.heading - half_fov, ego_pose.heading + half_fov, 96)
    coords = [(ego_pose.x, ego_pose.y)]
    coords.extend(
        (
            ego_pose.x + config.sensor_range * cos(angle),
            ego_pose.y + config.sensor_range * sin(angle),
        )
        for angle in angles
    )
    coords.append((ego_pose.x, ego_pose.y))
    return _regularize(Polygon(coords).intersection(road_map.omega))


def _build_occlusion_shadow(
    ego_pose: State2D,
    road_map: RoadMapGeometry,
    occluder: Polygon,
    config: ScenarioConfig,
) -> BaseGeometry:
    sensor_sector = _build_sensor_sector(ego_pose, road_map, config)
    visible_occluder = occluder.intersection(sensor_sector)
    if visible_occluder.is_empty:
        return GeometryCollection()

    half_fov = np.deg2rad(config.sensor_fov_deg) / 2.0
    candidates: List[Tuple[float, Tuple[float, float]]] = []
    for x, y in _iter_geometry_coords(visible_occluder):
        rel_angle = _normalize_angle(atan2(y - ego_pose.y, x - ego_pose.x) - ego_pose.heading)
        if -half_fov - 1e-9 <= rel_angle <= half_fov + 1e-9:
            candidates.append((rel_angle, (float(x), float(y))))

    if len(candidates) < 2:
        return GeometryCollection()

    rel_min, min_vertex = min(candidates, key=lambda item: item[0])
    rel_max, max_vertex = max(candidates, key=lambda item: item[0])
    if rel_min >= rel_max:
        return GeometryCollection()

    min_angle = ego_pose.heading + rel_min
    max_angle = ego_pose.heading + rel_max
    far_min = (
        ego_pose.x + config.sensor_range * cos(min_angle),
        ego_pose.y + config.sensor_range * sin(min_angle),
    )
    far_max = (
        ego_pose.x + config.sensor_range * cos(max_angle),
        ego_pose.y + config.sensor_range * sin(max_angle),
    )

    shadow = Polygon([min_vertex, max_vertex, far_max, far_min])
    if not shadow.is_valid:
        shadow = shadow.buffer(0)
    return _regularize(_difference(shadow.intersection(sensor_sector), occluder))


def compute_visible_and_blind_region(
    ego_pose: State2D,
    road_map: RoadMapGeometry,
    occluder: Polygon,
    config: ScenarioConfig,
) -> Tuple[BaseGeometry, BaseGeometry]:
    sensor_sector = _build_sensor_sector(ego_pose, road_map, config)
    shadow = _build_occlusion_shadow(ego_pose, road_map, occluder, config)
    blind_region = _regularize(sensor_sector.intersection(shadow))
    visible_region = _regularize(
        _difference(sensor_sector, unary_union([blind_region, occluder]))
    )
    return visible_region, blind_region


def _projection_values(line: LineString, geometry: BaseGeometry) -> List[float]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Point":
        point = geometry
        return [float(line.project(point))]
    if geometry.geom_type == "MultiPoint":
        return [float(line.project(point)) for point in geometry.geoms]
    if geometry.geom_type == "LineString":
        coords = list(geometry.coords)
        return [float(line.project(Point(coord))) for coord in coords]
    if geometry.geom_type == "MultiLineString":
        values: List[float] = []
        for part in geometry.geoms:
            values.extend(_projection_values(line, part))
        return values
    if geometry.geom_type == "GeometryCollection":
        values = []
        for part in geometry.geoms:
            values.extend(_projection_values(line, part))
        return values
    return [float(line.project(geometry.representative_point()))]


def compute_risk_support_domains(
    vru_path_set: Sequence[Path2D],
    vru_corridors: Sequence[BaseGeometry],
    collision_corridors: Sequence[BaseGeometry],
    blind_region: BaseGeometry,
    config: ScenarioConfig,
) -> Tuple[Tuple[BaseGeometry, ...], BaseGeometry, Tuple[int, ...]]:
    max_reachable_distance = config.vru_speed_max * config.risk_time_horizon
    radius = config.vru_radius + config.vru_safety_buffer
    domains: List[BaseGeometry] = []
    active_indices: List[int] = []

    for index, (path, vru_corridor, collision_corridor) in enumerate(
        zip(vru_path_set, vru_corridors, collision_corridors)
    ):
        if collision_corridor.is_empty or blind_region.is_empty:
            domains.append(GeometryCollection())
            continue

        line_collision = path.line.intersection(collision_corridor)
        projections = _projection_values(path.line, line_collision)
        if not projections:
            projections = _projection_values(path.line, collision_corridor)
        if not projections:
            domains.append(GeometryCollection())
            continue

        lower = max(0.0, min(projections) - max_reachable_distance)
        upper = min(path.total_length, max(projections))
        if upper <= lower:
            domains.append(GeometryCollection())
            continue

        reachable_centerline = substring(path.line, lower, upper)
        reachable_corridor = reachable_centerline.buffer(radius, cap_style=2, join_style=1)
        support_domain = _regularize(
            reachable_corridor.intersection(vru_corridor).intersection(blind_region)
        )
        domains.append(support_domain)
        if not support_domain.is_empty:
            active_indices.append(index)

    non_empty_domains = [domain for domain in domains if not domain.is_empty]
    total_domain = (
        _regularize(unary_union(non_empty_domains))
        if non_empty_domains
        else GeometryCollection()
    )
    return tuple(domains), total_domain, tuple(active_indices)


def _compute_emergence_boundary(
    blind_region: BaseGeometry,
    vru_corridors: Sequence[BaseGeometry],
    total_risk_support_domain: BaseGeometry,
) -> BaseGeometry:
    if blind_region.is_empty:
        return GeometryCollection()
    vru_domain = unary_union(list(vru_corridors))
    boundary_seed = total_risk_support_domain if not total_risk_support_domain.is_empty else vru_domain
    return blind_region.boundary.intersection(boundary_seed.buffer(0.05))


def build_unprotected_left_turn_ghost_probing_scenario(
    config: Optional[ScenarioConfig] = None,
    road_map: Optional[RoadMapGeometry] = None,
    path_source_config: VRUPathSourceConfig | None = None,
) -> ScenarioSnapshot:
    config = ScenarioConfig() if config is None else config
    road_map = build_chinese_intersection_geometry(config) if road_map is None else road_map

    approach_extension_length = _resolve_approach_extension_length(config)
    ego_left_turn_path = build_ego_left_turn_path(
        config,
        road_map,
        approach_extension_length=approach_extension_length,
    )
    ego_initial_state = build_scene_ego_state(approach_extension_length)
    if not np.allclose(
        ego_left_turn_path.points[0],
        (ego_initial_state.x, ego_initial_state.y),
        atol=1.0e-9,
    ):
        raise ValueError("Ego path must start from ego_initial_state.")
    if abs(_normalize_angle(ego_left_turn_path.headings[0] - SCENE_EGO_HEADING)) > 1e-6:
        raise ValueError("Ego path initial heading must match SCENE_EGO_HEADING.")
    ego_forward_corridor = build_ego_corridor(ego_left_turn_path, config)
    vru_path_set = build_vru_paths_from_source(config, road_map, path_source_config)
    vru_corridors = tuple(build_vru_corridor(path, config) for path in vru_path_set)
    occluder = build_scene_occluding_truck_polygon()
    visible_region, blind_region = compute_visible_and_blind_region(
        ego_initial_state, road_map, occluder, config
    )
    collision_corridors = compute_collision_corridors(ego_forward_corridor, vru_corridors)
    risk_support_domains, total_risk_support_domain, active_path_indices = (
        compute_risk_support_domains(
            vru_path_set,
            vru_corridors,
            collision_corridors,
            blind_region,
            config,
        )
    )
    emergence_boundary = _compute_emergence_boundary(
        blind_region, vru_corridors, total_risk_support_domain
    )

    return ScenarioSnapshot(
        road_map=road_map,
        ego_initial_state=ego_initial_state,
        ego_left_turn_path=ego_left_turn_path,
        ego_forward_corridor=ego_forward_corridor,
        vru_path_set=vru_path_set,
        vru_corridors=vru_corridors,
        occluder=occluder,
        visible_region=visible_region,
        blind_region=blind_region,
        collision_corridors=collision_corridors,
        active_path_indices=active_path_indices,
        risk_support_domains=risk_support_domains,
        total_risk_support_domain=total_risk_support_domain,
        emergence_boundary=emergence_boundary,
        config=config,
    )


def build_scenario_snapshot(
    config: Optional[ScenarioConfig] = None,
    road_map: Optional[RoadMapGeometry] = None,
    path_source_config: VRUPathSourceConfig | None = None,
) -> ScenarioSnapshot:
    return build_unprotected_left_turn_ghost_probing_scenario(
        config,
        road_map,
        path_source_config,
    )


def _iter_polygons(geometry: BaseGeometry) -> Iterable[Polygon]:
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type == "MultiPolygon":
        yield from geometry.geoms
    elif geometry.geom_type == "GeometryCollection":
        for part in geometry.geoms:
            yield from _iter_polygons(part)


def _iter_geometry_coords(geometry: BaseGeometry) -> Iterable[Tuple[float, float]]:
    if geometry.is_empty:
        return
    if geometry.geom_type == "Point":
        yield (geometry.x, geometry.y)
    elif geometry.geom_type in {"LineString", "LinearRing"}:
        yield from geometry.coords
    elif geometry.geom_type == "Polygon":
        yield from geometry.exterior.coords
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _iter_geometry_coords(part)


def _add_fill(
    ax: plt.Axes,
    geometry: BaseGeometry,
    *,
    facecolor: str,
    edgecolor: str,
    alpha: float,
    linewidth: float = 1.0,
    zorder: float = 3.0,
    hatch: Optional[str] = None,
) -> None:
    for polygon in _iter_polygons(geometry):
        ax.add_patch(
            patches.Polygon(
                np.asarray(polygon.exterior.coords),
                closed=True,
                facecolor=facecolor,
                edgecolor=edgecolor,
                alpha=alpha,
                linewidth=linewidth,
                zorder=zorder,
                hatch=hatch,
            )
        )


def _iter_lines(geometry: BaseGeometry) -> Iterable[LineString]:
    if geometry.is_empty:
        return
    if geometry.geom_type == "LineString":
        yield geometry
    elif geometry.geom_type == "MultiLineString":
        yield from geometry.geoms
    elif geometry.geom_type == "GeometryCollection":
        for part in geometry.geoms:
            yield from _iter_lines(part)
    elif geometry.geom_type in {"Polygon", "MultiPolygon"}:
        for polygon in _iter_polygons(geometry):
            yield LineString(polygon.exterior.coords)


def _plot_geometry_lines(
    ax: plt.Axes,
    geometry: BaseGeometry,
    *,
    color: str,
    linewidth: float,
    linestyle: str = "-",
    zorder: float = 5.0,
) -> None:
    for line in _iter_lines(geometry):
        x, y = line.xy
        ax.plot(x, y, color=color, linewidth=linewidth, linestyle=linestyle, zorder=zorder)


def _plot_path(
    ax: plt.Axes,
    path: Path2D,
    *,
    color: str,
    linewidth: float,
    linestyle: str = "-",
    alpha: float = 1.0,
    zorder: float = 6.0,
) -> None:
    points = np.asarray(path.points)
    ax.plot(
        points[:, 0],
        points[:, 1],
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        zorder=zorder,
    )


def _geometry_anchor(
    geometry: BaseGeometry,
    fallback: Tuple[float, float],
) -> Tuple[float, float]:
    if geometry.is_empty:
        return fallback
    point = geometry.representative_point()
    return (float(point.x), float(point.y))


def _largest_nonempty_geometry(geometries: Sequence[BaseGeometry]) -> Optional[BaseGeometry]:
    nonempty = [geometry for geometry in geometries if not geometry.is_empty]
    if not nonempty:
        return None
    return max(nonempty, key=lambda geometry: geometry.area)


def _annotate_debug_feature(
    ax: plt.Axes,
    text: str,
    xy: Tuple[float, float],
    xytext: Tuple[float, float],
    *,
    color: str = "#222222",
) -> None:
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords="data",
        ha="center",
        va="center",
        fontsize=8.5,
        color=color,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "edgecolor": color,
            "linewidth": 0.6,
            "alpha": 0.82,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": color,
            "linewidth": 0.9,
            "shrinkA": 2,
            "shrinkB": 3,
        },
        zorder=20,
    )


def draw_ego_vehicle(
    ax: plt.Axes,
    ego_state: State2D,
    config: ScenarioConfig,
    zorder: int = 7,
) -> AxesImage:
    return draw_oriented_icon(
        ax,
        image_path=EGO_ICON_PATH,
        center=(ego_state.x, ego_state.y),
        length=config.vehicle_length,
        width=config.vehicle_width,
        heading=ego_state.heading,
        source_heading=EGO_ICON_SOURCE_HEADING,
        length_axis="x",
        zorder=zorder,
    )


def draw_occluding_truck(ax: plt.Axes, zorder: int = 7) -> AxesImage:
    truck = draw_oriented_icon(
        ax,
        image_path=TRUCK_ICON_PATH,
        center=SCENE_TRUCK_CENTER,
        length=SCENE_TRUCK_LENGTH,
        width=SCENE_TRUCK_WIDTH,
        heading=SCENE_TRUCK_HEADING,
        source_heading=TRUCK_ICON_SOURCE_HEADING,
        length_axis="x",
        zorder=zorder,
    )
    draw_motion_arrow(
        ax,
        start=(SCENE_TRUCK_CENTER[0], SCENE_TRUCK_CENTER[1] - 7.0),
        end=(SCENE_TRUCK_CENTER[0], SCENE_TRUCK_CENTER[1] + 7.0),
        color=TRUCK_FACE_COLOR,
        linewidth=2.4,
        zorder=zorder + 1,
    )
    return truck


def draw_scene_vru_box(ax: plt.Axes, zorder: int = 8) -> AxesImage:
    vru = draw_oriented_icon(
        ax,
        image_path=VRU_ICON_PATH,
        center=SCENE_VRU_CENTER,
        length=SCENE_VRU_LENGTH,
        width=SCENE_VRU_WIDTH,
        heading=SCENE_VRU_HEADING,
        source_heading=VRU_ICON_SOURCE_HEADING,
        length_axis="y",
        zorder=zorder,
    )
    draw_motion_arrow(
        ax,
        start=(SCENE_VRU_CENTER[0] + 5.0, SCENE_VRU_CENTER[1]),
        end=(SCENE_VRU_CENTER[0] - 5.0, SCENE_VRU_CENTER[1]),
        color=VRU_EDGE_COLOR,
        linewidth=2.0,
        zorder=zorder + 1,
    )
    return vru


def draw_scene_agents(ax: plt.Axes, config: ScenarioConfig) -> Tuple[AxesImage, ...]:
    """Draw default scene agents for quick visualization.

    The experiment/debug pipeline should draw ego from snapshot.ego_initial_state
    so state inconsistencies cannot be hidden by this convenience helper.
    """
    ego = draw_ego_vehicle(ax, build_scene_ego_state(), config, zorder=8)
    truck = draw_occluding_truck(ax, zorder=7)
    vru = draw_scene_vru_box(ax, zorder=9)
    return ego, truck, vru


def export_scene_debug_plot(snapshot: ScenarioSnapshot, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = ScenarioConfig()
    fig, ax = plot_chinese_intersection_map(
        snapshot.road_map, show_geometry_layers=False
    )

    _add_fill(
        ax,
        snapshot.visible_region,
        facecolor="#4C78A8",
        edgecolor="#4C78A8",
        alpha=0.12,
        zorder=2.0,
    )
    _add_fill(
        ax,
        snapshot.blind_region,
        facecolor="#5A3E8B",
        edgecolor="#3F2A63",
        alpha=0.38,
        zorder=2.1,
    )
    _add_fill(
        ax,
        snapshot.ego_forward_corridor,
        facecolor="#F58518",
        edgecolor="#F58518",
        alpha=0.16,
        zorder=2.5,
    )

    for vru_corridor in snapshot.vru_corridors:
        _add_fill(
            ax,
            vru_corridor,
            facecolor="#54A24B",
            edgecolor="#54A24B",
            alpha=0.16,
            zorder=2.6,
        )
    primary_collision_geometry = _largest_nonempty_geometry(snapshot.collision_corridors)
    for collision_corridor in snapshot.collision_corridors:
        _add_fill(
            ax,
            collision_corridor,
            facecolor="#E45756",
            edgecolor="#8C1D18",
            alpha=0.45,
            zorder=4.0,
        )
    if primary_collision_geometry is not None:
        _add_fill(
            ax,
            primary_collision_geometry,
            facecolor="#F2A0A1",
            edgecolor="#A9323A",
            alpha=0.36,
            linewidth=1.2,
            zorder=4.25,
        )
    for support_domain in snapshot.risk_support_domains:
        _add_fill(
            ax,
            support_domain,
            facecolor="#B279A2",
            edgecolor="#7F3C8D",
            alpha=0.58,
            linewidth=1.0,
            hatch="///",
            zorder=4.4,
        )

    _plot_path(
        ax,
        snapshot.ego_left_turn_path,
        color="#FFB000",
        linewidth=2.4,
        zorder=6.0,
    )
    draw_ego_vehicle(ax, snapshot.ego_initial_state, config, zorder=8)
    draw_occluding_truck(ax, zorder=7)
    draw_scene_vru_box(ax, zorder=9)
    risk_areas = [domain.area for domain in snapshot.risk_support_domains]
    primary_risk_index = int(np.argmax(risk_areas)) if any(risk_areas) else 0
    for index, path in enumerate(snapshot.vru_path_set):
        is_primary_risk_path = index == primary_risk_index
        _plot_path(
            ax,
            path,
            color="#00A087",
            linewidth=2.6 if is_primary_risk_path else 1.5,
            linestyle="--",
            alpha=0.95 if is_primary_risk_path else 0.58,
            zorder=6.2,
        )
    _plot_geometry_lines(
        ax,
        snapshot.emergence_boundary,
        color="#000000",
        linewidth=2.0,
        linestyle="-.",
        zorder=6.5,
    )

    vru_path_for_label = snapshot.vru_path_set[min(1, len(snapshot.vru_path_set) - 1)]
    vru_path_anchor = vru_path_for_label.points[len(vru_path_for_label.points) // 2]
    risk_label_geometry = (
        snapshot.total_risk_support_domain
        if not snapshot.total_risk_support_domain.is_empty
        else snapshot.blind_region
    )
    collision_anchor = (
        _geometry_anchor(primary_collision_geometry, (1.0, -5.5))
        if primary_collision_geometry is not None
        else (1.0, -5.5)
    )

    _annotate_debug_feature(
        ax,
        "ego vehicle\n" + r"$x_e(t_k)$",
        (snapshot.ego_initial_state.x, snapshot.ego_initial_state.y),
        (-15.0, -29.0),
        color=EGO_EDGE_COLOR,
    )
    _annotate_debug_feature(
        ax,
        "occluder",
        SCENE_TRUCK_CENTER,
        (16.0, -29.0),
        color="#7F0000",
    )
    _annotate_debug_feature(
        ax,
        r"$\Omega_{\mathrm{vis}}(t_k)$",
        _geometry_anchor(snapshot.visible_region, (-8.0, -6.0)),
        (-25.0, -2.0),
        color="#2F5F8F",
    )
    _annotate_debug_feature(
        ax,
        r"$\mathcal{O}_{\mathrm{risk}}(t_k)$",
        _geometry_anchor(risk_label_geometry, (10.0, -8.5)),
        (24.0, -1.5),
        color="#3F2A63",
    )
    _annotate_debug_feature(
        ax,
        "potential VRU paths",
        vru_path_anchor,
        (23.0, -13.5),
        color="#006F60",
    )
    _annotate_debug_feature(
        ax,
        r"$\mathcal{C}_{\mathrm{col}}^f(t_k)$",
        collision_anchor,
        (-18.0, 6.5),
        color="#8C1D18",
    )

    ax.set_title("Unprotected Left-Turn Ghost-Probing Scenario", fontsize=12)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def export_scene_overview_plot(snapshot: ScenarioSnapshot, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = ScenarioConfig()
    fig, ax = plot_chinese_intersection_map(
        snapshot.road_map, show_geometry_layers=False
    )
    _add_fill(
        ax,
        snapshot.visible_region,
        facecolor="#4C78A8",
        edgecolor="#4C78A8",
        alpha=0.12,
        zorder=2.0,
    )
    _add_fill(
        ax,
        snapshot.blind_region,
        facecolor="#7B61A8",
        edgecolor="#5E3C99",
        alpha=0.24,
        zorder=2.1,
    )
    _plot_path(
        ax,
        snapshot.ego_left_turn_path,
        color="#FFB000",
        linewidth=2.4,
        zorder=5.0,
    )
    _plot_path(
        ax,
        snapshot.vru_path_set[0],
        color="#00A087",
        linewidth=2.4,
        zorder=5.2,
    )
    draw_ego_vehicle(ax, snapshot.ego_initial_state, config, zorder=8)
    draw_occluding_truck(ax, zorder=7)
    draw_scene_vru_box(ax, zorder=9)

    ax.set_title("Scene Overview", fontsize=12)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def export_geometry_validation_plot(snapshot: ScenarioSnapshot, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plot_chinese_intersection_map(
        snapshot.road_map, show_geometry_layers=False
    )
    _add_fill(
        ax,
        snapshot.ego_forward_corridor,
        facecolor="#F58518",
        edgecolor="#F58518",
        alpha=0.24,
        zorder=2.2,
    )
    _add_fill(
        ax,
        snapshot.vru_corridors[0],
        facecolor="#00A087",
        edgecolor="#00A087",
        alpha=0.26,
        zorder=2.4,
    )
    _add_fill(
        ax,
        snapshot.collision_corridors[0],
        facecolor="#E45756",
        edgecolor="#8C1D18",
        alpha=0.56,
        zorder=3.0,
    )
    _add_fill(
        ax,
        snapshot.risk_support_domains[0],
        facecolor="#B279A2",
        edgecolor="#7F3C8D",
        alpha=0.62,
        linewidth=1.0,
        hatch="///",
        zorder=3.4,
    )
    _plot_geometry_lines(
        ax,
        snapshot.emergence_boundary,
        color="#000000",
        linewidth=2.0,
        linestyle="-.",
        zorder=4.2,
    )
    _plot_path(
        ax,
        snapshot.ego_left_turn_path,
        color="#FFB000",
        linewidth=2.0,
        zorder=4.4,
    )
    _plot_path(
        ax,
        snapshot.vru_path_set[0],
        color="#00A087",
        linewidth=2.0,
        zorder=4.5,
    )

    ax.set_title("Geometry Validation", fontsize=12)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
