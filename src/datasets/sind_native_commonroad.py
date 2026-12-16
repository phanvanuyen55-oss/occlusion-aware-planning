"""Convert an evidenced native SinD Lanelet2 map without fitting the trajectories.

The template-scene alignment and per-agent time normalization in the existing
SinD VRU loader are deliberately not applied to a complete native recording.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import CRS, Transformer
from shapely.geometry import LineString, Point, Polygon


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def reject_lfs_pointer(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Input does not exist: {path}")
    with path.open("rb") as stream:
        if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"{path} is a Git LFS pointer, not the actual input data.")


@dataclass(frozen=True)
class RigidTransform:
    """A unit-scale, orientation-preserving transform shared by all states."""

    rotation_rad: float = 0.0
    translation_m: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if len(self.translation_m) != 2 or not np.isfinite([self.rotation_rad, *self.translation_m]).all():
            raise ValueError("Rigid transform requires finite rotation and a two-dimensional translation.")

    @property
    def matrix(self) -> np.ndarray:
        c, s = math.cos(self.rotation_rad), math.sin(self.rotation_rad)
        return np.array([[c, -s], [s, c]])

    def vectors(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(xy, dtype=float) @ self.matrix.T

    def positions(self, xy: np.ndarray) -> np.ndarray:
        return self.vectors(xy) + np.asarray(self.translation_m)

    def angles(self, angles: np.ndarray) -> np.ndarray:
        if self.rotation_rad == 0.0:
            return np.asarray(angles, dtype=float).copy()
        angle = np.asarray(angles, dtype=float) + self.rotation_rad
        return np.arctan2(np.sin(angle), np.cos(angle))


def load_coordinate_profile(config: Path, map_path: Path, tracks_path: Path) -> dict[str, Any]:
    profile = read_json(config)
    if not profile.get("evidence"):
        raise ValueError("Coordinate configuration must document the origin/projection evidence.")
    for key, path in (("map_sha256", map_path), ("tracks_sha256", tracks_path)):
        expected = profile.get(key)
        if not expected or sha256(path) != expected:
            raise ValueError(f"{key} does not match {path}. Supply an evidenced --coordinate-config for this input version; no automatic alignment is performed.")
    if profile.get("map_coordinates") not in {"geodetic", "local_tags"}:
        raise ValueError("map_coordinates must be geodetic or local_tags.")
    return profile


def read_recording_metadata(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    reject_lfs_pointer(path)
    if path.suffix.lower() == ".json":
        return read_json(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError("--metadata must identify exactly one recording, not a collection of recordings.")
    return rows[0]


@dataclass
class NativeMap:
    nodes: dict[str, np.ndarray]
    node_tags: dict[str, dict[str, str]]
    ways: dict[str, dict[str, Any]]
    relations: dict[str, dict[str, Any]]
    projection_audit: dict[str, Any]


def parse_native_map(path: Path, profile: dict[str, Any], transform: RigidTransform) -> NativeMap:
    reject_lfs_pointer(path)
    tree = ET.parse(path).getroot()
    if tree.tag != "osm":
        raise ValueError("--map must be a Lanelet2 OSM XML file.")
    tag_dict = lambda element: {t.attrib["k"]: t.attrib["v"] for t in element.findall("tag")}
    elements = tree.findall("node")
    if not elements:
        raise ValueError("OSM contains no nodes.")
    if len({n.attrib['id'] for n in elements}) != len(elements):
        raise ValueError("OSM contains duplicate node IDs.")
    has_latlon = all("lat" in n.attrib and "lon" in n.attrib for n in elements)
    key_x, key_y = profile.get("local_coordinate_keys", ["local_x", "local_y"])
    has_local = all(key_x in tag_dict(n) and key_y in tag_dict(n) for n in elements)
    audit: dict[str, Any] = {"has_lat_lon": has_latlon, "has_complete_local_tags": has_local,
                             "node_tag_keys": sorted({k for n in elements for k in tag_dict(n)}),
                             "coordinate_mode": profile["map_coordinates"]}
    if profile["map_coordinates"] == "geodetic":
        if not has_latlon:
            raise ValueError("Configured geodetic map has nodes without latitude/longitude.")
        if "projection" not in profile or "origin_latitude" not in profile or "origin_longitude" not in profile:
            raise ValueError("Geodetic maps require a documented projection and origin.")
        crs = CRS.from_user_input(profile["projection"])
        if not crs.is_projected or any(a.unit_name != "metre" for a in crs.axis_info[:2]):
            raise ValueError("Target map projection must be a projected metric CRS.")
        projector = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        lon = np.array([float(n.attrib["lon"]) for n in elements])
        lat = np.array([float(n.attrib["lat"]) for n in elements])
        easting, northing = projector.transform(lon, lat, errcheck=True)
        origin = np.array(projector.transform(profile["origin_longitude"], profile["origin_latitude"], errcheck=True))
        local = np.column_stack((easting, northing)) - origin
        audit.update({"projection": profile["projection"], "projection_wkt": crs.to_wkt(),
                      "origin_lat_lon": [profile["origin_latitude"], profile["origin_longitude"]],
                      "projected_origin_m": origin.tolist(),
                      "longitude_bounds": [float(lon.min()), float(lon.max())],
                      "latitude_bounds": [float(lat.min()), float(lat.max())],
                      "synthetic_georeference": profile.get("georeference_warning")})
        if has_local:
            tagged = np.array([[float(tag_dict(n)[key_x]), float(tag_dict(n)[key_y])] for n in elements])
            residual = np.linalg.norm(tagged - local, axis=1)
            audit["local_tag_projection_max_difference_m"] = float(residual.max())
            if residual.max() > profile.get("local_tag_tolerance_m", 0.01):
                raise ValueError("OSM local coordinates disagree with the configured geodetic projection.")
    else:
        if not has_local:
            raise ValueError("Configured local-tag map lacks complete local coordinates.")
        local = np.array([[float(tag_dict(n)[key_x]), float(tag_dict(n)[key_y])] for n in elements])
        audit.update({"projection": "not applied; local metric tags", "projected_origin_m": None})
    xy = transform.positions(local)
    if not np.isfinite(xy).all():
        raise ValueError("Non-finite map coordinates.")
    nodes = {n.attrib["id"]: pt for n, pt in zip(elements, xy)}
    ways = {}
    for way in tree.findall("way"):
        refs = [nd.attrib["ref"] for nd in way.findall("nd")]
        if len(refs) < 2 or any(ref not in nodes for ref in refs):
            raise ValueError(f"Way {way.attrib['id']} has insufficient points or missing node references.")
        ways[way.attrib["id"]] = {"tags": tag_dict(way), "node_refs": refs, "xy": np.array([nodes[r] for r in refs])}
    relations = {r.attrib["id"]: {"tags": tag_dict(r), "members": [dict(m.attrib) for m in r.findall("member")]} for r in tree.findall("relation")}
    for relation_id, relation in relations.items():
        for member in relation["members"]:
            objects = {"node": nodes, "way": ways, "relation": relations}.get(member["type"])
            if objects is None or member["ref"] not in objects:
                raise ValueError(f"Relation {relation_id} references a missing {member}.")
    return NativeMap(nodes, {n.attrib["id"]: tag_dict(n) for n in elements}, ways, relations, audit)


@dataclass
class RecordingTracks:
    header: list[str]
    raw_rows: list[dict[str, str]]
    track_ids: np.ndarray
    frames: np.ndarray
    time_s: np.ndarray
    xy: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    yaw: np.ndarray
    heading: np.ndarray
    length: np.ndarray
    width: np.ndarray
    agent_types: np.ndarray
    dt: float
    audit: dict[str, Any]


def load_raw_recording(path: Path, transform: RigidTransform, metadata: dict[str, Any]) -> RecordingTracks:
    reject_lfs_pointer(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        required = {"track_id", "frame_id", "timestamp_ms", "agent_type", "x", "y", "vx", "vy", "ax", "ay", "yaw_rad", "heading_rad", "length", "width"}
        if missing := required - set(header):
            raise ValueError(f"Raw SinD vehicle CSV is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Trajectory CSV is empty.")
    number = lambda key: np.array([float(r[key]) for r in rows])
    numeric = {key: number(key) for key in required - {"track_id", "agent_type"}}
    if not all(np.isfinite(v).all() for v in numeric.values()):
        raise ValueError("Required trajectory states must be finite; data are not silently dropped or repaired.")
    raw_frames = numeric["frame_id"]
    frames = raw_frames.astype(np.int64)
    if not np.array_equal(raw_frames, frames) or (frames < 0).any():
        raise ValueError("frame_id must contain nonnegative integers.")
    time_s = numeric["timestamp_ms"] / 1000.0
    ids = np.array([r["track_id"] for r in rows])
    if len(set(zip(ids, frames))) != len(rows):
        raise ValueError("Duplicate (track_id, frame_id); no samples were discarded.")
    unique_frames, first_indices = np.unique(frames, return_index=True)
    frame_times = time_s[first_indices]
    order = np.searchsorted(unique_frames, frames)
    global_error = float(np.max(np.abs(time_s - frame_times[order])))
    if global_error > 1e-8:
        raise ValueError("Participants at the same frame have inconsistent global timestamps.")
    if len(unique_frames) < 2:
        raise ValueError("At least two global frames are required to verify sampling time.")
    intervals = np.diff(frame_times) / np.diff(unique_frames)
    dt = float(np.median(intervals))
    time_origin = float(np.median(frame_times - unique_frames * dt))
    grid_error = float(np.max(np.abs(frame_times - (time_origin + unique_frames * dt))))
    if dt <= 0.0 or grid_error > 1e-6:
        raise ValueError("Nonuniform or nonmonotonic timestamp/frame grid; cannot represent it using one CommonRoad dt without altering raw time.")
    input_unordered = 0
    for track_id in np.unique(ids):
        select = np.flatnonzero(ids == track_id)
        input_unordered += int(bool((np.diff(frames[select]) < 0).any()))
    if (numeric["length"] <= 0).any() or (numeric["width"] <= 0).any():
        raise ValueError("Vehicle length and width must be positive; no replacement dimensions were invented.")
    velocity = transform.vectors(np.column_stack((numeric["vx"], numeric["vy"])))
    acceleration = transform.vectors(np.column_stack((numeric["ax"], numeric["ay"])))
    heading = transform.angles(numeric["heading_rad"])
    yaw = transform.angles(numeric["yaw_rad"])
    moving = np.linalg.norm(velocity, axis=1) > 0.5
    angle_error = np.abs(np.arctan2(np.sin(heading - np.arctan2(velocity[:, 1], velocity[:, 0])), np.cos(heading - np.arctan2(velocity[:, 1], velocity[:, 0]))))
    body_motion = np.abs(np.arctan2(np.sin(yaw - heading), np.cos(yaw - heading)))
    audit = {"rows": len(rows), "track_count": len(np.unique(ids)), "agent_type_counts": {t: int(sum(r["agent_type"] == t for r in rows)) for t in sorted({r['agent_type'] for r in rows})},
             "frame_range": [int(unique_frames[0]), int(unique_frames[-1])], "global_time_range_s": [float(frame_times[0]), float(frame_times[-1])],
             "dt_s": dt, "sampling_rate_hz": 1.0 / dt, "global_time_origin_s": time_origin,
             "max_shared_frame_timestamp_error_s": global_error, "max_frame_grid_error_s": grid_error,
             "per_agent_time_reset": False, "resampling_performed": False, "input_tracks_not_frame_sorted": input_unordered,
             "moving_heading_vs_velocity_error_p95_rad": float(np.quantile(angle_error[moving], 0.95)) if moving.any() else None,
             "moving_heading_vs_velocity_error_max_rad": float(angle_error[moving].max()) if moving.any() else None,
             "body_yaw_vs_motion_heading_p95_rad": float(np.quantile(body_motion[moving], 0.95)) if moving.any() else None,
             "footprint_orientation_column": "yaw_rad", "motion_direction_column": "heading_rad"}
    raw_rate = metadata.get("Raw frame rate")
    if raw_rate:
        audit["metadata_raw_frame_rate_hz"] = float(raw_rate)
        audit["raw_frames_per_track_sample"] = dt * float(raw_rate)
    return RecordingTracks(header, rows, ids, frames, time_s,
                           transform.positions(np.column_stack((numeric['x'], numeric['y']))),
                           velocity, acceleration, yaw, heading, numeric['length'], numeric['width'],
                           np.array([r['agent_type'] for r in rows]), dt, audit)


def export_track_coordinates(path: Path, tracks: RecordingTracks) -> None:
    appended = ["cr_x", "cr_y", "cr_vx", "cr_vy", "cr_ax", "cr_ay", "cr_yaw_rad", "cr_heading_rad", "global_time_s"]
    if set(appended) & set(tracks.header):
        raise ValueError("Input already contains converted state columns; refusing a repeated transformation.")
    states = np.column_stack((tracks.xy, tracks.velocity, tracks.acceleration, tracks.yaw, tracks.heading, tracks.time_s))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, [*tracks.header, *appended])
        writer.writeheader()
        for raw, values in zip(tracks.raw_rows, states):
            writer.writerow({**raw, **dict(zip(appended, values))})


def _polyline_station(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = np.r_[True, np.linalg.norm(np.diff(vertices, axis=0), axis=1) > 1e-12]
    vertices = vertices[keep]
    if len(vertices) < 2:
        raise ValueError("A lane boundary has zero length.")
    station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    return vertices, station / station[-1]


def match_boundary_vertices(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, bool]]:
    left, right = left.copy(), right.copy()
    reversed_right = bool(np.linalg.norm(left[0] - right[0]) + np.linalg.norm(left[-1] - right[-1]) > np.linalg.norm(left[0] - right[-1]) + np.linalg.norm(left[-1] - right[0]))
    if reversed_right:
        right = right[::-1]
    # Union stations insert vertices on the original straight segments. Neither
    # boundary is smoothed, snapped, fitted, or truncated.
    left, left_s = _polyline_station(left)
    right, right_s = _polyline_station(right)
    common_s = np.unique(np.r_[left_s, right_s])
    l = np.column_stack([np.interp(common_s, left_s, left[:, i]) for i in range(2)])
    r = np.column_stack([np.interp(common_s, right_s, right[:, i]) for i in range(2)])
    tangent = np.diff((l + r) / 2, axis=0)
    across = ((r - l)[:-1] + (r - l)[1:]) / 2
    side = tangent[:, 0] * across[:, 1] - tangent[:, 1] * across[:, 0]
    reversed_both = bool(side.sum() > 0)
    if reversed_both:
        l, r = l[::-1], r[::-1]
    return l, r, {"reversed_right": reversed_right, "reversed_both": reversed_both}


def build_road_network(native: NativeMap, dt: float, profile: dict[str, Any], *, endpoint_tolerance: float = 0.01):
    from commonroad.common.common_scenario import FileInformation, GeoTransformation, Location
    from commonroad.scenario.lanelet import Bound, Lanelet, LaneletType, LineMarking, RoadUser, StopLine
    from commonroad.scenario.scenario import Scenario, ScenarioID, Tag
    from commonroad.scenario.traffic_light import TrafficLight, TrafficLightCycle, TrafficLightCycleElement, TrafficLightState

    relations = [(key, r) for key, r in native.relations.items() if r['tags'].get('type') == 'lanelet']
    if not relations:
        raise ValueError("No Lanelet2 lanelet relations found; a generic OSM street map is not sufficient.")
    id_map = {key: i + 1 for i, (key, _) in enumerate(relations)}
    scenario = Scenario(dt=dt, scenario_id=ScenarioID(country_id='CHN', map_name='SinDTianjinNative', map_id=1), tags={Tag.URBAN},
                        file_information=FileInformation(author='Native SinD adapter', source='SinD native Lanelet2 + unmodified recording coordinates'))
    lanes, mapping = {}, {}
    invalid_polygons = []
    def marking(way_id):
        tags = native.ways[way_id]['tags']
        if tags.get('type') == 'curbstone':
            return LineMarking.LOWERED_CURB if tags.get('subtype') == 'low' else LineMarking.CURB
        if tags.get('type') in {'line_thin', 'line_thick'}:
            return {'solid': LineMarking.SOLID, 'dashed': LineMarking.DASHED}.get(tags.get('subtype'), LineMarking.UNKNOWN)
        return LineMarking.NO_MARKING if tags.get('type') in {'virtual', 'zebra_marking'} else LineMarking.UNKNOWN

    max_geometry_error = 0.0
    next_id = len(relations) + 1
    for source_id, relation in relations:
        left_members = [m['ref'] for m in relation['members'] if m['type'] == 'way' and m['role'] == 'left']
        right_members = [m['ref'] for m in relation['members'] if m['type'] == 'way' and m['role'] == 'right']
        if len(left_members) != 1 or len(right_members) != 1:
            raise ValueError(f"Lanelet {source_id} needs exactly one left and one right boundary.")
        left_id, right_id = left_members[0], right_members[0]
        left, right, direction = match_boundary_vertices(native.ways[left_id]['xy'], native.ways[right_id]['xy'])
        tags = relation['tags']
        crosswalk = tags.get('subtype') == 'crosswalk'
        lane_type = LaneletType.CROSSWALK if crosswalk else LaneletType.URBAN if tags.get('location') == 'urban' else LaneletType.UNKNOWN
        users = {RoadUser.PEDESTRIAN} if crosswalk else {RoadUser.CAR, RoadUser.MOTORCYCLE, RoadUser.BICYCLE} if tags.get('subtype') == 'road' else set()
        if tags.get('bicycle') == 'yes':
            users.add(RoadUser.BICYCLE)
        bidirectional = tags.get('one_way') == 'no'
        left_bound = Bound(next_id, left, marking(left_id))
        right_bound = Bound(next_id + 1, right, marking(right_id))
        next_id += 2
        scenario.add_objects([left_bound, right_bound])
        lane = Lanelet(left_bound, (left + right) / 2, right_bound, id_map[source_id],
                       lanelet_type={lane_type}, user_one_way=set() if bidirectional else users,
                       user_bidirectional=users if bidirectional else set(),
                       line_marking_left_vertices=marking(left_id), line_marking_right_vertices=marking(right_id))
        scenario.add_objects(lane)
        lanes[lane.lanelet_id] = lane
        for way_id, vertices in ((left_id, left), (right_id, right)):
            max_geometry_error = max(max_geometry_error, float(LineString(native.ways[way_id]['xy']).hausdorff_distance(LineString(vertices))))
        polygon = Polygon(np.vstack((left, right[::-1])))
        if not polygon.is_valid:
            invalid_polygons.append(lane.lanelet_id)
        mapping[lane.lanelet_id] = {'source_relation': source_id, 'name': tags.get('name', ''), 'source_tags': tags,
                                   'left_way': left_id, 'right_way': right_id, **direction}

    # Source-boundary endpoint correspondence defines topology. Overlapping
    # intersection polygons alone never imply a driving connection.
    edges = []
    for a_id, a in lanes.items():
        for b_id, b in lanes.items():
            if a_id == b_id:
                continue
            gap = max(float(np.linalg.norm(a.left_vertices[-1] - b.left_vertices[0])), float(np.linalg.norm(a.right_vertices[-1] - b.right_vertices[0])))
            if gap <= endpoint_tolerance:
                a.successor.append(b_id)
                b.predecessor.append(a_id)
                edges.append({'from': a_id, 'to': b_id, 'max_boundary_endpoint_gap_m': gap})

    ambiguous_adjacencies = []
    candidates = {}
    for a_id in lanes:
        for side in ('left', 'right'):
            matches = []
            way_id = mapping[a_id][side + '_way']
            for b_id in lanes:
                if b_id == a_id:
                    continue
                for other_side in ('left', 'right'):
                    if way_id == mapping[b_id][other_side + '_way']:
                        matches.append((b_id, side != other_side))
            candidates[a_id, side] = matches
    for (a_id, side), matches in candidates.items():
        if not matches:
            continue
        reciprocal = False
        if len(matches) == 1:
            b_id, same_direction = matches[0]
            other_side = ('right' if side == 'left' else 'left') if same_direction else side
            reciprocal = candidates[b_id, other_side] == [(a_id, same_direction)]
        if reciprocal:
            setattr(lanes[a_id], 'adj_' + side, matches[0][0])
            setattr(lanes[a_id], 'adj_' + side + '_same_direction', matches[0][1])
        else:
            ambiguous_adjacencies.append({'lanelet': a_id, 'side': side, 'candidates': [m[0] for m in matches],
                                          'reason': 'Shared boundary does not define a unique reciprocal neighbor.'})

    signals, stop_assignments = [], []
    stop_way_ids = {key for key, way in native.ways.items() if way['tags'].get('type') == 'stop_line'}
    for relation_id, relation in native.relations.items():
        if relation['tags'].get('type') != 'regulatory_element' or relation['tags'].get('subtype') != 'traffic_light':
            continue
        refers = [m['ref'] for m in relation['members'] if m['type'] == 'way' and m['role'] == 'refers']
        stop_refs = [m['ref'] for m in relation['members'] if m['type'] == 'way' and m['role'] == 'ref_line']
        if len(refers) != 1:
            raise ValueError(f"Traffic light {relation_id} has unsupported refers geometry: {refers}")
        signal_id = next_id
        next_id += 1
        position = native.ways[refers[0]]['xy'].mean(axis=0)
        # The OSM has static signal geometry, no recorded phase timing. Never
        # fabricate a red/yellow/green cycle for this recording.
        # IO 2026.1 XML reader requires a <cycle>, and the XSD requires at least
        # one element. An inactive sentinel is not a measured signal phase.
        inactive = TrafficLightCycle([TrafficLightCycleElement(TrafficLightState.INACTIVE, 1)], active=False)
        signal = TrafficLight(signal_id, position=position, active=False, traffic_light_cycle=inactive)
        explicit = {id_map[rid] for rid, r in relations if any(m['type'] == 'relation' and m['ref'] == relation_id for m in r['members'])}
        associated = set(explicit)
        for stop_id in stop_refs:
            stop_xy = native.ways[stop_id]['xy']
            stop_shape = LineString(stop_xy)
            for lane_id, lane in lanes.items():
                if LaneletType.CROSSWALK in lane.lanelet_type:
                    continue
                distance = stop_shape.distance(Point(lane.center_vertices[-1]))
                if lane_id in explicit or distance <= 0.05:
                    associated.add(lane_id)
                    lane.stop_line = StopLine(stop_xy[0].copy(), stop_xy[-1].copy(), LineMarking.SOLID,
                                              traffic_light_ref={signal_id}, stop_line_id=next_id)
                    scenario.add_objects(lane.stop_line)
                    next_id += 1
                    stop_assignments.append({'source_stop_way': stop_id, 'lanelet': lane_id, 'signal_id': signal_id,
                                             'basis': 'explicit regulatory reference' if lane_id in explicit else 'end-center lies on source stop line within 0.05 m', 'distance_m': float(distance)})
        scenario.add_objects(signal, lanelet_ids=associated)
        signals.append({'source_relation': relation_id, 'source_way': refers[0], 'commonroad_id': signal_id,
                        'lanelet_ids': sorted(associated), 'explicit_lanelet_references': sorted(explicit),
                        'active': False, 'phase_timing': 'not supplied; one inactive serialization sentinel, duration 1, with active=False'})

    if native.projection_audit.get('projected_origin_m') is not None:
        origin = native.projection_audit['projected_origin_m']
        rigid = profile.get('local_to_commonroad', {})
        theta = float(rigid.get('rotation_rad', 0))
        translation = np.array(rigid.get('translation_m', [0, 0]), dtype=float)
        # CommonRoad metadata describes the inverse, CR-local -> projected CRS.
        offset = np.array(origin) - RigidTransform(-theta).vectors(translation)
        scenario.lanelet_network.location = Location(geo_transformation=GeoTransformation(
            geo_reference=profile['projection'], x_translation=float(offset[0]), y_translation=float(offset[1]), z_rotation=-theta, scaling=1.0))

    connector_ids = [key for key, entry in mapping.items() if '_to_' in entry['name']]
    incomplete = [key for key in connector_ids if not lanes[key].predecessor or not lanes[key].successor]
    detailed_connectors = [key for key in connector_ids if not mapping[key]['source_tags'].get('subtype')]
    approach_reachability = {}
    for prefix in sorted({entry['name'][:2] for entry in mapping.values() if entry['name'].startswith('R') and 'In' in entry['name']}):
        seen = {key for key, entry in mapping.items() if entry['name'].startswith(prefix + 'In')}
        pending = list(seen)
        while pending:
            for following in lanes[pending.pop()].successor:
                if following not in seen:
                    seen.add(following)
                    pending.append(following)
        approach_reachability[prefix] = sorted({mapping[key]['name'][:2] for key in seen if 'Out' in mapping[key]['name']})
    audit = {'source_lanelet_count': len(relations), 'converted_lanelet_count': len(lanes),
             'crosswalk_count': sum(LaneletType.CROSSWALK in lane.lanelet_type for lane in lanes.values()),
             'unknown_type_count': sum(LaneletType.UNKNOWN in lane.lanelet_type for lane in lanes.values()),
             'source_stop_line_way_count': len(stop_way_ids), 'assigned_stop_line_way_count': len({x['source_stop_way'] for x in stop_assignments}),
             'source_traffic_light_way_count': sum(way['tags'].get('type') == 'traffic_light' for way in native.ways.values()),
             'traffic_light_count': len(signals), 'source_regulatory_references_on_lanelets': sum(len(x['explicit_lanelet_references']) for x in signals),
             'endpoint_tolerance_m': endpoint_tolerance, 'successor_edge_count': len(edges),
             'max_connected_endpoint_gap_m': max((e['max_boundary_endpoint_gap_m'] for e in edges), default=0.0),
             'source_geometry_preservation_max_hausdorff_m': max_geometry_error, 'invalid_lane_polygon_ids': invalid_polygons,
             'named_connector_count': len(connector_ids), 'incomplete_named_connector_ids': incomplete,
             'detailed_connector_count': len(detailed_connectors),
             'detailed_connectors_with_both_predecessor_and_successor': len([key for key in detailed_connectors if key not in incomplete]),
             'approach_reachable_exit_groups': approach_reachability,
             'ambiguous_shared_boundary_adjacencies': ambiguous_adjacencies, 'signals': signals,
             'stop_line_assignments': stop_assignments, 'connections': edges,
             'standalone_semantics_preserved_in': 'native_map_semantics.json',
             'intersection_priority_objects': 'not inferred; no source intersection/priority relation',
             'legal_routing_limit': 'Inferred endpoint connectivity is geometric continuity, not a certification of legal turns.'}
    if max_geometry_error > 1e-7:
        raise ValueError(f"Boundary geometry changed during conversion: {max_geometry_error} m")
    return scenario, mapping, audit


def export_and_reread(scenario, path: Path) -> tuple[Any, dict[str, Any]]:
    from commonroad.common.file_reader import CommonRoadFileReader
    from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
    from commonroad.common.util import FileFormat
    from commonroad.planning.planning_problem import PlanningProblemSet

    writer = CommonRoadFileWriter(scenario, PlanningProblemSet(), file_format=FileFormat.XML, decimal_precision=10)
    writer.write_scenario_to_file(str(path), overwrite_existing_file=OverwriteExistingFile.ALWAYS)
    from lxml import etree
    import commonroad
    schema_path = Path(commonroad.__file__).parent / 'common/xml_definition_files/XML_commonRoad_XSD.xsd'
    schema = etree.XMLSchema(etree.parse(str(schema_path)))
    schema_valid = schema.validate(etree.parse(str(path)))
    schema_errors = [str(e) for e in schema.error_log]
    # XML 2020a's full-scenario XSD mandates a planning problem. This task is a
    # map conversion; do not manufacture a planning problem to satisfy it.
    if not schema_valid and not all(e.type_name == 'SCHEMAV_ELEMENT_CONTENT' and e.line == 2 and 'planningProblem' in e.message for e in schema.error_log):
        raise ValueError(f'Unexpected XML schema errors: {schema_errors}')
    loaded, _ = CommonRoadFileReader(str(path)).open()
    old, new = scenario.lanelet_network, loaded.lanelet_network
    if {l.lanelet_id for l in old.lanelets} != {l.lanelet_id for l in new.lanelets}:
        raise ValueError("CommonRoad roundtrip changed lanelet IDs/count.")
    max_error = 0.0
    for lane in old.lanelets:
        other = new.find_lanelet_by_id(lane.lanelet_id)
        for key in ('left_vertices', 'center_vertices', 'right_vertices'):
            a, b = getattr(lane, key), getattr(other, key)
            if a.shape != b.shape:
                raise ValueError(f"Roundtrip changed {key} shape on lanelet {lane.lanelet_id}.")
            max_error = max(max_error, float(np.linalg.norm(a - b, axis=1).max()))
        for key in ('predecessor', 'successor', 'lanelet_type', 'user_one_way', 'user_bidirectional', 'traffic_lights', 'traffic_signs'):
            if set(getattr(lane, key)) != set(getattr(other, key)):
                raise ValueError(f"Roundtrip changed {key} on lanelet {lane.lanelet_id}.")
        for key in ('adj_left', 'adj_right', 'adj_left_same_direction', 'adj_right_same_direction', 'line_marking_left_vertices', 'line_marking_right_vertices'):
            if getattr(lane, key) != getattr(other, key):
                raise ValueError(f"Roundtrip changed {key} on lanelet {lane.lanelet_id}.")
        if (lane.stop_line is None) != (other.stop_line is None):
            raise ValueError('Roundtrip lost a stop line.')
        if lane.stop_line is not None:
            for key in ('start', 'end'):
                if not np.allclose(getattr(lane.stop_line, key), getattr(other.stop_line, key), rtol=0, atol=1e-8):
                    raise ValueError('Roundtrip moved a stop line.')
            if lane.stop_line.traffic_light_ref != other.stop_line.traffic_light_ref:
                raise ValueError('Roundtrip changed stop-line signal references.')
    if len(old.traffic_lights) != len(new.traffic_lights):
        raise ValueError('Roundtrip lost traffic lights.')
    for signal in old.traffic_lights:
        other = new.find_traffic_light_by_id(signal.traffic_light_id)
        if not np.allclose(signal.position, other.position, rtol=0, atol=1e-8) or signal.active != other.active:
            raise ValueError('Roundtrip changed a traffic light.')
    if max_error > 1e-8 or not math.isclose(scenario.dt, loaded.dt, abs_tol=1e-12):
        raise ValueError('CommonRoad roundtrip changed coordinates or dt beyond tolerance.')
    # The native map-only 2024+ format has its own public writer/reader and does
    # not need a fabricated scenario or planning problem.
    pb_path = path.with_suffix('.pb')
    map_writer = CommonRoadFileWriter(scenario, PlanningProblemSet(), file_format=FileFormat.PROTOBUF, decimal_precision=10)
    map_writer.write_map_to_file(str(pb_path), overwrite_existing_file=OverwriteExistingFile.ALWAYS)
    pb_network, _ = CommonRoadFileReader(filename_map=str(pb_path)).open_map()
    if {l.lanelet_id for l in pb_network.lanelets} != {l.lanelet_id for l in old.lanelets}:
        raise ValueError('Native CommonRoad Map roundtrip changed lanelet IDs.')
    pb_error = 0.0
    for lane in old.lanelets:
        other = pb_network.find_lanelet_by_id(lane.lanelet_id)
        for key in ('left_vertices', 'center_vertices', 'right_vertices'):
            a, b = getattr(lane, key), getattr(other, key)
            if a.shape != b.shape:
                raise ValueError('Native map changed lanelet vertex counts.')
            pb_error = max(pb_error, float(np.linalg.norm(a - b, axis=1).max()))
        for key in ('predecessor', 'successor', 'lanelet_type', 'user_one_way', 'user_bidirectional', 'traffic_lights'):
            if set(getattr(lane, key)) != set(getattr(other, key)):
                raise ValueError(f'Native map changed {key} on lanelet {lane.lanelet_id}.')
        for key in ('adj_left', 'adj_right', 'adj_left_same_direction', 'adj_right_same_direction', 'line_marking_left_vertices', 'line_marking_right_vertices'):
            if getattr(lane, key) != getattr(other, key):
                raise ValueError(f'Native map changed {key}.')
        if (lane.stop_line is None) != (other.stop_line is None):
            raise ValueError('Native map lost a stop line.')
        if lane.stop_line is not None:
            if any(not np.allclose(getattr(lane.stop_line, k), getattr(other.stop_line, k), rtol=0, atol=1e-8) for k in ('start', 'end')):
                raise ValueError('Native map moved a stop line.')
            if lane.stop_line.traffic_light_ref != other.stop_line.traffic_light_ref:
                # The native Map protobuf stores signal references on lanelets,
                # not on StopLine. Verify the equivalent lane->stop-line and
                # lane->signal association instead of claiming field identity.
                if other.stop_line.traffic_light_ref is not None or not set(lane.stop_line.traffic_light_ref or set()) <= set(other.traffic_lights):
                    raise ValueError('Native map lost a stop-line/signal association.')
    if len(pb_network.traffic_lights) != len(old.traffic_lights):
        raise ValueError('Native map lost traffic lights.')
    for light in old.traffic_lights:
        other = pb_network.find_traffic_light_by_id(light.traffic_light_id)
        if not np.allclose(light.position, other.position, rtol=0, atol=1e-8):
            raise ValueError('Native map moved a traffic light.')
    if pb_error > 1e-8:
        raise ValueError('Native map coordinate serialization error exceeds tolerance.')
    from commonroad.scenario.scenario import Scenario
    plot_scenario = Scenario(dt=scenario.dt, scenario_id=scenario.scenario_id, tags=scenario.tags)
    plot_scenario.add_objects(pb_network)
    return plot_scenario, {'reread_success': True, 'xml_schema_validated': schema_valid, 'xml_schema_errors': schema_errors,
                    'xml_schema_limitation': 'Full 2020a scenario XSD requires a planningProblem; this is a map-only export. No planning problem is invented.',
                    'native_map_file': str(pb_path), 'native_map_reread_success': True, 'native_map_max_coordinate_roundtrip_error_m': pb_error,
                    'overlay_map_source': 'Re-read native CommonRoad Map protobuf',
                    'native_stop_line_signal_links': 'Verified via lanelet.stop_line and lanelet.traffic_lights; the Map protobuf does not store a signal-ref field on StopLine.',
                    'schema_path': str(schema_path), 'lanelet_count': len(new.lanelets),
                    'traffic_light_count': len(new.traffic_lights), 'dt_s': loaded.dt,
                    'max_coordinate_roundtrip_error_m': max_error,
                    'topology_semantics_stoplines_signals_checked': True}


def semantic_inventory(native: NativeMap, mapping: dict[int, dict]) -> dict[str, Any]:
    return {'nodes': {key: {'xy_m': xy.tolist(), 'tags': native.node_tags[key]} for key, xy in native.nodes.items()},
            'ways': {key: {**way, 'xy': way['xy'].tolist()} for key, way in native.ways.items()},
            'relations': native.relations, 'lanelet_id_mapping': mapping,
            'note': 'Original source tags are retained here, including untyped connectors, zebra markings, regional labels and unattached regulatory elements.'}


def environment_inventory() -> dict[str, Any]:
    packages = {}
    for name in ('commonroad-io', 'commonroad-scenario-designer', 'commonroad-dataset-converter', 'pyproj', 'numpy', 'shapely', 'matplotlib', 'lxml', 'pillow'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'python': sys.executable, 'python_version': sys.version, 'packages': packages}
