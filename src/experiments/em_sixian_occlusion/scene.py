"""Truth and sensor side only. Never pass this Scene object to the planner."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
from shapely.geometry import shape, LineString, Point
from datasets.visibility_2d import Body, VisibilityConfig
from datasets.jh_closed_loop_scene import sensed_detections


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class Scene:
    def __init__(self, root, *, pass_through=False):
        if type(pass_through) is not bool:raise ValueError('pass_through must be boolean')
        self.root = Path(root)
        self.measurement_rule = "any_contour"
        self.source_config = read_json(self.root / "scene_geometry/config_full_map_0_20s_vref20_ABv6_wvis5_soft_r0_v1.json")
        template = self.root / self.source_config["template"]
        frozen = read_json(template / "frozen_config.json")
        self.visibility = VisibilityConfig.from_dict(frozen["visibility_config"])
        self.vehicle = dict(frozen["vehicle"], maximum_speed_mps=22.)
        self.vehicle["model"] = "Inherited geometry-centre bicycle assumptions; not accident-vehicle calibration"
        self.config = dict(self.source_config)
        prepared = self.root / "outputs/sixian_crrp_prepared_20261114"
        self.metadata = read_json(prepared / "manifest.json")
        self.reference = np.asarray(read_json(prepared / "reference_path_resampled_0p5m.json")["points_xy_m"], float)
        # Keep geometry beyond the static goal for local interpolation while
        # avoiding the finite road-map end where a whole OBB cannot fit.
        goal_station = LineString(self.reference).project(Point(self.metadata["task"]["goal_center_xy_m"]))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.reference,axis=0),axis=1))]
        # Pass-through keeps more of the EXISTING static route downstream, so
        # a 20m preview crop does not manufacture a nearby endpoint to brake for.
        limit = arc[-1]-3. if pass_through else goal_station+20.
        self.reference = self.reference[arc <= limit]
        geometry = read_json(self.root / "scene_geometry/corridor_v2/hard_drivable_area.geojson")
        self.corridor = shape(geometry["features"][0]["geometry"])
        if not self.corridor.is_valid:
            raise ValueError("Invalid inherited hard corridor")
        if pass_through:
            from experiments.em_sixian_occlusion.controller import rectangle
            while len(self.reference)>2:
                a,b=self.reference[-2:];yaw=np.arctan2(*(b-a)[::-1])
                if self.corridor.buffer(1e-7).covers(rectangle(*b,yaw)):break
                self.reference=self.reference[:-1]
            if LineString(self.reference).length <= goal_station+3.:
                raise ValueError('Insufficient mapped downstream route for pass-through')
        self.shapes = {}
        xml = ET.parse(self.metadata["input_paths"]["map"]).getroot()
        for node in xml.findall("dynamicObstacle"):
            self.shapes[int(node.get("id"))] = (
                float(node.findtext("shape/rectangle/length")),
                float(node.findtext("shape/rectangle/width")), node.findtext("type"))
        self.tracks = {}
        with (prepared / "states_with_background_cv_to_20s.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                oid = int(row["obstacle_id"])
                values = [float(row[key]) for key in ("time_s", "x_m", "y_m", "vx_mps", "vy_mps", "orientation_rad")]
                self.tracks.setdefault(oid, []).append(values)
        self.tracks = {k: np.asarray(sorted(v), float) for k, v in self.tracks.items()}
        for oid, a in self.tracks.items():
            a[:, 5] = np.unwrap(a[:, 5])
            if not np.allclose(np.diff(a[:, 0]), .04, atol=1e-9):
                raise ValueError("Unexpected truth time grid")
        self.input_paths = [Path(p) for p in self.metadata["input_paths"].values()] + [
            prepared / "states_with_background_cv_to_20s.csv",
            prepared / "reference_path_resampled_0p5m.json",
            self.root / "scene_geometry/corridor_v2/hard_drivable_area.geojson",
            template / "frozen_config.json"]

    def row(self, oid, time):
        if oid == 5001 and time > 1e-12:
            raise ValueError("Original ego future replay is prohibited after takeover")
        track = self.tracks[oid]
        if time < track[0, 0]-1e-8 or time > track[-1, 0]+1e-8:
            raise ValueError("Truth query outside declared finite record")
        return np.array([np.interp(time, track[:, 0], track[:, i]) for i in range(1, 6)])

    def background(self, time):
        result = {}
        for oid in (5002, 5003, 5004):
            x, y, vx, vy, yaw = self.row(oid, time)
            length, width, kind = self.shapes[oid]
            body = Body.rectangle(oid, (x, y), yaw, length, width, self.visibility,
                                  original_id=str(oid), namespace="vehicle", agent_type=kind)
            result[oid] = SimpleNamespace(body=body, vx=vx, vy=vy)
        return result

    def ego_body(self, state):
        return Body.rectangle(6001, (state.x, state.y), state.phi, state.length, state.width,
                              self.visibility, original_id="5001", namespace="controlled_ego")

    def sense(self, state, time):
        diagnostics = {}
        measurements, pair = sensed_detections(
            self.ego_body(state), self.background(time), self.visibility,
            "SIXIAN_EM_OCCLUDED", round(time/.04), time, "5002",
            namespace_prefix="Sixian_", diagnostics=diagnostics)
        if self.measurement_rule == "center_los":
            measurements = tuple(d for d in measurements
                if diagnostics[d.original_id]["center_in_range"]
                and diagnostics[d.original_id]["center_in_fov"]
                and not diagnostics[d.original_id]["center_los_blocked"])
        return measurements, diagnostics
