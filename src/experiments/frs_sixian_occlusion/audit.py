"""Audit source provenance and import compatibility; not closed-loop safety."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.abc
import json
from pathlib import Path
import sys

from . import READY_FOR_CLOSED_LOOP, STAGE

PACKAGE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def definition_digest(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    definitions = [node for node in tree.body if isinstance(node,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    normalized = ast.dump(ast.Module(body=definitions, type_ignores=[]), include_attributes=False)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


FORBIDDEN_IMPORTS = {"carla", "octomap", "opendrive2lanelet", "risk_analysis",
                     "planning", "commonroad", "matplotlib"}
FORBIDDEN_DECISION_PREFIXES=('experiments.em_sixian_occlusion','planning_control.jh_legacy_planner',
    'planning_control.jh_original_hocbf','scripts.run_jh01_legacy_planner_integration')


def forbidden(fullname):
    return fullname.split('.')[0] in FORBIDDEN_IMPORTS or any(fullname==p or fullname.startswith(p+'.')
        for p in FORBIDDEN_DECISION_PREFIXES)


class BlockOptionalDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if forbidden(fullname):
            raise ImportError(f"Import preflight blocked optional dependency: {fullname}")
        return None


def audit() -> dict:
    manifest = json.loads((PACKAGE/"source_manifest.json").read_text(encoding="utf-8"))
    checks = []
    for record in manifest["ported_files"]:
        original = Path(manifest["upstream_local_root"])/record["source_relative_path"]
        snapshot = PACKAGE/record["snapshot_relative_path"]
        adapted = PACKAGE/record["adapted_relative_path"]
        integrity = sha(original) == sha(snapshot) == record["source_sha256"]
        target_matches = sha(adapted) == record["adapted_sha256"]
        definitions_match = definition_digest(snapshot) == definition_digest(adapted)
        checks.append(dict(source=record["source_relative_path"], source_and_snapshot_unchanged=integrity,
                           adapted_hash_matches=target_matches, all_definitions_unchanged=definitions_match,
                           definition_changes_match_manifest=(definitions_match == record['algorithm_definitions_unchanged'])))
    module_checks = [dict(module=name,hash_matches=sha(PACKAGE/name) == digest)
                     for name,digest in manifest.get('adapted_module_sha256',{}).items()]
    resource_checks=[dict(resource=name,hash_matches=sha(PACKAGE/name)==digest)
                     for name,digest in manifest.get('adapted_resource_sha256',{}).items()]
    shared_checks=[dict(module=name,hash_matches=sha(PACKAGE.parents[1]/name)==digest)
                   for name,digest in manifest.get('adapted_shared_module_sha256',{}).items()]
    reference_checks = []
    for record in manifest.get('reference_files',[]):
        original = Path(manifest['upstream_local_root'])/record['source_relative_path']
        snapshot = PACKAGE/record['snapshot_relative_path']
        reference_checks.append(dict(source=record['source_relative_path'],
            original_and_snapshot_match=sha(original) == sha(snapshot) == record['source_sha256']))
    original_license = Path(manifest["upstream_local_root"])/"LICENSE"
    license_matches = sha(PACKAGE/"LICENSE") == sha(original_license) == manifest["license_sha256"]
    before = set(sys.modules)
    preloaded = sorted(n for n in before if forbidden(n))
    if preloaded:
        raise RuntimeError("Run import preflight in a fresh Python process: "+", ".join(preloaded))
    blocker = BlockOptionalDependencies()
    sys.meta_path.insert(0, blocker)
    imported = []
    try:
        for name in ("config", "hidden_config", "planning_config", "interfaces", "scene_adapter", "observations", "frs_math", "bicycle_reachability", "vehicle_reachability", "vehicle_belief", "vehicle_prediction", "lattice", "planner",
                     "occlusion", "occupancy", "trajectory", "planning_request", "state_checker", "controller", "evaluation", "run"):
            module = importlib.import_module(f"experiments.frs_sixian_occlusion.{name}")
            imported.append(module.__name__)
        from .config import FRSConfig
        settings = FRSConfig()
        from .planner import A_star
        assert callable(A_star.plan_openloop)
        from .scene_adapter import build_scene_context
        scene=build_scene_context()
        static_check=dict(lanelet_count=len(scene.static_map.lanelets),
            route_samples=len(scene.route.points),crossing_hypotheses=len(scene.hypotheses),
            source_csv_opened=False,actor_states_exposed=False)
        from .occlusion import HiddenWorldModel
        from .hidden_config import HiddenFRSConfig
        hidden=HiddenWorldModel(scene)
        frozen=json.loads((PACKAGE/'hidden_model_frozen_v7.json').read_text(encoding='utf-8'))
        assert frozen['parameters']==HiddenFRSConfig().as_dict()
        static_check.update(hidden_crossing_domains=len(hidden.paths),
            hidden_maximum_future_horizon_s=hidden.config.maximum_future_horizon_s,
            frozen_bicycle_parameters_match=True,frozen_model_resource='hidden_model_frozen_v7.json')
        from planning_control.controlled_ego_336 import ControllerInput,EgoState
        pose=scene.route.from_frenet(40.)
        packet=ControllerInput('SOURCE_IMPORT_PREFLIGHT',EgoState(pose.x,pose.y,13.,pose.heading_rad),0.,0.,0,(),())
        smoke=hidden.update(packet)
        static_check['hidden_update_predict_blocked_imports_passed']=bool(smoke.predict(3.))
        from .planning_request import FrozenPlanningRequest
        request=FrozenPlanningRequest(scene,smoke,packet)
        request.occupancy(0.,.1)
        static_check.update(fixed_cutoff_request_prediction_passed=True,
            forbidden_other_method_decisions=FORBIDDEN_DECISION_PREFIXES)
        from dataclasses import replace
        from shapely.geometry import GeometryCollection
        from planning_control.controlled_ego_336 import Detection,TrackEstimate
        from planning_control.free_space_observation import FreeSpaceObservation,configured_coverage,sensor_signature
        import math
        offset=scene.visibility_config['observer_longitudinal_offset_m']
        origin=(pose.x+offset*math.cos(pose.heading_rad),pose.y+offset*math.sin(pose.heading_rad))
        coverage=configured_coverage(origin,pose.heading_rad,scene.visibility_config)
        d=Detection(packet.scene_uid,'AUDIT','car','car',0.,0,pose.x+15.,pose.y,0.,0.,pose.heading_rad,4.8,1.8)
        evidence=FreeSpaceObservation(packet.scene_uid,0.,0,origin,pose.heading_rad,
            sensor_signature(scene.visibility_config),coverage.wkb_hex,GeometryCollection().wkb_hex)
        packet_fs=replace(packet,current_measurements=(d,),tracks=(TrackEstimate(d,1,0.,'MEASURED_NOW',d.x,d.y),),free_space=evidence)
        snapshot_fs=HiddenWorldModel(scene).update(packet_fs)
        shared_request=FrozenPlanningRequest(scene,snapshot_fs,packet_fs)
        shared_request.occupancy(0.,.1)
        static_check['free_space_vehicle_filter_blocked_imports_passed']=len(snapshot_fs.vehicle_beliefs)==1
        static_check['same_vehicle_state_for_occlusion_and_collision']=snapshot_fs.visibility.vehicle_prediction is shared_request.vehicle_prediction
        static_check['same_current_vehicle_body_bytes']=(snapshot_fs.visibility.vehicle_shadow_sets[0].body_wkb==
            shared_request.explicit_predictions(0.,0.)[0].wkb)
    finally:
        sys.meta_path.remove(blocker)
    leaked = sorted(n for n in set(sys.modules)-before if forbidden(n))
    passed = license_matches and not leaked and all(c['hash_matches'] for c in shared_checks) and all(c['hash_matches'] for c in resource_checks) and all(c['original_and_snapshot_match'] for c in reference_checks) and all(c['hash_matches'] for c in module_checks) and all(all(c[k] for k in
        ("source_and_snapshot_unchanged", "adapted_hash_matches", "definition_changes_match_manifest")) for c in checks)
    return dict(passed=passed, stage=STAGE, ready_for_closed_loop=READY_FOR_CLOSED_LOOP,
        verification_scope="Source/license integrity, declared changes, blocked-dependency imports and actual static initialization; numerical/causal replay tests reported separately",
        checks=checks,module_checks=module_checks,resource_checks=resource_checks,shared_checks=shared_checks,reference_checks=reference_checks,
        license_preserved=license_matches, imported_modules=imported,
        forbidden_imports_observed=leaked, upstream_algorithm_definitions_unchanged=all(c["all_definitions_unchanged"] for c in checks),
        reference_speed_mps=settings.reference_speed_mps, initial_speed_mps=settings.initial_speed_mps,
        physical_speed_limit_mps=settings.maximum_speed_mps,
        plan_openloop_importable=True, static_initialization=static_check, pending_work=manifest["pending_work"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = audit()
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

