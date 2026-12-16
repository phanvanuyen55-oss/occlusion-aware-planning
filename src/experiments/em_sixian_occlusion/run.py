"""Run the actual C++ EM core with occluded sensing and causal CV tracks.

Use the existing .venv-sind-commonroad Python. No NLP, HOCBF, source-trajectory
ego replay or future-background interface is connected to the planner.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from shapely.geometry import Point, LineString

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.em_sixian_occlusion.scene import Scene
from experiments.em_sixian_occlusion.controller import EMController, Worker, rectangle, road_bounds
from planning_control.controlled_ego_336 import SpatialRoute, initialize_ego, propagate, wrap


def save(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda x: x.item() if isinstance(x,np.generic) else x.tolist())+"\n",encoding="utf-8")


def write_csv(path, rows):
    if not rows: return
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def evaluate(scene, state, now):
    ego=scene.ego_body(state).polygon;nearest=math.inf;contacts=[];collisions=[]
    for oid,agent in scene.background(now).items():
        distance=float(ego.distance(agent.body.polygon));nearest=min(nearest,distance)
        if distance<1e-5: contacts.append(oid)
        if distance<=1e-10:
            area=float(ego.intersection(agent.body.polygon).area)
            if area>1e-6: collisions.append(dict(id=oid,overlap_area_m2=area))
    outside=float(ego.difference(scene.corridor).area)
    return dict(minimum_outline_gap_m=nearest,contact_ids=contacts,
                collisions=collisions,outside_area_m2=outside)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--duration",type=float,default=20.)
    parser.add_argument("--visibility",choices=("occluded","transparent"),default="occluded")
    parser.add_argument("--measurement-rule",choices=("any_contour","center_los"),default="center_los")
    parser.add_argument("--binary",type=Path,default=ROOT/".em-validation-deps/build-em/online_em_worker.exe")
    args=parser.parse_args()
    if not 0<args.duration<=20: raise ValueError("Duration must be within declared background record")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    scene=Scene(ROOT);route=SpatialRoute(scene.reference,duplicate_distance_m=1e-8,arc_resample_spacing_m=.2)
    scene.measurement_rule=args.measurement_rule
    if args.visibility=="transparent":
        from dataclasses import replace
        scene.visibility=replace(scene.visibility,occluder_classes=())
    initial=scene.row(5001,0.)
    state=initialize_ego(*initial[:4],initial[4],4.8,1.8,route,scene.vehicle)
    # Full input list and hashes remain on the experiment/evaluator side only.
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in scene.input_paths}
    for key,p in scene.metadata["input_paths"].items():
        if hashes[p]!=scene.metadata["input_sha256"][key]: raise ValueError("Input changed: "+key)
    bounds=road_bounds(scene.reference,scene.corridor)
    goal=scene.metadata["task"]
    line=LineString(scene.reference)
    goal_station=float(line.project(Point(goal["goal_center_xy_m"])))
    configuration=dict(method="EM_CAUSAL_OCCLUDED_CV_V1",duration_s=args.duration,
        visibility_condition=args.visibility,
        source_dt_s=.04,planning_period_s=.2,control_step_s=.01,qp_step_s=.1,
        planning_horizon_s=6.,track_retention_s=4.,reference_speed_mps=20.,maximum_speed_mps=22.,
        acceleration_bounds_mps2=[-5.,3.],maximum_jerk_mps3=5.,
        visibility=asdict(scene.visibility),vehicle=scene.vehicle,goal=goal,
        observation_rule=args.measurement_rule,
        measurement_assumption="Exact synthetic current pose and velocity when visibility predicate passes; no noise model",
        hidden_object_rule="No never-observed actor state; retained last-seen tracks use CV only",
        predictor="World vx/vy CV, fixed last-observed body yaw; no source future trajectory",
        st_ego_envelope="Oriented rectangle expanded for physical beta bound +0.05rad, 0.25m clearance and half path grid",
        reference_window="Original resampled XY prefix ending20m after static B04 goal; no smoothing",
        speed_dp="Jerk-action beam dynamic programming, 0.2s graph, up to1200 states per layer",
        planner_structure="Path DP -> path QP -> causal ST -> speed DP -> speed QP",
        execution="Inherited geometry-centre bicycle; pure-pursuit path tracker and speed feedback",
        fallback="Jerk-limited braking on static guide, no hidden-state avoidance override",
        collision="0.01s actual OBB positive intersection area>1e-6m2; substep sweep screening",
        sources=hashes,initial_state=asdict(state),worker_binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest())
    save(out/"config.json",configuration);np.savetxt(out/"road_bounds.txt",bounds)
    source_files=list((ROOT/"experiments/em_sixian_occlusion").glob("*.py"))+[
        ROOT/"EM-Planner-master/EM-Planner-master/emplanner/src/online_em.cpp",
        ROOT/"EM-Planner-master/EM-Planner-master/emplanner/include/online_em.h",
        ROOT/"EM-Planner-master/EM-Planner-master/tests/online_em_worker.cpp",
        ROOT/"datasets/visibility_2d.py",ROOT/"datasets/jh_closed_loop_scene.py",
        ROOT/"planning_control/controlled_ego_336.py"]
    save(out/"source_sha256.json",{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files})
    worker=Worker(args.binary,scene.reference,bounds,out/"worker_stderr.log")
    controller=EMController(worker,scene.corridor,scene.vehicle,goal_station)
    history=[];observations=[];visibility=[];measurements=[];plan_events=[];sweep_candidates=[]
    reason="TIME_LIMIT";completed=False;started=time.perf_counter();last_feedback=None
    audit_path=out/"planner_inputs_outputs.jsonl"
    try:
        with audit_path.open("w",encoding="utf-8") as audit_stream:
            total=round(args.duration/.01)
            for step in range(total+1):
                now=step*.01
                result=evaluate(scene,state,now)
                history.append(dict(time_s=now,**asdict(state),**{
                    "minimum_outline_gap_m":result["minimum_outline_gap_m"],
                    "outside_area_m2":result["outside_area_m2"],
                    "contact_ids":";".join(map(str,result["contact_ids"])),
                    "collision_ids":";".join(str(x["id"]) for x in result["collisions"]),
                    "fallback_active":controller.last_plan is None}))
                if result["collisions"]:reason="COLLISION";break
                if result["outside_area_m2"]>1e-6:reason="ROAD_DEPARTURE";break
                goal_distance=math.hypot(state.x-goal["goal_center_xy_m"][0],state.y-goal["goal_center_xy_m"][1])
                if goal_distance<=1. and .5<=state.v<=5.+1e-6 and abs(wrap(state.phi-goal["goal_orientation_rad"]))<=math.radians(20):
                    reason="GOAL_REACHED";completed=True;break
                if step==total:break
                if step%4==0:
                    detections,diagnostics=scene.sense(state,now)
                    controller.observe(detections)
                    measurements.extend(asdict(d) for d in detections)
                    measured_ids={d.original_id for d in detections}
                    for oid,pair in diagnostics.items():
                        visibility.append(dict(time_s=now,id=oid,occlusion_class=pair["occlusion_class"],
                            visible_samples=pair["visible_samples"],blocked_samples=pair["blocked_samples"],
                            total_samples=pair["total_contour_samples"],center_distance_m=pair["center_distance_m"],
                            center_los_blocked=pair["center_los_blocked"],center_in_range=pair["center_in_range"],
                            measurement_received=oid in measured_ids,
                            center_los_blockers=";".join(map(str,pair["center_los_blockers"]))))
                if step%20==0:
                    horizon=min(6.,args.duration-now)
                    if horizon>=.2-1e-8:
                        audit=controller.plan(state,now,horizon)
                        audit_stream.write(json.dumps(audit,ensure_ascii=False,allow_nan=False)+"\n");audit_stream.flush()
                        plan_events.append({key:audit.get(key) for key in
                            ("time_s","path_ok","speed_ok","error","region_count","wall_time_s")})
                        observations.append(dict(time_s=now,ids=";".join(p["id"] for p in audit["causal_tracks"]),
                            last_measurement_times=";".join(str(p["last_measurement_s"]) for p in audit["causal_tracks"])))
                        print(f"t={now:.1f} v={state.v:.3f} plan={audit.get('speed_ok',False)} tracks={observations[-1]['ids']} {audit['error']}",flush=True)
                command,fallback=controller.command(state,now,.01,route)
                previous=state
                state=propagate(state,command,.01,scene.vehicle,route)
                # Independent truth-side swept-volume screen. Potential sweeps
                # are refined in time; only synchronized OBB overlap terminates.
                ego_sweep=shapely_union(scene.ego_body(previous).polygon,scene.ego_body(state).polygon)
                before,after=scene.background(now),scene.background(now+.01)
                for oid in before:
                    bg_sweep=shapely_union(before[oid].body.polygon,after[oid].body.polygon)
                    if ego_sweep.intersects(bg_sweep):
                        sweep_candidates.append(dict(time_s=now,id=oid))
                        from dataclasses import replace
                        for fraction in (.25,.5,.75):
                            test=replace(previous,x=previous.x+fraction*(state.x-previous.x),
                                y=previous.y+fraction*(state.y-previous.y),
                                phi=previous.phi+fraction*wrap(state.phi-previous.phi))
                            checked=evaluate(scene,test,now+.01*fraction)
                            if checked["collisions"]:
                                reason="COLLISION_BETWEEN_CONTROL_STEPS";state=test;break
                        if reason=="COLLISION_BETWEEN_CONTROL_STEPS":break
                if reason=="COLLISION_BETWEEN_CONTROL_STEPS":break
    finally:
        worker.close()
    write_csv(out/"ego_execution.csv",history);write_csv(out/"visibility.csv",visibility)
    write_csv(out/"measurements.csv",measurements);write_csv(out/"planning_events.csv",plan_events)
    write_csv(out/"planner_track_access.csv",observations)
    save(out/"sweep_candidates.json",sweep_candidates)
    successful=sum(bool(e.get("speed_ok")) for e in plan_events)
    counts={}
    for p in plan_events:
        if p.get("error"):counts[p["error"]]=counts.get(p["error"],0)+1
    vru_rows=[v for v in visibility if v["id"]=="5002"]
    first_visible=next((r["time_s"] for r in vru_rows if r["visible_samples"]>0),None)
    first_measured=next((r["time_s"] for r in vru_rows if r["measurement_received"]),None)
    summary=dict(termination_reason=reason,task_completed=completed,
        requested_duration_s=args.duration,actual_end_time_s=history[-1]["time_s"],
        wall_time_s=time.perf_counter()-started,planning_cycles=len(plan_events),
        successful_plans=successful,failed_plans=len(plan_events)-successful,planning_errors=counts,
        first_vru_visible_s=first_visible,
        first_vru_measured_s=first_measured,
        vru_blocked_center_samples=sum(r["center_los_blocked"] and r["center_in_range"] for r in vru_rows),
        vru_visibility_counts={kind:sum(r["occlusion_class"]==kind for r in vru_rows) for kind in sorted({r["occlusion_class"] for r in vru_rows})},
        minimum_outline_gap_m=min(r["minimum_outline_gap_m"] for r in history),
        maximum_outside_area_m2=max(r["outside_area_m2"] for r in history),
        maximum_abs_acceleration_mps2=max(abs(r["a"]) for r in history),
        maximum_abs_jerk_mps3=max((abs(history[i]["a"]-history[i-1]["a"])/.01 for i in range(1,len(history))),default=0),
        maximum_abs_yaw_rate_rad_s=max(abs(r["omega"]) for r in history),
        maximum_lateral_acceleration_mps2=max(abs(r["v"]*r["omega"]) for r in history),
        fallback_fraction=sum(r["fallback_active"] for r in history)/len(history),
        ego_future_replay_used=False,never_observed_actor_states_used=False,
        hidden_risk_inference_used=False,full_future_background_used=False,
        input_hashes_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()))
    save(out/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def shapely_union(a,b):
    return a.union(b).convex_hull


if __name__=="__main__":main()
