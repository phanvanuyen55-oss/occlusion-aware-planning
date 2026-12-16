"""Independently verify saved observation provenance and execution metrics."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import math


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def audit(directory):
    directory=Path(directory)
    config=json.loads((directory/"config.json").read_text(encoding="utf-8"))
    summary=json.loads((directory/"summary.json").read_text(encoding="utf-8"))
    measurements=read_csv(directory/"measurements.csv")
    visibility=read_csv(directory/"visibility.csv")
    plans=[json.loads(line) for line in (directory/"planner_inputs_outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    checks={};problems=[]
    def check(name,condition):
        checks[name]=bool(condition)
        if not condition:problems.append(name)
    perception={(round(float(v["time_s"]),8),v["id"]):v for v in visibility}
    check("every_measurement_passed_visibility_predicate",all(
        perception[(round(float(m["measurement_time_s"]),8),m["original_id"])]["measurement_received"]=="True"
        for m in measurements))
    if config["observation_rule"]=="center_los":
        check("blocked_center_never_delivered_as_current_measurement",all(
            perception[(round(float(m["measurement_time_s"]),8),m["original_id"])]["center_los_blocked"]=="False"
            for m in measurements))
    for plan in plans:
        now=plan["time_s"]
        for track in plan["causal_tracks"]:
            prior=[m for m in measurements if m["original_id"]==track["id"] and float(m["measurement_time_s"])<=now+1e-9]
            if not prior:problems.append(f"never-observed actor at {now}: {track['id']}");continue
            last=max(prior,key=lambda m:float(m["measurement_time_s"]))
            age=now-float(last["measurement_time_s"])
            values=[abs(track["last_measurement_s"]-float(last["measurement_time_s"]))<1e-9,
                age>=-1e-9,age<=4.+1e-9,
                abs(track["x"]-(float(last["x"])+age*float(last["vx"])))<1e-7,
                abs(track["y"]-(float(last["y"])+age*float(last["vy"])))<1e-7,
                abs(track["yaw"]-float(last["body_yaw"]))<1e-9]
            if not all(values):problems.append(f"noncausal CV at {now}: {track['id']}")
    check("all_planner_tracks_reconstructed_from_last_legal_measurement",not problems)
    history=read_csv(directory/"ego_execution.csv")
    check("no_sampled_positive_area_collision",all(not h["collision_ids"] for h in history))
    check("entire_executed_ego_footprint_inside_map",max(float(h["outside_area_m2"]) for h in history)<=1e-6)
    check("actual_acceleration_within_bounds",all(-5.-1e-6<=float(h["a"])<=3.+1e-6 for h in history))
    jerk=max(abs(float(history[i]["a"])-float(history[i-1]["a"]))/.01 for i in range(1,len(history)))
    check("actual_jerk_within_bounds",jerk<=5.+1e-6)
    check("actual_yaw_rate_within_bounds",all(abs(float(h["omega"]))<=.6+1e-6 for h in history))
    check("actual_lateral_acceleration_within_bounds",all(abs(float(h["v"])*float(h["omega"]))<=4.5+1e-6 for h in history))
    check("input_hashes_unchanged",all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in config["sources"].items()))
    sources=json.loads((directory/"source_sha256.json").read_text(encoding="utf-8"))
    check("executed_source_version_matches_current_source",all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in sources.items()))
    times=[p["wall_time_s"] for p in plans]
    observed=[v for v in visibility if v["id"]=="5002" and v["measurement_received"]=="True"]
    gaps=[]
    for a,b in zip(observed,observed[1:]):
        gap=float(b["time_s"])-float(a["time_s"])
        if gap>.0400001:gaps.append({"last_seen_s":float(a["time_s"]),"seen_again_s":float(b["time_s"]),"gap_s":gap})
    result=dict(passed=all(checks.values()),checks=checks,problems=problems,
        vru_measurement_gaps=gaps,
        current_vru_measurements=len(observed),
        vru_prediction_cycles_without_current_measurement=sum(
            track["id"]=="5002" and track["age_s"]>1e-8 for plan in plans for track in plan["causal_tracks"]),
        mean_planning_wall_time_s=sum(times)/len(times),maximum_planning_wall_time_s=max(times),
        planning_cycles_over_0p2s=sum(t>.2 for t in times),
        computing_delay_simulated=False,
        sweep_collision_semantics="Swept convex-hull screen, positive synchronized OBB overlap at0.0025s when flagged; no continuous-time proof",
        original_summary=summary)
    (directory/"audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("directory",type=Path)
    args=parser.parse_args();result=audit(args.directory)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result["passed"] else 1)
