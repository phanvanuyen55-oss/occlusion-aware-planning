"""Metrics computed from an experiment's states.csv."""
import csv
import math
from pathlib import Path


def calculate(directory):
    directory=Path(directory)
    with (directory/'states.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    if len(rows)<2:raise ValueError('At least two recorded states are required')
    t=[float(r['time_s']) for r in rows];v=[float(r['v']) for r in rows];a=[float(r['a']) for r in rows]
    dt=[y-x for x,y in zip(t,t[1:])]
    if any(x<=0 for x in dt):raise ValueError('State times must increase')
    jerk=[(y-x)/h for x,y,h in zip(a,a[1:],dt)];duration=t[-1]-t[0]
    return dict(end_time_s=t[-1],minimum_speed_mps=min(v),minimum_acceleration_mps2=min(a),maximum_acceleration_mps2=max(a),
        rms_acceleration_mps2=math.sqrt(sum((x*x+y*y)*.5*h for x,y,h in zip(a,a[1:],dt))/duration),
        maximum_abs_jerk_mps3=max(map(abs,jerk)),rms_jerk_mps3=math.sqrt(sum(x*x*h for x,h in zip(jerk,dt))/duration),
        minimum_vru_gap_m=min(float(r['vru_gap_m']) for r in rows),
        collision_samples=sum(bool(r.get('collision_ids','')) for r in rows),
        maximum_outside_area_m2=max(float(r.get('outside_area_m2',0)) for r in rows),samples=len(rows))
