"""Planner/tracker side. No CSV/XML reader, truth scene or visibility flags.

Dynamic inputs are only timestamped visible Detection objects. Occluded tracks
use the last legal measurement's CV estimate for at most four seconds of age.
"""
from __future__ import annotations
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import time
import numpy as np
import shapely
from shapely.geometry import Point, Polygon, LineString
from planning_control.controlled_ego_336 import ObservationMemory, Control, wrap


def rectangle(x, y, yaw, length=4.8, width=1.8):
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([[-length/2, -width/2], [length/2, -width/2],
                      [length/2, width/2], [-length/2, width/2]])
    return Polygon(local @ np.array([[c,s],[-s,c]]) + [x,y])


def road_bounds(reference, corridor):
    """Connected feasible centre-offset interval from the inherited CAD domain.

    Every sampled pose uses the entire OBB, not only its centre. Final execution
    and the returned path are independently checked against the original domain.
    """
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1))]
    delta = np.gradient(reference, axis=0)
    headings = np.arctan2(delta[:, 1], delta[:, 0])
    offsets = np.arange(-4., 4.001, .1)
    samples = []
    for station, (x,y), yaw in zip(arc, reference, headings):
        polys = [rectangle(x-l*math.sin(yaw), y+l*math.cos(yaw), yaw) for l in offsets]
        valid = np.asarray(shapely.covers(corridor, polys), bool)
        index = int(np.argmin(abs(offsets)))
        if not valid[index]:
            samples.append([station, 1., -1.]); continue
        lo = hi = index
        while lo and valid[lo-1]: lo -= 1
        while hi+1 < len(offsets) and valid[hi+1]: hi += 1
        samples.append([station, float(offsets[lo]), float(offsets[hi])])
    return np.asarray(samples)


class Worker:
    def __init__(self, binary, reference, bounds, log, *, reference_speed_mps=None, maximum_speed_mps=22.):
        self.reference_speed_mps=20. if reference_speed_mps is None else float(reference_speed_mps)
        if not 0<self.reference_speed_mps<=maximum_speed_mps or not math.isfinite(maximum_speed_mps):
            raise ValueError('Invalid reference/physical speed')
        self.log = Path(log).open("w", encoding="utf-8")
        self.process = subprocess.Popen([str(Path(binary).resolve())], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="ascii", bufsize=1)
        custom=reference_speed_mps is not None
        response = self.request("INIT_OPTIONS" if custom else "INIT", [len(reference), len(bounds)]+
            ([self.reference_speed_mps,maximum_speed_mps] if custom else []), reference, bounds)
        if not response["ok"]: raise RuntimeError(response)
        if custom and abs(response.get('reference_speed_mps',-1)-self.reference_speed_mps)>1e-10:
            self.close();raise ValueError('Native worker reference-speed mismatch')
        self.identity=response

    def request(self, command, numbers=(), *arrays):
        text = command+" "+" ".join(format(float(v), ".17g") for v in numbers)+"\n"
        text += "".join(" ".join(format(float(v), ".17g") for v in row)+"\n"
                        for array in arrays for row in array)
        self.process.stdin.write(text); self.process.stdin.flush()
        # Replies are bounded, one line per request. The C++ process has no truth
        # file paths; native diagnostic output is redirected to a separate file.
        line = self.process.stdout.readline()
        if not line: raise RuntimeError("C++ worker exited; see worker_stderr.log")
        return json.loads(line)

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write("QUIT\n"); self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired): self.process.kill()
        if self.process.poll() is None: self.process.wait(timeout=5)
        self.process.stdin.close();self.process.stdout.close()
        self.log.close()


class EMController:
    def __init__(self, worker, corridor, vehicle, goal_station, *, goal_speed_mps=5.):
        self.worker = worker; self.corridor = corridor; self.vehicle = vehicle
        self.goal_station = goal_station
        if goal_speed_mps is not None and not 0 < goal_speed_mps <= vehicle['maximum_speed_mps']:
            raise ValueError('Invalid EM goal-speed cap')
        self.goal_speed_mps = goal_speed_mps
        self.reference_speed_mps=getattr(worker,'reference_speed_mps',20.)
        self.memory = ObservationMemory(4.)
        self.measurement_audit = []
        self.last_plan = None; self.plan_time = None

    def observe(self, detections):
        self.memory.update(detections)

    def prediction_packet(self, now):
        result = []
        for estimate in self.memory.estimates(now):
            if estimate.predicted_x is None: continue
            d = estimate.last_measurement
            if d.measurement_time_s > now+1e-9: raise ValueError("Future measurement")
            result.append(dict(id=d.original_id, x=estimate.predicted_x, y=estimate.predicted_y,
                vx=d.vx, vy=d.vy, yaw=d.body_yaw, length=d.length, width=d.width,
                last_measurement_s=d.measurement_time_s, age_s=estimate.age_s,
                history_count=estimate.history_count, status=estimate.status))
        return result

    def speed_limits(self, path, origin):
        s, kappa = path[:,0], np.abs(path[:,4])
        v = self.vehicle
        cap = np.minimum(22., np.sqrt(v["maximum_lateral_acceleration_mps2"]/np.maximum(kappa,1e-8)))
        cap = np.minimum(cap, v["maximum_yaw_rate_rad_s"]/np.maximum(kappa,1e-8))
        if self.goal_speed_mps is not None:
            remaining = np.maximum(0., self.goal_station-(origin+s))
            cap = np.minimum(cap, np.sqrt(self.goal_speed_mps**2+2*2.*remaining))
        # Spatial preview only: deceleration before a known geometric speed cap.
        for i in range(len(cap)-2,-1,-1):
            cap[i] = min(cap[i], math.sqrt(cap[i+1]**2+2*2.*(s[i+1]-s[i])))
        return np.column_stack((s, cap))

    def occupancies(self, path, tracks, horizon):
        regions = []
        # An oriented rectangle envelope covers body/motion-heading slip up to
        # the configured steering limit, with a 0.05 rad tracking allowance.
        # Unlike a circumscribed circle this does not block an adjacent lane
        # solely because the ego is long. Also cover half a path sample gap.
        beta = math.atan(self.vehicle["rear_axle_to_center_fraction"] *
                         math.tan(self.vehicle["maximum_steering_rad"])) + .05
        guard = .25+float(np.max(np.diff(path[:,0])))/2
        length = 2*(2.4+.9*math.sin(beta)+guard)
        width = 2*(.9+2.4*math.sin(beta)+guard)
        poses = [rectangle(p[1],p[2],p[3],length,width) for p in path]
        for track in tracks:
            for left in np.arange(0., horizon-1e-8, .1):
                right = min(horizon,left+.1)
                a = rectangle(track["x"]+track["vx"]*left, track["y"]+track["vy"]*left,
                              track["yaw"],track["length"],track["width"])
                b = rectangle(track["x"]+track["vx"]*right, track["y"]+track["vy"]*right,
                              track["yaw"],track["length"],track["width"])
                swept = shapely.union(a,b).convex_hull
                indices = np.flatnonzero(shapely.intersects(poses,swept))
                for group in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1):
                    if not len(group): continue
                    lo = float(path[group[0],0]-.1); hi = float(path[group[-1],0]+.1)
                    regions.append([float(left),float(right),lo,hi,lo,hi])
        return np.asarray(regions).reshape((-1,6))

    def plan(self, state, now, horizon):
        started = time.perf_counter(); packet = self.prediction_packet(now)
        vx,vy = state.velocity
        # Executed motion has normal acceleration in addition to tangential a.
        theta = state.phi+state.slip_angle
        normal = state.v*state.omega
        ax = state.a*math.cos(theta)-normal*math.sin(theta)
        ay = state.a*math.sin(theta)+normal*math.cos(theta)
        request = [state.x,state.y,theta,state.v,state.a,0.,vx,vy,ax,ay]
        path_response = self.worker.request("PATH",request)
        audit = dict(time_s=now,input_state=asdict(state),causal_tracks=packet,
                     reference_speed_mps=self.reference_speed_mps,
                     terminal_speed_cap_mps=self.goal_speed_mps,
                     path_ok=path_response["ok"], error=path_response.get("error",""))
        if path_response["ok"]:
            path = np.asarray(path_response["path"])
            # Conservative centre-line/motion-heading footprint check; actual
            # body pose remains independently checked after vehicle propagation.
            bad = any(not self.corridor.buffer(1e-7).covers(rectangle(p[1],p[2],p[3])) for p in path[::2])
            if bad:
                audit["error"] = "Path outside inherited CAD domain";audit["speed_ok"] = False
            else:
                limits = self.speed_limits(path,path_response["origin"])
                regions = self.occupancies(path,packet,horizon)
                audit.update(speed_limits=limits.tolist(),occupancy_regions=regions.tolist())
                response = self.worker.request("SPEED",[horizon,len(limits),len(regions)],limits,regions)
                audit.update(speed_ok=response["ok"],error=response.get("error",""),
                    region_count=len(regions),initial=path_response["initial"],reference_origin=path_response["origin"])
                if response["ok"]:
                    self.last_plan = np.asarray(response["trajectory"])
                    self.plan_time = now
                    audit["trajectory"] = self.last_plan.tolist()
        if not audit.get("speed_ok",False): self.last_plan = None;self.plan_time = None
        audit["wall_time_s"] = time.perf_counter()-started
        self.measurement_audit.append(audit)
        return audit

    def command(self, state, now, dt, route):
        v=self.vehicle;fallback=self.last_plan is None
        if fallback:
            desired_a = v["minimum_acceleration_mps2"]
            position = route.project(state.x,state.y)
            tx,ty = route.point(min(route.length,position+max(3.,.4*state.v)))
        else:
            plan=self.last_plan;age=now-self.plan_time
            if age > plan[-1,0]+1e-8: raise ValueError("Expired trajectory")
            target_v=float(np.interp(age+.05,plan[:,0],plan[:,2]))
            target_a=float(np.interp(age+.05,plan[:,0],plan[:,3]))
            desired_a=target_a+1.5*(target_v-state.v)
            line=LineString(plan[:,4:6]);position=line.project(Point(state.x,state.y))
            point=line.interpolate(min(line.length,position+max(3.,.4*state.v)))
            tx,ty=point.x,point.y
        desired_a=float(np.clip(desired_a,v["minimum_acceleration_mps2"],v["maximum_acceleration_mps2"]))
        acceleration=float(np.clip(desired_a,state.a-5*dt,state.a+5*dt))
        # Reserve enough speed to ramp negative acceleration to zero at max jerk.
        acceleration=max(acceleration,5*dt-math.sqrt((5*dt)**2+2*5*state.v))
        dx,dy=tx-state.x,ty-state.y;distance=max(math.hypot(dx,dy),.1)
        alpha=wrap(math.atan2(dy,dx)-(state.phi+state.slip_angle))
        kappa=2*math.sin(alpha)/distance
        lr=v["wheelbase_m"]*v["rear_axle_to_center_fraction"]
        beta=math.asin(float(np.clip(kappa*lr,-.99,.99)))
        desired_delta=math.atan(math.tan(beta)/v["rear_axle_to_center_fraction"])
        next_v=max(0.,state.v+acceleration*dt)
        maximum_sin=min(1.,v["maximum_yaw_rate_rad_s"]*lr/max(next_v,1e-8),
                        v["maximum_lateral_acceleration_mps2"]*lr/max(next_v**2,1e-8))
        beta_limit=math.asin(maximum_sin)
        delta_limit=min(v["maximum_steering_rad"],math.atan(math.tan(beta_limit)/v["rear_axle_to_center_fraction"]))
        slew=v["maximum_steering_rate_rad_s"]*dt
        lo=max(-delta_limit,state.steering-slew);hi=min(delta_limit,state.steering+slew)
        if lo>hi+1e-9: raise ValueError("Tracker steering/dynamics infeasible")
        steering=float(np.clip(desired_delta,lo,hi))
        return Control(acceleration,steering,self.reference_speed_mps,self.reference_speed_mps,False,False,
                       max(0.,self.goal_station-state.p_e),position),fallback
