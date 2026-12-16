"""Dense nominal motion and swept bodies for the stated pose interpolant."""
from dataclasses import dataclass
import math

import numpy as np
from shapely.geometry import MultiPoint

from .scene_adapter import footprint


def motion_pose(route,p,l,v,vl):
    from planning_control.controlled_ego_336 import EgoState
    pose=route.from_frenet(float(p),float(l))
    # Use the same continuous reference heading/curvature as the spatial route.
    # A raw polyline segment tangent jumps at mesh vertices and would create
    # artificial yaw-rate violations even at low speed on a smooth bend.
    curvature=float(route._sample(float(p))['kappa_ref'])
    heading=pose.heading_rad;right=np.array([math.sin(heading),-math.cos(heading)])
    velocity=(1+l*curvature)*np.array([math.cos(heading),math.sin(heading)])*v+right*vl
    speed=float(np.linalg.norm(velocity))
    yaw=math.atan2(velocity[1],velocity[0]) if speed>1e-8 else heading
    return EgoState(pose.x,pose.y,speed,yaw,p_e=p)


def edge_samples(route,parent,p,l,v,duration,step):
    count=max(1,int(math.ceil(duration/step-1e-8)));times=np.linspace(0,duration,count+1)
    acceleration=(v-parent.v)/duration;lateral_a=4*(l-parent.l)/duration**2
    expected=parent.p+parent.v*duration+acceleration*duration**2/2
    if abs(expected-p)>1e-7:raise ValueError('Edge endpoint and integrated motion disagree')
    states=[]
    for t in times:
        station=parent.p+parent.v*t+acceleration*t*t/2
        speed=parent.v+acceleration*t
        if t<=duration/2:
            lateral=parent.l+lateral_a*t*t/2;vl=lateral_a*t
        else:
            lateral=l-lateral_a*(duration-t)**2/2;vl=lateral_a*(duration-t)
        states.append(motion_pose(route,station,lateral,speed,vl))
    return tuple(states),times


def swept_body(before,after,vehicle):
    """Outer OBB sweep for linear XY and shortest-angle yaw interpolation.

    A corner's rotational arc deviates from its chord by at most R*dtheta²/8.
    Buffer the hull of endpoint bodies by that amount, with outward polygon
    approximation. This certifies the declared interpolant, not arbitrary
    unmodelled inter-sample motion or a formal floating-point theorem.
    """
    a=footprint(before,vehicle);b=footprint(after,vehicle)
    delta=math.atan2(math.sin(after.phi-before.phi),math.cos(after.phi-before.phi))
    radius=math.hypot(vehicle.length_m,vehicle.width_m)/2
    guard=radius*delta*delta/8+1e-8
    return MultiPoint(list(a.exterior.coords)+list(b.exterior.coords)).convex_hull.buffer(
        guard/math.cos(math.pi/64),quad_segs=16)


@dataclass(frozen=True)
class DensePlan:
    times: tuple
    stations: tuple
    laterals: tuple
    speeds: tuple
    accelerations: tuple
    xy: tuple

    @classmethod
    def from_search(cls,planner,route,step):
        data=planner.get_plan(step)
        if not data:return None
        root=planner.goal_node
        while root.parent is not None:root=root.parent
        times=[planner.t0];stations=[root.p];laterals=[root.l];speeds=[root.v]
        for t,row in sorted(data.items()):
            times.append(float(t));stations.append(row[0]);laterals.append(row[1]);speeds.append(row[2])
        accelerations=np.r_[np.diff(speeds)/np.diff(times),0.]
        xy=[(q.x,q.y) for q in (route.from_frenet(p,l) for p,l in zip(stations,laterals))]
        return cls(tuple(times),tuple(stations),tuple(laterals),tuple(speeds),tuple(accelerations),tuple(xy))
