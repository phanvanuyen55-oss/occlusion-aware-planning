"""Outer supports of a bounded-turn unicycle, not sampled-trajectory hulls.

Model: xdot=v*cos(psi), ydot=v*sin(psi), vdot=a, psidot=omega,
0<=v<=vmax, -braking<=a<=acceleration and
|omega|<=min(yaw_limit, curvature_limit*v, lateral_acceleration_limit/v).
The curvature constraint sets omega=0 at v=0; no division by zero is used.

On every integration slab we bound ALL admissible speeds and headings. For each
unit normal n we integrate an upper bound of n.dot(velocity). Intersecting those
halfplanes encloses every reachable centre. Taking the maximum over the requested
slabs encloses the entire time interval, including inter-sample positions. The
initial position disk and all body orientations are added analytically to the
supports (h(P+disk(r),n)=h(P,n)+r), without rounded-buffer approximation.
Losing speed/heading correlation enlarges these sets, never shrinks them.

This is an analytical outer-enclosure construction with a numerical guard and
coverage tests, not a claim of formally verified floating-point arithmetic.
No map clipping, route selection, actor truth or hypothetical observations.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from shapely.geometry import Polygon


TAU=2*math.pi


class MotionModelViolation(ValueError):pass


def heading_arc(center,half_width):
    if half_width>=math.pi:return ((-math.pi,math.pi),)
    center=(center+math.pi)%TAU-math.pi
    lo,hi=center-half_width,center+half_width
    if lo< -math.pi:return ((-math.pi,hi),(lo+TAU,math.pi))
    if hi>math.pi:return ((-math.pi,hi-TAU),(lo,math.pi))
    return ((lo,hi),)


def intersect_angles(left,right):
    values=sorted((max(a,c),min(b,d)) for a,b in left for c,d in right if max(a,c)<=min(b,d)+1e-12)
    merged=[]
    for lo,hi in values:
        hi=max(lo,hi)
        if merged and lo<=merged[-1][1]+1e-12:merged[-1]=(merged[-1][0],max(merged[-1][1],hi))
        else:merged.append((lo,hi))
    return tuple(merged)


def expanded_angles(intervals,amount):
    return tuple(part for lo,hi in intervals for part in heading_arc((lo+hi)/2,(hi-lo)/2+amount))


def measurement_angles(d,bounds,motion):
    speed=math.hypot(d.vx,d.vy)
    if speed-bounds.measured_speed_error_mps<=motion.minimum_direction_speed_mps:
        return ((-math.pi,math.pi),)
    velocity=heading_arc(math.atan2(d.vy,d.vx),motion.measured_velocity_heading_error_rad)
    body=heading_arc(d.body_yaw,min(math.pi,motion.measured_body_yaw_error_rad+motion.maximum_body_velocity_angle_rad))
    angles=intersect_angles(velocity,body)
    if not angles:raise MotionModelViolation('Measured velocity direction and body yaw violate the declared alignment/error bounds')
    return angles


@dataclass(frozen=True)
class InitialMotionState:
    speed_lower_mps: float
    speed_upper_mps: float
    heading_intervals_rad: tuple
    history_measurements_used: int


def initial_motion_state(d,bounds,motion,history=()):
    """Condition headings only on actual measurements at/before the last one.

    A retained history can constrain orientation at its last measurement by the
    global yaw-rate bound. Position/history filtering and anonymous association
    are deliberately not done here. An inconsistent history is never repaired
    by picking the most convenient measurement or a hidden crossing guide.
    """
    angles=measurement_angles(d,bounds,motion);records={}
    for old in history:
        if old.key!=d.key:continue
        age=d.measurement_time_s-old.measurement_time_s
        if age< -1e-9:raise MotionModelViolation('Future bicycle measurement in heading history')
        if old.scene_uid!=d.scene_uid:raise MotionModelViolation('Bicycle history changed scene')
        if age>motion.history_window_s+1e-9:continue
        stamp=old.measurement_time_s
        if stamp in records and records[stamp]!=old:raise MotionModelViolation('Conflicting bicycle history timestamp')
        records[stamp]=old
    if d.measurement_time_s in records and records[d.measurement_time_s]!=d:
        raise MotionModelViolation('Current bicycle measurement disagrees with retained history')
    records[d.measurement_time_s]=d
    for old in records.values():
        speed=math.hypot(old.vx,old.vy)
        if speed>bounds.maximum_speed_mps+bounds.measured_speed_error_mps:
            raise MotionModelViolation('Historical bicycle speed exceeds frozen bounds')
        prior=expanded_angles(measurement_angles(old,bounds,motion),
            motion.maximum_yaw_rate_rad_s*max(0.,d.measurement_time_s-old.measurement_time_s))
        angles=intersect_angles(angles,prior)
        if not angles:raise MotionModelViolation('Bicycle heading history violates the frozen turning/error bounds')
    speed=math.hypot(d.vx,d.vy)
    return InitialMotionState(max(0.,speed-bounds.measured_speed_error_mps),
        min(bounds.maximum_speed_mps,speed+bounds.measured_speed_error_mps),angles,len(records))


def maximum_turn_rate(speed_lower,speed_upper,motion):
    """Maximum of min(W,K*v,A/v) over the WHOLE speed interval."""
    if speed_upper<=0 or min(motion.maximum_yaw_rate_rad_s,motion.maximum_curvature_per_m,
            motion.maximum_lateral_acceleration_mps2)==0:return 0.
    peak=math.sqrt(motion.maximum_lateral_acceleration_mps2/motion.maximum_curvature_per_m)
    speed=min(speed_upper,max(speed_lower,peak))
    return min(motion.maximum_yaw_rate_rad_s,motion.maximum_curvature_per_m*speed,
        motion.maximum_lateral_acceleration_mps2/speed)


def _maximum_cos(intervals,growth,normals):
    result=np.full(len(normals),-1.)
    for lo,hi in intervals:
        a=lo-growth-normals;b=hi+growth-normals
        peaks=np.ceil(a/TAU)*TAU
        value=np.maximum(np.cos(a),np.cos(b))
        value=np.where(peaks<=b+1e-14,1.,value)
        result=np.maximum(result,value)
    return result


@lru_cache(maxsize=4096)
def displacement_supports(seed,start,end,bounds,motion):
    if not math.isfinite(start+end) or not 0<=start<=end:
        raise ValueError('Invalid relative bicycle prediction interval')
    normals=np.arange(motion.support_directions)*TAU/motion.support_directions
    cumulative=np.zeros(len(normals));maximum=np.full(len(normals),-math.inf)
    growth=0.;step=motion.integration_step_s
    # Include both requested endpoints exactly, rather than rounding timestamps.
    boundaries=sorted(set([0.,start,end]+[min(end,k*step) for k in range(1,int(math.ceil(end/step))+1)]))
    if start==0:maximum=cumulative.copy()
    for left,right in zip(boundaries,boundaries[1:]):
        dt=right-left
        lo=max(0.,seed.speed_lower_mps-bounds.maximum_deceleration_mps2*right)
        hi=min(bounds.maximum_speed_mps,seed.speed_upper_mps+bounds.maximum_acceleration_mps2*right)
        growth+=maximum_turn_rate(lo,hi,motion)*dt
        cosine=_maximum_cos(seed.heading_intervals_rad,growth,normals)
        derivative=np.where(cosine>=0,hi*cosine,lo*cosine)
        # For every intermediate t in this slab, h(t)<=h(left)+g*(t-left).
        if left>=start-1e-12:maximum=np.maximum(maximum,cumulative+np.maximum(0.,dt*derivative))
        cumulative=cumulative+dt*derivative
        if abs(right-start)<1e-12:maximum=np.maximum(maximum,cumulative)
    if not np.isfinite(maximum).all():raise ArithmeticError('Bicycle support interval was not covered')
    return tuple(float(x) for x in maximum)


def _clip_halfplane(vertices,nx,ny,upper):
    result=[]
    previous=vertices[-1];pv=nx*previous[0]+ny*previous[1]-upper
    for current in vertices:
        cv=nx*current[0]+ny*current[1]-upper
        if (pv<=0)!=(cv<=0):
            ratio=pv/(pv-cv)
            result.append((previous[0]+ratio*(current[0]-previous[0]),previous[1]+ratio*(current[1]-previous[1])))
        if cv<=0:result.append(current)
        previous=current;pv=cv
    return result


def centre_envelope(seed,start,end,bounds,motion,guard,*,radial_margin=0.):
    """Enclose displacements, optionally plus a disk, with no route cut.

    Adding a disk to every support is exact before the finite halfplane outer
    approximation. It avoids relying on a polygon library's rounded corners to
    enclose a physical body/position-error disk.
    """
    if radial_margin<0 or not math.isfinite(radial_margin):raise ValueError('Invalid radial support margin')
    supports=displacement_supports(seed,start,end,bounds,motion)
    # v<=vmax is enough for the initial bounding square; tighter supports follow.
    radius=bounds.maximum_speed_mps*end+radial_margin+4*guard
    points=[(-radius,-radius),(radius,-radius),(radius,radius),(-radius,radius)]
    for i,upper in enumerate(supports):
        angle=i*TAU/len(supports)
        points=_clip_halfplane(points,math.cos(angle),math.sin(angle),upper+radial_margin+guard)
        if len(points)<3:raise ArithmeticError('Empty/degenerate bicycle outer support intersection')
    geometry=Polygon(points)
    if not geometry.is_valid:raise ArithmeticError('Invalid bicycle support polygon; no shrinking repair')
    return geometry
