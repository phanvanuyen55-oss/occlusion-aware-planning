# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2021, The Trustees of Princeton University and The Regents of the
# University of California. All rights reserved.
# Derived from SafeRoboticsLab/Safe_Occlusion_Aware_Planning (Zhang--Fisac 2021).
# See LICENSE and source_manifest.json for original snapshots and exact changes.
"""Conservative position/velocity tubes for a speed-bounded double integrator.

Model: s_dot=v, v_dot in [-d,a], 0<=v_min<=v<=v_max, s(0)=0,
v(0) in [v0_min,v0_max]. Initial position/body extent is added horizontally.

For T in [L,U] and terminal speed in [b,c], every admissible trajectory obeys
 max(v_min, v0_min-d*r, b-a*(U-r)) <= v(r)
 <= min(v_max, v0_max+a*r, c+d*(U-r)), for 0<=r<=T.
All speeds are nonnegative. Integrating the lower envelope only through L and
the upper envelope through U therefore bounds s(T). Each time/speed cell gives
an enclosing rectangle; their convex hull encloses their union. These are
outer bounds, not chords through sampled trajectories or a repaired polygon.

The numerical implementation adds outward roundoff guards. Degenerate sets
are returned as Point/LineString rather than invalid zero-area polygons.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiPoint


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _count(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _integral_envelope(lines, end, *, lower):
    """Integrate the max (lower) or min (upper) of affine lines exactly by parts."""
    if end == 0:
        return 0.0
    cuts = [0.0, end]
    for i, (intercept, slope) in enumerate(lines):
        for other_intercept, other_slope in lines[i+1:]:
            if slope != other_slope:
                root = (other_intercept-intercept)/(slope-other_slope)
                if 0 < root < end:
                    cuts.append(root)
    cuts = sorted(set(cuts))
    choose = max if lower else min
    areas = []
    for left, right in zip(cuts, cuts[1:]):
        middle = left+(right-left)/2
        intercept, slope = choose(lines, key=lambda line: line[0]+line[1]*middle)
        areas.append(((intercept+slope*left)+(intercept+slope*right))*(right-left)/2)
    return math.fsum(areas)


def _validate(v0_min, v0_max, t_min, t_max, a, d, v_min, v_max, extent, n):
    values = [_finite(name, value) for name, value in zip(
        ('v0_min','v0_max','delta_t_min','delta_t_max','a_max_accel','a_max_decel',
         'v_min','v_max','x_extend'), (v0_min,v0_max,t_min,t_max,a,d,v_min,v_max,extent))]
    low, high, start, end, accel, decel, minimum, maximum, radius = values
    if not 0 <= minimum <= low <= high <= maximum:
        raise ValueError('Require 0<=v_min<=v0_min<=v0_max<=v_max')
    if not 0 <= start <= end or min(accel, decel, radius) < 0:
        raise ValueError('Time, acceleration magnitudes and extent must be nonnegative and ordered')
    scale = max(1., maximum*end, accel*end*end, decel*end*end, radius)
    if not math.isfinite(scale):
        raise ValueError('Inputs exceed supported finite arithmetic')
    return (*values, _count('n', n), 64*math.ulp(scale))


def double_integrator_reachable_tube(v0_min, v0_max, delta_t_min, delta_t_max,
        a_max_accel, a_max_decel, v_min, v_max, x_extend=0, n=20,
        BRS=False, oppo=False, *, time_slices=None):
    """Outer convex tube in (position, speed); a and d are independent magnitudes.

    n controls speed cells. time_slices controls time cells for a time interval;
    both affect tightness, not the model-based enclosure property. BRS/oppo
    preserve the upstream coordinate-reflection convention, not a new model.
    """
    (low, high, start, end, a, d, minimum, maximum, radius, count, guard) = _validate(
        v0_min,v0_max,delta_t_min,delta_t_max,a_max_accel,a_max_decel,v_min,v_max,x_extend,n)
    if not isinstance(BRS, bool) or not isinstance(oppo, bool):
        raise ValueError('BRS and oppo must be booleans')
    slices = min(8, count) if time_slices is None else _count('time_slices', time_slices)
    if end == 0:
        vertices = [(-radius, low), (-radius, high), (radius, low), (radius, high)]
    else:
        times = [start, end] if start == end else np.linspace(start, end, slices+1)
        vertices = []
        for left_time, right_time in zip(times, times[1:]):
            velocity_guard = 64*math.ulp(max(1., maximum, high+a*right_time, low-d*right_time))
            bottom = max(minimum, low-d*right_time-velocity_guard)
            top = min(maximum, high+a*right_time+velocity_guard)
            speeds = np.linspace(bottom, top, count+1) if top > bottom else [bottom, top]
            for bottom_speed, top_speed in zip(speeds, speeds[1:]):
                lower = _integral_envelope([(minimum,0.),(low,-d),(bottom_speed-a*right_time,a)],
                                           left_time, lower=True)
                upper = _integral_envelope([(maximum,0.),(high,a),(top_speed+d*right_time,-d)],
                                           right_time, lower=False)
                if not math.isfinite(lower+upper) or lower > upper+2*guard:
                    raise ArithmeticError('Invalid analytic tube bounds')
                x_left, x_right = max(0.,lower)-radius-guard, upper+radius+guard
                vertices.extend([(x_left,bottom_speed),(x_left,top_speed),
                                 (x_right,bottom_speed),(x_right,top_speed)])
    geometry = MultiPoint(vertices).convex_hull
    if not geometry.is_valid or geometry.is_empty:
        raise ArithmeticError('Tube construction did not produce a valid enclosing set')
    return affine_transform(geometry, [-1. if BRS != oppo else 1.,0.,0.,-1. if oppo else 1.,0.,0.])


def _boundary(v0_min,v0_max,t_min,t_max,a,d,v_min,v_max,n,*,left):
    geometry = double_integrator_reachable_tube(v0_min,v0_max,t_min,t_max,a,d,v_min,v_max,n=n)
    coords = list(geometry.exterior.coords) if geometry.geom_type == 'Polygon' else list(geometry.coords)
    velocities = sorted({p[1] for p in coords}, reverse=left)
    xmin, _, xmax, _ = geometry.bounds
    positions = []
    for speed in velocities:
        section = geometry.intersection(LineString([(xmin-1.,speed),(xmax+1.,speed)]))
        if section.is_empty:
            raise ArithmeticError('Missing convex tube boundary section')
        positions.append(section.bounds[0 if left else 2])
    return np.asarray(velocities), np.asarray(positions)


def double_integrator_reachable_tube_cb(v0_min,v0_max,delta_t_min,delta_t_max,
        a_max_accel,a_max_decel,v_min,v_max,n=20):
    """Left outer boundary, ordered high-to-low speed for upstream callers."""
    return _boundary(v0_min,v0_max,delta_t_min,delta_t_max,a_max_accel,a_max_decel,v_min,v_max,n,left=True)


def double_integrator_reachable_tube_fb(v0_min,v0_max,delta_t_min,delta_t_max,
        a_max_accel,a_max_decel,v_min,v_max,n=20):
    """Right outer boundary, ordered low-to-high speed for upstream callers."""
    return _boundary(v0_min,v0_max,delta_t_min,delta_t_max,a_max_accel,a_max_decel,v_min,v_max,n,left=False)


def double_integrator_stop_distance(v_ego,a_ego,v_obj,a_obj,x_extend=0):
    """Maximum closing distance when both agents brake, including intermediate time.

    The final stopping-distance difference alone is insufficient when braking
    capabilities differ. Speeds stop at zero; a_ego/a_obj are positive magnitudes.
    """
    ve,de,vo,do,extent = [_finite(k,v) for k,v in zip(
        ('v_ego','a_ego','v_obj','a_obj','x_extend'),(v_ego,a_ego,v_obj,a_obj,x_extend))]
    if min(ve,vo,extent) < 0 or min(de,do) <= 0:
        raise ValueError('Speeds/extent must be nonnegative and braking magnitudes positive')
    te,to = ve/de,vo/do
    times = [0.,te,to]
    if de != do:
        crossing = (ve-vo)/(de-do)
        if 0 < crossing < min(te,to):
            times.append(crossing)
    def distance(v,d,t):
        moving = min(t,v/d)
        return v*moving-0.5*d*moving*moving
    return max(distance(ve,de,t)-distance(vo,do,t) for t in times)+extent


def double_integrator_stop_dangerzone(v_ego,a_max_decel,v_max,x_extend=0,n=20,
                                    *, object_max_deceleration=None):
    """Conservative front-stopping danger set in relative-position/target-speed.

    This is a same-path braking criterion, not a complete intersection checker.
    """
    ve = _finite('v_ego',v_ego); vmax = _finite('v_max',v_max)
    extent = _finite('x_extend',x_extend); count = _count('n',n)
    decel = _finite('a_max_decel',a_max_decel)
    other = decel if object_max_deceleration is None else _finite('object_max_deceleration',object_max_deceleration)
    if min(ve,vmax,extent) < 0 or min(decel,other) <= 0:
        raise ValueError('Invalid stopping-set parameters')
    speeds = np.linspace(0.,vmax,count+1) if vmax else [0.,0.]
    vertices = []
    for low,high in zip(speeds,speeds[1:]):
        # Required closing distance is nonincreasing in the front agent's speed.
        reach = double_integrator_stop_distance(ve,decel,low,other,extent)
        guard = 64*math.ulp(max(1.,reach,extent))
        vertices.extend([(-extent-guard,low),(-extent-guard,high),(reach+guard,low),(reach+guard,high)])
    return MultiPoint(vertices).convex_hull, double_integrator_stop_distance(ve,decel,0.,other,extent)


def double_integrator_merge_dangerzone(p_shield,t_shield,a_max_accel,a_max_decel,v_max,x_extend=0,n=20):
    """Outer hull of the upstream merge-danger boundary construction."""
    p = _finite('p_shield',p_shield)
    radius = _finite('x_extend',x_extend)
    if radius < 0:
        raise ValueError('x_extend must be nonnegative')
    vc,sc = double_integrator_reachable_tube_cb(0,v_max,t_shield,t_shield,a_max_accel,a_max_decel,0,v_max,n)
    vf,sf = double_integrator_reachable_tube_fb(0,v_max,t_shield,t_shield,a_max_accel,a_max_decel,0,v_max,n)
    same = -sc+p+radius
    opposite = sf+p+radius
    points = [(-radius,-v_max),(-radius,v_max)]
    points += list(zip(same,vc))+list(zip(opposite,-vf))
    # Use the entire boundary, not the loop's final scalar s_i.
    return MultiPoint(points).convex_hull, float(np.max(same)), float(np.max(opposite))


def translate_polygon(original,s_trans):
    return affine_transform(original,[1.,0.,0.,1.,_finite('s_trans',s_trans),0.])
