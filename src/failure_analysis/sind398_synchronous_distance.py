"""Offline simultaneous center distances from saved states and frozen track.

No planner, simulator, risk updater, or control code is imported here. Target
interpolation follows SINDTrackVRUActor, including its np.isclose knot rule.
"""
from __future__ import annotations

import math
import numpy as np


def target_at_time(trajectory, offset, time):
    local = float(time) - float(offset)
    knots = np.array([float(r['time']) for r in trajectory])
    assert len(knots) >= 2 and np.all(np.diff(knots) > 0)
    active = bool(knots[0] <= local <= knots[-1])
    if local < knots[0]:
        row = trajectory[0]
    elif local > knots[-1]:
        row = trajectory[-1]
    else:
        close = np.flatnonzero(np.isclose(knots, local))
        row = trajectory[int(close[0])] if len(close) else None
    if row is not None:
        values = {k: float(row[k]) for k in ('x', 'y', 'vx', 'vy', 'speed')}
    else:
        values = {k: float(np.interp(local, knots, [float(r[k]) for r in trajectory]))
                  for k in ('x', 'y', 'vx', 'vy')}
        values['speed'] = math.hypot(values['vx'], values['vy'])
    return dict(time_s=float(time), local_time_s=local, active=active, **values)


def synchronous_distances(states, trajectory, offset, threshold=1.8):
    rows = []
    for state in states:
        t = float(state['time_s'])
        target = target_at_time(trajectory, offset, t)
        distance = math.hypot(float(state['x']) - target['x'], float(state['y']) - target['y']) if target['active'] else None
        rows.append(dict(time_s=t, ego_x_m=float(state['x']), ego_y_m=float(state['y']),
            ego_speed_mps=float(state['speed_mps']), target_active=target['active'],
            target_x_m=target['x'], target_y_m=target['y'], target_speed_mps=target['speed'],
            synchronous_center_distance_m=distance,
            synchronous_threshold_le_1p8=bool(distance is not None and distance <= threshold)))
    finite = [r for r in rows if r['synchronous_center_distance_m'] is not None]
    minimum = min(finite, key=lambda r: r['synchronous_center_distance_m']) if finite else None
    first = next((r for r in rows if r['synchronous_threshold_le_1p8']), None)
    return dict(minimum_synchronous_center_distance_m=minimum['synchronous_center_distance_m'] if minimum else None,
        minimum_synchronous_center_distance_time_s=minimum['time_s'] if minimum else None,
        synchronous_sample_count=len(finite),
        synchronous_threshold_crossing=first is not None,
        first_synchronous_threshold_time_s=first['time_s'] if first else None,
        first_synchronous_threshold_ego_speed_mps=first['ego_speed_mps'] if first else None,
        first_synchronous_threshold_target_speed_mps=first['target_speed_mps'] if first else None), rows
