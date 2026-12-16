"""Process-local terminal evaluation adapter; control code is unchanged."""
from __future__ import annotations

from contextlib import contextmanager
import math

from failure_analysis.sind398_synchronous_distance import target_at_time

MODE = 'SYNCHRONOUS_CENTER_DISTANCE_V1'
THRESHOLD_M = 1.8


def evaluate_state(state, trajectory, offset, time_s, threshold_m=THRESHOLD_M):
    if float(threshold_m) != THRESHOLD_M:
        raise ValueError('The frozen threshold is 1.8 m')
    target = target_at_time(trajectory, offset, time_s)
    distance = math.hypot(float(state['x'])-target['x'], float(state['y'])-target['y']) if target['active'] else None
    return dict(mode=MODE, time_s=float(time_s), ego_x_m=float(state['x']), ego_y_m=float(state['y']),
        ego_speed_mps=float(state.get('v', state.get('speed_mps', 0.))),
        target_active=target['active'], target_x_m=target['x'], target_y_m=target['y'],
        target_speed_mps=target['speed'], synchronous_center_distance_m=distance,
        collision=bool(distance is not None and distance <= THRESHOLD_M))


@contextmanager
def installed_terminal_predicate(production, trajectory, offset, dt, events):
    """Replace only the post-integration break predicate in one worker.

    Interpolation reads an environment trajectory copy. It never calls the
    live actor, updates its cache, modifies a row or supplies planner inputs.
    The original predicate is restored even when the loop raises.
    """
    original = production._log_row_has_collision

    def predicate(row, *, collision_threshold):
        event = evaluate_state(row, trajectory, offset, float(row['time'])+float(dt), collision_threshold)
        events.append(event)
        return event['collision']

    production._log_row_has_collision = predicate
    try:
        yield
    finally:
        production._log_row_has_collision = original
