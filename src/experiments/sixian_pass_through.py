"""Static B04 crossing task; no stopping or desired arrival speed is imposed."""
import math
from datasets.jh_online_task import goal_status

ARRIVAL_MODE = 'B04_ARRIVAL_V1'
PASS_THROUGH_MODE = 'B04_PASS_THROUGH_V1'


def task_mode(config):
    mode = config.get('intersection_task_mode', ARRIVAL_MODE)
    if mode not in (ARRIVAL_MODE, PASS_THROUGH_MODE):
        raise ValueError('Unsupported intersection_task_mode: '+str(mode))
    return mode


def evaluate_goal(state, body, goal, region, clearance):
    result = goal_status(state, body, goal, region, clearance)
    mode = goal.get('evaluation_mode', ARRIVAL_MODE)
    if mode == ARRIVAL_MODE:
        return result
    if mode != PASS_THROUGH_MODE:
        raise ValueError('Unsupported goal evaluation mode')
    dx = state.x-goal['center_x_m'];dy = state.y-goal['center_y_m']
    c, s = math.cos(goal['heading_rad']), math.sin(goal['heading_rad'])
    progress = dx*c+dy*s;lateral = -dx*s+dy*c
    # The ego centre crosses the static exit cross-section inside the same
    # lateral tolerance. Heading, forward motion, whole-body junction clearance,
    # hard road containment and collisions remain independently checked.
    position_met = progress >= 0. and abs(lateral) <= goal['radius_m']
    result.update(position_met=position_met, signed_goal_progress_m=progress,
        goal_lateral_error_m=lateral, evaluation_mode=mode,
        task_completed=bool(position_met and result['heading_met'] and
            result['speed_met'] and result['whole_obb_past_interaction']))
    return result
