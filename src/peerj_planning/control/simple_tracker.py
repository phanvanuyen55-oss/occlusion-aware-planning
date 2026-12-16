"""Pure-pursuit route follower and longitudinal speed tracking."""
import math

class SimpleRouteFollower:
    """Pure pursuit plus proportional speed control with physical slew bounds."""

    def __init__(self, route, vehicle, reference_speed):
        self.route = route
        self.vehicle = vehicle
        self.reference_speed = reference_speed
        self.speed_gain_per_s = 1.2
        self.minimum_lookahead_m = 3.0
        self.lookahead_time_s = 0.8
        self.jerk_limit_mps3 = 5.0

    def command(self, state, dt):
        from planning_control.controlled_ego_336 import Control
        vehicle = self.vehicle
        station = self.route.project(state.x, state.y, state.p_e)
        target_station = min(self.route.length, station + max(
            self.minimum_lookahead_m, self.lookahead_time_s * state.v))
        target = self.route.point(target_station)
        requested = min(vehicle['maximum_acceleration_mps2'], max(
            vehicle['minimum_acceleration_mps2'],
            self.speed_gain_per_s * (self.reference_speed - state.v)))
        slew = self.jerk_limit_mps3 * dt
        acceleration = min(state.a + slew, max(state.a - slew, requested))
        # Reserve enough speed to ramp a negative acceleration back to zero.
        acceleration = max(acceleration, slew - math.sqrt(slew**2 + 2 * self.jerk_limit_mps3 * state.v))
        dx, dy = target[0] - state.x, target[1] - state.y
        distance = math.hypot(dx, dy)
        rear = vehicle['wheelbase_m'] * vehicle['rear_axle_to_center_fraction']
        if distance < 1e-5:
            desired = state.steering
        else:
            angle = math.atan2(dy, dx) - state.phi - state.slip_angle
            curvature = 2 * math.sin(angle) / distance
            beta = math.asin(min(.99, max(-.99, rear * curvature)))
            desired = math.atan(math.tan(beta) / vehicle['rear_axle_to_center_fraction'])
        next_speed = max(0., state.v + acceleration * dt)
        sine_bound = min(1., vehicle['maximum_yaw_rate_rad_s'] * rear / max(next_speed, 1e-8),
                         vehicle['maximum_lateral_acceleration_mps2'] * rear / max(next_speed**2, 1e-8))
        angle_bound = min(vehicle['maximum_steering_rad'], math.atan(
            math.tan(math.asin(sine_bound)) / vehicle['rear_axle_to_center_fraction']))
        steering_slew = vehicle['maximum_steering_rate_rad_s'] * dt
        lower = max(-angle_bound, state.steering - steering_slew)
        upper = min(angle_bound, state.steering + steering_slew)
        if lower > upper + 1e-8:
            raise ValueError('Steering and lateral-dynamics constraints are incompatible')
        steering = min(upper, max(lower, desired))
        return Control(acceleration, steering, self.reference_speed, self.reference_speed,
                       False, False, max(0., self.route.length - state.p_e), target_station)
