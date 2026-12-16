"""
?(Game-Theoretic Strategy Dispatcher) - V8 
?CasADi ?Numba JIT  RSS ?
"""

import numpy as np
from numba import njit
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict

# ?(Single Source of Truth)
from common_types_v1 import GlobalVehicleState, SimulationFrameData, BlindZoneTopology

# 
from casadi_game_solver import CasadiGameSolver

# 
from piecewise_reference_line_v1 import PiecewiseReferenceLine


# ==========================================
# 1. ?
# ==========================================

@dataclass
class PlannerConfig:
    """Planner configuration."""
    N: int = 15
    dt: float = 0.2
    N_s: int = 5  # ?

    v_limit: float = 10.0  # ?(m/s)
    a_max: float = 3.0  # 
    a_min: float = -5.0  #  ()
    omega_max: float = 0.6
    delta_max: float = 0.5
    wheelbase: float = 2.8
    lateral_accel_max: float = 4.5
    route_curve_speed_cap: float = 6.0
    route_curve_preview_margin: float = 5.0

    # --- ?---
    w_exp: float = 1.0  # ?
    w_imp: float = 1.5  # ?(?
    w_eff: float = 10.0  # 
    w_smooth: float = 1.0  # 
    w_lat: float = 10.0  # 
    w_head: float = 5.0  # 
    w_stop: float = 50.0  # 
    w_route_lat: float = 2.0
    w_route_heading: float = 1.0
    w_route_progress: float = 1.0
    w_route_omega_ref: float = 0.2
    v_min_progress: float = 1.0
    fallback_implicit_gain: float = 1.5
    fallback_stop_gain: float = 1.0
    fallback_stop_belief_threshold: float = 0.65
    fallback_stop_abnormal_threshold: float = 0.25
    fallback_stop_dlos_start: float = 10.0
    fallback_stop_dlos_full: float = 5.0
    fallback_min_pass_speed: float = 0.8
    fallback_stop_gate_floor: float = 0.0

    # --- ?---
    lambda_v: float = 0.5  # 
    v_ema_alpha: float = 0.2  # EMA  (?
    rss_buffer: float = 2.0  # RSS  (m)
    epsilon: float = 1e-3  # ?


@dataclass
class ControlSequence:
    """Control sequence data."""
    a_seq: np.ndarray
    omega_seq: np.ndarray
    predicted_v_exp: np.ndarray
    predicted_v_fb: np.ndarray
    pred_x_exp: np.ndarray
    pred_y_exp: np.ndarray
    pred_x_fb: np.ndarray
    pred_y_fb: np.ndarray
    solve_time_ms: float
    trajectory_divergence: float = 0.0
    exp_final_speed: float = 0.0
    fb_final_speed: float = 0.0
    exp_min_speed: float = 0.0
    fb_min_speed: float = 0.0
    fb_is_more_conservative: bool = False
    speed_gap_max: float = 0.0
    divergence_step_index: int = 0
    divergence_time: float = 0.0
    a_fb_seq: Optional[np.ndarray] = None
    omega_fb_seq: Optional[np.ndarray] = None
    route_curve_speed_limit: float = float("inf")
    route_kappa_max: float = 0.0
    route_omega_speed_limit: float = float("inf")
    route_lateral_accel_speed_limit: float = float("inf")
    route_configured_speed_limit: float = float("inf")
    route_steering_kappa_limit: float = float("inf")
    route_steering_feasible: bool = True

    def update_diagnostics(self, planner_dt: float) -> "ControlSequence":
        """Refresh derived diagnostics without changing the optimized controls."""
        dt = float(planner_dt)
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError("planner_dt must be finite and non-negative.")

        v_exp = np.asarray(self.predicted_v_exp, dtype=float)
        v_fb = np.asarray(self.predicted_v_fb, dtype=float)
        speed_count = min(v_exp.size, v_fb.size)
        if speed_count > 0:
            v_exp_common = v_exp[:speed_count]
            v_fb_common = v_fb[:speed_count]
            self.exp_final_speed = float(v_exp_common[-1])
            self.fb_final_speed = float(v_fb_common[-1])
            self.exp_min_speed = float(np.min(v_exp_common))
            self.fb_min_speed = float(np.min(v_fb_common))
            self.fb_is_more_conservative = bool(
                self.fb_min_speed < self.exp_min_speed - 1e-3
                or self.fb_final_speed < self.exp_final_speed - 1e-3
            )
            self.speed_gap_max = float(np.max(v_exp_common - v_fb_common))
        else:
            self.exp_final_speed = 0.0
            self.fb_final_speed = 0.0
            self.exp_min_speed = 0.0
            self.fb_min_speed = 0.0
            self.fb_is_more_conservative = False
            self.speed_gap_max = 0.0

        x_exp = np.asarray(self.pred_x_exp, dtype=float)
        y_exp = np.asarray(self.pred_y_exp, dtype=float)
        x_fb = np.asarray(self.pred_x_fb, dtype=float)
        y_fb = np.asarray(self.pred_y_fb, dtype=float)
        position_count = min(x_exp.size, y_exp.size, x_fb.size, y_fb.size)
        if position_count > 0:
            distances = np.hypot(
                x_exp[:position_count] - x_fb[:position_count],
                y_exp[:position_count] - y_fb[:position_count],
            )
            step_index = int(np.argmax(distances))
            self.divergence_step_index = step_index
            self.trajectory_divergence = float(distances[step_index])
            self.divergence_time = float(step_index * dt)
        else:
            self.divergence_step_index = 0
            self.trajectory_divergence = 0.0
            self.divergence_time = 0.0

        return self


# ==========================================
# 2. ?
# ==========================================

class DynamicSpeedProfile:
    """Generate a smoothed dynamic speed reference."""

    def __init__(self, config: PlannerConfig):
        self.config = config
        self.last_v_des: Optional[float] = None

    def calculate_v_des(
        self,
        p_k: float,
        d_los: float,
        current_v: float,
        curve_speed_limit: float | None = None,
    ) -> float:
        # 1. ?(Probabilistic Decay)
        d_los_safe = max(d_los, self.config.epsilon)
        decay_factor = np.exp(-self.config.lambda_v * p_k / d_los_safe)
        v_target = self.config.v_limit * decay_factor

        # 2. RSS ?(Kinematic Safety Limit)
        # ?d_los  a_min : v^2 / (2 * |a|) <= d_los - buffer
        safe_dist = max(0.1, d_los - self.config.rss_buffer)
        v_rss_max = np.sqrt(2.0 * abs(self.config.a_min) * safe_dist)

        # ?
        v_target = min(v_target, v_rss_max)
        if curve_speed_limit is not None and np.isfinite(curve_speed_limit):
            v_target = min(v_target, float(curve_speed_limit))

        # 3. EMA  (Temporal Smoothing)
        # ?p_k ?"
        if self.last_v_des is None:
            self.last_v_des = current_v

        alpha = self.config.v_ema_alpha
        v_smoothed = alpha * v_target + (1.0 - alpha) * self.last_v_des
        if curve_speed_limit is not None and np.isfinite(curve_speed_limit):
            v_smoothed = min(v_smoothed, float(curve_speed_limit))
        self.last_v_des = v_smoothed

        return float(v_smoothed)


def compute_curve_speed_limit_from_kappa(
    kappa_values: np.ndarray,
    config: PlannerConfig,
) -> dict[str, float | bool]:
    """Return the route speed cap implied by curvature and vehicle limits."""
    kappa_array = np.asarray(kappa_values, dtype=float)
    finite_kappa = np.abs(kappa_array[np.isfinite(kappa_array)])
    kappa_max = float(np.max(finite_kappa)) if finite_kappa.size else 0.0
    epsilon = max(float(config.epsilon), 1.0e-6)
    base_limit = float(config.v_limit)
    configured_cap = float(config.route_curve_speed_cap)
    if np.isfinite(configured_cap) and configured_cap > 0.0:
        base_limit = min(base_limit, configured_cap)
    steering_kappa_limit = float(np.tan(float(config.delta_max)) / float(config.wheelbase))
    if kappa_max <= epsilon:
        return {
            "active": False,
            "speed_limit": float(config.v_limit),
            "kappa_max": 0.0,
            "omega_speed_limit": float("inf"),
            "lateral_accel_speed_limit": float("inf"),
            "configured_speed_limit": configured_cap,
            "steering_kappa_limit": steering_kappa_limit,
            "steering_feasible": True,
        }
    omega_limit = float(config.omega_max) / kappa_max
    lateral_accel_limit = float(np.sqrt(float(config.lateral_accel_max) / kappa_max))
    speed_limit = min(base_limit, omega_limit, lateral_accel_limit)
    return {
        "active": True,
        "speed_limit": float(max(0.0, speed_limit)),
        "kappa_max": kappa_max,
        "omega_speed_limit": float(omega_limit),
        "lateral_accel_speed_limit": float(lateral_accel_limit),
        "configured_speed_limit": configured_cap,
        "steering_kappa_limit": steering_kappa_limit,
        "steering_feasible": bool(kappa_max <= steering_kappa_limit + epsilon),
    }


# ---------------------------------------------------------
# [Numba JIT ]
# ?LLVM ?
# ---------------------------------------------------------
@njit(fastmath=True)
def fast_implicit_risk_eval(pred_x: np.ndarray, pred_y: np.ndarray,
                            occ_x: float, occ_y: float,
                            A_base: float, xi: float, p_k: float) -> float:
    """Control sequence data."""
    dist_sq = (pred_x - occ_x) ** 2 + (pred_y - occ_y) ** 2
    # ?C 
    risk_array = p_k * A_base * np.exp(-xi * np.sqrt(dist_sq))
    return float(np.sum(risk_array))


class RiskFieldEvaluator:
    """Lightweight implicit risk evaluator."""

    def __init__(self, config: PlannerConfig):
        self.config = config
        self.A_base_imp = 5.0
        self.xi_imp = 0.3

    def monitor_implicit_risk(self, trajectory_x: np.ndarray, trajectory_y: np.ndarray,
                              topology: BlindZoneTopology, p_hidden: float) -> float:
        """Monitor implicit risk with the lightweight evaluator."""
        if not topology.has_potential_conflict:
            return 0.0

        return fast_implicit_risk_eval(
            trajectory_x, trajectory_y,
            topology.p_occ_worst[0], topology.p_occ_worst[1],
            self.A_base_imp, self.xi_imp, p_hidden
        )


# ==========================================
# 3. ?(Dispatcher)
# ==========================================

class GameTheoreticPlanner:
    """
     CasADi ?
     -> ?-> ?
    """

    def __init__(self, ref_line: PiecewiseReferenceLine, config: Optional[PlannerConfig] = None):
        self.config = config or PlannerConfig()

        # ?
        self.ref_line = ref_line
        self.speed_profile = DynamicSpeedProfile(self.config)
        self.risk_evaluator = RiskFieldEvaluator(self.config)

        # ?CasADi 
        self.solver = CasadiGameSolver(self.config)

    def _prefetch_reference_line(
        self,
        ego: GlobalVehicleState,
        *,
        extra_s: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """
        []:  CasadiGameSolver
        """
        N = self.config.N
        dt = self.config.dt

        progress_speed = max(float(ego.v), float(self.config.v_min_progress))
        s_current = float(getattr(ego, "p_e", 0.0))
        if not np.isfinite(s_current):
            nearest = self.ref_line.get_nearest_reference(float(ego.x), float(ego.y))
            s_current = float(nearest["s_dist"])
        s_steps = np.arange(1, N + 1, dtype=float) * progress_speed * dt
        s_samples = np.clip(
            s_current + s_steps + max(0.0, float(extra_s)),
            0.0,
            float(getattr(self.ref_line, "total_length", s_current + s_steps[-1])),
        )
        raw_ref_info = self.ref_line.sample_at_s(s_samples)

        ref_info = {
            'ref_x': raw_ref_info['x_ref'],
            'ref_y': raw_ref_info['y_ref'],
            'ref_theta': raw_ref_info['theta_ref'],
            'ref_kappa': raw_ref_info['kappa_ref'],
            'ref_s': raw_ref_info['s_dist'],
        }

        return ref_info

    def route_curve_speed_limit(self, ego: GlobalVehicleState) -> dict[str, float | bool]:
        """Compute the previewed route speed cap for one ego state."""
        ref_info = self._prefetch_reference_line(
            ego,
            extra_s=float(self.config.route_curve_preview_margin),
        )
        return compute_curve_speed_limit_from_kappa(ref_info["ref_kappa"], self.config)

    def plan(self, frame_data: SimulationFrameData, topology: BlindZoneTopology) -> ControlSequence:
        """Plan one frame with the dual-track solver."""

        ref_info = self._prefetch_reference_line(frame_data.ego_state)
        speed_limit_ref_info = self._prefetch_reference_line(
            frame_data.ego_state,
            extra_s=float(self.config.route_curve_preview_margin),
        )
        curve_limit = compute_curve_speed_limit_from_kappa(
            speed_limit_ref_info["ref_kappa"],
            self.config,
        )

        # 1.  ( RSS ?EMA)
        v_des = self.speed_profile.calculate_v_des(
            p_k=frame_data.p_hidden,
            d_los=topology.d_los,
            current_v=frame_data.ego_state.v,
            curve_speed_limit=float(curve_limit["speed_limit"]),
        )

        # 3. ?CasADi ?()
        # solver ?numpy 
        u_opt = self.solver.solve(frame_data, topology, v_des, ref_info)
        u_opt.route_curve_speed_limit = float(curve_limit["speed_limit"])
        u_opt.route_kappa_max = float(curve_limit["kappa_max"])
        u_opt.route_omega_speed_limit = float(curve_limit["omega_speed_limit"])
        u_opt.route_lateral_accel_speed_limit = float(
            curve_limit["lateral_accel_speed_limit"]
        )
        u_opt.route_configured_speed_limit = float(curve_limit["configured_speed_limit"])
        u_opt.route_steering_kappa_limit = float(curve_limit["steering_kappa_limit"])
        u_opt.route_steering_feasible = bool(curve_limit["steering_feasible"])

        # 4.  (Trajectory Divergence Monitoring)
        # 
        u_opt.update_diagnostics(self.config.dt)

        #  Numba 
        # exp_risk = self.risk_evaluator.monitor_implicit_risk(
        #     u_opt.pred_x_exp, u_opt.pred_y_exp, topology, frame_data.p_hidden
        # )

        return u_opt
