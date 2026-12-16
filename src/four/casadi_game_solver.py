import casadi as ca
import numpy as np
import time
from typing import Optional


#  ControlSequence?
# from common_types_v1 import GlobalVehicleState, SimulationFrameData, BlindZoneTopology

class CasadiGameSolver:
    """
     CasADi + Ipopt ?
     Numpy ?10ms ?
    """

    def __init__(self, config):
        self.config = config
        self.last_U_opt = None

        # ==========================================
        # ? ?
        # ==========================================
        self._build_casadi_graph()

    def _build_casadi_graph(self):
        """Build the CasADi NLP graph."""
        N = self.config.N
        dt = self.config.dt
        N_s = self.config.N_s

        # ------------------------------------------
        # 1.  U (Symbolic Variables)
        # ------------------------------------------
        self.U = ca.SX.sym('U', 4 * N)
        a_exp = self.U[0: N]
        omega_exp = self.U[N: 2 * N]
        a_fb = self.U[2 * N: 3 * N]
        omega_fb = self.U[3 * N: 4 * N]

        # ------------------------------------------
        # 2.  P (Parameters)
        # ------------------------------------------
        self.p_init = ca.SX.sym('p_init', 4)
        self.p_v_des = ca.SX.sym('p_v_des', 1)
        self.p_ref = ca.SX.sym('p_ref', 4 * N)
        self.p_obs = ca.SX.sym('p_obs', 2)
        self.p_implicit = ca.SX.sym('p_implicit', 6)

        self.P = ca.vertcat(self.p_init, self.p_v_des, self.p_ref, self.p_obs, self.p_implicit)

        # ------------------------------------------
        # 3.  (Kinematic Graph & Cost)
        # ------------------------------------------
        def integrate_and_cost(a_seq, omega_seq, is_fallback=False):
            cost = 0.0
            x_curr = self.p_init[0]
            y_curr = self.p_init[1]
            v_curr = self.p_init[2]
            phi_curr = self.p_init[3]

            ref_x = self.p_ref[0: N]
            ref_y = self.p_ref[N: 2 * N]
            ref_theta = self.p_ref[2 * N: 3 * N]
            ref_kappa = self.p_ref[3 * N: 4 * N]

            for k in range(N):
                # 1) ?
                v_curr = v_curr + a_seq[k] * dt
                v_curr = ca.fmin(ca.fmax(v_curr, 0.0), self.config.v_limit)
                phi_curr = phi_curr + omega_seq[k] * dt
                x_curr = x_curr + v_curr * ca.cos(phi_curr) * dt
                y_curr = y_curr + v_curr * ca.sin(phi_curr) * dt

                # 2) 
                cost += self.config.w_smooth * (a_seq[k] ** 2 + omega_seq[k] ** 2)
                dx = x_curr - ref_x[k]
                dy = y_curr - ref_y[k]
                lat_err = ca.cos(ref_theta[k]) * dy - ca.sin(ref_theta[k]) * dx
                head_err = ca.atan2(ca.sin(phi_curr - ref_theta[k]), ca.cos(phi_curr - ref_theta[k]))
                cost += self.config.w_lat * (lat_err ** 2) + self.config.w_head * (head_err ** 2)
                cost += self.config.w_route_lat * (lat_err ** 2) + self.config.w_route_heading * (head_err ** 2)
                omega_ref = v_curr * ref_kappa[k]
                cost += self.config.w_route_omega_ref * ((omega_seq[k] - omega_ref) ** 2)

                # 3)  (?
                dist_obs_sq = (x_curr - self.p_obs[0]) ** 2 + (y_curr - self.p_obs[1]) ** 2 + 1e-3
                cost += self.config.w_exp * 10.0 * ca.exp(-0.5 * ca.sqrt(dist_obs_sq))

                # 4) ?(?
                dist_occ_sq = (x_curr - self.p_implicit[0]) ** 2 + (y_curr - self.p_implicit[1]) ** 2 + 1e-3
                p_hidden = ca.fmin(ca.fmax(self.p_implicit[2], 0.0), 1.0)
                has_conflict = ca.fmin(ca.fmax(self.p_implicit[3], 0.0), 1.0)
                d_los = ca.fmax(self.p_implicit[4], 0.0)
                abnormal_evidence = ca.fmin(ca.fmax(self.p_implicit[5], 0.0), 1.0)
                cost_imp = self.config.w_imp * p_hidden * 5.0 * ca.exp(-0.3 * ca.sqrt(dist_occ_sq))

                belief_gate = ca.fmin(
                    ca.fmax(
                        (p_hidden - self.config.fallback_stop_belief_threshold)
                        / ca.fmax(
                            1.0 - self.config.fallback_stop_belief_threshold,
                            1e-3,
                        ),
                        0.0,
                    ),
                    1.0,
                )
                abnormal_gate = ca.fmin(
                    ca.fmax(
                        (abnormal_evidence - self.config.fallback_stop_abnormal_threshold)
                        / ca.fmax(
                            1.0 - self.config.fallback_stop_abnormal_threshold,
                            1e-3,
                        ),
                        0.0,
                    ),
                    1.0,
                )
                dlos_gate = ca.fmin(
                    ca.fmax(
                        (self.config.fallback_stop_dlos_start - d_los)
                        / ca.fmax(
                            self.config.fallback_stop_dlos_start
                            - self.config.fallback_stop_dlos_full,
                            1e-3,
                        ),
                        0.0,
                    ),
                    1.0,
                )
                stop_gate = has_conflict * ca.fmin(
                    ca.fmax(
                        belief_gate * dlos_gate + abnormal_gate * dlos_gate,
                        self.config.fallback_stop_gate_floor,
                    ),
                    1.0,
                )

                if is_fallback:
                    # ?
                    cost += cost_imp * self.config.fallback_implicit_gain

                    if k >= self.config.N_s:
                        # ?
                        ramp = float(k - self.config.N_s + 1) / float(
                            max(1, N - self.config.N_s)
                        )
                        gated_stop = stop_gate * ramp
                        cost_stop = (
                            self.config.w_stop
                            * self.config.fallback_stop_gain
                            * (v_curr ** 2)
                        )
                        cost_pass = self.config.w_eff * (
                            (v_curr - self.config.fallback_min_pass_speed) ** 2
                        )
                        cost += gated_stop * cost_stop + (1.0 - gated_stop) * cost_pass
                    else:
                        cost += self.config.w_eff * ((v_curr - self.p_v_des) ** 2)
                else:
                    # ?
                    cost += cost_imp  # ?
                    cost += self.config.w_eff * 2.0 * ((v_curr - self.p_v_des) ** 2)  # 

            terminal_dx = x_curr - ref_x[N - 1]
            terminal_dy = y_curr - ref_y[N - 1]
            terminal_longitudinal_error = (
                ca.cos(ref_theta[N - 1]) * terminal_dx
                + ca.sin(ref_theta[N - 1]) * terminal_dy
            )
            route_progress_error = ca.fmax(0.0, -terminal_longitudinal_error)
            cost += self.config.w_route_progress * (route_progress_error ** 2)

            return cost

        J_total = integrate_and_cost(a_exp, omega_exp, is_fallback=False) + \
                  integrate_and_cost(a_fb, omega_fb, is_fallback=True)

        # ------------------------------------------
        # 4. ?
        # ------------------------------------------
        g = []
        for k in range(N_s):
            g.append(a_exp[k] - a_fb[k])
            g.append(omega_exp[k] - omega_fb[k])

        self.g = ca.vertcat(*g)

        # ------------------------------------------
        # 5. ?NLP ?
        # ------------------------------------------
        nlp_prob = {'f': J_total, 'x': self.U, 'p': self.P, 'g': self.g}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 30,
            'ipopt.acceptable_tol': 1e-2,
            'print_time': 0,
            'ipopt.sb': 'yes'
        }
        self.solver = ca.nlpsol('solver', 'ipopt', nlp_prob, opts)

    def _extract_trajectory(self, init_state, a_seq: np.ndarray, omega_seq: np.ndarray):
        """Extract the predicted trajectory with numpy integration."""
        dt = self.config.dt

        v_seq = init_state.v + np.cumsum(a_seq * dt)
        v_seq = np.clip(v_seq, 0.0, self.config.v_limit)
        phi_seq = init_state.phi + np.cumsum(omega_seq * dt)

        dx = v_seq * np.cos(phi_seq) * dt
        dy = v_seq * np.sin(phi_seq) * dt

        pred_x = init_state.x + np.cumsum(dx)
        pred_y = init_state.y + np.cumsum(dy)

        return pred_x, pred_y, v_seq

    def _make_emergency_brake_sequence(
        self,
        init_state,
        solve_time_ms: float = 0.0,
        ref_info: dict | None = None,
    ):
        """Build a full-horizon emergency-brake sequence after solver failure."""
        from game_theoretic_planner_v8 import ControlSequence

        N = self.config.N
        a_emergency = np.full(N, self.config.a_min, dtype=float)
        ref_kappa = np.zeros(N, dtype=float)
        if ref_info is not None:
            ref_kappa = np.asarray(ref_info.get('ref_kappa', ref_kappa), dtype=float)
            if ref_kappa.shape != (N,):
                ref_kappa = np.resize(ref_kappa, N)
        v_seq = init_state.v + np.cumsum(a_emergency * self.config.dt)
        v_seq = np.clip(v_seq, 0.0, self.config.v_limit)
        omega_emergency = np.clip(
            v_seq * ref_kappa,
            -self.config.omega_max,
            self.config.omega_max,
        )
        pred_x, pred_y, pred_v = self._extract_trajectory(
            init_state,
            a_emergency,
            omega_emergency,
        )

        sequence = ControlSequence(
            a_seq=a_emergency.copy(),
            omega_seq=omega_emergency.copy(),
            predicted_v_exp=pred_v.copy(),
            predicted_v_fb=pred_v.copy(),
            pred_x_exp=pred_x.copy(),
            pred_y_exp=pred_y.copy(),
            pred_x_fb=pred_x.copy(),
            pred_y_fb=pred_y.copy(),
            solve_time_ms=float(solve_time_ms),
            a_fb_seq=a_emergency.copy(),
            omega_fb_seq=omega_emergency.copy(),
        )
        return sequence.update_diagnostics(self.config.dt)

    def solve(self, frame_data, topology, v_des, ref_info):
        """Solve one dual-track planning problem."""
        from game_theoretic_planner_v8 import ControlSequence

        N = self.config.N

        required_keys = ['ref_x', 'ref_y', 'ref_theta']
        for key in required_keys:
            if key not in ref_info:
                raise KeyError(f"Solver missing required reference key: {key}")
        ref_kappa = np.asarray(ref_info.get('ref_kappa', np.zeros(N)), dtype=float)
        if ref_kappa.shape != (N,):
            ref_kappa = np.resize(ref_kappa, N)

        ego = frame_data.ego_state
        target = frame_data.target_vehicle_state
        obs_x = target.x if target else 0.0
        obs_y = target.y if target else 0.0
        has_con = 1.0 if topology.has_potential_conflict else 0.0
        d_los = float(getattr(topology, "d_los", 50.0))
        if not np.isfinite(d_los):
            d_los = 50.0
        abnormal_evidence = float(
            getattr(
                frame_data,
                "hidden_abnormal_evidence",
                getattr(frame_data, "combined_evidence", 0.0),
            )
        )
        if not np.isfinite(abnormal_evidence):
            abnormal_evidence = 0.0
        abnormal_evidence = float(np.clip(abnormal_evidence, 0.0, 1.0))

        P_val = np.concatenate([
            [ego.x, ego.y, ego.v, ego.phi],
            [v_des],
            ref_info['ref_x'],
            ref_info['ref_y'],
            ref_info['ref_theta'],
            ref_kappa,
            [obs_x, obs_y],
            [
                topology.p_occ_worst[0],
                topology.p_occ_worst[1],
                frame_data.p_hidden,
                has_con,
                d_los,
                abnormal_evidence,
            ]
        ])

        if self.last_U_opt is None:
            U0 = np.zeros(4 * N)
        else:
            U0 = np.zeros(4 * N)
            for i in range(4):
                U0[i * N: (i + 1) * N - 1] = self.last_U_opt[i * N + 1: (i + 1) * N]
                U0[(i + 1) * N - 1] = self.last_U_opt[(i + 1) * N - 1]
        route_omega_guess = np.clip(
            max(float(ego.v), float(v_des), 0.0) * ref_kappa,
            -self.config.omega_max,
            self.config.omega_max,
        )
        U0[N:2 * N] = route_omega_guess
        U0[3 * N:4 * N] = route_omega_guess

        lbx_single = np.array([self.config.a_min] * N + [-self.config.omega_max] * N)
        ubx_single = np.array([self.config.a_max] * N + [self.config.omega_max] * N)
        lbx = np.tile(lbx_single, 2)
        ubx = np.tile(ubx_single, 2)

        lbg = np.zeros(2 * self.config.N_s)
        ubg = np.zeros(2 * self.config.N_s)

        t_start = time.perf_counter()
        try:
            res = self.solver(x0=U0, p=P_val, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        except Exception:
            t_end = time.perf_counter()
            self.last_U_opt = None
            return self._make_emergency_brake_sequence(
                ego,
                solve_time_ms=(t_end - t_start) * 1000.0,
                ref_info=ref_info,
            )
        t_end = time.perf_counter()

        solve_time_ms = (t_end - t_start) * 1000.0

        try:
            success = bool(self.solver.stats().get("success", False))
            solution = None if res is None else res.get('x')
            if solution is None:
                success = False
                U_opt = np.array([], dtype=float)
            else:
                U_opt = np.asarray(solution.full(), dtype=float).flatten()
        except (AttributeError, KeyError, TypeError, ValueError):
            success = False
            U_opt = np.array([], dtype=float)

        if (
            not success
            or U_opt.shape != (4 * N,)
            or not np.all(np.isfinite(U_opt))
        ):
            self.last_U_opt = None
            return self._make_emergency_brake_sequence(
                ego,
                solve_time_ms,
                ref_info=ref_info,
            )

        self.last_U_opt = U_opt

        a_exp = U_opt[0:N]
        omega_exp = U_opt[N:2 * N]
        a_fb = U_opt[2 * N:3 * N]
        omega_fb = U_opt[3 * N:4 * N]

        x_exp, y_exp, v_exp = self._extract_trajectory(ego, a_exp, omega_exp)
        x_fb, y_fb, v_fb = self._extract_trajectory(ego, a_fb, omega_fb)

        sequence = ControlSequence(
            a_seq=a_exp, omega_seq=omega_exp,
            predicted_v_exp=v_exp, predicted_v_fb=v_fb,
            pred_x_exp=x_exp, pred_y_exp=y_exp,
            pred_x_fb=x_fb, pred_y_fb=y_fb,
            solve_time_ms=solve_time_ms,
            a_fb_seq=a_fb,
            omega_fb_seq=omega_fb,
        )
        return sequence.update_diagnostics(self.config.dt)
