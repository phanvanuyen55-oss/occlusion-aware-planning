import numpy as np
import math


class EBikeTracker:
    """
    EBikeTrackerV3: 拟人化博弈与平滑避让追踪器
    优化项：斥力梯度平滑、速度-斥力耦合抑制、航向角低通滤波。
    """

    def __init__(self,
                 ref_trajectory: np.ndarray,
                 dt: float = 0.01,
                 lookahead_base: float = 10, # (基础前视距离) (越小越平滑)
                 lookahead_gain: float = 0.2,#(前视距离速度增益)
                 kp_v: float = 1.5,#纵向速度参数
                 k_repel: float = 1.0,  # 斥力增益
                 influence_radius: float = 10.0,#(感应半径)
                 v_inhibition_gain: float = 0.5,  # 速度抑制增益 (eta)
                 lpf_alpha: float = 0.3):  # 低通滤波系数 (越小越平滑)

        self.ref_traj = ref_trajectory
        self.dt = dt
        self.traj_len = len(ref_trajectory)

        # 控制参数
        self.Ld0, self.kv = lookahead_base, lookahead_gain
        self.kp_v = kp_v

        # 拟人化博弈参数
        self.k_repel = k_repel
        self.influence_radius = influence_radius
        self.v_inhibition_gain = v_inhibition_gain
        self.lpf_alpha = lpf_alpha

        # 运动学极限
        self.MAX_ACC, self.MIN_ACC = 3.0, -5.0
        self.MAX_YAW_RATE = 0.2  # 调低最大转向率，更符合两轮车稳定性

        # 内部状态：用于滤波器和最近点记忆
        self.last_closest_idx = 0
        self.last_target_phi = None

    def _normalize_angle(self, angle: float) -> float:
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def _compute_smooth_repulsive_vector(self, eb_pos: np.ndarray, ego_pos: np.ndarray) -> np.ndarray:
        """
        优化 1: 引入双曲正切函数的平滑斥力梯度
        防止进入半径瞬间的加速度抖动。
        """
        diff = eb_pos - ego_pos
        dist = np.linalg.norm(diff)

        if dist > self.influence_radius or dist < 0.2:
            return np.array([0.0, 0.0])

        # 计算归一化距离因子 (0 到 1)
        # 使用 tanh 使得在边缘处的力从 0 平滑增长
        norm_dist = dist / self.influence_radius
        strength_factor = np.tanh(self.k_repel * (1.0 - norm_dist) ** 2)

        # 方向矢量
        unit_direction = diff / dist
        return unit_direction * strength_factor * self.k_repel

    def compute_control_command(self,
                                state: dict,
                                ego_state: dict = None,
                                external_v_target: float = None) -> dict:
        """
        计算优化后的控制指令
        """
        eb_pos = np.array([state['x'], state['y']])
        curr_v, curr_phi = state['v'], state['phi']

        # 1. 基础引力矢量 (循迹意图)
        closest_idx, target_idx = self._search_target_index(state['x'], state['y'], curr_v)
        v_track_dir = self.ref_traj[target_idx, 0:2] - eb_pos
        v_track = v_track_dir / np.linalg.norm(v_track_dir) if np.linalg.norm(v_track_dir) > 0.1 else np.array(
            [0.0, 0.0])

        # 2. 斥力矢量与速度抑制计算
        v_repel = np.array([0.0, 0.0])
        v_modifier = 1  # 默认速度不抑制

        if ego_state is not None:
            v_repel = self._compute_smooth_repulsive_vector(eb_pos, np.array([ego_state['x'], ego_state['y']]))
            repel_norm = np.linalg.norm(v_repel)

            # 优化 2: 速度-斥力耦合抑制模型
            # 斥力越大，指数级降低参考速度
            v_modifier = np.exp(-self.v_inhibition_gain * repel_norm)

        # 3. 矢量合成与滤波
        v_final = v_track + v_repel
        raw_target_phi = math.atan2(v_final[1], v_final[0])

        # 优化 3: 航向角低通滤波器 (一阶滞后)
        if self.last_target_phi is None:
            self.last_target_phi = raw_target_phi

        # 处理角度环绕问题后再滤波
        angle_diff = self._normalize_angle(raw_target_phi - self.last_target_phi)
        filtered_target_phi = self.last_target_phi + self.lpf_alpha * angle_diff
        self.last_target_phi = filtered_target_phi

        # 4. 横纵向指令下发
        alpha = self._normalize_angle(filtered_target_phi - curr_phi)
        delta_phi = np.clip(alpha, -self.MAX_YAW_RATE * self.dt, self.MAX_YAW_RATE * self.dt)
        phi_cmd = self._normalize_angle(curr_phi + delta_phi)

        # 速度计算：应用抑制系数
        base_v_ref = external_v_target if external_v_target is not None else self.ref_traj[closest_idx, 2]
        final_v_ref = base_v_ref * v_modifier

        a_cmd = np.clip(self.kp_v * (final_v_ref - curr_v), self.MIN_ACC, self.MAX_ACC)

        return {
            'a': float(a_cmd),
            'phi_cmd': float(phi_cmd),
            'v_target': float(final_v_ref),  # 供调试
            'repel_strength': float(np.linalg.norm(v_repel))
        }

    def _search_target_index(self, x, y, v):
        # 局部搜索逻辑保持不变
        search_window = 60
        end_idx = min(self.last_closest_idx + search_window, self.traj_len)
        dist_sq = np.sum((self.ref_traj[self.last_closest_idx:end_idx, 0:2] - [x, y]) ** 2, axis=1)
        self.last_closest_idx += np.argmin(dist_sq)
        Ld = self.Ld0 + self.kv * v
        for i in range(self.last_closest_idx, self.traj_len):
            if np.hypot(self.ref_traj[i, 0] - x, self.ref_traj[i, 1] - y) >= Ld:
                return self.last_closest_idx, i
        return self.last_closest_idx, self.traj_len - 1