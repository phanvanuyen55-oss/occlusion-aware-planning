import numpy as np
from typing import Optional, List, Callable

# 引入全局统一的数据结构 (Single Source of Truth)
from common_types_v1 import GlobalVehicleState, BlindZoneTopology, SimulationFrameData
from collision_checker import CollisionChecker

# ======================================================================
# [Upgrade V8]: 升级底层核心算法依赖导入
# ======================================================================
from game_theoretic_planner_v8 import GameTheoreticPlanner
from inference_engine_v1 import InferenceEngine
from 风险场代码.结构化代码.implicit_field_v1 import PhantomFieldModel
from explicit_field_v1 import CurvedRiskField
# [Upgrade V8]: 接入基于 OSQP 的极速安全过滤器
from safety_shield_v4_osqp import HOCBFSafetyFilter

try:
    from visualizer_v3 import SimulationVisualizer
except ImportError:
    SimulationVisualizer = type('SimulationVisualizer', (object,), {})


class SimulationRunner:
    """
    自动驾驶双速率闭环仿真核心调度引擎 (Core Simulation Engine) - V3 极速增强版

    核心功能：
    1. 视场裁剪 (FOV Culling)：消除自车后方残余风险场，解决 Ghost Pushing 问题。
    2. 高性能集成：深度整合 CasADi 规划引擎与 OSQP 安全盾。
    3. 双速率解耦：慢速博弈层 (Decision) 与 快速控制层 (Safety) 异频运行。
    """

    def __init__(self,
                 planner: GameTheoreticPlanner,
                 inference_engine: InferenceEngine,
                 phantom_engine: PhantomFieldModel,
                 explicit_engine: CurvedRiskField,
                 safety_filter: HOCBFSafetyFilter,
                 visualizer: Optional[SimulationVisualizer] = None):

        self.planner = planner
        self.inference_engine = inference_engine
        self.phantom_engine = phantom_engine
        self.explicit_engine = explicit_engine
        self.safety_filter = safety_filter
        self.visualizer = visualizer

    def run_simulation(self, total_time: float, dt_fast: float, ego: GlobalVehicleState,
                       truck: GlobalVehicleState, e_bike: GlobalVehicleState,
                       X: np.ndarray, Y: np.ndarray, U_static: np.ndarray,
                       road_width: float, scenario_script: Optional[Callable] = None) -> None:

        total_steps = int(total_time / dt_fast)
        # 根据规划器配置动态计算慢速层触发步数
        slow_steps = max(1, int(self.planner.config.dt / dt_fast))

        # 零阶保持器 (ZOH) 状态初始化
        zoh_a_nom = 0.0
        zoh_omega = 0.0
        zoh_p_hidden = 0.05
        zoh_i_wall = False
        zoh_solve_time = 0.0
        was_hidden = True

        topology = BlindZoneTopology(
            p_occ_worst=(0.0, 5.0), has_potential_conflict=True, d_los=15.0
        )

        for step in range(total_steps):
            t = step * dt_fast

            # [场景脚本注入]
            if scenario_script is not None:
                scenario_script(t, ego, truck, e_bike)

            # =========================================================
            # 🐌 SLOW LAYER: 慢速认知与博弈层 (Decision Level)
            # =========================================================
            if step % slow_steps == 0:
                # 1. 生成隐性概率场矩阵
                phantom_res = self.phantom_engine.generate_phantom_field(
                    X, Y, ego.to_dict(), truck.to_dict(), road_width=road_width, P_k=zoh_p_hidden
                )
                U_occ = phantom_res['U_occ']
                S_stage = phantom_res['S_stage']

                # ======================================================================
                # [新增 FOV Culling]: 1. 网格级视场裁剪 (消除自车后方的残留势场，防止幽灵推力)
                # ======================================================================
                dx_grid = X - ego.x
                dy_grid = Y - ego.y
                dot_product = dx_grid * np.cos(ego.phi) + dy_grid * np.sin(ego.phi)

                # 点乘结果 >= -半个车长 的区域被视为“前方及有效侧方”
                front_mask = dot_product >= -(ego.length / 2.0)
                U_occ = np.where(front_mask, U_occ, 0.0)
                S_stage = np.where(front_mask, S_stage, 0.0)

                # 2. LOS 阴影拓扑判断
                is_hidden = self.phantom_engine.calculate_shadow_topology(
                    np.array([e_bike.x]), np.array([e_bike.y]), ego.to_dict(), truck.to_dict()
                )[0]

                if is_hidden:
                    dynamic_worst_x = truck.x - (truck.width / 2.0) - 0.5
                    dynamic_worst_y = truck.y + (truck.length / 2.0)

                    # ======================================================================
                    # [新增 FOV Culling]: 2. 逻辑级冲突解除 (判断最差冲突点是否已被甩在身后)
                    # ======================================================================
                    dx_worst = dynamic_worst_x - ego.x
                    dy_worst = dynamic_worst_y - ego.y
                    dot_worst = dx_worst * np.cos(ego.phi) + dy_worst * np.sin(ego.phi)

                    if dot_worst < -(ego.length / 2.0):
                        # 冲突点在车尾后方，强制解除威胁，让规划器恢复巡航
                        topology.has_potential_conflict = False
                        topology.p_occ_worst = (0.0, 0.0)
                    else:
                        # 冲突点仍在前方或侧方，维持威胁拓扑
                        topology.p_occ_worst = (dynamic_worst_x, dynamic_worst_y)
                        topology.has_potential_conflict = True

                    # 3. 执行贝叶斯推断
                    inf_res = self.inference_engine.step(ego, truck, topology)
                    self.inference_engine.belief_updater.p_k = max(0.01, inf_res.p_hidden)

                    zoh_p_hidden = self.inference_engine.belief_updater.p_k
                    zoh_i_wall = inf_res.is_wall_triggered
                    active_target = truck
                    U_explicit_ebike = np.zeros_like(X)
                else:
                    if was_hidden:
                        zoh_i_wall = False
                        self.inference_engine.belief_updater.p_k = self.inference_engine.config.p_initial
                    zoh_p_hidden = self.inference_engine.belief_updater.p_k
                    topology.has_potential_conflict = False
                    active_target = e_bike
                    # 计算显性电瓶车风险场
                    U_explicit_ebike = self.explicit_engine.calculate_risk_field(X, Y, e_bike.to_dict())

                was_hidden = is_hidden

                # 4. 委派 CasADi 求解器执行博弈规划
                frame_data = SimulationFrameData(
                    ego_state=ego, target_vehicle_state=active_target, p_hidden=zoh_p_hidden
                )

                u_opt = self.planner.plan(frame_data, topology)
                zoh_a_nom = u_opt.a_seq[0]
                zoh_omega = u_opt.omega_seq[0]
                zoh_solve_time = u_opt.solve_time_ms

                # [V8 Monitor]: 轨迹散度监控
                zoh_divergence = getattr(u_opt, 'trajectory_divergence', 0.0)
                if zoh_divergence > 1.5:
                    print(f"[V8 Monitor] t={t:.2f}s | 轨迹严重散度: {zoh_divergence:.2f}m")

                # 5. 可视化渲染
                if self.visualizer is not None:
                    U_explicit_truck = self.explicit_engine.calculate_risk_field(X, Y, truck.to_dict())
                    U_explicit_combined = np.maximum(U_explicit_truck, U_explicit_ebike)
                    U_sum = 0.3 * U_static + 0.1 * U_explicit_combined + 3.0 * U_occ
                    U_combined = 1.0 - np.exp(-0.6 * U_sum)

                    self.visualizer.render_frame(
                        X, Y, U_combined, S_stage,
                        ego, truck, e_bike,
                        u_opt.pred_x_exp, u_opt.pred_y_exp,
                        u_opt.pred_x_fb, u_opt.pred_y_fb,
                        is_hidden, zoh_i_wall, topology.p_occ_worst,
                        zoh_p_hidden, zoh_solve_time
                    )

            # =========================================================
            # ⚡ FAST LAYER: 快速安全与物理层 (Control Level - 100Hz)
            # =========================================================
            d_list = []
            cos_phi, sin_phi = np.cos(ego.phi), np.sin(ego.phi)
            ego_half_w, ego_half_l = ego.width / 2.0, ego.length / 2.0

            # 1. 扫描虚拟墙冲突
            if zoh_i_wall:
                dx_wall, dy_wall = topology.p_occ_worst[0] - ego.x, topology.p_occ_worst[1] - ego.y
                proj_dist_wall = dx_wall * cos_phi + dy_wall * sin_phi
                lat_dist_wall = abs(cos_phi * dy_wall - sin_phi * dx_wall)
                if proj_dist_wall > 0 and lat_dist_wall < (ego_half_w + 0.5):
                    d_list.append(max(0.1, proj_dist_wall - ego_half_l))

            # 2. 扫描物理障碍物冲突
            for target in [truck, e_bike]:
                dx, dy = target.x - ego.x, target.y - ego.y
                proj_dist = dx * cos_phi + dy * sin_phi
                lat_dist = abs(cos_phi * dy - sin_phi * dx)
                if proj_dist > 0 and lat_dist < (ego_half_w + target.width / 2.0 + 0.5):
                    edge_dist = proj_dist - ego_half_l - (target.length / 2.0)
                    d_list.append(max(0.1, edge_dist))

            d_min = min(d_list) if d_list else 100.0
            is_cbf_active = len(d_list) > 0

            # 3. OSQP 安全过滤与运动学积分
            a_safe = self.safety_filter.filter(
                u_nom=zoh_a_nom, x_e=ego, d_min=d_min, is_active=is_cbf_active
            )

            # 更新实体物理状态
            ego.x += ego.v * np.cos(ego.phi) * dt_fast
            ego.y += ego.v * np.sin(ego.phi) * dt_fast
            ego.p_e += ego.v * dt_fast + 0.5 * a_safe * (dt_fast ** 2)
            ego.v = max(0.0, ego.v + a_safe * dt_fast)
            ego.a = a_safe
            ego.phi += zoh_omega * dt_fast
            ego.omega = zoh_omega

            truck.x += truck.v * np.cos(truck.phi) * dt_fast
            truck.y += truck.v * np.sin(truck.phi) * dt_fast
            truck.v = max(0.0, truck.v + truck.a * dt_fast)

            e_bike.x += e_bike.v * np.cos(e_bike.phi) * dt_fast
            e_bike.y += e_bike.v * np.sin(e_bike.phi) * dt_fast
            e_bike.v = max(0.0, e_bike.v + e_bike.a * dt_fast)

            # 数据遥测记录
            if self.visualizer is not None:
                self.visualizer.log_data(
                    t=t, ego=ego, truck=truck, e_bike=e_bike,
                    p_hidden=zoh_p_hidden, a_nom=zoh_a_nom, a_safe=a_safe,
                    solve_time_ms=zoh_solve_time
                )

            # 碰撞检测 (Early Stop)
            if CollisionChecker.check_collision(ego, truck) or CollisionChecker.check_collision(ego, e_bike):
                print(f"\n🚨 [FATAL] t = {t:.2f}s 发生碰撞，仿真终止。")
                break