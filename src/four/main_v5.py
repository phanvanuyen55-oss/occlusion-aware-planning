"""
自动驾驶博弈与控制闭环仿真系统 - V8 极速增强版
重构点：全量接入 CasADi 博弈求解引擎与 OSQP 安全底盘
"""

import numpy as np

# 基础组件与算法库
from common_types_v1 import GlobalVehicleState
from explicit_field_v1 import CurvedRiskField
from 风险场代码.结构化代码.implicit_field_v3 import PhantomFieldModel
from inference_engine_v1 import InferenceEngine, InferenceConfig
from 风险场代码.结构化代码.calculate_static_road_potential_v3 import calculate_static_road_potential
from piecewise_reference_line_v1 import PiecewiseReferenceLine
from simulation_engine_v3 import SimulationRunner
from visualizer_v3 import SimulationVisualizer

from trajectory_loader import TrajectoryLoader
from ebike_tracker_v1 import EBikeTracker

# ======================================================================
# [Upgrade V8]: 全面指向新的高性能架构文件
# ======================================================================
from game_theoretic_planner_v8 import PlannerConfig, GameTheoreticPlanner
from safety_shield_v4_osqp import CBFConfig, HOCBFSafetyFilter

# === 全局常量与配置 ===
CSV_PATH = "Veh_smoothed_tracks.csv"
EB_TRACK_ID = 172
EB_TARGET_X0 = 10.0
EB_TARGET_Y0 = -9.0
EB_ROTATION = np.pi


def interaction_aware_script(t: float,
                             ego: GlobalVehicleState,
                             truck: GlobalVehicleState,
                             e_bike: GlobalVehicleState,
                             tracker: EBikeTracker):
    """
    交互式博弈剧本：卡车动态遮挡，电动车执行矢量合成避让
    """
    if 0.1 <= t < 2.5:
        truck.a = -3.0
    else:
        truck.a = 1.5

    state_dict = {'x': e_bike.x, 'y': e_bike.y, 'v': e_bike.v, 'phi': e_bike.phi}
    ego_state_dict = {'x': ego.x, 'y': ego.y}

    control_cmd = tracker.compute_control_command(
        state=state_dict,
        ego_state=ego_state_dict,
    )

    e_bike.a = control_cmd['a']
    e_bike.phi = control_cmd['phi_cmd']

    if t > 7.5:
        e_bike.a = min(e_bike.a, 0.0)


def main():
    print("=== [Main V8] 启动：CasADi + OSQP 极速博弈仿真系统 ===")

    # 1. 轨迹加载与追踪器初始化
    loader = TrajectoryLoader(CSV_PATH, EB_TRACK_ID, EB_TARGET_X0, EB_TARGET_Y0, EB_ROTATION)
    total_duration = loader.get_total_duration()
    dt_sample = 0.1
    ref_pts = []
    for ts in np.arange(0, total_duration, dt_sample):
        s = loader.get_state_at_time(ts)
        ref_pts.append([s['x'], s['y'], s['v']])
    ref_pts = np.array(ref_pts)

    eb_tracker = EBikeTracker(
        ref_trajectory=ref_pts, dt=0.01,
        lookahead_base=20, lookahead_gain=0.2,
        kp_v=1.5, k_repel=3.0, influence_radius=10.0, v_inhibition_gain=-5
    )

    # 2. 参考线定义
    start_pose = (1.875, -35.0, np.pi / 2)
    end_state = (-15.0, 1.875, np.pi, 0.0)
    ref_line = PiecewiseReferenceLine(start_pose, end_state, straight_len=20.0)

    # ======================================================================
    # [Upgrade V8]: 强化 PlannerConfig，引入平滑控制和 RSS 距离
    # ======================================================================
    planner_config = PlannerConfig(
        N=30, dt=0.1,
        N_s=5,
        a_min=-2.5,
        v_limit=10.0,
        lambda_v=50.0,
        w_lat=0.5,#纵向位移的权重
        w_eff=2,#
        w_exp=1.0,#横向位移的权重
        w_imp=5.0,
        w_smooth=20,
        v_ema_alpha=0.3,  # [新增] EMA 低通滤波，避免概率抖动引发车辆频繁点头
        rss_buffer=1.5  # [新增] 动态安全缓冲垫，严格约束视距内刹停能力
    )

    planner = GameTheoreticPlanner(ref_line=ref_line, config=planner_config)

    # 3. 推断与安全过滤引擎
    inf_config = InferenceConfig(p_critical=0.90, sigma_noise=0.4, eta=0.95)
    inference_engine = InferenceEngine(inf_config)

    # ======================================================================
    # [Upgrade V8]: 实例化基于 OSQP 的高速护盾
    # ======================================================================
    safety_filter = HOCBFSafetyFilter(CBFConfig(a_max=3.0, a_min=-5.0, d_buffer=1.8))

    # 4. 实体初始化
    ego = GlobalVehicleState.create_car(x=1.875, y=-32.0, v=8.0, phi=np.pi / 2)
    truck = GlobalVehicleState.create_truck(x=5.625, y=-26.0, v=6.5, phi=np.pi / 2)
    init_s = loader.get_state_at_time(0.0)
    e_bike = GlobalVehicleState.create_e_bike(x=init_s['x'], y=init_s['y'], v=init_s['v'], phi=init_s['phi'])

    # 5. 仿真配置
    visualizer = SimulationVisualizer(enable_render=True, ref_line=ref_line)
    runner = SimulationRunner(
        planner=planner,
        inference_engine=inference_engine,
        phantom_engine=PhantomFieldModel(A_base=6.5, xi=0.18),
        explicit_engine=CurvedRiskField(),
        safety_filter=safety_filter,
        visualizer=visualizer
    )

    def v8_script(t, e, tr, eb):
        interaction_aware_script(t, e, tr, eb, eb_tracker)

    # 6. 环境静态场计算
    grid_size = 100
    x_vec = np.linspace(-40, 40, grid_size)
    y_vec = np.linspace(-40, 40, grid_size)
    X, Y = np.meshgrid(x_vec, y_vec)
    map_config = {'lane_width': 3.75, 'num_lanes': 2, 'motor_side_width': 7.5, 'total_side_width': 10.5}
    U_static = calculate_static_road_potential(map_config, x_vec, y_vec)

    # 7. 运行仿真
    runner.run_simulation(
        total_time=10,
        dt_fast=0.01,
        ego=ego, truck=truck, e_bike=e_bike,
        X=X, Y=Y, U_static=U_static,
        road_width=map_config['total_side_width'],
        scenario_script=v8_script
    )

    if visualizer:
        visualizer.export_to_csv("simulation_v8_results.csv")
        visualizer.close()


if __name__ == '__main__':
    main()