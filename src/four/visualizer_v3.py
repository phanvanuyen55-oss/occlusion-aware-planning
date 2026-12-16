import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any

# 假设这些类在你的上下文中可用
from common_types_v1 import GlobalVehicleState
from 风险场代码.结构化代码.chinese_intersection_map import create_complete_chinese_intersection_map

# 引入参考线类型以支持依赖注入和类型提示
from piecewise_reference_line_v1 import PiecewiseReferenceLine


class SimulationVisualizer:
    """
    自动驾驶仿真独立可视化与数据记录模块 (Decoupled Visualizer & Logger) - V3版

    职责：
    1. 接收外部计算好的状态数据并进行 Matplotlib 渲染。
    2. 管理遥测数据的缓存，支持无头模式 (Headless Mode) 静默记录。
    3. 提供出版级科研图表的数据导出接口 (CSV 格式)，包含在线TTC与高频运动学状态。
    """

    def __init__(self, enable_render: bool = True, ref_line: Optional[PiecewiseReferenceLine] = None):
        self.enable_render = enable_render
        self.ref_line = ref_line

        # --- 数据缓存字典 (包含在线TTC与离线运动学状态) ---
        self.history_data: Dict[str, List[float]] = {
            'time': [],
            'p_hidden': [],
            'v_ego': [], 'v_truck': [], 'v_ebike': [],
            'a_nom': [], 'a_safe': [],
            'solve_time_ms': [],
            'ttc_proposed': [],
            'ttc_baseline': [],
            # [必须新增] 以下是离线分析必须导出的状态列！
            'ego_x': [], 'ego_y': [], 'ego_phi': [],
            'ebike_x': [], 'ebike_y': [], 'ebike_phi': [],
            'truck_x': [], 'truck_y': [], 'truck_phi': []
        }

        self.fig = None
        self.ax_map = None
        self.ax_pk = None
        self.ax_vel = None
        self.ax_acc = None

        self._dynamic_artists: Dict[str, Any] = {
            'mesh': None, 'shadow': None, 'traj_exp': None, 'traj_fb': None,
            'wall': None, 'marker': None, 'vehicles': [], 'time_text': None
        }
        self._telemetry_lines: Dict[str, Any] = {}

        if self.enable_render:
            self._setup_plots()

    def _setup_plots(self) -> None:
        """[内部方法] 初始化静态 UI 布局、底图与遥测坐标系"""
        plt.ion()  # 开启交互模式

        self.fig, self.ax_map = create_complete_chinese_intersection_map()
        self.fig.set_size_inches(18, 9)
        self.ax_map.set_position([0.05, 0.1, 0.45, 0.8])

        if self.ref_line is not None:
            self.ax_map.plot(
                self.ref_line.x_ref, self.ref_line.y_ref,
                color='gold', linestyle='--', linewidth=2.5, alpha=0.8,
                zorder=3, label='Reference Line'
            )
            self.ax_map.legend(loc='upper left')

        self.ax_pk = self.fig.add_axes([0.55, 0.70, 0.4, 0.22])
        self.ax_vel = self.fig.add_axes([0.55, 0.40, 0.4, 0.22])
        self.ax_acc = self.fig.add_axes([0.55, 0.10, 0.4, 0.22])

        self._telemetry_lines['pk'], = self.ax_pk.plot([], [], 'm-', linewidth=2)
        self.ax_pk.axhline(y=0.8, color='r', linestyle='--', label='Critical Threshold')
        self.ax_pk.set_title("Inference: Hidden Object Probability ($P_k$)")
        self.ax_pk.set_xlim(0, 10)
        self.ax_pk.set_ylim(-0.05, 1.05)
        self.ax_pk.grid(True, linestyle=':', alpha=0.6)

        self._telemetry_lines['v_ego'], = self.ax_vel.plot([], [], 'b-', linewidth=2, label='Ego')
        self._telemetry_lines['v_truck'], = self.ax_vel.plot([], [], 'r-', linewidth=2, label='Truck')
        self._telemetry_lines['v_ebike'], = self.ax_vel.plot([], [], 'g-', linewidth=2, label='E-bike')
        self.ax_vel.set_title("Telemetry: Absolute Velocity")
        self.ax_vel.set_xlim(0, 10)
        self.ax_vel.set_ylim(-1, 20)
        self.ax_vel.legend()
        self.ax_vel.grid(True, linestyle=':', alpha=0.6)

        self._telemetry_lines['a_nom'], = self.ax_acc.plot([], [], 'g--', linewidth=2, label='Nominal ($a_{nom}$)')
        self._telemetry_lines['a_safe'], = self.ax_acc.plot([], [], 'b-', linewidth=2, label='CBF Shield ($a_{safe}$)')
        self.ax_acc.set_title("Control: Game-Theoretic vs Kinematic CBF")
        self.ax_acc.set_xlim(0, 10)
        self.ax_acc.set_ylim(-6.0, 4.0)
        self.ax_acc.legend()
        self.ax_acc.grid(True, linestyle=':', alpha=0.6)

    # [修复] 在参数列表中加入 ttc_proposed 和 ttc_baseline，并给默认值防止报错
    def log_data(self, t: float, ego: GlobalVehicleState, truck: GlobalVehicleState,
                 e_bike: GlobalVehicleState, p_hidden: float, a_nom: float, a_safe: float,
                 solve_time_ms: float, ttc_proposed: float = 0.0, ttc_baseline: float = 0.0) -> None:
        """记录当前帧的标量数据与高频运动学状态至内存缓存"""
        self.history_data['time'].append(t)
        self.history_data['p_hidden'].append(p_hidden)
        self.history_data['v_ego'].append(ego.v)
        self.history_data['v_truck'].append(truck.v)
        self.history_data['v_ebike'].append(e_bike.v)
        self.history_data['a_nom'].append(a_nom)        
        self.history_data['a_safe'].append(a_safe)
        self.history_data['solve_time_ms'].append(solve_time_ms)
        self.history_data['ttc_proposed'].append(ttc_proposed)
        self.history_data['ttc_baseline'].append(ttc_baseline)

        # [必须新增] 记录所有车辆的全局坐标与航向角，供 offline_ttc_analyzer 读取
        self.history_data['ego_x'].append(ego.x)
        self.history_data['ego_y'].append(ego.y)
        self.history_data['ego_phi'].append(ego.phi)

        self.history_data['ebike_x'].append(e_bike.x)
        self.history_data['ebike_y'].append(e_bike.y)
        self.history_data['ebike_phi'].append(e_bike.phi)

        self.history_data['truck_x'].append(truck.x)
        self.history_data['truck_y'].append(truck.y)
        self.history_data['truck_phi'].append(truck.phi)

    def render_frame(self,
                     X: np.ndarray, Y: np.ndarray,
                     U_combined: np.ndarray, S_stage: np.ndarray,
                     ego: GlobalVehicleState, truck: GlobalVehicleState, e_bike: GlobalVehicleState,
                     pred_x_exp: np.ndarray, pred_y_exp: np.ndarray,
                     pred_x_fb: np.ndarray, pred_y_fb: np.ndarray,
                     is_hidden: bool, is_wall_triggered: bool, p_occ_worst: Tuple[float, float],
                     zoh_p_hidden: float, zoh_solve_time: float) -> None:
        """执行单帧画面更新"""
        if not self.enable_render:
            return

            # 清理上一帧
        for artist_key in ['mesh', 'shadow', 'traj_exp', 'traj_fb', 'wall', 'marker', 'time_text']:
            if self._dynamic_artists[artist_key] is not None:
                try:
                    self._dynamic_artists[artist_key].remove()
                except Exception:
                    pass

        for p in self._dynamic_artists['vehicles']:
            try:
                p.remove()
            except Exception:
                pass
        self._dynamic_artists['vehicles'].clear()

        # 重新绘制场与特征
        self._dynamic_artists['shadow'] = self.ax_map.contourf(
            X, Y, S_stage, levels=[0.5, 1.5], colors=['#888888'], alpha=0.3, zorder=1
        )
        self._dynamic_artists['mesh'] = self.ax_map.pcolormesh(
            X, Y, U_combined, cmap='jet', alpha=0.5, shading='auto', zorder=2
        )

        if is_hidden:
            self._dynamic_artists['marker'], = self.ax_map.plot(
                p_occ_worst[0], p_occ_worst[1], 'r*', markersize=12, zorder=6
            )
            if is_wall_triggered:
                wall_alpha = np.clip(zoh_p_hidden, 0.3, 1.0)
                wall_thickness = 1 + 4 * zoh_p_hidden
                self._dynamic_artists['wall'], = self.ax_map.plot(
                    [-5, 15], [5.0, 5.0], color='red', linestyle='--',
                    linewidth=wall_thickness, alpha=wall_alpha, zorder=3
                )

        # 绘制实体与预测轨迹
        for veh, color in [(ego, 'blue'), (truck, 'red'), (e_bike, 'green')]:
            rect = patches.Rectangle(
                (veh.x - veh.width / 2, veh.y - veh.length / 2), veh.width, veh.length,
                angle=np.degrees(veh.phi - np.pi / 2), rotation_point='center',
                facecolor=color, edgecolor='black', zorder=4
            )
            self.ax_map.add_patch(rect)
            self._dynamic_artists['vehicles'].append(rect)

        self._dynamic_artists['traj_exp'], = self.ax_map.plot(
            pred_x_exp, pred_y_exp,
            color='lime', linestyle='-', marker='o', markersize=4, zorder=5
        )

        self._dynamic_artists['traj_fb'], = self.ax_map.plot(
            pred_x_fb, pred_y_fb,
            color='darkorange', linestyle='--', marker='x', markersize=4, zorder=5
        )

        # 渲染性能看板
        text_str = f"Dual-Track Planner Solve Time: {zoh_solve_time:.2f} ms"
        self._dynamic_artists['time_text'] = self.ax_map.text(
            0.05, 0.95, text_str,
            transform=self.ax_map.transAxes,
            fontsize=12, fontweight='bold', color='darkred',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'), zorder=10
        )

        # 更新遥测曲线
        t_data = self.history_data['time']
        self._telemetry_lines['pk'].set_data(t_data, self.history_data['p_hidden'])
        self._telemetry_lines['v_ego'].set_data(t_data, self.history_data['v_ego'])
        self._telemetry_lines['v_truck'].set_data(t_data, self.history_data['v_truck'])
        self._telemetry_lines['v_ebike'].set_data(t_data, self.history_data['v_ebike'])
        self._telemetry_lines['a_nom'].set_data(t_data, self.history_data['a_nom'])
        self._telemetry_lines['a_safe'].set_data(t_data, self.history_data['a_safe'])

        plt.pause(0.001)

    def export_to_csv(self, filepath: str = "simulation_telemetry.csv") -> None:
        """将历史遥测数据导出为标准 CSV 格式"""
        if not self.history_data['time']:
            print("[Visualizer] 警告: 缓存中没有数据可供导出。")
            return

        df = pd.DataFrame(self.history_data)
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"\n[Visualizer] 成功：仿真数据(含高频运动学状态与TTC)已导出至 -> {filepath}")

    def close(self):
        """关闭可视化窗口"""
        if self.enable_render and self.fig is not None:
            plt.ioff()
            plt.show()