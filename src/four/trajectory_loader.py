import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


class TrajectoryLoader:
    """
    轨迹加载与处理模块
    用于从真实交通流数据集中提取指定车辆的轨迹，并进行空间变换、运动学状态补全以及高频插值拟合。
    """

    def __init__(self,
                 csv_path: str,
                 track_id: int,
                 target_x0: float = None,
                 target_y0: float = None,
                 rotation_rad: float = 0.0):
        """
        初始化并完成所有数据的加载、变换与插值函数的拟合

        :param csv_path: 轨迹CSV文件路径
        :param track_id: 需要提取的车辆track_id
        :param target_x0: 轨迹平移的目标起始X坐标，若为None则保持原坐标
        :param target_y0: 轨迹平移的目标起始Y坐标，若为None则保持原坐标
        :param rotation_rad: 轨迹旋转角度（弧度），以起始点为中心
        """
        # 1. 数据加载与基础异常校验
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"找不到指定的CSV文件: {csv_path}")

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            raise RuntimeError(f"读取CSV文件失败: {e}")

        # 检查必要的列是否存在
        required_cols = ['track_id', 'timestamp_ms', 'x', 'y', 'vx', 'vy', 'ax', 'ay']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"数据缺失必要的列: {col}")

        # 2. 过滤指定 track_id 的轨迹
        track_df = df[df['track_id'] == track_id].copy()
        if track_df.empty:
            raise ValueError(f"在数据集中未找到 track_id = {track_id} 的轨迹数据")

        # 按时间排序，确保时间序列严格递增
        track_df = track_df.sort_values(by='timestamp_ms')

        # 去除时间戳重复的异常帧 (三次样条插值要求自变量严格单调增加)
        track_df = track_df.drop_duplicates(subset=['timestamp_ms'])

        # 3. 时间归一化 (转换为以秒为单位的相对时间 t)
        t_ms = track_df['timestamp_ms'].values
        self.t = (t_ms - t_ms[0]) / 1000.0
        self.duration = self.t[-1]

        # 如果轨迹点过少，样条插值会报错，进行前置拦截
        if len(self.t) < 4:
            raise ValueError("轨迹点数量不足，无法进行三次样条插值拟合 (至少需要4个点)")

        # 提取原始数据
        orig_x = track_df['x'].values
        orig_y = track_df['y'].values
        orig_vx = track_df['vx'].values
        orig_vy = track_df['vy'].values
        orig_ax = track_df['ax'].values
        orig_ay = track_df['ay'].values

        # 4. 空间变换 (平移与旋转)
        orig_x0 = orig_x[0]
        orig_y0 = orig_y[0]

        # 确定起始坐标对齐目标
        start_x = target_x0 if target_x0 is not None else orig_x0
        start_y = target_y0 if target_y0 is not None else orig_y0

        cos_theta = np.cos(rotation_rad)
        sin_theta = np.sin(rotation_rad)

        # 相对轨迹原始起点的位移 (所有点归零到原点方便旋转计算)
        dx = orig_x - orig_x0
        dy = orig_y - orig_y0

        # 应用旋转矩阵并加上目标初始点位置
        new_x = start_x + (dx * cos_theta - dy * sin_theta)
        new_y = start_y + (dx * sin_theta + dy * cos_theta)

        # 旋转速度矢量
        new_vx = orig_vx * cos_theta - orig_vy * sin_theta
        new_vy = orig_vx * sin_theta + orig_vy * cos_theta

        # 旋转加速度矢量 (虽然计算合加速度时对模长没影响，但严谨起见统一处理)
        new_ax = orig_ax * cos_theta - orig_ay * sin_theta
        new_ay = orig_ax * sin_theta + orig_ay * cos_theta

        # 5. 运动学状态补全
        # 计算合速度 v 和 合加速度 a (欧几里得范数)
        v = np.sqrt(new_vx ** 2 + new_vy ** 2)
        a = np.sqrt(new_ax ** 2 + new_ay ** 2)

        # 计算航向角 phi，并使用 np.unwrap 处理跨越 +-pi 时的跳跃问题
        phi = np.arctan2(new_vy, new_vx)
        phi_unwrapped = np.unwrap(phi)

        # 6. 时间轴高频插值函数构建
        # 此时基于 10Hz 的离散数据分别建立 x, y, v, phi, a 关于时间 t 的连续数学表达式
        self.interp_x = CubicSpline(self.t, new_x)
        self.interp_y = CubicSpline(self.t, new_y)
        self.interp_v = CubicSpline(self.t, v)
        self.interp_phi = CubicSpline(self.t, phi_unwrapped)
        self.interp_a = CubicSpline(self.t, a)

    def get_state_at_time(self, t: float) -> dict:
        """
        输入仿真时间 t (秒)，返回插值后的车辆状态。
        返回格式：{'x': float, 'y': float, 'v': float, 'phi': float, 'a': float}
        """
        # 边界异常处理：仿真器查询超出轨迹自身生命周期时需抛出异常
        if t < 0.0 or t > self.duration:
            raise ValueError(f"请求的仿真时间 t={t:.3f} 超出轨迹总时长范围 [0.0, {self.duration:.3f}]")

        # 将结果强转为标准的 Python float 类型，以确保外部引擎的 C++/Python Binding 兼容性
        return {
            'x': float(self.interp_x(t)),
            'y': float(self.interp_y(t)),
            'v': float(self.interp_v(t)),
            'phi': float(self.interp_phi(t)),
            'a': float(self.interp_a(t))
        }

    def get_total_duration(self) -> float:
        """返回该段轨迹的总时长，用于仿真边界判断"""
        return float(self.duration)