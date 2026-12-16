from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import KDTree


class PiecewiseReferenceLine:
    """
    具备人类驾驶特性的分段参考线生成器 (UPLT 专用)。

    结构：[前置直行段] + [参数化五次多项式转弯段] + [驶出直行段]
    优势：完全规避非线性优化，利用边界条件矩阵求逆实现 C2 连续平滑拼接。
    性能：内部集成 KD-Tree，支持 O(log N) 级别的 100Hz 高频横向偏差投影查询。
    """

    def __init__(self,
                 start_pose: Tuple[float, float, float],
                 end_state: Tuple[float, float, float, float],
                 straight_len: float = 5.0,
                 end_straight_len: float = 8.0,
                 num_points: int = 500):
        """
        初始化三段式参考线并预计算所有离散几何特征。
        """
        self.x0, self.y0, self.theta0 = start_pose
        self.xf, self.yf, self.thetaf, self.kappaf = end_state
        self.straight_len = straight_len
        self.end_straight_len = end_straight_len
        self.num_points = num_points

        # 预计算数据缓存容器
        self.x_ref = np.zeros(num_points)
        self.y_ref = np.zeros(num_points)
        self.theta_ref = np.zeros(num_points)
        self.kappa_ref = np.zeros(num_points)
        self.s_dist = np.zeros(num_points)

        self._kd_tree = None

        # 记录分段的索引位置，方便外部调用或绘图时切片
        self._idx_transition_1 = 0
        self._idx_transition_2 = 0

        # 立即生成整条拼接曲线
        self._generate_piecewise_curve()

    def _generate_piecewise_curve(self) -> None:
        """
        [内部核心方法] 生成两端直行段与中间的五次多项式段，并进行无缝拼接。
        """
        # ==========================================
        # 1. 逆推与计算所有拼接点位姿
        # ==========================================
        x1 = self.x0 + self.straight_len * np.cos(self.theta0)
        y1 = self.y0 + self.straight_len * np.sin(self.theta0)
        theta1 = self.theta0
        kappa1 = 0.0

        x2 = self.xf - self.end_straight_len * np.cos(self.thetaf)
        y2 = self.yf - self.end_straight_len * np.sin(self.thetaf)

        # ==========================================
        # 2. 估算物理长度与离散点比例分配
        # ==========================================
        curve_chord_len = np.hypot(x2 - x1, y2 - y1)
        total_estimated_len = self.straight_len + curve_chord_len + self.end_straight_len

        total_alloc_points = self.num_points + 2

        n_straight_start = max(2, int(total_alloc_points * (self.straight_len / total_estimated_len)))
        n_straight_end = max(2, int(total_alloc_points * (self.end_straight_len / total_estimated_len)))
        n_curve = total_alloc_points - n_straight_start - n_straight_end

        # ==========================================
        # 3. 生成前置直行段 (Start Straight Segment)
        # ==========================================
        s_start = np.linspace(0, self.straight_len, n_straight_start)
        x_start = self.x0 + s_start * np.cos(self.theta0)
        y_start = self.y0 + s_start * np.sin(self.theta0)
        theta_start = np.full(n_straight_start, self.theta0)
        kappa_start = np.zeros(n_straight_start)

        # ==========================================
        # 4. 生成五次多项式转弯段 (Quintic Polynomial Segment)
        # ==========================================
        k = curve_chord_len * 1.2

        bx = np.array([
            x1, k * np.cos(theta1), -k ** 2 * kappa1 * np.sin(theta1),
            x2, k * np.cos(self.thetaf), -k ** 2 * self.kappaf * np.sin(self.thetaf)
        ])

        by = np.array([
            y1, k * np.sin(theta1), k ** 2 * kappa1 * np.cos(theta1),
            y2, k * np.sin(self.thetaf), k ** 2 * self.kappaf * np.cos(self.thetaf)
        ])

        A = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 2, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 1, 2, 3, 4, 5],
            [0, 0, 2, 6, 12, 20]
        ])

        cx = np.linalg.solve(A, bx)
        cy = np.linalg.solve(A, by)

        u = np.linspace(0, 1, n_curve)
        u2, u3, u4, u5 = u ** 2, u ** 3, u ** 4, u ** 5

        x_curve = cx[0] + cx[1] * u + cx[2] * u2 + cx[3] * u3 + cx[4] * u4 + cx[5] * u5
        y_curve = cy[0] + cy[1] * u + cy[2] * u2 + cy[3] * u3 + cy[4] * u4 + cy[5] * u5

        dx = cx[1] + 2 * cx[2] * u + 3 * cx[3] * u2 + 4 * cx[4] * u3 + 5 * cx[5] * u4
        dy = cy[1] + 2 * cy[2] * u + 3 * cy[3] * u2 + 4 * cy[4] * u3 + 5 * cy[5] * u4
        ddx = 2 * cx[2] + 6 * cx[3] * u + 12 * cx[4] * u2 + 20 * cx[5] * u3
        ddy = 2 * cy[2] + 6 * cy[3] * u + 12 * cy[4] * u2 + 20 * cy[5] * u3

        theta_curve = np.arctan2(dy, dx)
        denominator = np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-8)
        kappa_curve = (dx * ddy - dy * ddx) / denominator

        # ==========================================
        # 5. 生成尾部直行段 (End Straight Segment)
        # ==========================================
        s_end = np.linspace(0, self.end_straight_len, n_straight_end)
        x_end = x2 + s_end * np.cos(self.thetaf)
        y_end = y2 + s_end * np.sin(self.thetaf)
        theta_end = np.full(n_straight_end, self.thetaf)
        kappa_end = np.zeros(n_straight_end)

        # ==========================================
        # 6. 无缝拼接与去重
        # ==========================================
        self.x_ref = np.concatenate([x_start, x_curve[1:], x_end[1:]])
        self.y_ref = np.concatenate([y_start, y_curve[1:], y_end[1:]])
        self.theta_ref = np.concatenate([theta_start, theta_curve[1:], theta_end[1:]])
        self.kappa_ref = np.concatenate([kappa_start, kappa_curve[1:], kappa_end[1:]])

        self._idx_transition_1 = n_straight_start
        self._idx_transition_2 = n_straight_start + n_curve - 1

        points = np.c_[self.x_ref, self.y_ref]
        diffs = np.diff(points, axis=0)
        distances = np.linalg.norm(diffs, axis=1)
        self.s_dist[1:] = np.cumsum(distances)

        self._kd_tree = KDTree(points)

    def get_nearest_reference(self, ego_x: float, ego_y: float) -> Dict[str, float]:
        """[原版] 标量极速查询接口 (保留以防外部调用)"""
        _, min_idx = self._kd_tree.query([ego_x, ego_y])

        xr = self.x_ref[min_idx]
        yr = self.y_ref[min_idx]
        thetar = self.theta_ref[min_idx]

        dx = ego_x - xr
        dy = ego_y - yr
        lateral_error = np.cos(thetar) * dy - np.sin(thetar) * dx

        return {
            'x_ref': float(xr),
            'y_ref': float(yr),
            'theta_ref': float(thetar),
            'kappa_ref': float(self.kappa_ref[min_idx]),
            'lateral_error': float(lateral_error),
            's_dist': float(self.s_dist[min_idx])
        }

    def get_nearest_reference_vectorized(self, ego_x_array: np.ndarray, ego_y_array: np.ndarray) -> Dict[
        str, np.ndarray]:
        """
        [工程优化] 全向量化查询接口，专门服务于规划器预测域的高频调用。
        一次调用计算整个 Horizon 内所有轨迹点的最近参考与横向偏差。

        Args:
            ego_x_array: 预测轨迹点的 X 坐标数组 [N]
            ego_y_array: 预测轨迹点的 Y 坐标数组 [N]

        Returns:
            Dict: 包含所有对应点的横向偏差、航向角等几何特征的 Numpy 数组 [N]
        """
        # 利用 np.c_ 将坐标组合成 Nx2 矩阵，进行 KDTree 的批处理 O(log N) 映射查询
        query_points = np.c_[ego_x_array, ego_y_array]
        _, min_indices = self._kd_tree.query(query_points)

        # 基于索引批量切片获取参考线属性
        xr = self.x_ref[min_indices]
        yr = self.y_ref[min_indices]
        thetar = self.theta_ref[min_indices]

        # 向量化计算带符号的横向几何偏差 (Lateral Error)
        dx = ego_x_array - xr
        dy = ego_y_array - yr
        lateral_error = np.cos(thetar) * dy - np.sin(thetar) * dx

        return {
            'x_ref': xr,
            'y_ref': yr,
            'theta_ref': thetar,
            'kappa_ref': self.kappa_ref[min_indices],
            'lateral_error': lateral_error,
            's_dist': self.s_dist[min_indices]
        }