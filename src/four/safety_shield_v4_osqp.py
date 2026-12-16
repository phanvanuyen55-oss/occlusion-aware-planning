"""
基于 OSQP 软约束的高阶运动学控制障碍函数安全过滤器 (HOCBF Safety Shield)
已重构：使用 scipy.sparse 与 OSQP 内存锁定实现 100Hz+ 的极速求解。
"""

import numpy as np
import osqp
from scipy import sparse
from dataclasses import dataclass
from typing import Tuple
try:
    from .hocbf_constraint_core import static_wall_constraint
except ImportError:
    from hocbf_constraint_core import static_wall_constraint


# 请根据你的实际路径导入 GlobalVehicleState
# from common_types_v1 import GlobalVehicleState

# ==========================================
# 1. 数据结构与参数配置
# ==========================================
@dataclass
class CBFConfig:
    """高阶控制障碍函数 (HOCBF) 物理极限与软约束参数配置"""
    a_max: float = 3.0  # 最大加速度 (m/s^2)
    a_min: float = -5.0  # 最大减速度 (最大制动力) (m/s^2)

    # HOCBF 级联参数
    p1: float = 1.2  # 一阶平滑响应因子
    p2: float = 1.5  # 二阶响应因子
    d_buffer: float = 2.0  # 驻车安全缓冲垫距离 (m)

    # 软约束优化参数
    w_slack: float = 1e5  # 软约束松弛变量的极高惩罚权重
    epsilon: float = 1e-3  # 数值稳定保护极小值


# ==========================================
# 2. 核心组件类
# ==========================================
class HOCBFFormulator:
    """基于相对阶为2的高阶控制障碍函数 (HOCBF) 约束构建器"""

    def __init__(self, config: CBFConfig):
        self.config = config

    def get_cbf_constraints(self, state, d_to_wall: float) -> Tuple[float, float]:
        """
        计算关于实际控制输入 a_e 的线性不等式约束 A * a_e <= b
        """
        _, v_e = state.get_longitudinal_state()
        p1 = self.config.p1
        p2 = self.config.p2
        d_buffer = self.config.d_buffer

        return static_wall_constraint(v_e, d_to_wall, d_buffer, p1, p2)


class CBFQPOptimizer:
    """基于 OSQP 稀疏矩阵的极速软约束安全过滤器求解器"""

    def __init__(self, config: CBFConfig):
        self.config = config

        # 1. 构建代价矩阵 P (CSC格式)
        self.P = sparse.csc_matrix([[1.0, 0.0],
                                    [0.0, self.config.w_slack]])

        # 2. 构建初始 q 向量
        self.q = np.array([0.0, 0.0])

        # 3. 构建约束雅可比矩阵 A (CSC格式)
        self.A = sparse.csc_matrix([[1.0, 0.0],
                                    [0.0, 1.0],
                                    [1.0, -1.0]])

        # 4. 构建固定不变的下界 l
        self.l = np.array([self.config.a_min, 0.0, -np.inf])

        # 5. 构建上界占位符 u
        self.u = np.array([self.config.a_max, np.inf, np.inf])

        # 6. OSQP 实例化与预编译 (内存分配在此处一次性完成)
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=self.P, q=self.q, A=self.A, l=self.l, u=self.u,
            warm_start=True, verbose=False, adaptive_rho=False,
            eps_abs=1e-3, eps_rel=1e-3
        )

    def solve(self, a_nom: float, A_cbf: float, b_cbf: float, is_active: bool) -> float:
        """极速求解接口 (只更新指针，不重新建图)"""
        a_nom_clipped = np.clip(a_nom, self.config.a_min, self.config.a_max)

        # 更新向量
        q_new = np.array([-a_nom_clipped, 0.0])
        if is_active:
            u_new = np.array([self.config.a_max, np.inf, b_cbf])
        else:
            u_new = np.array([self.config.a_max, np.inf, np.inf])

        # 纯内存更新与求解
        try:
            self.solver.update(q=q_new, u=u_new)
            result = self.solver.solve()
        except Exception:
            return float(self.config.a_min)

        # 安全退化机制
        try:
            solution = np.asarray(result.x, dtype=float)
            status = str(result.info.status).lower()
        except (AttributeError, TypeError, ValueError):
            return float(self.config.a_min)
        if (
            result is None
            or solution.size == 0
            or status not in ("solved", "solved inaccurate")
            or not np.all(np.isfinite(solution))
        ):
            return float(self.config.a_min)

        return float(np.clip(solution[0], self.config.a_min, self.config.a_max))


# ==========================================
# 3. 主控类
# ==========================================
class HOCBFSafetyFilter:
    """高阶控制障碍函数安全过滤器主控类"""

    def __init__(self, config: CBFConfig = None):
        self.config = config or CBFConfig()
        self.cbf_formulator = HOCBFFormulator(self.config)
        self.qp_optimizer = CBFQPOptimizer(self.config)

    def filter(self, u_nom: float, x_e, d_min: float, is_active: bool) -> float:
        try:
            d_to_wall = float(d_min)
        except (TypeError, ValueError):
            d_to_wall = 0.0
        if not np.isfinite(d_to_wall):
            d_to_wall = 0.0
        d_to_wall = max(d_to_wall, 0.0)
        is_active = bool(is_active or d_to_wall <= self.config.d_buffer)

        A_cbf, b_cbf = self.cbf_formulator.get_cbf_constraints(x_e, d_to_wall=d_to_wall)
        u_safe = self.qp_optimizer.solve(a_nom=u_nom, A_cbf=A_cbf, b_cbf=b_cbf, is_active=is_active)
        if not np.isfinite(u_safe):
            return float(self.config.a_min)
        return float(np.clip(u_safe, self.config.a_min, self.config.a_max))
