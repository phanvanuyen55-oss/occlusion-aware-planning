import numpy as np
from typing import Union


class ID_ADERPF:
    """
    意图驱动各向异性动态显性风险势场 (Intent-Driven Anisotropic Dynamic Explicit Risk Potential Field)
    纯粹的 C^2 连续性物理几何场建模，无任何不可导算子。
    """

    def __init__(self,
                 alpha: float = 0.2,  # 纵向加速度敏感因子
                 beta_a: float = 2.0,  # 加速度平滑锐度因子
                 epsilon_kappa: float = 0.01,  # 曲率正则化极小量 (防止除零)
                 beta_v: float = 2.0,  # 速度 Softplus 平滑锐度因子
                 gamma: float = 1.0,  # 空间过渡 tanh 的缩放系数
                 k_v: float = 0.1,  # 速度与多普勒系数的比例增益
                 eta_min: float = 0.5,  # 基础防守空间阈值 (防止违背物理常识的异常收缩)
                 epsilon_sdf: float = 0.1,  # 双曲平滑 SDF 的渐近线极小量 (替代绝对值折点)
                 beta_sdf: float = 5.0,  # SDF 到 Core 转换的 Softplus 锐度因子
                 beta_x: float = 2.0,  # 前向距离 Softplus 锐度因子
                 c_y: float = 1.0):  # 横向方差缩放因子

        # 显性场的全局物理特性与平滑超参数
        self.alpha = alpha
        self.beta_a = beta_a
        self.epsilon_kappa = epsilon_kappa
        self.beta_v = beta_v
        self.gamma = gamma
        self.k_v = k_v
        self.eta_min = eta_min
        self.epsilon_sdf = epsilon_sdf
        self.beta_sdf = beta_sdf
        self.beta_x = beta_x
        self.c_y = c_y

    def _softplus(self, x: Union[np.ndarray, float], beta: float = 1.0) -> Union[np.ndarray, float]:
        """数值稳定的纯解析 Softplus 映射，保障 C^2 连续性"""
        return (1.0 / beta) * np.logaddexp(0, beta * x)

    def calculate_risk_field(self, X: np.ndarray, Y: np.ndarray, state: dict) -> np.ndarray:
        """
        计算单辆车的显性风险势场 (严格 O(N^2 * M) 纯张量运算)
        """
        # 1. 动态状态与几何参数解析
        x_c = state['x']
        y_c = state['y']
        v = state['v']
        phi = state['phi']
        omega = state.get('omega', 0.0)
        a = state.get('a', 0.0)

        length = state['length']
        width = state['width']
        k_type = state['k_type']
        A_base = state['A_base']
        sigma_0 = state['sigma_0']
        sigma_y = state['sigma_y']
        lam = state['lam']

        # =====================================================================
        # [预留接口] 基于 IQL 的风险场参数自适应调节器 (IQL-based Parameter Regulator)
        # 默认设为 0，未来可以由神经网络推断出 delta 向量传入
        # =====================================================================
        delta_A = state.get('delta_A', 0.0)
        delta_sigma = state.get('delta_sigma', 0.0)
        delta_eta = state.get('delta_eta', 0.0)

        # 利用 tanh 软截断机制将动作映射为物理参数
        c_A, c_sigma, c_eta = 0.5, 0.5, 0.5  # 探索约束边界
        A_dynamic_factor = 1.0 + c_A * np.tanh(delta_A)
        sigma_dynamic_factor = 1.0 + c_sigma * np.tanh(delta_sigma)
        eta_dynamic_factor = 1.0 + c_eta * np.tanh(delta_eta)

        # =====================================================================
        # 步骤 2: 坐标变换 (Coordinate Transformation)
        # =====================================================================
        dx = X - x_c
        dy = Y - y_c
        x_rot = dx * np.cos(phi) + dy * np.sin(phi)
        y_rot = -dx * np.sin(phi) + dy * np.cos(phi)

        # =====================================================================
        # 步骤 3: 异质性与幅值平滑调制
        # =====================================================================
        # 避免硬截断引起的梯度奇点，使得加速度变化时风险幅值 C^2 平滑过渡
        A_veh = A_base * k_type * A_dynamic_factor * (1.0 + self.alpha * self._softplus(a, self.beta_a))

        # =====================================================================
        # 步骤 4: 考虑二阶曲率的动态坐标变换 (Curvature Pseudo-Inverse)
        # =====================================================================
        # 利用正则化极小量彻底消除低速时的除零奇异性
        kappa = (omega * v) / (v ** 2 + self.epsilon_kappa ** 2)

        # 基于 Softplus 的二阶平滑修正项，使得高风险脊线精准契合车辆非完整约束转向轨迹
        x_front_smooth = self._softplus(x_rot, beta=self.beta_x)
        y_curved = y_rot - 0.5 * kappa * (x_front_smooth ** 2)

        # =====================================================================
        # 步骤 5: 带 S-Curve 的多普勒非对称分布 (Doppler Asymmetric Distribution)
        # =====================================================================
        # 利用 Softplus 对有效速度进行平滑非负映射 (应对溜车/倒车场景)
        v_eff = self._softplus(v, beta=self.beta_v)

        # 空间平滑过渡权重
        w_trans = 0.5 * (1.0 + np.tanh(self.gamma * x_rot))

        # 多普勒非对称膨胀系数
        eta_Doppler = self.eta_min + (1.0 + self.k_v * v_eff - self.eta_min) * w_trans
        eta_Doppler *= eta_dynamic_factor

        # =====================================================================
        # 步骤 6: 基于双曲平滑 SDF 的刚体边界建模 (Hyperbolic Smoothed SDF)
        # =====================================================================
        # 利用双曲线渐近线特性进行解析平滑，剔除不可导的绝对值算子 np.abs()
        d_x = np.sqrt((x_rot - lam) ** 2 + self.epsilon_sdf ** 2) - (length / 2.0)
        d_y = np.sqrt(y_curved ** 2 + self.epsilon_sdf ** 2) - (width / 3.0)

        # 结合 Softplus 构建核心势场距离，消除车辆中轴线上的梯度奇点
        x_core = self._softplus(d_x, beta=self.beta_sdf)
        y_core = self._softplus(d_y, beta=self.beta_sdf)

        # =====================================================================
        # 步骤 7: 计算最终势场 (Continuous Field Exponent)
        # =====================================================================
        sigma_0_eff = eta_Doppler * sigma_0 * sigma_dynamic_factor
        sigma_y_eff = sigma_y * sigma_dynamic_factor

        exponent = - (
                (x_core ** 2) / (2.0 * sigma_0_eff ** 2) +
                (y_core ** 2) / (self.c_y * sigma_y_eff ** 2)
        )

        U = A_veh * np.exp(exponent)

        return U


# 为了兼容 VehicleManager.py 原有的调用名称，设置一个类同义别名
CurvedRiskField = ID_ADERPF