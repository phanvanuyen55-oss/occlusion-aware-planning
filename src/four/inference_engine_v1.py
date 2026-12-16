import numpy as np
from dataclasses import dataclass
from typing import Optional

# 引入全局统一数据结构 (Single Source of Truth)
from common_types_v1 import GlobalVehicleState, BlindZoneTopology


# ==========================================
# 1. 数据结构与配置定义
# ==========================================

@dataclass
class InferenceConfig:
    """推断引擎的超参数配置类"""
    mu_brk: float = 3.0  # 盲区有目标时，对向车制动散度的高斯均值 (m/s^2)
    sigma_brk: float = 1.0  # 盲区有目标时，制动散度的高斯标准差
    sigma_noise: float = 0.8  # 盲区无目标时，正常驾驶噪声的高斯标准差
    eta: float = 0.90  # 无冲突时的概率衰减系数 (0.0 ~ 1.0)
    p_critical: float = 0.95  # 触发高危标识的概率阈值
    p_initial: float = 0.05  # 隐蔽目标的初始先验概率 (自然状态下的背景概率)


@dataclass
class InferenceResult:
    """推断模块输出结果"""
    p_hidden: float  # 隐蔽目标存在的后验概率 P_k
    is_wall_triggered: bool  # 高危阈值触发标识 I_wall
    divergence: float  # 当前计算的行为散度记录 (便于调试追踪)


# ==========================================
# 2. 核心算法组件
# ==========================================

class NominalModelPredictor:
    """
    标称预期控制模型 (Nominal Expected Control Model)
    用于预测如果盲区没有危险，对向车“理应”做出的驾驶行为。
    """

    def __init__(self, config: InferenceConfig) -> None:
        self.config = config

    def predict_nominal_acceleration(self, ego: GlobalVehicleState, target: GlobalVehicleState) -> float:
        """
        计算对向车辆在无盲区威胁时的标称预期控制输入 a_nom。

        [未来扩展接口 (IDM 接入)]:
        未来的高阶版本中，这里应当接入智能驾驶员模型 (Intelligent Driver Model, IDM)。
        公式示例: a_nom = a_max * [1 - (v/v0)^4 - (s*/s)^2]
        其中 s 为目标车前方跟车距离 (可由感知模块提供)，v 为 target.v。
        如果 target 前方无车，则退化为自由流巡航。

        当前版本使用简化的自由巡航逻辑作为 Placeholder。
        """
        # 假设在自由流状态下，对向车倾向于保持匀速 (期望加速度为 0.0)
        return 0.0


class BehavioralDivergenceCalculator:
    """行为散度计算器"""

    def calculate_divergence(self, a_nom: float, a_obs: float) -> float:
        """
        量化对向车对预期博弈轨迹的偏离程度。
        公式: D(t) = ReLU(a_nom(t) - a_obs(t))

        解析:
        如果 a_nom = 0 (期望匀速), 实际 a_obs = -3.0 (急刹), 则 Divergence = 3.0
        如果 a_nom = 0 (期望匀速), 实际 a_obs = 1.0 (加速), ReLU 截断过滤, Divergence = 0.0
        """
        # 使用 np.maximum 实现安全的 ReLU，过滤掉加速行为，仅捕捉异常减速
        return float(np.maximum(0.0, a_nom - a_obs))


class BayesianBeliefUpdater:
    """贝叶斯信念更新器 (递归贝叶斯推断 / HMM 观测更新)"""

    def __init__(self, config: InferenceConfig) -> None:
        self.config = config
        self.p_k = config.p_initial  # 初始化系统状态为先验概率

    @staticmethod
    def _gaussian_pdf(x: float, mu: float, sigma: float) -> float:
        """计算一维高斯分布的概率密度"""
        # [极小值保护] 防止方差趋于 0 导致数值爆炸
        sigma = max(sigma, 1e-9)
        coeff = 1.0 / (sigma * np.sqrt(2.0 * np.pi))
        exponent = -((x - mu) ** 2) / (2.0 * sigma ** 2)
        return coeff * np.exp(exponent)

    def update(self, divergence: float, has_conflict: bool) -> float:
        """执行单步隐马尔可夫信念更新"""
        if has_conflict:
            # --- 阶段 1：存在时空冲突，基于观测进行贝叶斯后验更新 ---
            # 1. 计算似然函数 L(D|Omega=1) 和 L(D|Omega=0)
            l_brk = self._gaussian_pdf(divergence, self.config.mu_brk, self.config.sigma_brk)
            l_null = self._gaussian_pdf(divergence, 0.0, self.config.sigma_noise)

            # 2. 贝叶斯后验更新公式: P(Omega|D) = L(D|Omega) * P(Omega) / P(D)
            numerator = l_brk * self.p_k
            denominator = numerator + l_null * (1.0 - self.p_k)

            # [极小值保护] 避免分母为 0 导致数值崩溃
            if denominator > 1e-9:
                self.p_k = numerator / denominator
        else:
            # --- 阶段 2：冲突解除，后验概率向先验基线平滑衰减 ---
            # 修正逻辑：不应衰减到0，而是渐近回归到自然先验概率 (p_initial)
            # 公式: P_k = P_initial + eta * (P_k - P_initial)
            self.p_k = self.config.p_initial + self.config.eta * (self.p_k - self.config.p_initial)

        # 严格约束概率在 [0, 1] 区间内
        self.p_k = float(np.clip(self.p_k, 0.0, 1.0))
        return self.p_k


# ==========================================
# 3. 主控引擎
# ==========================================

class InferenceEngine:
    """
    交互状态感知与推断模块主控类
    负责整合观测信息、计算行为散度，并输出连续的隐蔽目标概率场权重。
    """

    def __init__(self, config: Optional[InferenceConfig] = None) -> None:
        self.config = config or InferenceConfig()

        # 实例化底层组件
        self.predictor = NominalModelPredictor(self.config)
        self.divergence_calc = BehavioralDivergenceCalculator()
        self.belief_updater = BayesianBeliefUpdater(self.config)

    def step(self, ego: GlobalVehicleState, target: GlobalVehicleState, topology: BlindZoneTopology) -> InferenceResult:
        """
        执行一帧状态推断 (纯函数式外部调用，内部维护马尔可夫状态)。

        Args:
            ego: 自车状态 (供后续 IDM 模型参考相对距离)
            target: 对向车/交互目标车辆的实际观测状态
            topology: 盲区几何拓扑特征

        Returns:
            InferenceResult: 包含后验概率 P_k、高危触发标识以及散度记录
        """
        # 1. 预测标称控制输入 a_nom
        a_nom: float = self.predictor.predict_nominal_acceleration(ego, target)

        # 2. 计算行为散度 D(t)
        # 从 GlobalVehicleState 中安全获取对向车的实际加速度 a
        divergence: float = self.divergence_calc.calculate_divergence(a_nom, target.a)

        # 3. 校验时空冲突并执行贝叶斯/衰减更新
        p_k: float = self.belief_updater.update(divergence, topology.has_potential_conflict)

        # 4. 判断是否突破高危拦截阈值
        is_wall_triggered: bool = (p_k >= self.config.p_critical)

        return InferenceResult(
            p_hidden=p_k,
            is_wall_triggered=is_wall_triggered,
            divergence=divergence
        )


# ==========================================
# 4. 场景测试代码
# ==========================================
def run_demo() -> None:
    print("=== 初始化贝叶斯推断引擎 ===")
    # 设置初始先验为 0.05，高危阈值为 0.75
    engine: InferenceEngine = InferenceEngine(InferenceConfig(p_critical=0.75, p_initial=0.05, eta=0.8))

    # 采用全局标准实例化自车
    ego_state: GlobalVehicleState = GlobalVehicleState.create_car(x=0, y=0, v=5.0)

    # 模拟场景序列 (Frame 1-9)
    # [场景 1]: 对向车正常匀速行驶，无异常减速
    print("\n--- 场景 1: 对向车正常行驶 (Frame 1-3) ---")
    for i in range(1, 4):
        target: GlobalVehicleState = GlobalVehicleState.create_truck(x=10, y=20, a=-0.1)  # 轻微波动的正常驾驶
        topology: BlindZoneTopology = BlindZoneTopology(has_potential_conflict=True)
        res: InferenceResult = engine.step(ego_state, target, topology)
        print(f"Frame {i}: a={target.a: .1f}, 散度={res.divergence:.2f}, "
              f"隐性概率 P_k={res.p_hidden:.3f}, I_wall={res.is_wall_triggered}")

    # [场景 2]: 对向车突然急刹车 (提供强烈观测证据，推断盲区有目标)
    print("\n--- 场景 2: 对向车突然急刹车 (Frame 4-6) ---")
    for i in range(4, 7):
        target: GlobalVehicleState = GlobalVehicleState.create_truck(x=10, y=10, a=-3.5)  # 强烈制动
        topology: BlindZoneTopology = BlindZoneTopology(has_potential_conflict=True)
        res: InferenceResult = engine.step(ego_state, target, topology)
        print(f"Frame {i}: a={target.a: .1f}, 散度={res.divergence:.2f}, "
              f"隐性概率 P_k={res.p_hidden:.3f}, I_wall={res.is_wall_triggered}")

    # [场景 3]: 对向车驶离盲区威胁范围，概率应逐渐平滑回落至先验基线 0.05
    print("\n--- 场景 3: 时空冲突解除，概率向先验基线平滑衰减 (Frame 7-10) ---")
    for i in range(7, 11):
        target: GlobalVehicleState = GlobalVehicleState.create_truck(x=10, y=-5, a=0.0)
        topology: BlindZoneTopology = BlindZoneTopology(has_potential_conflict=False)  # 离开交集
        res: InferenceResult = engine.step(ego_state, target, topology)
        print(f"Frame {i}: a={target.a: .1f}, 散度={res.divergence:.2f}, "
              f"隐性概率 P_k={res.p_hidden:.3f}, I_wall={res.is_wall_triggered}")

if __name__ == "__main__":
    run_demo()
