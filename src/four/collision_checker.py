import numpy as np
from common_types_v1 import GlobalVehicleState


class CollisionChecker:
    """
    独立的 2D 纯几何碰撞检测工具类。
    利用分离轴定理 (SAT) 及矩阵投影优化，快速计算两辆有向包围盒 (OBB) 的干涉状态。
    非常适合在 100Hz 甚至更高频率的控制层中进行高频调用。
    """
    # 极小值容差，用于吸收极度平行或垂直状态下的浮点数精度误差，确保数值安全
    EPSILON = 1e-8

    @staticmethod
    def check_collision(veh1: GlobalVehicleState, veh2: GlobalVehicleState) -> bool:
        """
        判断两个车辆的 OBB 是否发生物理重叠。

        工作原理:
        根据分离轴定理(SAT)，两凸包不相交的充要条件是存在一条轴线，使得两者在上面的投影不重叠。
        对于两个 OBB，这 4 条潜在分离轴就是两车各自的局部 X 轴和 Y 轴。
        本方法通过矩阵运算，一次性将中心平移向量映射到这 4 条轴上，并与半长/半宽的投影和进行比对。
        """
        # 1. 计算两车几何中心平移向量
        # T: 指向从 veh1 中心到 veh2 中心的向量
        T = np.array([veh2.x - veh1.x, veh2.y - veh1.y], dtype=np.float64)

        # 2. 计算包围盒的半长(X方向)和半宽(Y方向)
        h1 = np.array([veh1.length * 0.5, veh1.width * 0.5], dtype=np.float64)
        h2 = np.array([veh2.length * 0.5, veh2.width * 0.5], dtype=np.float64)

        # 3. 构造局部坐标系的单位方向矩阵
        # 行向量分别代表 OBB 的局部 X 轴 (车头方向) 和 局部 Y 轴 (侧向)
        c1, s1 = np.cos(veh1.phi), np.sin(veh1.phi)
        A = np.array([
            [c1, s1],  # veh1_x_axis
            [-s1, c1]  # veh1_y_axis
        ], dtype=np.float64)

        c2, s2 = np.cos(veh2.phi), np.sin(veh2.phi)
        B = np.array([
            [c2, s2],  # veh2_x_axis
            [-s2, c2]  # veh2_y_axis
        ], dtype=np.float64)

        # 4. 计算两个局部坐标系之间的旋转映射绝对值矩阵 R
        # R 的元素代表了另一个坐标系的轴投射到当前坐标系轴上的余弦值的绝对值
        # 加上 EPSILON 提供数值保护，防止边缘相切或完全平行时的浮点计算假象
        R = np.abs(A @ B.T) + CollisionChecker.EPSILON

        # 5. 将中心平移向量投影到各自的局部坐标系下
        t_A = np.abs(A @ T)  # T 在 veh1 局部坐标系的投影长度
        t_B = np.abs(B @ T)  # T 在 veh2 局部坐标系的投影长度

        # 6. 执行分离轴测试 (Separating Axis Test)
        # 轴组 A: veh1 的局部 X 轴和 Y 轴
        # 如果在 veh1 的任意一个局部轴上，中心距的投影大于 两车半尺寸投影之和，则存在分离轴
        if np.any(t_A > h1 + R @ h2):
            return False

        # 轴组 B: veh2 的局部 X 轴和 Y 轴
        # 如果在 veh2 的任意一个局部轴上，中心距的投影大于 两车半尺寸投影之和，则存在分离轴
        if np.any(t_B > h2 + R.T @ h1):
            return False

        # 如果 4 条轴上投影均有重叠，则发生物理碰撞
        return True