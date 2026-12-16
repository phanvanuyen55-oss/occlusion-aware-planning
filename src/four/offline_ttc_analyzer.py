"""
offline_ttc_analyzer.py
离线 TTC (Time-to-Collision) 计算与验证脚本

基于向量化运算处理高频轨迹数据，分析自车(Ego)与电瓶车(E-bike)之间的极端冲突指标。
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 车辆静态尺寸配置 (单位: 米)
# ==========================================
EGO_LENGTH: float = 4.8
EGO_WIDTH: float = 1.8
EBIKE_LENGTH: float = 1.8
EBIKE_WIDTH: float = 0.8


def analyze_ttc(csv_filepath: str = "simulation_v8_results.csv") -> None:
    """
    读取仿真遥测数据，使用向量化操作计算 TTC 并生成验证图表。
    """
    # 1. 检查文件是否存在
    if not os.path.exists(csv_filepath):
        print(f"❌ 错误: 未找到数据文件 '{csv_filepath}'。请确保仿真已跑完并正确导出。")
        return

    print(f"📊 正在加载数据: {csv_filepath}...")
    df = pd.read_csv(csv_filepath)

    # 提取时间轴与状态量 (转换为 Numpy 数组以加速运算)
    t = df['time'].values

    x_ego = df['ego_x'].values
    y_ego = df['ego_y'].values
    phi_ego = df['ego_phi'].values
    v_ego = df['v_ego'].values

    x_ebike = df['ebike_x'].values
    y_ebike = df['ebike_y'].values
    phi_ebike = df['ebike_phi'].values
    v_ebike = df['v_ebike'].values

    # ==========================================
    # 核心计算逻辑 (Numpy 向量化运算)
    # ==========================================

    # 2. 计算两车质心距 D(t)
    dx = x_ebike - x_ego
    dy = y_ebike - y_ego
    D = np.sqrt(dx ** 2 + dy ** 2)

    # 避免后续除以 0 的极小值保护
    D_safe = np.where(D < 1e-6, 1e-6, D)

    # 3. 计算连线方向单位向量 (由 Ego 指向 E-bike)
    ux = dx / D_safe
    uy = dy / D_safe

    # 4. 计算两车在全局坐标系下的速度分量
    vx_ego = v_ego * np.cos(phi_ego)
    vy_ego = v_ego * np.sin(phi_ego)

    vx_ebike = v_ebike * np.cos(phi_ebike)
    vy_ebike = v_ebike * np.sin(phi_ebike)

    # 5. 将速度投影至连线方向，求出相对接近速度 v_rel(t)
    # 投影公式: v_proj = vx * ux + vy * uy
    # 相对速度: Ego 投影速度 - Ebike 投影速度 (正值代表正在相互接近)
    proj_v_ego = vx_ego * ux + vy_ego * uy
    proj_v_ebike = vx_ebike * ux + vy_ebike * uy
    v_rel = proj_v_ego - proj_v_ebike

    # 6. 扣除车辆包围盒，计算有效物理距离 D_edge(t)
    # 针对侧向切入场景：Ego 的车头 (L_ego/2) 接近 Ebike 的侧面 (W_ebike/2)
    D_edge = D - (EGO_LENGTH / 2.0) - (EBIKE_WIDTH / 2.0)

    # 7. 计算最终 TTC
    # 初始化 TTC 数组为极大值 10.0
    ttc = np.full_like(D, 10.0)

    # 构建布尔掩码条件：D_edge > 0 且 v_rel > 0.1
    valid_mask = (D_edge > 0) & (v_rel > 0.1)

    # 利用掩码一次性计算所有满足条件帧的 TTC
    ttc[valid_mask] = D_edge[valid_mask] / v_rel[valid_mask]

    # ==========================================
    # 结果输出与绘图
    # ==========================================

    # 查找全局最小 TTC 及其对应时间
    min_ttc = np.min(ttc)
    min_idx = np.argmin(ttc)
    min_t = t[min_idx]

    print("\n" + "=" * 40)
    print("🎯 离线分析计算完成")
    print("=" * 40)
    if min_ttc >= 10.0:
        print(">> 仿真过程中未发生高危接近 (TTC 均大于等于 10.0s)")
    else:
        print(f">> 全局最小 TTC (Min-TTC): {min_ttc:.3f} s")
        print(f">> 发生该极值的时间点 (t): {min_t:.2f} s")
        print(f">> 该时刻物理边界距离: {D_edge[min_idx]:.3f} m")
        print(f">> 该时刻相对接近速度: {v_rel[min_idx]:.3f} m/s")
    print("=" * 40 + "\n")

    # 绘制验证图
    plt.figure(figsize=(10, 5))

    # 绘制 TTC 曲线，为了视觉清晰，超出 10 的部分可以被顶部的图表边缘切掉
    plt.plot(t, ttc, color='darkred', linewidth=2.5, label='Ego-to-Ebike TTC')

    # 标注最小值点
    if min_ttc < 10.0:
        plt.scatter([min_t], [min_ttc], color='gold', edgecolor='black', s=100, zorder=5)
        plt.annotate(f'Min TTC: {min_ttc:.2f}s\n@ t={min_t:.2f}s',
                     xy=(min_t, min_ttc),
                     xytext=(min_t + 0.5, min_ttc + 1.0),
                     arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6),
                     fontsize=10, fontweight='bold',
                     bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="black", lw=1, alpha=0.8))

    # 绘制 1.5s 常见警戒线
    plt.axhline(y=1.5, color='orange', linestyle='--', linewidth=1.5, label='Warning Threshold (1.5s)')

    plt.title("Offline Time-to-Collision (TTC) Analysis", fontsize=14, fontweight='bold')
    plt.xlabel("Time [s]", fontsize=12)
    plt.ylabel("TTC [s]", fontsize=12)
    plt.ylim(0, 10.5)
    plt.xlim(t[0], t[-1])
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='upper right')

    plt.tight_layout()
    output_img = "offline_ttc_check.png"
    plt.savefig(output_img, dpi=300)
    print(f"📈 验证图表已保存至: {output_img}")
    plt.close()


if __name__ == "__main__":
    # 运行分析脚本
    analyze_ttc()