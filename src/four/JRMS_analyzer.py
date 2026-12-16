"""
offline_jerk_analyzer.py
离线工程平顺性 (Jerk & JRMS) 分析脚本

基于 PT1 一阶低通滤波器模拟真实的车辆底层执行器延迟，
计算标称加速度与 HOCBF 安全加速度的加加速度 (Jerk) 及其均方根 (JRMS)。
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ==========================================
# SCI 绘图全局规范设置
# ==========================================
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['font.size'] = 12
rcParams['mathtext.fontset'] = 'stix'
rcParams['axes.linewidth'] = 1.2
rcParams['axes.labelweight'] = 'bold'


def pt1_filter(signal: np.ndarray, dt: float, tau: float = 0.1) -> np.ndarray:
    """
    一阶惯性滤波器 (PT1 Filter) 离散化实现
    用于模拟真实的底层执行机构 (制动系统/电机) 响应延迟

    Args:
        signal: 原始离散信号数组 (如高层下发的加速度指令)
        dt: 采样时间间隔 (s)
        tau: 执行器时间常数 (s)，典型值在 0.1 ~ 0.3 之间

    Returns:
        滤波后的物理平滑信号数组
    """
    alpha = dt / (tau + dt)
    filtered = np.zeros_like(signal)

    if len(signal) > 0:
        filtered[0] = signal[0]  # 初始状态对齐

    for i in range(1, len(signal)):
        filtered[i] = alpha * signal[i] + (1 - alpha) * filtered[i - 1]

    return filtered


def analyze_jerk(csv_filepath: str = "simulation_v8_results.csv", tau_actuator: float = 0.1) -> None:
    """
    读取仿真遥测数据，计算滤波后的 Jerk 与 JRMS，并生成对比图表。
    """
    if not os.path.exists(csv_filepath):
        print(f"❌ 错误: 未找到数据文件 '{csv_filepath}'。")
        return

    print(f"📊 正在加载数据: {csv_filepath}...")
    df = pd.read_csv(csv_filepath)

    # 1. 提取时间与原始加速度数据
    t = df['time'].values
    a_nom_raw = df['a_nom'].values
    a_safe_raw = df['a_safe'].values

    # 计算全局平均采样步长 dt
    dt_array = np.diff(t)
    dt = np.mean(dt_array)
    if dt <= 0:
        dt = 0.01  # 默认 100Hz 保护

    print(f"⏱️ 检测到仿真步长 dt = {dt:.4f} s")
    print(f"⚙️ 启用一阶惯性滤波，执行器时间常数 tau = {tau_actuator} s")

    # ==========================================
    # 核心计算逻辑
    # ==========================================
    # 2. 对高频指令信号进行 PT1 滤波，还原真实物理响应
    a_nom_filtered = pt1_filter(a_nom_raw, dt, tau=tau_actuator)
    a_safe_filtered = pt1_filter(a_safe_raw, dt, tau=tau_actuator)

    # 3. 对物理加速度求导，获取 Jerk (加加速度)
    # diff 后数组长度会减 1，时间轴对应偏移半个步长或取右端点
    t_jerk = t[1:]
    jerk_nom = np.diff(a_nom_filtered) / dt
    jerk_safe = np.diff(a_safe_filtered) / dt

    # 4. 计算全局 JRMS (加加速度均方根)
    jrms_nom = np.sqrt(np.mean(jerk_nom ** 2))
    jrms_safe = np.sqrt(np.mean(jerk_safe ** 2))

    print("\n" + "=" * 45)
    print("🎯 工程平顺性分析结果 (JRMS)")
    print("=" * 45)
    print(f">> 规划标称意图 (a_nom) JRMS : {jrms_nom:.3f} m/s^3")
    print(f">> HOCBF 底层干预 (a_safe) JRMS: {jrms_safe:.3f} m/s^3")
    print("=" * 45 + "\n")

    # ==========================================
    # 结果输出与绘图 (SCI 级排版)
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.subplots_adjust(hspace=0.15)

    # --- Subplot 1: 加速度的滤波对比 ---
    ax1.plot(t, a_safe_raw, color='gray', linestyle=':', alpha=0.6, linewidth=1.5, label='Raw Command ($a_{safe}$)')
    ax1.plot(t, a_nom_filtered, color='forestgreen', linestyle='--', linewidth=2.5,
             label=r'Filtered Nominal ($a_{nom}$)')
    ax1.plot(t, a_safe_filtered, color='indigo', linestyle='-', linewidth=2.5, label=r'Filtered Physical ($a_{safe}$)')

    ax1.set_ylabel(r'$\mathrm{Acceleration}\ (\mathrm{m/s^2})$', fontsize=14)
    ax1.legend(loc='lower left', frameon=True, edgecolor='black', ncol=3, fontsize=10)
    ax1.grid(True, linestyle=':', alpha=0.7)
    ax1.set_title('Experiment I: Acceleration & Physical Actuator Response', fontsize=15, fontweight='bold', pad=10)

    # --- Subplot 2: Jerk (加加速度) 曲线 ---
    ax2.plot(t_jerk, jerk_nom, color='lightgreen', linestyle='--', linewidth=2, label='Nominal Jerk')
    ax2.plot(t_jerk, jerk_safe, color='purple', linestyle='-', linewidth=2, label='Actual Jerk (with CBF Shield)')

    ax2.axhline(0, color='black', linewidth=1)
    # 绘制舒适度参考边界带 (例如 ±2.0 m/s^3)
    ax2.fill_between(t_jerk, -2.0, 2.0, color='gray', alpha=0.15, label=r'Comfort Zone ($\pm 2.0\ \mathrm{m/s^3}$)')
    ax2.axhline(2.0, color='gray', linestyle='-.', alpha=0.8)
    ax2.axhline(-2.0, color='gray', linestyle='-.', alpha=0.8)

    ax2.set_ylabel(r'$\mathrm{Jerk}\ (\mathrm{m/s^3})$', fontsize=14)
    ax2.set_xlabel(r'$\mathrm{Time}\ (\mathrm{s})$', fontsize=14)
    ax2.legend(loc='upper right', frameon=True, edgecolor='black', ncol=2, fontsize=10)
    ax2.grid(True, linestyle=':', alpha=0.7)

    # 标出突发切入的时间点，与之前 TTC 图像对齐
    cut_in_time = 1.77  # 这个数值来自我们跑出来的 Min-TTC 极值时刻
    ax1.axvline(cut_in_time, color='darkred', linestyle='--', alpha=0.6)
    ax2.axvline(cut_in_time, color='darkred', linestyle='--', alpha=0.6)
    ax2.text(cut_in_time + 0.1, ax2.get_ylim()[1] * 0.8, 'Critical E-bike Cut-in', color='darkred', fontsize=11,
             fontstyle='italic')

    plt.tight_layout()
    output_img = "offline_jerk_analysis.pdf"
    plt.savefig(output_img, format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig(output_img.replace('.pdf', '.png'), format='png', dpi=300, bbox_inches='tight')

    print(f"📈 高清验证图表已保存至: {output_img} (及 PNG 格式)")
    plt.show()


if __name__ == "__main__":
    analyze_jerk("simulation_v5_apf_results.csv", tau_actuator=0.1)