"""Headless figures and explicit scope report for the original planner bridge."""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
from datasets.jh_online_rendering import setup,base_geometry,patch


def render(out,scene,task,result,env=None):
    out=Path(out);plt=setup();plans=result['plans'];states=result['states'];controls=result['controls']
    contact_ids={str(c['original_id']) for c in result['contacts']}
    important_ids={'257','266','284'}|contact_ids
    fig,axes=plt.subplots(1,2,figsize=(15,8),constrained_layout=True)
    selected_indices=np.unique(np.linspace(0,max(0,len(plans)-1),min(5,len(plans))).astype(int))
    xy=np.array([[r['x_m'],r['y_m']] for r in states])
    when=result['summary']['terminal_original_time_s']
    from datasets.jh_closed_loop_scene import ReplayEnvironment
    from planning_control.controlled_ego_336 import EgoState
    if env is None:
        excluded=result['summary'].get('excluded_background_original_ids',[])
        if excluded:
            from datasets.jh_background_ablation import FixedIdAblationEnvironment
            env=FixedIdAblationEnvironment(scene,'276',excluded)
        else:env=ReplayEnvironment(scene,'276')
    for ax in axes:
        base_geometry(ax,scene,task)
        for j,i in enumerate(selected_indices):
            plan=plans[int(i)];candidate=plan['candidates'][plan['selected_candidate_id']]
            q=np.array(candidate['states'])
            ax.plot(q[:,0],q[:,1],color='#40a5ab',alpha=.5,lw=1.,label='原NLP代表性重规划（探索）' if j==0 else None)
            backup=np.array(plan['candidates'][1]['states'])
            ax.plot(backup[:,0],backup[:,1],color='#8768a3',alpha=.3,lw=.8,ls=':',label='同次优化后备候选' if j==0 else None)
        ax.plot(xy[:,0],xy[:,1],color='#086bc0',lw=2.2,label='受控自车实际动力学轨迹')
        for oid,poly,_ in env.collision_background(float(when)):
            color={'257':'#e4942f','266':'#d34243','284':'#6f42a1'}.get(oid,'#9f4a9c' if oid in contact_ids else '#b9bfc4')
            patch(ax,poly,fc=color,ec=color,alpha=.55,lw=.5,label=f'{oid} 终止时刻OBB' if oid in important_ids else None)
            if oid in important_ids:ax.text(poly.centroid.x,poly.centroid.y,oid,fontsize=8,clip_on=True)
        end=states[-1]
        body=env.ego_body(EgoState(end['x_m'],end['y_m'],end['speed_mps'],end['body_yaw_model_rad']))
        patch(ax,body.polygon,fc='#168bd0',ec='#075a99',alpha=.25,lw=1.4,label='受控自车终止OBB')
        if result['contacts']:
            c=result['contacts'][0];ax.plot(c['intersection_centroid_x_m'],c['intersection_centroid_y_m'],'rx',ms=11,mew=2,label=f"首次重叠 {c['original_id']}")
        ax.legend(fontsize=7,loc='best')
    lo=xy.min(axis=0)-5;hi=xy.max(axis=0)+5
    axes[1].set_xlim(lo[0],hi[0]);axes[1].set_ylim(lo[1],hi[1]);axes[1].set_title('实际运行范围局部检查；灰色为其余真实背景')
    handles,labels=axes[1].get_legend_handles_labels()
    keep=({'受控自车实际动力学轨迹','受控自车终止OBB','原NLP代表性重规划（探索）','同次优化后备候选'}|
          {f'{oid} 终止时刻OBB' for oid in contact_ids}|{f'首次重叠 {oid}' for oid in contact_ids})
    axes[1].legend([h for h,l in zip(handles,labels) if l in keep],[l for l in labels if l in keep],fontsize=7,loc='upper left')
    axes[0].set_title('冻结目标与9米人工假设走廊（非真实道路边界）')
    variant='；移除284的合成消融场景' if result['summary'].get('synthetic_background_ablation') else ''
    fig.suptitle(f"JH01 原规划链接入：固定风险0.25、无HOCBF{variant}\n{result['summary']['termination_reason']}；原始时间 {when:.2f}s")
    fig.savefig(out/'trajectory_integration.png',dpi=150);fig.savefig(out/'trajectory_integration.pdf');plt.close(fig)
    if controls:
        t=np.array([r['simulation_time_s'] for r in controls])
        fig,ax=plt.subplots(3,1,figsize=(12,9),sharex=True,constrained_layout=True)
        for key,label in [('selected_acceleration_mps2','选中优化加速度'),('tracker_acceleration_mps2','二维跟踪输出'),
                          ('policy_acceleration_mps2','策略控制输出'),('actual_acceleration_mps2','最终执行加速度')]:
            ax[0].plot(t,[r[key] for r in controls],label=label,lw=1.1)
        ax[0].set_ylabel('纵向加速度 / m/s²');ax[0].legend(fontsize=8)
        ax[1].plot(t,[r['selected_motion_rate_radps'] for r in controls],label='优化运动航向角速度')
        ax[1].plot(t,[r['motion_rate_realizable_radps'] for r in controls],label='映射后可执行运动航向角速度')
        ax[1].plot(t,[r['after_state']['omega'] for r in controls],label='实际车身横摆角速度',ls=':')
        ax[1].set_ylabel('角速度 / rad/s');ax[1].legend(fontsize=8)
        ax[2].plot(t,[r['after_state']['v'] for r in controls],label='执行后速度')
        ax[2].plot(t,[r['reference_speed_mps'] for r in controls],label='选中轨迹速度参考',ls='--')
        ax[2].set_ylabel('速度 / m/s');ax[2].set_xlabel('仿真时间 / s');ax[2].legend(fontsize=8)
        for a in ax:a.grid(alpha=.2)
        fig.suptitle('规划 → 策略控制 → 物理执行；HOCBF和恢复分支关闭'+variant)
        fig.savefig(out/'control_lineage.png',dpi=150);plt.close(fig)
    report(out,result)


def render_saved(out):
    """Layout/report refresh from saved logs; no planning or simulation."""
    import csv,gzip
    from scripts.run_jh01_closed_loop_comparison import make_scene,load
    out=Path(out);actual=load(out/'frozen_config.json');scene,_,_,_,_=make_scene(actual['baseline'])
    def lines(name):
        with gzip.open(out/name,'rt',encoding='utf-8') as f:return [json.loads(v) for v in f]
    def rows(name):
        with (out/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    states=rows('states.csv')
    for r in states:
        for key in ('x_m','y_m','speed_mps','body_yaw_model_rad'):r[key]=float(r[key])
    contacts=rows('first_contacts.csv')
    for r in contacts:
        for key in ('intersection_centroid_x_m','intersection_centroid_y_m'):r[key]=float(r[key])
    render(out,scene,load(out/'frozen_task.json'),dict(summary=load(out/'summary.json'),states=states,
        contacts=contacts,controls=lines('execution_steps.jsonl.gz'),plans=lines('planning_cycles.jsonl.gz')))


def report(out,result):
    s=result['summary'];tm=s['timing'];out=Path(out)
    if s.get('synthetic_background_ablation'):
        (out/'report.md').write_text('# 移除284的合成消融场景\n\n最近8对象规则、控制与目标保持。仅原始ID284被固定排除，其他116名背景继续原始回放。详细结果、完整背景基线对照及限制见remove284_report.md；这不是原始完整交通场景的安全结论。\n',encoding='utf-8')
        return
    if result['plans'] and result['plans'][0].get('nlp_selection'):
        (out/'report.md').write_text('# JH01 最近8对象：固定风险、无HOCBF\n\n本版本仅将NLP输入限定为最近8个合法对象；完整观测、策略和全背景碰撞评价保留。独立验收、实测结果、限制及复现命令见nearest8_report.md；逐周期选择与换槽见object_selection.csv和object_slots.csv。\n',encoding='utf-8')
        return
    text=f'''# JH01原规划链适配验证：固定风险、无HOCBF

仅一次名义JH/C00021（276—257—266），原276移出背景，117名其他背景完整保留，包括284。独立目录不覆盖原398或既有JH成果。HOCBF、HOCBF不可行恢复、旧风险推断均未接入；未运行其他方法或敏感性。

## 实际调用链与适配范围

原 `GameTheoreticPlanner.plan` → 原 `CasadiGameSolver.solve` → 原两分支NLP（探索/后备） → 独立二维策略跟踪适配 → 原 `rate_limit_acceleration` → 物理转角/速率/加速度边界 → 原 `propagate`/`step_global_vehicle_state`。原共享源码不修改。没有用此前交叉熵演示规划器替代原NLP。

必要新增适配：原NLP单静态显式点势场被相同权重的全部合法CV预测势场替换；原其余代价、共享前缀等式、控制边界、热启动和失败制动序列保留。无对象时不再向世界原点注入假显式目标。候选全轮廓/走廊检查仅诊断；成功时仍按旧实现执行探索首段，后备共同优化且前5步相同。没有新增“安全候选已保证”的选择规则。

原策略只有纵向规则且名义模式可能覆盖优化加速度。本轮明确增加选中轨迹的加速度前馈、速度/位置反馈；旧hidden-only速度策略的参考改为选中轨迹速度。原显式策略是单目标接口，仅接收合法观测或历史CV得到的指定266；其他对象仍参加多对象NLP/CV预测和全部背景OBB评价。没有将远处任意VRU的谨慎标志替代指定目标。保留266合法CV停止/谨慎规则；clear后返回选中轨迹，不返回独立固定速度规则。新增运动方向/横向位置跟踪和角速度→转角映射。这些属于接口适配，不能称作398控制代码原封不动移植。

## 状态、输入、时间与目标

JH位置米、速度m/s、加速度m/s²、角度rad；Angle仍为运动方向代理，尺寸仍为模板。初态沿用147.36s，历史只有147.32s一帧，未观测到266历史，不能伪造预热。

JH状态位置是几何中心，phi是模型车身朝向、beta是运动方向偏差；传给原NLP的phi=phi_body+beta。NLP控制omega是运动航向角速度；JH转角delta和转角速率均不与omega混用。每步求解 beta_next-beta+dt*v_next/lr*sin(beta_next)=dt*omega_requested，再反算delta，随后遵守原车辆边界。零速无需除以v，不能原地改变车身朝向。原NLP与自行车存在模型差异，实际状态每次回传重规划。

固定p_hidden=0.25；不经过旧推断。合法对象来自ControllerInput的当前可见测量及最多4秒的历史CV传播。NLP网格0.1s、3秒时域，规划周期0.2s；感知使用真实0.04s时间戳；控制/积分/OBB评价0.01s。固定周期调用不等于实时认证；未模拟计算延迟。耗时包括相应调用内计算和诊断，规划进程耗时与IPC耗时分别保存，绘图/文件写入不计入规划时间。

目标直接复制既有冻结配置；175.24–176.44s仅为目标提取来源，不是到达时间窗。9米人工走廊几何完全复用。静态软引导截到目标在原空间线上的投影，无横向等式锁定。原始交汇区域仅作离线任务完成评价和绘图，未传入风险预测。隐风险支撑点为引导线上前方6米的显式工程假设、d_los=50m，不是隐藏266位置/未来或实测盲区边界。

## 实际结果

|项目|结果|
|---|---|
|终止原因|{s['termination_reason']}|
|任务完成|{s['task_completed']}|
|终止原始/仿真时间|{s['terminal_original_time_s']:.6f} / {s['terminal_simulation_time_s']:.6f}s|
|首次重叠对象|{s['first_contact_original_id']}|
|首次重叠原始/仿真时间|{s['first_contact_original_time_s']} / {s['first_contact_simulation_time_s']}|
|目标266最小模板OBB间距|{s['target266_minimum_obb_gap_m']}m|
|全部背景最小模板OBB间距|{s['minimum_all_background_obb_gap_m']}m|
|规划/执行/感知次数|{s['planning_cycles']} / {s['control_steps']} / {s['perception_cycles']}|
|NLP失败次数|{s['solver_failure_cycles']}|
|规划超过0.2秒预算次数|{s['planner_deadline_misses']}|
|策略覆盖二维跟踪输出步数|{s['policy_override_steps']}|
|候选几何诊断不通过周期|{s['selected_candidate_diagnostic_infeasible_cycles']}|
|规划均值/P95/最大|{tm['planning']['mean_ms']} / {tm['planning']['p95_ms']} / {tm['planning']['max_ms']}ms|
|NLP均值/P95/最大|{tm['original_nlp']['mean_ms']} / {tm['original_nlp']['p95_ms']} / {tm['original_nlp']['max_ms']}ms|
|HOCBF/恢复/旧推断调用|0 / 0 / 0|

重叠按每0.01秒检查未膨胀模板OBB交集面积>1e-6m²，非连续时间精确接触；首次重叠立即终止。未完成时通过时间为空，不以结束时刻替代。背景不反应，尺寸/中心/朝向仍是已有模型假设，不作行为因果或安全保证。

## 文件与复现

frozen_config.json/frozen_task.json冻结全部配置与源哈希；participant_roles.csv保留全部身份；planning_cycles.jsonl.gz保留原优化初态、风险、合法CV、两候选完整状态/控制及求解信息；execution_steps.jsonl.gz/CSV保留选中参考、策略/执行、限幅及前后状态；controller_inputs.jsonl.gz保留白名单；states.csv、first_contacts.csv、background_consistency.csv供独立复算。validation.json单独报告接口与任务成败。

```powershell
& .\\.venv-sind-commonroad\\Scripts\\python.exe scripts/run_jh01_legacy_planner_integration.py --output-dir outputs/jh01_legacy_planner_integration_recheck
& .\\.venv-sind-commonroad\\Scripts\\python.exe scripts/validate_jh01_legacy_planner_integration.py --output-dir outputs/jh01_legacy_planner_integration_recheck
```

若目录存在，使用程序打印的新后缀路径验证。数据/执行在既有Python3.12环境，原CasADi/Numba优化在既有C:/Anaconda/python.exe（通过严格JSON白名单），未安装/升级依赖。本轮停在第2步。
'''
    (out/'report.md').write_text(text,encoding='utf-8')
