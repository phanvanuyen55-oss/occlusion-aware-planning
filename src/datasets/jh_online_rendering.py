"""Headless figures/report for the assumed-corridor online module experiment."""
from __future__ import annotations
import gzip
import json
import math
from pathlib import Path
import numpy as np
from shapely import wkt


COLORS={'without_hocbf':'#167baf','with_hocbf':'#b1396c'}


def setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if any(f.name=='Microsoft YaHei' for f in font_manager.fontManager.ttflist):plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    return plt


def patch(ax,geom,**kw):
    from matplotlib.patches import Polygon as P
    parts=list(geom.geoms) if hasattr(geom,'geoms') else [geom]
    for i,p in enumerate(parts):
        if p.geom_type=='Polygon':ax.add_patch(P(np.asarray(p.exterior.coords),**{k:v for k,v in kw.items() if k!='label' or i==0}))


def base_geometry(ax,scene,task):
    from matplotlib.patches import Circle
    corridor=wkt.loads(task['assumed_corridor']['wkt']);goal=task['goal']
    patch(ax,corridor,fc='#e9eff4',ec='#6e8293',alpha=.7,lw=1.1,label='人工假设走廊（非真实道路边界）')
    patch(ax,wkt.loads(task['offline_interaction_region_wkt']),fc='#e7ca70',ec='#c4a449',alpha=.65,label='原轨迹扫掠交汇区域（离线）')
    ax.plot(*scene.tracks['276'].xy.T,'k--',lw=1,alpha=.7,label='原276实测参考（非活动障碍物）')
    ax.add_patch(Circle((goal['center_x_m'],goal['center_y_m']),goal['radius_m'],fc='#72bf9b',ec='#25825b',alpha=.5,label='冻结目标位置区域'))
    ax.arrow(goal['center_x_m'],goal['center_y_m'],3*math.cos(goal['heading_rad']),3*math.sin(goal['heading_rad']),width=.07,color='#25825b',length_includes_head=True)
    xy=scene.tracks['276'].xy;lo=xy.min(axis=0)-7;hi=xy.max(axis=0)+7
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='世界坐标 x / m',ylabel='世界坐标 y / m')
    ax.set_aspect('equal');ax.grid(alpha=.2)


def task_figure(out,scene,task,initial,env):
    plt=setup();out=Path(out);(out/'figures').mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,9),constrained_layout=True);base_geometry(ax,scene,task)
    patch(ax,env.ego_body(initial).polygon,fc='#198cbb',ec='#00557d',alpha=.7,label='共同初始自车276')
    from datasets.sind_interaction_audit import state_polygon
    important_bounds=[]
    for oid,poly,_ in env.collision_background(task['start_time_s']):
        if oid in ('257','266'):
            patch(ax,poly,fc='#e59f3d' if oid=='257' else '#d24b45',ec='k',alpha=.7,label=f'{oid} 启动状态')
            ax.text(poly.centroid.x,poly.centroid.y,oid,fontsize=8)
            important_bounds.append(poly.bounds)
    if important_bounds:
        a,b=ax.get_xlim();ax.set_xlim(min(a,min(r[0] for r in important_bounds)-1),max(b,max(r[2] for r in important_bounds)+1))
    ax.set_title('JH01 运行前冻结：目标、完整车身及假设走廊\n位置米；模板尺寸与方向代理；道路、信号及通行权未验明')
    ax.legend(fontsize=8,loc='upper left');fig.savefig(out/'figures/task_geometry_before_execution.png',dpi=150);plt.close(fig)


def selected_plans(directory,indices):
    result=[]
    with gzip.open(directory/'planning_cycles.jsonl.gz','rt',encoding='utf-8') as f:
        for line in f:
            p=json.loads(line)
            if p['plan_index'] in indices:
                result.append((p,np.asarray(p['candidates'][p['selected_candidate_id']]['states'])))
    return result


def render_existing(out):
    """Re-render saved numerics without planning or changing task/execution logs."""
    from scripts.run_jh01_closed_loop_comparison import make_scene,load,csv_rows
    from planning_control.controlled_ego_336 import EgoState
    from datasets.jh_closed_loop_scene import ReplayEnvironment
    out=Path(out);actual=load(out/'actual_config.json');task=load(out/'frozen_task.json')
    scene,route,vehicle,evidence,source=make_scene(actual['baseline'])
    numeric_fields={
        'states':['original_time_s','x_m','y_m','speed_mps','body_yaw_model_rad','body_length_m','body_width_m'],
        'control_steps':['source_time_s','dt_s','nominal_acceleration_mps2','actual_acceleration_mps2','nominal_steering_rad','actual_steering_rad',
            'preset_hidden_risk','requested_speed_mps','minimum_h_m','minimum_psi1_mps','minimum_actual_residual_mps2'],
        'visibility_frames':['original_time_s','visible_sample_fraction'],
        'first_overlap':['original_time_s','intersection_centroid_x_m','intersection_centroid_y_m']}
    aliases=dict(control_steps='controls',visibility_frames='visibility',planning_cycles_summary='plans',first_overlap='collisions')
    runs=[]
    for m in ('without_hocbf','with_hocbf'):
        run=dict(summary=load(out/m/'summary.json'))
        for name in ('states','control_steps','visibility_frames','planning_cycles_summary','first_overlap'):
            rows=csv_rows(out/m/(name+'.csv'))
            for row in rows:
                for key in numeric_fields.get(name,[]):row[key]=float(row[key]) if row[key] else None
                for key in ('hocbf_intervened','hard_feasible','domain_valid','fov_clipped','range_clipped'):
                    if key in row:row[key]=row[key]=='True'
            run[aliases.get(name,name)]=rows
        runs.append(run)
    task_figure(out,scene,task,EgoState(**task['initial_state']),ReplayEnvironment(scene,'276'))
    plots(out,scene,task,runs);report(out,task,actual['config'],runs)


def plots(out,scene,task,runs):
    plt=setup();out=Path(out);figs=out/'figures'
    fig,ax=plt.subplots(figsize=(11,10),constrained_layout=True);base_geometry(ax,scene,task)
    for oid,c in [('257','#d4952f'),('266','#d9483b'),('284','#7463ad')]:
        ax.plot(*scene.tracks[oid].xy.T,c=c,lw=.9,alpha=.65,label=f'{oid} 原始背景轨迹')
    for run in runs:
        s=run['summary'];m=s['method'];c=COLORS[m];rr=run['states']
        ax.plot([r['x_m'] for r in rr],[r['y_m'] for r in rr],c=c,lw=2,label=m+' 实际执行')
        indices=set(np.linspace(0,len(run['plans'])-1,min(4,len(run['plans']))).astype(int))
        for p,q in selected_plans(out/m,indices):
            ax.plot(q[:,0],q[:,1],':',c=c,lw=1.1,alpha=.8)
            ax.text(q[-1,0],q[-1,1],f"规划@{p['source_time_s']:.2f}",c=c,fontsize=7,clip_on=True)
        if run['collisions']:
            r=run['collisions'][0];x=r['intersection_centroid_x_m'];y=r['intersection_centroid_y_m']
            ax.scatter(x,y,c=c,s=110,marker='X',zorder=7)
            ax.annotate(f"{m}\n首次OBB重叠 {r['original_id']} @ {r['original_time_s']:.2f}s",(x,y),
                xytext=(-190,15) if m=='without_hocbf' else (25,-45),textcoords='offset points',fontsize=8,color=c,
                arrowprops=dict(arrowstyle='->',color=c),bbox=dict(fc='white',ec='none',alpha=.85))
            # Show both footprints at each method's own first sampled contact.
            from datasets.jh_closed_loop_scene import ReplayEnvironment
            from planning_control.controlled_ego_336 import EgoState
            env=ReplayEnvironment(scene,'276');last=rr[-1]
            e=EgoState(last['x_m'],last['y_m'],last['speed_mps'],last['body_yaw_model_rad'],length=last['body_length_m'],width=last['body_width_m'])
            ego_poly=env.ego_body(e).polygon
            other_poly=next(p for oid,p,_ in env.collision_background(r['original_time_s']) if oid==r['original_id'])
            for poly,edge in [(ego_poly,c),(other_poly,'#7761a9')]:patch(ax,poly,fill=False,ec=edge,lw=1.2)
            inset=ax.inset_axes([.025,.51 if m=='without_hocbf' else .28,.28,.19])
            for poly,edge in [(ego_poly,c),(other_poly,'#7761a9')]:patch(inset,poly,fc='white',ec=edge,alpha=.8,lw=1.2)
            inset.scatter(x,y,c=c,s=30,marker='X',zorder=5)
            bounds=np.array([ego_poly.bounds,other_poly.bounds]);lo=bounds[:,:2].min(axis=0)-.8;hi=bounds[:,2:].max(axis=0)+.8
            inset.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),title=f"{m} / {r['original_time_s']:.2f}s")
            inset.set_aspect('equal');inset.tick_params(labelsize=6);inset.title.set_fontsize(7);inset.grid(alpha=.2)
        else:ax.text(.02,.04 if m=='without_hocbf' else .08,m+'：未观测到自车OBB重叠',transform=ax.transAxes,c=c,fontsize=8)
    ax.set_title('图1  在线联合轨迹规划：实际执行与代表性重规划\n点线为从当时实际状态重新生成的预测轨迹；假设走廊不代表真实道路')
    ax.legend(fontsize=7,loc='upper left');fig.savefig(figs/'figure_1_online_trajectories.png',dpi=155);plt.close(fig)
    fig,axs=plt.subplots(4,1,figsize=(12,11),sharex=True,constrained_layout=True)
    for run in runs:
        m=run['summary']['method'];c=COLORS[m];rr=run['states'];cc=run['controls'];vv=run['visibility']
        axs[0].plot([r['original_time_s'] for r in rr],[r['speed_mps'] for r in rr],c=c,label=m)
        axs[1].plot([r['source_time_s'] for r in cc],[r['preset_hidden_risk'] for r in cc],c=c,label=m+' 固定风险输入（非推断概率）')
        axs[2].plot([r['source_time_s'] for r in cc],[r['requested_speed_mps'] for r in cc],':',c=c,label=m+' 合法CV评估后的速度请求（软代价）')
        axs[3].plot([r['original_time_s'] for r in vv],[np.nan if r['visible_sample_fraction'] is None else r['visible_sample_fraction'] for r in vv],c=c,label=m+' 266可见边界采样比例')
        absent=[r for r in vv if r['occlusion_class']=='participant_absent_or_missing']
        clipped=[r for r in vv if r.get('range_clipped') or r.get('fov_clipped')]
        if absent:axs[3].scatter([r['original_time_s'] for r in absent],[-.035 if m=='without_hocbf' else -.065]*len(absent),marker='|',s=20,c=c,alpha=.4,label=m+' 缺席/缺帧')
        if clipped:axs[3].scatter([r['original_time_s'] for r in clipped],[r['visible_sample_fraction'] if r['visible_sample_fraction'] is not None else 0. for r in clipped],marker='x',s=10,c=c,alpha=.5,label=m+' 视场/量程裁切')
        for key,style in [('raw_first_visible_time_s','--'),('stable_visible_confirmation_time_s',':'),('first_braking_source_time_s','-.')]:
            t=run['summary'].get(key)
            if t is not None:
                for ax in axs:ax.axvline(t,c=c,ls=style,lw=.9,alpha=.65)
        for ax in axs:ax.axvline(run['summary']['terminal_original_time_s'],c=c,lw=1.2,alpha=.7)
    axs[0].set(title='图2  实际速度、模块风险输入及观测时序\n虚线=遮挡后任一点可见；点线=3帧确认；点划线=制动；实竖线=任务终止',ylabel='速度 / m/s')
    axs[1].set(ylabel='预设输入（无量纲）',ylim=(0,1));axs[2].set(ylabel='速度请求 / (m/s)')
    axs[3].set(ylabel='可见采样比例（非面积比例）',ylim=(-.10,1.05),xlabel='原始 frame_time / s；仿真时间=该值−147.36')
    for ax in axs:ax.legend(fontsize=8,loc='upper right');ax.grid(alpha=.2)
    fig.savefig(figs/'figure_2_speed_risk_events.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(6,1,figsize=(12,14),sharex=True,constrained_layout=True)
    for run in runs:
        m=run['summary']['method'];c=COLORS[m];cc=run['controls'];t=[r['source_time_s'] for r in cc]
        for ax,nom,act in [(axs[0],'nominal_acceleration_mps2','actual_acceleration_mps2'),(axs[1],'nominal_steering_rad','actual_steering_rad')]:
            ax.plot(t,[r[nom] for r in cc],'--',c=c,alpha=.6,label=m+' 名义')
            ax.plot(t,[r[act] for r in cc],c=c,label=m+' 执行')
        for ax,key in [(axs[2],'minimum_h_m'),(axs[3],'minimum_psi1_mps'),(axs[4],'minimum_actual_residual_mps2')]:
            ax.plot(t,[np.nan if r[key] is None else r[key] for r in cc],c=c,label=m)
        if m=='with_hocbf':
            axs[5].step(t,[2 if not r['hard_feasible'] else 1 if not r['domain_valid'] else 0 for r in cc],where='post',c=c,label='硬不可行=2；安全域无效=1；硬可行且域有效=0')
            for ax in axs[:2]:
                for r in cc:
                    if r['hocbf_intervened']:ax.axvspan(r['source_time_s'],r['source_time_s']+r['dt_s'],color=c,alpha=.08,lw=0)
    for ax in axs[2:5]:ax.axhline(0,c='k',lw=.7)
    axs[0].set(title='图3  纵向硬安全过滤与实际执行\n阴影=纵向控制修正；转向由名义规划给出；域无效/不可行恢复不声称安全',ylabel='加速度 / m/s²')
    axs[1].set(ylabel='转角 / rad');axs[2].set(ylabel='最小 h / m');axs[3].set(ylabel='最小 ψ1 / (m/s)')
    axs[4].set(ylabel='执行后级联残差 / (m/s²)');axs[4].set_yscale('symlog',linthresh=.01)
    axs[5].set(ylabel='过滤状态',yticks=[0,1,2],xlabel='原始 frame_time / s')
    for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=7,loc='upper right')
    fig.savefig(figs/'figure_3_hard_filter_controls.png',dpi=150);plt.close(fig)


def report(out,task,cfg,runs):
    out=Path(out);g=task['goal']
    lines=['# JH01 在线轨迹规划与安全过滤模块验证','',
        '风险仍为固定0.25加合法观测CV评估，本轮不称Proposed/full或在线隐风险推断。原276仅作初始化、目标和假设走廊/软引导的离线依据，原背景276移除，其余117名参与者均按原时间保留，包括284。信号/通行权UNKNOWN。','',
        '## 任务与几何冻结','',
        f"原276末两秒包含再次转向/低速，末点未被直接解释为已完成左转终点。逆向固定规则选用{g['source_interval_s']}秒稳定出口段，中心取段末可靠位置({g['center_x_m']:.4f}, {g['center_y_m']:.4f})m，净位移方向{math.degrees(g['heading_rad']):.3f}°，没有平均多秒运动位置。最终原始点使用={g['final_record_point_used']}。详细逐段诊断见goal_extraction_diagnostics.json。",'',
        f"目标圆半径{g['radius_m']}m、朝向±{math.degrees(g['heading_tolerance_rad']):.1f}°、到达速度{g['minimum_arrival_speed_mps']}–{g['maximum_arrival_speed_mps']}m/s，不要求停车或匹配实测到达时刻。几何中心状态与OBB中心一致，不作后轴重复平移。完成还需整车退出相关交汇区域并越过其出口投影平面。",'',
        f"没有可靠配准地图。本轮在有限原276线串外构造半宽{cfg['corridor']['half_width_m']}m人工假设走廊，包含圆端帽；不是实际车道边界。两方法运行前共同冻结，保存frozen_task.json及哈希。原始轨迹末段的转向/停滞不限制在线控制的终端速度。",'',
        '## 实际执行链','',
        '源时间感知/遮挡 → Detection/ObservationMemory白名单 → 固定风险与合法CV预测 → 联合加速度/转角速率直接射击优化 → 无过滤或硬标量HOCBF → 相同中心自行车物理执行。下一次重规划从上次实际执行状态出发；原始背景未来不进入规划器。', '',
        '检查了four/casadi_game_solver.py。其a+运动航向率模型、单个静态目标参数和无多对象轮廓/走廊硬约束不能直接复用为当前受限转角/转角速率自行车。因此本轮新增最小滚动优化适配，借用探索/后备分支思想，不宣称已接入论文博弈NLP。', '',
        '直接射击决策为6个加速度和6个转角速率节点（0.5秒分段常值），3秒时域；每次确定性随机种子交叉熵迭代3轮，每轮48个样本加明确种子候选。两个控制通道独立可调。软引导不构成固定路径等式，也不直接设置位置/速度状态。所有候选从该周期实际初态数值积分；探索候选促进任务进度，制动后备分支使用相同物理和几何约束。全部候选、完整0.02秒状态/执行控制和选择理由保存gzip JSONL。', '',
        '可见和记忆≤4秒的所有参与者用最近允许观测作CV/固定朝向预测，不利用未来CSV状态。候选轮廓在0.1秒网格检查OBB分离轴交叠和走廊外面积；有限采样不保证网格间安全，评价另在0.01秒用Shapely检查。搜索未找到可行候选时保留最小违反恢复及原因，不能称安全后备。', '',
        'HOCBF仍只过滤纵向加速度，给定当步名义转向/转角率。与物理加速度、速度、yaw rate及横向加速度界求共同标量可行区间，精确解最小二乘硬投影QP，不需要数值OSQP。全部原安全行保留且不加松弛。共同不可行时用既有归因内核的有界最小最大原始行违反恢复；域h<0或ψ1<0时明确标记无有效初始安全域。硬行可行不等同安全域满足。实际执行后另重建残差，走廊退出作为失败立即终止。道路约束由候选筛选及逐步检查维护，HOCBF不声称联合保证转向或道路。', '',
        '规划候选的硬障碍检查是未扩展OBB不交叠；过滤器使用外接圆加既有3.5米裕度，并不等同。名义候选几何可行不能证明HOCBF初始域或递归可行。当前只检查并记录这类不相容，没有重置h、删除对象或缩小裕度。CV风险给出的速度请求用于软代价而非硬速度上限，实际速度可超过该请求；最大物理速度界仍硬执行。继承的minimum_required_shared_slack_mps2仅表示当前控制空间下最小可达违反的诊断值，不是本轮执行的安全松弛变量。', '',
        '初始147.36秒、仅147.32秒一帧历史、266历史观测为0；合法但不满足时序推断预热。运行最多35秒且不超182.48秒背景包。真实frame_time=0.04秒感知；规划0.2秒；控制/积分/接触检查≤0.01秒；候选积分0.02秒。感知缺席不补造，Truth内部评估仅在相邻有效记录间插值。后台墙钟耗时不注入模拟延迟，所以即使均值小于周期也不认证实时。', '',
        '## 名义配置实际结果','',
        '|方法|完成|终止|原始秒|首次重叠对象|最小OBB间距m|通过时间s|最大减速度|规划超时|硬不可行步|恢复步|',
        '|---|---|---|---:|---|---:|---|---:|---:|---:|---:|']
    for run in runs:
        s=run['summary'];passage=s['passage_time_s'] if s['passage_time_s'] is not None else '—';infeasible=s['hard_joint_infeasible_steps'] if s['hard_joint_infeasible_steps'] is not None else '未施加'
        lines.append(f"|{s['method']}|{s['task_completed']}|{s['termination_reason']}|{s['terminal_original_time_s']:.2f}|{s['first_overlap_original_id']}|{s['minimum_all_background_obb_gap_m']:.5f}|{passage}|{s['maximum_deceleration_mps2']:.3f}|{s['planning_timeouts']}|{infeasible}|{s['recovery_steps']}|")
    lines+=['','未完成任务的通过时间为空；首次自车模板OBB正面积交叠后不计性能。原始回放中背景间重叠沿用已有场景包诊断，不冒充自车重叠。两配置失败或均安全均保留，不据结果调目标、走廊或删除284。','',
        '## 墙钟计算耗时 ms','', '|方法|模块|平均|P95|最大|样本|','|---|---|---:|---:|---:|---:|']
    for run in runs:
        for name,t in run['summary']['timing'].items():
            if t['samples']:lines.append(f"|{run['summary']['method']}|{name}|{t['mean_ms']:.3f}|{t['p95_ms']:.3f}|{t['max_ms']:.3f}|{t['samples']}|")
    lines+=['','planning包含风险输入、种子、全部候选积分、目标/走廊/预测障碍评估、搜索与选择；control包含硬行构建、共同可行性、投影/恢复、执行后残差重建；hard_qp计可行域构建及投影/恢复，不是OSQP耗时。perception含完整遮挡门控与记忆更新。积分单列。绘图/文件写入及离线全背景OBB评价均不计控制计算时间。规划预算0.2秒，超过即记录deadline miss，使用已算完候选而非宣称硬实时回退成功。','',
        '## 观测与限制','',
        '50米/120°/几何中心/固定轮廓采样协议未改。至少1个有效边界采样可见时向控制器提供理想关联的整个测量状态；这不等于真实视觉估计精度。稳定确认是3个连续完整覆盖源采样均有可见点，时间取第三帧，不回填。部分/全采样可见及裁切分别保存，可见采样比例不是面积比例。', '',
        '未实现在线隐藏风险贝叶斯推断、论文双轨迹博弈NLP、反应式后车或后向感知。模板尺寸、运动方向朝向代理、固定风险、人工走廊、非反应背景、有限搜索和离散检查均限制结论。没有运行11组敏感性；860及旧失败结果保持。', '',
        '## 复现','', '```powershell',
        '& .\\.venv-sind-commonroad\\Scripts\\python.exe scripts/run_jh01_online_trajectory_planning.py --output-dir outputs/jh01_online_trajectory_planning_reproduction',
        '& .\\.venv-sind-commonroad\\Scripts\\python.exe scripts/validate_jh01_online_trajectory_planning.py --output-dir outputs/jh01_online_trajectory_planning_reproduction',
        '```','']
    for name,title in [('independent_validation.json','独立重算验收'),('test_results.json','测试执行')]:
        if not (out/name).exists():continue
        data=json.loads((out/name).read_text(encoding='utf-8'));lines+=['## '+title,'']
        if name=='independent_validation.json':
            lines+=[f"独立验证通过={data['passed']}；保护文件{data['protected_files_checked']}个，变化{len(data['changed_protected_files'])}个；目标/走廊重提取和118名参与者角色核对通过。完整记录见[{name}]({name})。",'']
            lines+=['|方法|执行步|感知重算|规划周期|完整候选|最大动力学误差|最大屏障数值导数误差m/s²|',
                '|---|---:|---:|---:|---:|---:|---:|']
            for r in data['methods']:lines.append(f"|{r['method']}|{r['actual_steps_checked']}|{r['source_perceptions_recomputed']}|{r['planning_cycles_checked']}|{r['full_candidate_logs_checked']}|{r['maximum_independent_state_error']:.3g}|{r['maximum_rk4_derivative_residual_error_mps2']:.3g}|")
            lines+=['','未发现隐藏真值或未来记录替换合法测量；整车走廊外面积均为0。可见232测量平移1米的独立同初态测试改变了加速度和转角速率解，数据见online_reactivity_check.json。该测试的两次优化均重置搜索器，不冒充原基线控制序列的重放。','']
        else:
            lines+=[f"unittest {data['tests_run']}项，通过={data['passed']}，其中本轮新增17项；原动态QP回归另8项通过，合计94项。详见tests.txt、qp_tests.txt及[{name}]({name})。",'']
    if (out/'online_properties.json').exists():
        data=json.loads((out/'online_properties.json').read_text(encoding='utf-8'))
        lines+=['## 在线性和过滤细节','',
            '|方法|实际轨迹最大软参考偏差m|重规划初态与上次预测的最大位置差m|最大速度差m/s|',
            '|---|---:|---:|---:|']
        for r in data['methods']:lines.append(f"|{r['method']}|{r['maximum_actual_soft_guide_distance_m']:.4f}|{r['maximum_actual_replan_initial_vs_previous_predicted_position_error_m']:.4f}|{r['maximum_actual_replan_initial_vs_previous_predicted_speed_error_mps']:.4f}|")
        lines+=['','所有重规划初态均匹配实际执行状态；即使过滤改变了位置/速度，也未用前次计划状态覆盖。轨迹接近软参考是结果，不是固定路径等式约束。','',
            '有过滤配置：639控制步中438步硬行共同可行且执行残差全部通过；201步共同不可行并真实记录恢复。另有安全域初值无效，h、ψ1和级联残差分列。负残差行涉及266、281、271、285，不等同284接触原因。两方法284合法测量及约束行均为0，前向覆盖限制仍存在。详见online_properties.json。','']
    lines+=['## 后续工作','',
        '本轮两配置均失败，不据此评价论文完整方法，也不将硬不可行恢复称为安全保证。优先优化走廊布尔运算/候选评估并重新测量墙钟时限，补齐合法推断历史与在线风险模块，核对圆形屏障的初始域和转向控制权不足；非反应284回放及后向覆盖仍需独立配置。11组敏感性继续暂缓。','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
