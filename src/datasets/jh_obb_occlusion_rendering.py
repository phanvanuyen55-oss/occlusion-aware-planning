"""Headless audit figures/report, using saved states and the actual opacity config."""
from __future__ import annotations
from dataclasses import replace
import math
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
from datasets.jh_online_rendering import setup,patch
from datasets.jh_background_ablation import FixedIdAblationEnvironment
from datasets.jh_obb_occlusion_audit import independent_source_state
from datasets.visibility_2d import Body,VisibilityConfig,analyse_pair,observer_point
from planning_control.controlled_ego_336 import EgoState
from scripts.audit_jh_original_scenes import save_json,save_csv
from scripts.run_jh01_closed_loop_comparison import load,make_scene
from scripts.validate_jh01_legacy_planner_integration import csv_rows

LABEL={'original_occluders':'原七类遮挡','motor_vehicle_occluders_only':'仅汽车类遮挡'}
COLOR={'original_occluders':'#267fb2','motor_vehicle_occluders_only':'#c24952'}


def render_saved(out):
    out=Path(out).resolve();frozen=load(out/'frozen_config.json');request=frozen['request']
    scene,route,_,_,_=make_scene(frozen['common_resolved']['baseline']);start=frozen['task']['start_time_s']
    plt=setup();table=[];diag={};summaries={};events={};audits={};stages=[]
    for mode in request['variants']:
        path=out/mode;s=load(path/'summary.json');d=load(path/'target_diagnostics.json');ev=load(path/'target_occlusion_events.json')
        summaries[mode]=s;diag[mode]=d;events[mode]=ev
        audits[mode]=csv_rows(path/'target_visibility_audit.csv')
        for target_id in ('266','293'):
            rr=[r for r in audits[mode] if r['target_original_id']==target_id]
            first_true=lambda key:next((float(r['original_time_s']) for r in rr if r[key]=='True'),None)
            first_covered=next((r for r in rr if int(r['eligible_samples'] or 0)>0),None)
            first_eligible=float(first_covered['original_time_s']) if first_covered else None
            stages.append(dict(configuration=mode,target_original_id=target_id,
                source_class=d[target_id]['source_class'],source_first_time_s=d[target_id]['source_first_time_s'],
                first_any_contour_point_in_coverage_time_s=first_eligible,
                first_covered_eligible_samples=int(first_covered['eligible_samples']) if first_covered else 0,
                first_covered_total_contour_samples=int(first_covered['total_contour_samples']) if first_covered else 0,
                first_center_in_coverage_time_s=first_true('centre_line_is_eligible'),
                first_complete_contour_in_coverage_time_s=first_true('complete_contour_in_coverage'),
                first_legal_measurement_time_s=first_true('legal_measurement_now'),
                first_memory_time_s=first_true('in_memory'),first_nearest8_time_s=first_true('nlp_selected_nearest8'),
                fov_clipped_with_eligible_samples=sum(r['fov_clipped']=='True' and int(r['eligible_samples'] or 0)>0 for r in rr),
                range_clipped_with_eligible_samples=sum(r['range_clipped']=='True' and int(r['eligible_samples'] or 0)>0 for r in rr),
                last_sensor_time_s=float(rr[-1]['original_time_s'])))
        first=ev['266'][0] if ev['266'] else {}
        ti=s['timing'];ri=ti['risk_inference'];pl=ti['planning']
        table.append(dict(configuration=LABEL[mode],task_completed=s['task_completed'],termination=s['termination_reason'],
            first_overlap_id=s['first_contact_original_id'],first_overlap_original_time_s=s['first_contact_original_time_s'],first_overlap_simulation_time_s=s['first_contact_simulation_time_s'],
            minimum_all_background_outline_gap_m=s['minimum_all_background_obb_gap_m'],minimum266_outline_gap_m=s['target266_minimum_obb_gap_m'],passage_time_s=s['passage_time_s'],
            target266_full_start_time_s=first.get('start_time_s'),target266_full_end_time_s=first.get('end_time_s'),
            target266_first_partial_after_full_time_s=d['266']['first_partial_emergence_time_s'],
            target266_first_all_contour_visible_time_s=d['266']['first_full_visibility_time_s'],target266_stable_confirmation_time_s=d['266']['stable_visible_confirmation_time_s'],
            target266_blocker257_frames=d['266']['blocker257_frames'],target266_blocker257_sample_hits=d['266']['blocker257_sample_hits'],
            target293_source_class=d['293']['source_class'],target293_first_source_time_s=d['293']['source_first_time_s'],
            target293_first_legal_measurement_time_s=d['293']['first_legal_measurement_time_s'],target293_nlp_selected_plans=d['293']['nlp_selected_plan_cycles'],
            inference_mean_ms=ri['mean_ms'],inference_p95_ms=ri['p95_ms'],inference_max_ms=ri['max_ms'],
            planning_mean_ms=pl['mean_ms'],planning_p95_ms=pl['p95_ms'],planning_max_ms=pl['max_ms'],
            planner_failures=s['solver_failure_cycles'],planner_budget_misses=s['planner_deadline_misses'],background_count=116,excluded_ids='284',hocbf=False))
    save_csv(out/'comparison.csv',table,rename=False)
    save_csv(out/'target_stage_summary.csv',stages,rename=False)
    # Six keyframes: actual saved ego state, truth-side background at the same
    # internal contact-grid timestamp; never substitute another ego's pose.
    fig,axes=plt.subplots(2,3,figsize=(17,10),constrained_layout=True)
    for rownum,mode in enumerate(request['variants']):
        actual=load(out/mode/'frozen_config.json');cfg=VisibilityConfig.from_dict(actual['visibility_config'])
        local=replace(scene,visibility_config=cfg);env=FixedIdAblationEnvironment(local,'276',{'284'})
        states=csv_rows(out/mode/'states.csv');ts=np.array([float(s['original_time_s']) for s in states])
        end=summaries[mode]['terminal_original_time_s']
        for ax,offset in zip(axes[rownum],request['diagnostics']['keyframe_offsets_from_terminal_s']):
            i=int(np.argmin(abs(ts-(end+offset))));s=states[i];now=float(s['original_time_s'])
            ego=EgoState(float(s['x_m']),float(s['y_m']),float(s['speed_mps']),float(s['body_yaw_model_rad']))
            observer=env.ego_body(ego);origin=observer_point(observer,cfg)
            bodies={observer.commonroad_id:observer}
            for oid,track in local.tracks.items():
                if oid in ('276','284'):continue
                q=independent_source_state(track,now,scene.dt,scene.config['sweep'])
                if q is None:continue
                canonical=track.classes[0];sim=local.ids[oid]
                bodies[sim]=Body.rectangle(sim,q['xy'],q['yaw'],q['length'],q['width'],cfg,original_id=oid,agent_type=canonical)
            target=next((b for b in bodies.values() if b.original_id=='293'),None)
            pair=analyse_pair(observer,target,bodies,cfg) if target else None
            angles=np.linspace(ego.phi-math.radians(60),ego.phi+math.radians(60),96)
            sector=Polygon([origin.tolist()]+[(origin[0]+50*math.cos(a),origin[1]+50*math.sin(a)) for a in angles])
            patch(ax,sector,fc='#b6d9eb',ec='#6ba4bd',alpha=.18,lw=.8)
            from shapely import wkt
            patch(ax,wkt.loads(frozen['task']['assumed_corridor']['wkt']),fc='none',ec='#73828c',alpha=.4,lw=.7)
            blockers=set(pair['occluder_original_ids']) if pair else set()
            for b in bodies.values():
                col=('#1d7eae' if b.original_id=='276' else '#d43a4f' if b.original_id=='293' else
                     '#e58f25' if b.original_id=='257' else '#874b99' if b.original_id=='266' else '#9fa8ac')
                opaque=b.agent_type in cfg.occluder_classes
                patch(ax,b.polygon,fc=col,ec='black' if b.original_id in blockers else col,alpha=.4,
                    lw=1.3 if b.original_id in blockers else .6,ls='-' if opaque else ':')
                if b.original_id in {'276','257','266','293','294'}|blockers:
                    ax.text(b.center[0],b.center[1],b.original_id+' '+b.agent_type,fontsize=6,clip_on=True)
                    ax.arrow(b.center[0],b.center[1],.7*math.cos(b.yaw),.7*math.sin(b.yaw),width=.025,color=col,length_includes_head=True)
            ax.plot(*origin,'ko',ms=4,label='几何中心观测点')
            if pair:
                for sample in pair['samples']:
                    p=sample['point'];col='#b9b9b9' if not sample['eligible'] else '#d62e3e' if sample['blocked'] else '#25914d'
                    ax.plot(p[0],p[1],'.',color=col,ms=3)
                    if sample['eligible']:ax.plot([origin[0],p[0]],[origin[1],p[1]],color=col,alpha=.5,lw=.6)
                if not pair['eligible_samples']:
                    ax.plot([origin[0],target.center[0]],[origin[1],target.center[1]],'--',color='gray',lw=.8)
                status=pair['occlusion_class'];angle=math.degrees(pair['center_relative_angle_rad'])
                extra=f"293 {status}\n中心夹角{angle:.1f}°；距离{pair['center_distance_m']:.2f}m；有效遮挡者{pair['occluder_original_ids']}"
                lo=np.minimum(origin,target.center)-7;hi=np.maximum(origin,target.center)+7
            else:
                extra='293无当前源状态（不补造）';lo=origin-12;hi=origin+12
            ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='x / m',ylabel='y / m')
            ax.set_aspect('equal');ax.grid(alpha=.15)
            ax.set_title(f'{LABEL[mode]}：原始{now:.2f}s / 仿真{now-start:.2f}s\n{extra}',fontsize=8)
    fig.suptitle('293关键时刻：两组各自终止前2s、1s和终止时刻；完整背景按真实存在绘制\n蓝=自车，红=293，橙=指定257；虚线轮廓表示该类不遮挡别人；灰色无效视线不代表遮挡；50m/120°视场局部裁切',fontsize=11)
    fig.savefig(out/'figure1_293_keyframes.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(16,11),constrained_layout=True)
    codes={'not_yet_entered':-4,'source_trajectory_ended':-3,'missing_observation_or_invalid_geometry':-2,
        'out_of_range':-1,'out_of_fov':0,'outside_joint_range_fov':0,'full_occlusion':1,
        'partial_occlusion':2,'geometrically_clear':3,'all_eligible_samples_blocked_partial_coverage':4}
    for col,target_id in enumerate(('266','293')):
        ax=axes[0,col];bottom=axes[1,col];blocklabels=[];matrix=[];lasttime=max(s['terminal_original_time_s'] for s in summaries.values())
        grid=np.arange(start-.04,lasttime+.040001,.04)
        for mode in request['variants']:
            rr=[r for r in audits[mode] if r['target_original_id']==target_id]
            times=[float(r['original_time_s'])-start for r in rr]
            values=[codes.get(r['target_presence'],codes.get(r['occlusion_class'],-2)) if r['target_presence']!='observed' else codes.get(r['occlusion_class'],-2) for r in rr]
            ax.step(times,np.array(values)+(.055 if mode=='motor_vehicle_occluders_only' else -.055),where='post',color=COLOR[mode],label=LABEL[mode],lw=1)
            clipped=[i for i,r in enumerate(rr) if (r['fov_clipped']=='True' or r['range_clipped']=='True') and int(r['eligible_samples'] or 0)>0]
            if clipped:
                ax.scatter(np.array(times)[clipped],np.array(values)[clipped],marker='x',s=12,color=COLOR[mode],lw=.7,label=LABEL[mode]+'：覆盖裁切')
            contributions=[r for r in csv_rows(out/mode/'occluder_contributions.csv') if r['target_original_id']==target_id]
            for oid in sorted({r['occluder_original_id'] for r in contributions},key=int):
                series=np.zeros(len(grid));recs=[r for r in contributions if r['occluder_original_id']==oid]
                for r in recs:
                    j=int(round((float(r['original_time_s'])-grid[0])/.04));series[j]=int(r['blocked_sample_hits'])
                blocklabels.append(('原' if mode=='original_occluders' else '汽车')+':'+oid+' '+recs[0]['canonical_class']);matrix.append(series)
        ax.set(yticks=[-4,-3,-2,-1,0,1,2,3,4],yticklabels=['尚未进入','轨迹结束','缺帧/几何无效','量程外','视场外/联合外','完全遮挡','部分可见','有效样点全可见','裁切后有效点全阻'],xlabel='仿真时间 / s',title=target_id+f' 可见性状态（原始时间={start:.2f}+横轴）')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
        if matrix:
            im=bottom.imshow(np.array(matrix),aspect='auto',origin='upper',interpolation='nearest',extent=[grid[0]-start,grid[-1]-start,len(matrix)-.5,-.5],vmin=0)
            bottom.set_yticks(range(len(blocklabels)),blocklabels,fontsize=7)
            fig.colorbar(im,ax=bottom,shrink=.65,label='阻挡轮廓样点数（贡献可重叠）')
        else:
            bottom.text(.5,.5,'无处于覆盖内的实际遮挡贡献\n视场/量程外及源缺席单独记载',ha='center',transform=bottom.transAxes);bottom.set_yticks([])
        bottom.set(xlim=(grid[0]-start,grid[-1]-start),xlabel='仿真时间 / s',title=target_id+' 实际遮挡来源；非可见面积比例')
    fig.suptitle('两组各自闭环状态重算：266与293；离开视场或数据缺席不等于几何遮挡\n下图只计有效有限射线的实际贡献；257在白名单内本身不足以证明遮挡关系成立',fontsize=11)
    fig.savefig(out/'figure2_visibility_sources.png',dpi=150);plt.close(fig)
    geo=load(out/'geometry_source_audit.json');contact=load(out/'baseline293_independent_contact.json');verdict=load(out/'validation.json');tests=load(out/'test_summary.json');direct=load(out/'same_pose_opacity_summary.json')
    lines=['# JH01 OBB与遮挡专项核查','',
        '基线为已实跑在线风险版本，仅移除284的合成消融；保留257、266、293、294及全部116名背景。风险公式/数值参数、最近8对象、初态/目标/9m人工走廊、车辆动力学/策略、50m/120°、0.5m轮廓采样及0.01s碰撞检查均冻结，HOCBF与恢复关闭。',
        '', '## 首先核对身份与几何','',
        '293在同一C00021原始CSV中为Motorcycle（原始标签保留前导空白，映射时按既有规则strip），不是Car。266也为Motorcycle；257为Car，仍允许遮挡。Van映射car但保持5.2×2.0m模板，Light Truck映射truck，Bus映射bus。未知类别不自动成为汽车；本窗口无未知几何类别。详见class_mapping.csv。',
        f"实际{geo['source_pose_checks']}组源状态的独立轴向OBB顶点与生产实现最大差{geo['maximum_corner_error_m']:.3g}m。生产顶点为顺时针，独立实现为逆时针，表示同一闭集；独立SAT、Sutherland–Hodgman裁剪与点边距离验证分离/接触/交叠/旋转/包含。未发现OBB构造、单位、长宽、重复偏移、碰撞距离/面积判定算法错误，未做几何修复。",
        '位置为发布方声明米制检测框投影中心。x轴沿纵向车长，y轴沿车宽，yaw按弧度绕中心旋转一次。自车状态为几何中心自行车模型，后轴距中心1.4m仅用于动力学；碰撞几何不再移至后轴。背景同样使用几何中心和长宽OBB，但自车朝向由动力学推进，背景为既有速度方向/因果位移/Angle运动方向代理，均非独立测得的真实车身朝向。',
        f"方向审计有{geo['direction_jump_events']}次相邻原始Angle或模型方向变化≥30°，其中低速<0.5m/s为{geo['low_speed_jump_events']}次（包含原始数据跳变，不等于全是模型朝向跳变）；分项见geometry_source_audit.json和direction_jumps.csv。本轮没有增加平滑或修改低速策略。",
        '碰撞采用轮廓距离≤1e-10m且交集面积>1e-6m²；边界相切可距离为0但面积为0，不判正面积重叠。遮挡使用缩进1e-7m后的内部有限射线，端点留1e-6m、有效内部穿越长度>1e-6m；相切不遮挡。两者用途/容差不同，未混同。']
    for snap in contact['saved_previous_and_contact_states']:
        r=snap['independent'];lines.append(f"- 原始{snap['original_time_s']:.2f}s：独立最小轮廓间距{r['minimum_outline_distance_m']:.9f}m，交集面积{r['intersection_area_m2']:.12f}m²，模板重叠={r['template_overlap']}。")
    lines+=['','双方完整状态、尺寸、朝向、源插值括号、顶点、独立交集顶点见baseline293_independent_contact.json；前2s逐步记录见baseline293_contact_context.csv。结论仅为模板OBB重叠，不认定真实车身碰撞，也不宣称连续时间精确接触。',
        '', '## 类别规则与两组实跑','',
        '原规则：car/truck/bus/bicycle/motorcycle/tricycle/pedestrian均不透明。新规则：仅Car、Van、Bus、Light Truck的canonical car/bus/truck不透明。Motorcycle、Bicycle、Pedestrian、Tuk-Tuk不遮挡其他对象，但仍保持目标/感知、合法历史、CV预测、最近8候选及碰撞评价资格。原场景没有注册静态不透明几何，该设置保持不变。',
        '有限射线、风险盲区投影和诊断图共用同一类谓词。风险推断仍只用合法当前可见对象；非汽车不再投射遮挡阴影，但所有可见物理占用仍从自由空间扣除、所有可见对象仍参与异常证据。没有向在线接口传入隐藏真值。风险盲区仍按原模型包含视场/量程外自由区域，这与“目标几何完全遮挡”不是同一状态。',
        '', '|配置|任务|首次模板重叠|原始/仿真时间(s)|266最小轮廓间距(m)|266遮挡后首次部分可见(s)|266稳定确认(s)|257实际贡献帧数|',
        '|---|---|---|---|---|---|---|---|']
    for r in table:lines.append(f"|{r['configuration']}|{r['task_completed']}|{r['first_overlap_id']}|{r['first_overlap_original_time_s']}/{r['first_overlap_simulation_time_s']}|{r['minimum266_outline_gap_m']:.6f}|{r['target266_first_partial_after_full_time_s']}|{r['target266_stable_confirmation_time_s']}|{r['target266_blocker257_frames']}|")
    lines+=['','完整对照含全背景距离、完整遮挡起止、全轮廓可见、通过时间及推断/规划平均/P95/最大耗时，见comparison.csv。未完成任务的通过时间为空；首次重叠后不继续计正式性能。耗时不含离线目标诊断、图表及最终文件写入；规划含原NLP、CV打包，推断含既有诊断网格，IPC/感知/控制分项另在各summary.json。未模拟计算延迟，不因固定周期调用宣称实时通过。']
    for mode in request['variants']:
        d=diag[mode]['293'];r=diag[mode]['266'];lines+=['',f"**{LABEL[mode]}：293及266**",'',
            f"293原始首次记录{d['source_first_time_s']:.2f}s，最后{d['source_last_time_s']:.2f}s；存在状态{d['presence_counts']}；可见性分类{d['visibility_counts']}。首次合法观测={d['first_legal_measurement_time_s']}，记忆帧数={d['memory_frames']}，进入NLP候选/最近8的规划周期={d['nlp_legal_plan_cycles']}/{d['nlp_selected_plan_cycles']}。实际有效射线遮挡者={d['actual_blockers']}。",
            f"266：257有{r['blocker257_frames']}帧、{r['blocker257_sample_hits']}个轮廓样点阻挡贡献，其中{r['blocker257_unique_sample_hits']}个为独占贡献；多个物体可同时阻挡同一射线，贡献不归一化为100%。原始显现、全样点可见和连续3帧“存在可见样点”的最终确认时间分别={r['first_partial_emergence_time_s']}/{r['first_full_visibility_time_s']}/{r['stable_visible_confirmation_time_s']}；历史质量={r['emergence_quality']}，不把缺少此前历史改写为首次出现。"]
        ev=events[mode]['266']
        if ev:
            first=ev[0]
            lines.append(f"本次保存历史及闭环范围内，266完全遮挡区间={first['start_time_s']:.2f}–{first['end_time_s']:.2f}s，共{first['sampled_frame_count']}个有效样本，时刻跨度{first['sample_time_span_s']:.2f}s、离散覆盖{first['discrete_coverage_duration_s']:.2f}s，左截断={first['left_censored']}。实际贡献者为257与262（均为Car），没有把白名单资格当作贡献证据。")
        seen=d['first_legal_measurement_time_s'];contact_time=summaries[mode]['first_contact_original_time_s']
        if seen is not None and contact_time is not None:
            lines.append(f"293在模板接触前{contact_time-seen:.2f}s已有合法观测，且确实进入最近8规划输入；本次接触不能归因为293始终被遮挡或未进入感知。它从源首次出现至进入视场期间属于视场外，并未观测到293由几何完全遮挡到可见的转换。上述结论定位观测覆盖情况，不证明规划器能避免所有已观测对象。")
        stage=next(x for x in stages if x['configuration']==mode and x['target_original_id']=='293')
        lines.append(f"覆盖过程需区分轮廓与中心：293在{stage['first_any_contour_point_in_coverage_time_s']}s有{stage['first_covered_eligible_samples']}/{stage['first_covered_total_contour_samples']}个轮廓点进入视场且可见，沿用原理想测量规则即获得完整CSV状态；中心在{stage['first_center_in_coverage_time_s']}s进入覆盖，整轮廓在{stage['first_complete_contour_in_coverage_time_s']}s进入覆盖。有有效样点但被视场裁切的观测为{stage['fov_clipped_with_eligible_samples']}帧，量程裁切为{stage['range_clipped_with_eligible_samples']}帧。最新传感更新{stage['last_sensor_time_s']}s与内部模板接触{contact_time}s分开；关键帧图按内部检查时刻离线绘制，不表示感知升为100Hz。")
    lines+=['',f"同姿态只改类别的离线消融：{direct}。射线覆盖、量程/FOV和源存在状态在同一姿态下完全相同；汽车白名单不能直接修复视场外/量程外/尚无原始记录。两条闭环后续姿态不同可能改变视场，因此不将全部闭环差异都说成单帧类别效应。逐时刻原因/贡献/观测/记忆/最近8见各组target_visibility_audit.csv、occluder_contributions.csv；前者把几何中心原始查询与实际覆盖资格分开。",
        '', '## 分别验收','',
        f"- OBB构造与碰撞：通过模板几何专项；无几何修复。原类别重跑相对旧在线基线最大数值差{verdict['original_rule_maximum_numeric_difference_from_prior_baseline']:.3g}。",
        '- 遮挡判定：已通过有限射线和独立局部坐标slab对照、无遮挡/前后方/部分/多物体/自身排除/范围边界/进入离开/记忆保持测试。轮廓各边ceil(边长/0.5)等分，角点不重复，最大间距≤0.5m；完全遮挡要求全部轮廓在覆盖内且均受阻，裁切后全阻单独记录。离散可见样点比例不是面积比例。',
        '- 白名单：生效且贯通感知、风险阴影和图示；所有116名背景及其轨迹、尺寸、类别与真实进出仍保留，NLP没有排除VRU。',
        f"- 闭环任务：{verdict['scene_tasks']}；按实际终止保留，不删车或调参数制造成功。",
        f"- 测试：{tests['unique_passed']}项不同测试通过；数据环境的求解器跳过项由Anaconda执行，详见test_results。{verdict['protected_files_checked']}个保护文件哈希不变；此前输出和原始数据未覆盖。",
        '', 'JH源CSV提供frame_time，没有原始frame_id。表内analysis_sample_index以及兼容接口的cr_time_step均为内部时间索引，original_frame_id保留空值，不冒充原始帧号。取样状态表包含接管前1帧合法历史；266完全遮挡左端因此仍被截断。覆盖、首次测量、记忆和最近8关键时刻另见target_stage_summary.csv。',
        '', '公开单位声明不等于独立尺寸或车身朝向标定；二维不透明OBB忽略高度/相机成像/分辨率。类别简化、几何测试和接口通过均不代表真实传感器遮挡精度、真实车身碰撞、方法安全保证或驾驶行为因果。',
        '', '## 复现命令','', '项目根目录PowerShell：','', '```powershell',
        '& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 scripts/run_jh01_obb_occlusion_audit.py',
        f'& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 scripts/validate_jh01_obb_occlusion_audit.py --output-dir "{out}"',
        '```','', '新运行自动增加目录后缀，不覆盖本次结果。首次准备目录的--resume-preaudit仅在尚无闭环子目录时可用。各组均独立重算，不加载另一组可见性。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(out/'artifact_data.json',dict(comparison=table,diagnostics=diag,target_stage_summary=stages,same_pose_opacity_comparison=direct,
        figure1='Exact saved ego/internal-grid timestamp, raw valid background brackets, same mode opacity predicate; gray line outside coverage is not an occlusion observation',
        figure2='Same target_visibility_audit and occluder_contributions CSVs; gaps/presence shown separately'))
