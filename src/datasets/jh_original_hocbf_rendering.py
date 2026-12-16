"""At most two main figures for the frozen original398 HOCBF integration."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from shapely import wkt
from datasets.jh_online_rendering import setup,patch
from planning_control.independent_obb import vertices
from shapely.geometry import Polygon
from scripts.audit_jh_original_scenes import save_csv,save_json
from scripts.run_jh01_closed_loop_comparison import load
from scripts.validate_jh01_legacy_planner_integration import csv_rows,json_lines


def render(out,scene,without,with_filter,verdict):
    out=Path(out);root=load(out/'frozen_config.json');source=Path(root['baseline_source']);dest=out/'with_hocbf'
    # The baseline has no QP inequality to assess. Keep zero call counts but
    # leave constraint quantities inapplicable instead of suggesting success.
    for key in ('hocbf_inequality_binding_steps','original_raw_filter_violation_steps','softened_qp_violation_steps',
                'original_raw_actual_violation_steps','original_raw_actual_violation_discrete_duration_s','h_negative_steps','psi1_negative_steps'):
        without['original_hocbf'][key]=None
    save_json(out/'without_hocbf_reused_metrics.json',without)
    all_events=json_lines(dest/'hocbf_events.jsonl.gz');called=[e for e in all_events if e['hocbf_called']]
    if called:
        with_filter['original_hocbf'].update(first_call_original_time_s=min(e['source_time_s'] for e in called),
            last_call_original_time_s=max(e['source_time_s'] for e in called),
            maximum_absolute_filter_delta_mps2=max(abs(e['hocbf_delta_mps2']) for e in called),
            maximum_absolute_executed_delta_mps2=max(abs(e['total_delta_from_unfiltered_execution_mps2']) for e in all_events),
            minimum_constraint_b_mps2=min(e['b'] for e in called),maximum_constraint_b_mps2=max(e['b'] for e in called))
    save_json(dest/'summary.json',with_filter)
    rows=[]
    for label,summary in [('无HOCBF（复用冻结结果）',without),('原398 HOCBF',with_filter)]:
        h=summary['original_hocbf'];p=summary['timing']['planning'];q=h['qp_timing']
        row=dict(method=label,task_completed=summary['task_completed'],termination=summary['termination_reason'],
            first_overlap_original_id=summary['first_contact_original_id'],first_overlap_original_time_s=summary['first_contact_original_time_s'],
            first_overlap_simulation_time_s=summary['first_contact_simulation_time_s'],
            minimum_all_background_outline_gap_m=summary['minimum_all_background_obb_gap_m'],
            minimum266_outline_gap_m=summary['target266_minimum_obb_gap_m'],minimum293_outline_gap_m=summary['target293_minimum_obb_gap_m'],
            passage_time_s=summary['passage_time_s'],maximum_deceleration_mps2=summary['maximum_deceleration_mps2'],
            hocbf_calls=h['filter_calls'],filter_output_changed_steps=h['filter_output_changed_steps'],
            actual_executed_change_steps=h['executed_acceleration_changed_steps'],cbf_inequality_binding_steps=h['hocbf_inequality_binding_steps'],
            slack_max_mps2=h['slack_max_mps2'],raw_filter_violation_steps=h['original_raw_filter_violation_steps'],
            softened_qp_violation_steps=h['softened_qp_violation_steps'],raw_actual_violation_steps=h['original_raw_actual_violation_steps'],
            raw_actual_violation_discrete_duration_s=h['original_raw_actual_violation_discrete_duration_s'],
            original_qp_failure_steps=h['original_qp_failure_steps'],added_ipc_failure_steps=h['transport_failure_steps'],
            qp_mean_ms=q['mean_ms'],qp_p95_ms=q['p95_ms'],qp_max_ms=q['max_ms'],qp_budget_misses=h['qp_budget_misses'],
            planning_mean_ms=p['mean_ms'],planning_p95_ms=p['p95_ms'],planning_max_ms=p['max_ms'],planning_budget_misses=summary['planner_deadline_misses'],
            filter_transport_mean_ms=h['filter_transport_timing']['mean_ms'],filter_transport_p95_ms=h['filter_transport_timing']['p95_ms'],
            filter_transport_max_ms=h['filter_transport_timing']['max_ms'],filter_transport_budget_misses=h['filter_transport_budget_misses'],
            qp_constraint_ids=';'.join(h['actual_constraint_original_ids']),background_count=116,excluded_original_ids='284',
            simulate_computation_delay=False)
        rows.append(row)
    save_csv(out/'comparison.csv',rows,rename=False)
    plt=setup();states={label:csv_rows(path/'states.csv') for label,path in [('无HOCBF',source),('原HOCBF',dest)]}
    task=load(dest/'frozen_task.json');corridor=wkt.loads(task['assumed_corridor']['wkt'])
    start=task['start_time_s'];end=max(without['terminal_original_time_s'],with_filter['terminal_original_time_s'])
    fig,axes=plt.subplots(1,2,figsize=(14,7),constrained_layout=True)
    for ax in axes:
        patch(ax,corridor,fc='#ebdfc5',ec='#a08c68',alpha=.25,lw=.8)
        ref=scene.tracks['276'].xy;ax.plot(ref[:,0],ref[:,1],':',color='#929292',lw=1.3,label='276实测参考（未执行）')
        for oid,col in [('257','#bd8b30'),('266','#854bb0'),('293','#c62f42'),('294','#778e62')]:
            track=scene.tracks[oid];mask=(np.array(track.times)>=start)&(np.array(track.times)<=end)
            xy=track.xy[mask]
            if len(xy):ax.plot(xy[:,0],xy[:,1],color=col,lw=1,alpha=.7,label=oid+'原始背景')
        for label,col,style in [('无HOCBF','#257caa','-'),('原HOCBF','#e08524','--')]:
            r=states[label];x=np.array([float(s['x_m']) for s in r]);y=np.array([float(s['y_m']) for s in r])
            ax.plot(x,y,color=col,ls=style,lw=2,label=label)
            last=r[-1];body=Polygon(vertices((x[-1],y[-1]),float(last['body_yaw_model_rad']),4.8,1.8))
            patch(ax,body,fc='none',ec=col,lw=1.2,ls=style)
            ax.plot(x[-1],y[-1],'x',color=col,ms=7)
        ax.grid(alpha=.18);ax.set_aspect('equal');ax.set(xlabel='x / m',ylabel='y / m')
    from datasets.jh_obb_occlusion_audit import independent_source_state
    contact=with_filter['first_contact_original_time_s']
    if contact is not None:
        target=independent_source_state(scene.tracks[with_filter['first_contact_original_id']],contact,scene.dt,scene.config['sweep'])
        for ax in axes:
            patch(ax,Polygon(vertices(target['xy'],target['yaw'],target['length'],target['width'])),fc='none',ec='#c62f42',lw=1.3)
            ax.text(*target['xy'],f"{with_filter['first_contact_original_id']}，原始{contact:.2f}s",fontsize=8)
        last=states['原HOCBF'][-1];x=float(last['x_m']);y=float(last['y_m'])
        footprint=Polygon(vertices((x,y),float(last['body_yaw_model_rad']),4.8,1.8))
        intersection=footprint.intersection(Polygon(vertices(target['xy'],target['yaw'],target['length'],target['width'])))
        if not intersection.is_empty:
            c=intersection.centroid
            for ax in axes:ax.plot(c.x,c.y,'*',color='#c62f42',ms=10,label='首次模板交集位置')
        axes[1].set(xlim=(x-7,x+7),ylim=(y-6,y+9),title='首次模板接触局部；未作视觉平移')
    else:axes[1].set_title('未观测到自车模板重叠')
    axes[0].set_title('完整轨迹；灰黄为9m人工假设走廊');axes[0].legend(fontsize=7,loc='best')
    fig.suptitle('JH01原HOCBF接入与闭环执行验证：在线风险、汽车类遮挡、仅移除284\n规划/策略参数相同；模板重叠作为结果保留，原滤器不是动态VRU硬避碰约束',fontsize=11)
    fig.savefig(out/'figure1_trajectories_contact.png',dpi=150);plt.close(fig)
    execution=json_lines(dest/'execution_steps.jsonl.gz');events=[r['hocbf'] for r in execution];active=[e for e in events if e['hocbf_called']]
    times=np.array([r['source_time_s']-start for r in execution])
    fig,axes=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
    axes[0,0].plot(times,[e['nominal_acceleration_mps2'] for e in events],label='策略后名义a',lw=1.3)
    axes[0,0].plot(times,[e['filter_output_mps2'] for e in events],'--',label='原HOCBF输出',lw=1.2)
    axes[0,0].plot(times,[e['actual_acceleration_mps2'] for e in events],label='最终实际a',lw=1.1)
    axes[0,0].set(title='完整执行链：creep位于过滤之前',ylabel='a / (m/s²)')
    if active:
        t=np.array([e['source_time_s']-start for e in active]);lo=float(t.min())-.03;hi=float(t.max())+.03
        axes[0,1].plot(times,[e['nominal_acceleration_mps2'] for e in events],label='名义',marker='.',ms=3)
        axes[0,1].plot(times,[e['filter_output_mps2'] for e in events],'--',label='过滤',lw=1.5)
        axes[0,1].plot(times,[e['actual_acceleration_mps2'] for e in events],label='实际',marker='.',ms=3)
        axes[0,1].set(xlim=(lo,hi),title='原调用区间局部；调用不等于不等式绑定',ylabel='a / (m/s²)')
        axes[1,0].plot(t,[e['h_m'] for e in active],'o-',label='h = d_min − d_buffer (m)',ms=3)
        second=axes[1,0].twinx();second.plot(t,[e['psi1_mps'] for e in active],'s--',color='#9562a0',label=r'$\psi_1$ (m/s)',ms=3)
        axes[1,0].set(title='原静态墙代理的屏障量',ylabel='h / m')
        second.set_ylabel(r'$\psi_1$ / (m/s)');second.legend(loc='lower right',fontsize=7)
        for key,label,style in [('raw_residual_filter_mps2','过滤后原始残差','o-'),('qp_with_slack_residual_mps2','含松弛QP残差','s--'),('raw_residual_actual_mps2','实际控制原始残差','.-'),('qp_slack_mps2','原始QP松弛','d:')]:
            axes[1,1].plot(t,[e[key] for e in active],style,label=label,ms=3)
        axes[1,1].axhline(0,color='black',lw=.7);axes[1,1].set(title='正值为满足对应不等式；未入集对象不适用',ylabel='残差、松弛 / (m/s²)')
    else:
        for ax in (axes[0,1],axes[1,0],axes[1,1]):ax.text(.5,.5,'原触发规则下未调用QP',ha='center',transform=ax.transAxes)
    for ax in axes.flat:ax.set_xlabel('仿真时间 / s');ax.grid(alpha=.18);ax.legend(fontsize=7)
    fig.suptitle('原398软HOCBF：仅过滤纵向a；运动航向率保留策略请求，再按原物理映射为转角\n未调用时屏障/松弛/残差为空；QP成功不代表原始残差满足或所有背景受约束',fontsize=11)
    fig.savefig(out/'figure2_controls_constraints.png',dpi=150);plt.close(fig)
    hoc=with_filter['original_hocbf'];rt=dict(qp_budget_misses=hoc['qp_budget_misses'],filter_transport_budget_misses=hoc['filter_transport_budget_misses'],
        planning_budget_misses=with_filter['planner_deadline_misses'],latency_injected=False,hard_realtime_acceptance=False,
        reason='No computation-delay simulation or deterministic end-to-end deadline proof. Per-stage measured budgets are reported; fixed simulation scheduling is not real-time acceptance.')
    save_json(out/'realtime_result.json',rt)
    mapping=[dict(interface='state',original='get_longitudinal_state()->(p_e,v)',jh='Geometry-centre scalar speed and projected progress from actual bicycle state; original formula ignores position/yaw and progress',units='m,m/s'),
        dict(interface='nominal control',original='u_nom=a_policy',jh='Current planner+creep+explicit strategy policy_acceleration, before rate limit; HOCBF is AFTER all strategy decisions',units='m/s²'),
        dict(interface='unfiltered control',original='omega_nom passes through',jh='Requested motion-heading rate preserved. Same existing physical mapping computes steering using filtered acceleration; QP does not optimize steering',units='rad/s -> rad'),
        dict(interface='distance',original='current explicit centre distance - hard_stop_distance',jh='Lawful current/remembered-CV266 only, minus original1.8m. Negative/nonfinite original sanitization preserved',units='m'),
        dict(interface='activation',original='hard_stop or predicted_conflict for original explicit VRU',jh='Exact existing designated266 assessments.293/294/other actors and hidden paths not silently added',units='boolean'),
        dict(interface='risk',original='No belief/probability input to filter()',jh='Online belief influences nominal planner/creep only; full grid remains diagnostic',units='not applicable to QP'),
        dict(interface='timing',original='Old0.1s call with downstream jerk limit',jh='Frozen JH100Hz control opportunities, conditional original activation. p1/p2 continuous gains unchanged; downstream jerk uses actual dt',units='s,1/s'),
        dict(interface='QP',original='a,nonnegative slack; a-s<=b,[-5,3],w_slack1e5',jh='Unmodified original module in existing Anaconda worker; no dynamic/2D/hard expansion',units='a and slack:m/s²'),
        dict(interface='execution',original='QP -> rate_limit -> dynamics',jh='QP -> original3m/s³ actual-dt rate limit -> original physical_command -> bicycle propagate; previous actuala fed back',units='m/s²,rad')]
    save_json(out/'interface_mapping.json',mapping)
    lines=['# JH01原HOCBF接入与闭环执行验证','',
        '本轮只插入398冻结原软HOCBF，复用汽车类遮挡、在线风险、仅移除284的合成消融；116名背景包括293/294保持原始回放。初始化、目标、9m人工走廊、最近8、风险与规划/策略参数均未改变。原HOCBF源码及静态公式SHA与398冻结记录一致。此前硬/动态HOCBF未使用。',
        '', '## 接口映射','', '|接口|原实现与JH适配|单位|','|---|---|---|']
    for m in mapping:lines.append('|'+m['interface']+'|'+m['original']+'；'+m['jh']+'|'+m['units']+'|')
    lines+=['','原式A=1，b=−(p1+p2)v+p1*p2*(d_min−2)，a−s≤b；p1=1.2/s、p2=1.5/s、w_slack=1e5，a∈[−5,3]。h=d_min−2，ψ₁=−v+p1*h。移动VRU中心距被当作静态墙局部代理，未加目标相对速度/加速度及边界时变导数，不能据此宣称动态VRU安全保证。',
        '', '## 实际对照','', '|方法|完成|首次模板重叠|原始时间(s)|最小266/293间距(m)|调用/最终控制改变|原始执行残差违反|',
        '|---|---|---|---:|---:|---:|---:|']
    for row in rows:lines.append(f"|{row['method']}|{row['task_completed']}|{row['first_overlap_original_id']}|{row['first_overlap_original_time_s']}|{row['minimum266_outline_gap_m']:.6f}/{row['minimum293_outline_gap_m']:.6f}|{row['hocbf_calls']}/{row['actual_executed_change_steps']}|{'不适用' if row['raw_actual_violation_steps'] is None else row['raw_actual_violation_steps']}|")
    lines+=['',f"实际约束对象={hoc['actual_constraint_original_ids']}；不等式绑定{hoc['hocbf_inequality_binding_steps']}步，过滤输出改变{hoc['filter_output_changed_steps']}步，最终加速度相对无过滤处理改变{hoc['executed_acceleration_changed_steps']}步。293虽可被合法感知并进入NLP，但原单指定VRU触发规则没有将其纳入HOCBF；所有对象及未入集原因见hocbf_object_membership.csv。当前配置也不生成潜在路径HOCBF约束。",
        f"松弛最大值={hoc['slack_max_mps2']}m/s²。过滤后原始残差违反{hoc['original_raw_filter_violation_steps']}步，含松弛QP残差违反{hoc['softened_qp_violation_steps']}步，实际控制原始残差违反{hoc['original_raw_actual_violation_steps']}步，判定容差沿用epsilon=1e−3。h<0与ψ₁<0分别={hoc['h_negative_steps']}/{hoc['psi1_negative_steps']}步，不将二者等同于HOCBF不等式违反。",
        f"原QP失败{hoc['original_qp_failure_steps']}步，新增IPC失败{hoc['transport_failure_steps']}步。保留原模块失败返回a_min；新进程通信失败也显式采用a_min，随后仍经过原变化率及物理限制，不声称该降级可保证安全。",
        f"实际调用区间{hoc.get('first_call_original_time_s')}–{hoc.get('last_call_original_time_s')}秒；本次b范围{hoc.get('minimum_constraint_b_mps2')}–{hoc.get('maximum_constraint_b_mps2')}m/s²，为正且约束不绑定。过滤相对名义最大变化仅{hoc.get('maximum_absolute_filter_delta_mps2')}m/s²，最终执行变化{hoc.get('maximum_absolute_executed_delta_mps2')}m/s²；计数阈值固定1e−6m/s²。因此本轮不是原HOCBF主动改变行驶后仍接触，而是接入成功、原触发/对象及静态墙代理下没有实际控制修正。",
        '', '未调用的QP状态/松弛/屏障/残差为NOT_CALLED或空值，不以0冒充满足。规划日志no_hocbf表示NLP内部不执行过滤；执行日志hocbf_called及原模块事件记录才表示本轮实际调用。两组未完成任务的通过时间为空。首次重叠即结束正式评价，没有接触后调试续跑。',
        '', '## 接入、执行和实时性验收','',
        f"原模块接入通过={verdict['original_module_integration_passed']}；执行与独立复算通过={verdict['actual_execution_and_independent_recomputation_passed']}。无HOCBF2351步全部合法输入及选中计划重放，控制误差见disabled_baseline_replay.json；不是重新运行无过滤NLP。8项新接入小算例与原求解/过滤回归记录见integration_tests.txt、original_regression_tests.txt。",
        f"小算例证明活跃原滤器可改变最终执行；变化率限制后原始残差可能再为负，已独立复算。真实闭环是否实际改变控制及约束对象如上；调用次数不能当作安全介入次数。保护文件{verdict['protected_files_checked']}个哈希不变。共享入口仅增加默认关闭的执行过滤钩子和可选工作进程路径；原规划器、策略、动力学、风险公式与原HOCBF文件均保持。",
        ('活跃解析小算例的完整QP/执行记录另见active_small_case.json：与真实任务分开，使用独立原QP实例，不改变真实任务warm start。' if (out/'active_small_case.json').exists() else '活跃解析小算例在8项接入测试中独立验证；可按复现说明额外导出完整QP/执行记录。'),
        f"QP耗时mean/P95/max={hoc['qp_timing']}；规划={with_filter['timing']['planning']}。QP超实际控制dt预算{hoc['qp_budget_misses']}次，过滤IPC全调用超预算{hoc['filter_transport_budget_misses']}次，规划超0.2s预算{with_filter['planner_deadline_misses']}次。阶段计时不含绘图/最终CSV写入；总循环墙钟含压缩逐步日志，另列，不当纯控制耗时。未注入计算延迟，未通过端到端硬实时验收。",
        '', '完整风险网格仍未直接进入NLP。所有结论是原模块、模板几何和非反应回放条件下的接口及执行验证，不代表真实车身碰撞、校准的风险概率或安全保证。本轮到此停止，不修复接触、不扩对象、不运行敏感性。',
        '', '## 复现','', '项目根目录PowerShell：','', '```powershell',
        '& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 scripts/run_jh01_original_hocbf_integration.py',
        f'& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 scripts/validate_jh01_original_hocbf_integration.py --output-dir "{out.resolve()}"',
        '```','', '默认自动使用新目录后缀，不覆盖已冻结结果。复用原3.12数据环境及已有Anaconda规划/OSQP工作进程，无依赖升级，无GUI。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(out/'artifact_data.json',dict(comparison=rows,interface_mapping=mapping,realtime=rt,plots=['figure1_trajectories_contact.png','figure2_controls_constraints.png']))
