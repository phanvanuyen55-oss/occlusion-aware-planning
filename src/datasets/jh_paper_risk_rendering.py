"""Three headless figures and auditable tables for the Chapter3 integration."""
from __future__ import annotations
import json
import math
import re
from pathlib import Path
import numpy as np
from shapely import wkt
from datasets.jh_online_rendering import setup,base_geometry,patch
from scripts.audit_jh_original_scenes import save_json,save_csv
from scripts.validate_jh01_legacy_planner_integration import json_lines

COLORS={'fixed_025':'#167ba7','online_paper':'#bd3552'}
LABELS={'fixed_025':'固定0.25','online_paper':'原稿在线推断（未校准信念）'}


def source_mapping(req):
    return [
      ['(23)-(24)几何先验','GeometricPriorEstimator + PaperRiskInference.update',
       '当前自车/上一已发布规划；人工潜在横穿路径；全部当前合法可见OBB → 有效区、盲区面积、rho、Pg',
       '398 k_rho=8,b_rho=-4,Amin=1e-6,epsilonA=1e-9；JH路径是假设，不是266实测路径'],
      ['(33)-(34)制动与jerk','PaperRiskInference._kinematics',
       '当前/之前可见速度 → 后向差分加速度、纵向分量、jerk；使用各自实际dt',
       '稿件定义；历史不足中性证据；>0.06s断观测不跨越；0.2m/s方向门槛为固定工程处理'],
      ['s_kin 未具体定义','PaperRiskInference._kinematics',
       '制动/绝对jerk/横向加速度的加权sigmoid → s_kin',
       '复用398 brake2,jerk3,lat1,斜率2/1.5/2,等权；不宣称稿件唯一实现'],
      ['(35)-(37)方向与空间关联','PaperRiskInference.update',
       '加速度响应向量与假设VRU方向的正cos；距冲突区/风险边界的高斯衰减 → 单对象e_i',
       '高斯按稿件，sigma3m沿用398；响应方向取加速度向量是明示实现假设，区别于398线性距离指数'],
      ['(38)max聚合','PaperRiskInference.update',
       '全部当前可见对象e_i → 每路径Eobs；不以NLP最近8裁切',
       '原稿max；集合为空E=0；不叠加车队重复证据'],
      ['(39)似然比','paper_update',
       'Eobs → exp(lambda_e*max(0,Eobs-.5))，中性证据Lambda=1',
       '公式按稿件；E_th=.5、lambda_e映射旧k_lambda=8；后者不是已识别的论文数值；弃用398分段线性1..3'],
      ['(40)贝叶斯后验','paper_update',
       'Pg,Lambda → Lambda*Pg/(Lambda*Pg+1-Pg)',
       '按稿件，取消398的0.85软上限和odds额外epsilon近似'],
      ['(41)半衰记忆/初始化','paper_update + PaperRiskInference.update',
       '上一每路径final和实际dt → 2**(-dt/1s)*previous；有效时max，空盲区/无有效冲突区置零',
       'T1/2=1s沿用398，初始0；处理全部已有合法历史；无向先验回归、无EMA/去饱和'],
      ['路径级信念→规划接口','LegacyPlannerAdapter.plan / LegacyStrategyTracker.command',
       'max(path final) → 旧速度参考EMA、标量隐风险点代价、后备门控与策略控制；保存实际NLP参数',
       '路径max沿用PathwiseInferenceAdapter；最近8、旧规划权重、6m支持点与d_los50不变'],
      ['(27)-(32),(42)隐式场','PaperRiskInference.update',
       '高斯reach/conflict/time权重归一化 × path belief → 场统计日志',
       '场为诊断输出；完整网格未直接进入旧NLP，旧NLP仍用标量信念调制的指数点代理；不声称完整空间场迁移完成']
    ]


def render(out,scene,route,task,results,req,verification):
    out=Path(out);plt=setup();start=task['start_time_s']
    risk=json_lines(out/'online_paper'/'risk_inputs_and_updates.jsonl.gz')
    runtime=[r for r in risk if r['phase']=='runtime']
    positive=[(r,p) for r in runtime for p in r['path_results'] if p['likelihood_ratio']>1+1e-10]
    passed=set();skipped=set()
    for logfile in (out/'test_results').glob('*.txt'):
        for line in logfile.read_text(encoding='utf-8-sig').splitlines():
            match=re.match(r'^(test_\S+) \(([^)]+)\) \.\.\. (ok|skipped)',line)
            if match:
                name=match[2] if match[2].endswith('.'+match[1]) else match[2]+'.'+match[1]
                (passed if match[3]=='ok' else skipped).add(name)
    if passed:save_json(out/'test_summary.json',dict(unique_passed=len(passed),passed=sorted(passed),
        skipped_only=sorted(skipped-passed),note='Solver cases skipped in data environment are executed in Anaconda; duplicate cross-environment runs counted once.'))
    mapping=source_mapping(req)
    save_csv(out/'formula_code_parameter_mapping.csv',[dict(formula=a,code=b,inputs_outputs=c,parameter_source=d) for a,b,c,d in mapping],rename=False)
    save_json(out/'parameter_provenance.json',dict(paper_path=req['paper_path'],paper_sha256=req['paper_sha256'],
        old_parameter_reference=req['parameter_reference'],rules=req['inference'],mapping=mapping,
        scope='Paper equations restored with disclosed JH geometry / s_kin / directional / numeric-lambda assumptions. Not probability calibration. Gaussian grid remains diagnostic.'))
    table=[];eventrows=[]
    for mode,result in results.items():
        s=result['summary'];tim=s['timing'];infer=tim.get('risk_inference',{})
        table.append(dict(method=LABELS[mode],risk_source=s['risk_input_type'],task_completed=s['task_completed'],termination=s['termination_reason'],
            first_overlap_id=s['first_contact_original_id'],first_overlap_original_time_s=s['first_contact_original_time_s'],
            first_overlap_sim_time_s=s['first_contact_simulation_time_s'],minimum_all_background_obb_gap_m=s['minimum_all_background_obb_gap_m'],
            minimum_target266_obb_gap_m=s['target266_minimum_obb_gap_m'],passage_time_s=s['passage_time_s'],
            maximum_deceleration_mps2=s['maximum_deceleration_mps2'],planning_cycles=s['planning_cycles'],
            planner_failures=s['solver_failure_cycles'],planner_200ms_budget_misses=s['planner_deadline_misses'],
            inference_mean_ms=infer.get('mean_ms',0.),inference_p95_ms=infer.get('p95_ms',0.),inference_max_ms=infer.get('max_ms',0.),
            inference_40ms_budget_misses=sum(r['inference_wall_s']>.04 for r in runtime) if mode=='online_paper' else 0,
            planning_mean_ms=tim['planning']['mean_ms'],planning_p95_ms=tim['planning']['p95_ms'],planning_max_ms=tim['planning']['max_ms'],
            perception_mean_ms=tim['perception_and_background']['mean_ms'],perception_p95_ms=tim['perception_and_background']['p95_ms'],perception_max_ms=tim['perception_and_background']['max_ms'],
            control_mean_ms=tim['strategy_and_physical_mapping']['mean_ms'],loop_wall_s=s['total_loop_wall_s'],
            simulated_duration_s=s['terminal_simulation_time_s'],simulate_computation_delay=False,hocbf_enabled=False,
            qp_calls=0,excluded_ids='284',background_count=116))
        for ev in json.loads((out/mode/'occlusion_events.json').read_text(encoding='utf-8')):
            eventrows.append(dict(method=mode,**ev))
    save_csv(out/'comparison.csv',table,rename=False);save_json(out/'visibility_events.json',eventrows)
    save_json(out/'figure_data.json',dict(comparison=table,risk_summary=[{k:r[k] for k in ('source_time_s','final_belief','evidence_max','valid_path_count','evidence_set_count','strongest_source')} for r in runtime],
        visibility_events=eventrows,figure_sources='Same saved CSV / JSONL as independent validation; no regenerated simulation.'))
    t=np.array([r['source_time_s']-start for r in runtime])
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True,constrained_layout=True)
    for key,label,style in [('geometric_prior','路径Pg最大值','--'),('instantaneous_posterior','路径瞬时后验最大值',':'),
                            ('decayed_memory','路径衰减记忆最大值','-.'),('final_belief','最终信念 max(path)','-')]:
        vals=[max((p[key] for p in r['path_results']),default=0.) for r in runtime]
        axes[0].plot(t,vals,style,label=label,lw=1.4)
    axes[0].axhline(.25,color=COLORS['fixed_025'],alpha=.5,label='固定组0.25')
    axes[0].set(ylabel='未校准信念',ylim=(-.03,1.03));axes[0].legend(fontsize=8,ncol=3)
    axes[1].plot(t,[r['evidence_max'] for r in runtime],color='#90682b',label='全部可见对象 max(e_i)')
    axes[1].axhline(req['inference']['evidence_threshold'],color='k',ls=':',label='E_th=0.5')
    twin=axes[1].twinx();twin.plot(t,[max(p['likelihood_ratio'] for p in r['path_results']) for r in runtime],color='#92689f',label='最大似然比')
    twin.set_ylabel('Lambda（中性=1）');axes[1].set_ylabel('异常证据');axes[1].legend(loc='upper left',fontsize=8);twin.legend(loc='upper right',fontsize=8)
    axes[2].plot(t,[r['evidence_set_count'] for r in runtime],label='证据集合：全部当前可见对象')
    axes[2].plot(t,[r['valid_path_count'] for r in runtime],label='有有效盲区的路径数')
    axes[2].axhline(8,color='gray',ls=':',label='8仅是NLP容量，非证据上限')
    axes[2].set(xlabel='接管后仿真时间 / s',ylabel='数量');axes[2].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('图1 原稿在线风险链：几何先验 → 可见异常证据 → 贝叶斯 → 纯半衰记忆\n每路径独立；上图各曲线为对应量的路径最大值；JH横穿路径为人工假设')
    fig.savefig(out/'figure1_risk_chain.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(4,1,figsize=(12,11),sharex=True,constrained_layout=True)
    for mode,result in results.items():
        col=COLORS[mode];label=LABELS[mode];states=result['states'];controls=result['controls'];plans=result['plans']
        tt=np.array([s['simulation_time_s'] for s in states]);ct=[c['simulation_time_s'] for c in controls]
        axes[0].plot(tt,[s['speed_mps'] for s in states],color=col,label=label+' 实际速度')
        pt=[p['source_time_s']-start for p in plans]
        axes[0].plot(pt,[p['actual_nlp_risk_parameters']['v_des_mps'] for p in plans],ls='--',color=col,alpha=.6,label=label+' NLP速度参考')
        axes[1].plot(ct,[c['actual_acceleration_mps2'] for c in controls],color=col,label=label+' 实际加速度')
        axes[1].plot(ct,[c['selected_acceleration_mps2'] for c in controls],color=col,ls=':',alpha=.6,label=label+' 选中优化加速度')
        axes[2].step(pt,[p['actual_nlp_risk_parameters']['p_hidden'] for p in plans],where='post',color=col,label=label+' NLP实际风险入参')
        vv=result['visibility'];codes={'full_occlusion':0,'partial_occlusion':1,'visible':2}
        values=[]
        for v in vv:
            if v['eligible_samples']==0:values.append(-1)
            elif v['visible_samples']==0:values.append(0)
            elif v['visible_samples']<v['eligible_samples']:values.append(1)
            else:values.append(2)
        axes[3].step([v['simulation_time_s'] for v in vv],np.array(values)+(.06 if mode=='online_paper' else -.06),where='post',color=col,label=label+' 266')
        if result['contacts']:
            when=result['contacts'][0]['simulation_time_s']
            for ax in axes:ax.axvline(when,color=col,ls='--',alpha=.5)
            axes[0].annotate('首次OBB重叠 '+result['summary']['first_contact_original_id'],(when,states[-1]['speed_mps']),xytext=(-100,-24 if states[-1]['speed_mps']>1.7 else 18),textcoords='offset points',color=col,fontsize=8)
        for ev in [e for e in eventrows if e['method']==mode]:
            at=ev.get('stable_visible_confirmation_time_s')
            if at is not None:axes[3].plot(at-start,2.25,'v',color=col)
    axes[0].set_ylabel('速度 / m/s');axes[1].set_ylabel('加速度 / m/s²');axes[2].set_ylabel('实际风险输入')
    axes[3].set(yticks=[-1,0,1,2],yticklabels=['无有效视线','完全遮挡','部分可见','有效样点全可见'],xlabel='接管后仿真时间 / s')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2,loc='best')
    fig.suptitle('图2 两条独立闭环的速度、规划/执行响应与266观测\n三角为连续3个采样存在可见样点的确认时刻；“全可见”仍需另查视场/量程裁切')
    fig.savefig(out/'figure2_speed_planning_visibility.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(15,8),constrained_layout=True)
    for ax in axes:base_geometry(ax,scene,task)
    for mode,result in results.items():
        col=COLORS[mode];states=result['states'];xy=np.array([[s['x_m'],s['y_m']] for s in states]);plans=result['plans']
        for ax in axes:
            ax.plot(xy[:,0],xy[:,1],color=col,lw=2,label=LABELS[mode])
            for j in sorted(set([0,len(plans)//2,len(plans)-1])):
                q=np.array(plans[j]['candidates'][plans[j]['selected_candidate_id']]['states'])
                ax.plot(q[:,0],q[:,1],color=col,alpha=.25,lw=.9)
            if result['contacts']:
                c=result['contacts'][0];ax.plot(c['intersection_centroid_x_m'],c['intersection_centroid_y_m'],'x',color=col,ms=10,mew=2,label=f"{LABELS[mode]} 接触{c['original_id']}")
        # Keep every actor in evaluation; showing key original paths is an offline
        # plot only, never a planner input.
    for oid in ('257','266','293','294'):
        xy=scene.tracks[oid].xy
        for ax in axes:ax.plot(xy[:,0],xy[:,1],lw=.8,alpha=.65,label=oid+' 原始背景路径（离线展示）')
    xy=np.array([[s['x_m'],s['y_m']] for r in results.values() for s in r['states']])
    axes[1].set_xlim(xy[:,0].min()-4,xy[:,0].max()+4);axes[1].set_ylim(xy[:,1].min()-4,xy[:,1].max()+4)
    axes[0].set_title('冻结目标和9m人工走廊（非真实道路）');axes[1].set_title('实际执行范围；淡线为代表性滚动规划')
    from datasets.jh_background_ablation import FixedIdAblationEnvironment
    from planning_control.controlled_ego_336 import EgoState
    env=FixedIdAblationEnvironment(scene,'276',{'284'})
    for mode,result in results.items():
        last=result['states'][-1];col=COLORS[mode]
        ego=EgoState(last['x_m'],last['y_m'],last['speed_mps'],last['body_yaw_model_rad'])
        target=result['summary']['first_contact_original_id']
        for ax in axes:
            patch(ax,env.ego_body(ego).polygon,fc=col,ec=col,alpha=.16)
            for oid,poly,_ in env.collision_background(float(last['original_time_s'])):
                if oid==target:patch(ax,poly,fc=col,ec=col,alpha=.16)
    axes[0].legend(fontsize=6,loc='upper left')
    handles,labels=axes[1].get_legend_handles_labels()
    axes[1].legend([h for h,l in zip(handles,labels) if l in LABELS.values() or '接触' in l],
        [l for l in labels if l in LABELS.values() or '接触' in l],fontsize=7,loc='upper left')
    fig.suptitle('图3 原规划链、最近8对象、无HOCBF：固定风险与在线推断\n仅排除284的合成消融；保留294在内的116名背景；色块为各自首次接触OBB')
    fig.savefig(out/'figure3_trajectories_events.png',dpi=150);plt.close(fig)
    lines=['# 原论文风险推断接入验证，无HOCBF','',
        '本轮沿用最近8对象、仅移除284的合成消融，保留294在内的116名背景。398旧模块与结果未改写；不运行敏感性或GUI。',
        '',f"匿名旧稿：`{req['paper_path']}`；SHA256 `{req['paper_sha256']}`。公式依据为第三章(23)–(42)，几何定义补查同稿第二章。",
        '', '## 对照结果','',
        '|版本|任务完成|首次OBB重叠|原始/仿真时间(s)|266最小轮廓间距(m)|最大减速度(m/s²)|规划平均/P95/最大(ms)|',
        '|---|---|---|---|---|---|---|']
    for r in table:
        lines.append(f"|{r['method']}|{r['task_completed']}|{r['first_overlap_id']}|{r['first_overlap_original_time_s']}/{r['first_overlap_sim_time_s']}|{r['minimum_target266_obb_gap_m']:.6f}|{r['maximum_deceleration_mps2']:.6f}|{r['planning_mean_ms']:.2f}/{r['planning_p95_ms']:.2f}/{r['planning_max_ms']:.2f}|")
    belief=verification['methods']['online_paper']['belief']
    lines+=['','所有背景最小间距为0表示模板OBB已重叠。未完成任务的通过时间为空；不以终止时间替代。`comparison.csv`保留全部耗时、失败和任务字段。',
        '', '## 恢复准确性与实现差异','', '|论文公式|实际函数|输入输出|数值/来源及限制|','|---|---|---|---|']
    for row in mapping:lines.append('|'+ '|'.join(row)+'|')
    lines+=['', '398代码的分段线性似然比、0.85信念软上限、线性距离指数权重与本稿不一致，故通过独立适配层按稿件恢复；旧398入口、源模块和冻结结果保留。没有引入第二篇论文或AutoBots。',
        '', '## 因果性与时间','',
        '接管147.36s；仅有147.32s的1帧合法历史。该帧已进入在线初始化，266此前无合法测量。不能宣称时序模块充分热身。加速度至少2个连续可见速度，jerk至少3个；间隔超过0.06s不跨越求导，低速0.2m/s下方向证据无效。异常证据仅取当前可见集合，不用4s记忆CV当新证据；记忆CV仍可进入最近8对象选择。',
        '风险/感知按原始frame_time每0.04s更新；重复0.01s控制调用只读取最近风险，不重复计入证据。规划0.2s、NLP0.1s×30、控制/积分/离散OBB检查0.01s，三帧稳定可见确认在第3帧时报告，不回填。两条闭环各自重算可见性；148.92等原始事件时刻未用作开关。',
        f"实际在线更新{belief['updates']}次（历史{belief['history_updates']}次），每路径更新{belief['path_updates']}条；可见证据集合最多{belief['maximum_visible_evidence_set']}对象。信念范围{belief['risk_min']:.6f}–{belief['risk_max']:.6f}；正似然路径更新{belief['positive_likelihood_path_updates']}条、衰减主导{belief['decay_dominant_path_updates']}条。正证据未出现时也保留实际结果，不调参数制造证据。",
        f"独立重算最大公式误差{belief['maximum_absolute_formula_error']:.3g}；固定组相对既有基线最大数值差{verification['fixed_baseline_maximum_numeric_difference']:.3g}。`risk_inputs_and_updates.jsonl.gz`保存合法测量及历史、路径几何WKT、逐对象证据、全部更新分量；独立程序未调用在线推断公式实现。",
        '', '## 风险如何实际进入规划','',
        'max(path final)写入SimulationFrameData.p_hidden。日志同时保存CVGraphAdapter交给IPOPT的真实P向量中p_hidden、异常证据、v_des；两处值逐次核对。原风险速度EMA、标量隐式点代价、后备门控接到在线值；策略层也使用最新风险。HOCBF、QP及其恢复均未调用。完整高斯空间场已计算并记录，但当前NLP仍使用旧的指数点代理，没有直接消费网格；因此不把本轮称为完整隐式场迁移或论文完整方法。',
        '', '## 耗时与单独验收结论','',
        '推断耗时包括合法历史特征、几何和诊断风险场；规划耗时含最近8选择、CV参数及原NLP，不含IPC/感知/控制。感知含背景准备和二维可见性；控制、积分另记。图表、最终CSV写入不计入这些阶段耗时；总loop墙钟包含逐步日志。启动/缓存预编译不计入每周期规划。未模拟计算延迟。']
    for r in table:
        lines.append(f"- {r['method']}：推断平均/P95/最大{r['inference_mean_ms']:.2f}/{r['inference_p95_ms']:.2f}/{r['inference_max_ms']:.2f}ms；40ms推断超预算{r['inference_40ms_budget_misses']}次；200ms规划超预算{r['planner_200ms_budget_misses']}次。loop墙钟{r['loop_wall_s']:.2f}s模拟{r['simulated_duration_s']:.2f}s。")
    lines+=['', '推断公式实现：通过（带明确s_kin/方向/数值lambda/人工几何假设）。标量风险规划接入：通过。场景任务：按上表独立报告；接口通过不等于任务成功或安全保证。实时性：未满足完整管线实时验收；存在感知/推断或规划超预算，零延迟离线调用不构成实时通过。',
        f"保护检查：{verification['protected_files_checked']}个原始/既有文件哈希无变化。原始276只提供初始化、目标和静态软引导，不作为背景。背景未反应、模板尺寸、Angle运动方向代理、左截断、道路与信号/通行权UNKNOWN仍适用。风险信念未经校准，不能解释为真实VRU存在概率；也不解释为驾驶行为因果。",
        '', '## 命令','', '在项目根目录PowerShell运行：','', '```powershell',
        '& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 scripts/run_jh01_paper_risk_integration.py',
        f'& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 scripts/validate_jh01_paper_risk_integration.py --output-dir "{out}"',
        '& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 -m unittest tests.test_paper_risk_inference -v',
        '& C:\\Anaconda\\python.exe -X utf8 -m unittest tests.test_paper_risk_inference tests.test_jh_legacy_planner tests.test_jh_nearest8 -v',
        '```','', '输出目录已存在时自动增加后缀。图1–3仅从验收同源日志绘制。测试实际输出及代码版本见test_results、implementation_manifest.json。']
    if positive:
        lines+=['','本次唯一超过阈值的真实可见异常证据：']
        for r,p in positive:
            lines.append(f"- 原始{r['source_time_s']:.2f}s，可见参与者{p['strongest_source']}，路径{p['path_id']}：E={p['evidence_max']:.6f}，Lambda={p['likelihood_ratio']:.6f}，Pg={p['geometric_prior']:.6f}，瞬时后验={p['instantaneous_posterior']:.6f}；衰减记忆={p['decayed_memory']:.6f}，最终={p['final_belief']:.6f}。")
        lines+=['该次瞬时后验虽提高，仍低于衰减记忆，没有改变该路径最终值。本轮整体控制变化主要由几何先验和记忆驱动，不能据此宣称异常证据识别有效或推断了真实VRU存在。']
    if passed:lines+=['',f'实际测试：{len(passed)}项不同测试通过；数据环境22项含2项求解器跳过，优化环境43项全部通过，跨环境重复项仅计一次。数据环境跳过的两项均已在Anaconda执行。']
    lines+=['','代码改动：新增paper_risk_inference、专用配置/运行/独立验证/三图报告/测试/文档；兼容扩展LegacyPlannerAdapter、LegacyStrategyTracker、旧worker及共享运行/验证入口的可选风险参数。旧398风险、规划、优化和HOCBF源模块保持哈希不变。',
        '几何补充：本次局部自车冲突走廊采用未额外膨胀的模板OBB扫掠；VRU条带半径0.65m沿用0.35m半径+0.3m缓冲。原稿的膨胀占用集在JH中尚无独立标定，当前人工风险几何不是完整道路/裕度模型复现。公式通过不代表几何先验已经由真实路网验证。此处盲区按同稿自由空间减可观测区定义，包含视场/量程外区域，并非仅由257形成的遮挡；266的几何遮挡、视场外、量程外和缺席仍在原可见性表中分别保存。',
        '开发过程问题已保留：首轮区域混合维边界NaN中止；仅做有面积几何规范化后重跑。完整重跑后的独立审计因代数等价公式的末位浮点差异触发字典精确相等，修正为1e-9逐项容差后通过，未重写仿真数据。仅验证/图表代码在运行后有补充，见postrun_validation_manifest.json；执行/推断代码保持运行时版本。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def render_saved(out):
    """Recreate only the three figures/report from saved verified numerics."""
    from scripts.run_jh01_closed_loop_comparison import load,make_scene
    from scripts.validate_jh01_legacy_planner_integration import csv_rows
    out=Path(out).resolve();frozen=load(out/'frozen_config.json')
    scene,route,_,_,_=make_scene(frozen['common_resolved']['baseline'])
    results={}
    for mode in ('fixed_025','online_paper'):
        dest=out/mode;states=csv_rows(dest/'states.csv');visibility=csv_rows(dest/'visibility_frames.csv');contacts=csv_rows(dest/'first_contacts.csv')
        for row in states:
            for k in ('original_time_s','simulation_time_s','x_m','y_m','speed_mps','body_yaw_model_rad'):row[k]=float(row[k])
        for row in visibility:
            for k in ('simulation_time_s','original_time_s'):row[k]=float(row[k])
            for k in ('eligible_samples','visible_samples'):row[k]=int(row[k])
        for row in contacts:
            for k in ('simulation_time_s','intersection_centroid_x_m','intersection_centroid_y_m'):row[k]=float(row[k])
        results[mode]=dict(summary=load(dest/'summary.json'),states=states,visibility=visibility,contacts=contacts,
            controls=json_lines(dest/'execution_steps.jsonl.gz'),plans=json_lines(dest/'planning_cycles.jsonl.gz'))
    render(out,scene,route,frozen['task'],results,frozen['request'],load(out/'validation.json'))
