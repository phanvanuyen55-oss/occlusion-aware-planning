"""Saved-log metrics and up to three figures; no planning or policy changes."""
from __future__ import annotations
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from shapely import wkt
from shapely.geometry import Polygon
from planning_control.independent_obb import vertices
from datasets.jh_obb_occlusion_audit import independent_source_state
from scripts.audit_jh_original_scenes import save_json,save_csv
from scripts.run_jh01_closed_loop_comparison import load,statistics
from scripts.run_jh01_original_hocbf_integration import augment_metrics

ROOT=Path(__file__).resolve().parents[1]
COLORS={'reactive_only':'#2477b3','worst_case_hidden':'#d68a22','no_hocbf':'#2d9b72','full':'#b8476c'}
STYLES={'reactive_only':'-','worst_case_hidden':'--','no_hocbf':'-','full':(0,(5,2,1,2))}


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def lines(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:yield json.loads(line)


def metrics(entry,scene,*,case=None):
    path=Path(entry['result_source']);enabled=entry['enable_hocbf']
    summary=augment_metrics(path,scene,enabled=enabled,diagnostic_ids=None if case is None else list(dict.fromkeys([case['roles']['target_id'],*case['evaluation']['diagnostic_ids']])))
    controls=list(lines(path/'execution_steps.jsonl.gz'));plans=list(lines(path/'planning_cycles.jsonl.gz'))
    states=rows(path/'states.csv');h=summary['original_hocbf'];called=[r['hocbf'] for r in controls if r['hocbf_called']]
    # Null means not applicable/no sample; zero usage count is still factual.
    if not called:
        for k in ('hocbf_inequality_binding_steps','original_raw_filter_violation_steps','softened_qp_violation_steps',
            'original_raw_actual_violation_steps','original_raw_actual_violation_discrete_duration_s',
            'h_negative_steps','psi1_negative_steps','original_qp_failure_steps','transport_failure_steps',
            'qp_budget_misses','filter_transport_budget_misses'):
            h[k]=None
    termination=load(path/'termination.json')
    row=dict(method_key=entry['method_key'],method=entry['method'],implementation='CURRENT_JH_MIGRATION',
        result_source_kind=entry['source_kind'],result_source=str(path),common_fingerprint=entry['common_fingerprint'],
        risk_input_rule=entry['risk_input_rule'],task_completed=summary['task_completed'],termination_reason=summary['termination_reason'],
        terminal_original_time_s=summary['terminal_original_time_s'],terminal_simulation_time_s=summary['terminal_simulation_time_s'],
        first_overlap_original_id=summary['first_contact_original_id'],first_overlap_original_time_s=summary['first_contact_original_time_s'],
        first_overlap_simulation_time_s=summary['first_contact_simulation_time_s'],
        minimum_all_background_outline_gap_m=summary['minimum_all_background_obb_gap_m'],
        minimum266_outline_gap_m=summary['target266_minimum_obb_gap_m'],minimum293_outline_gap_m=summary['target293_minimum_obb_gap_m'],
        task_completion_time_s=summary['passage_time_s'],efficiency=None,
        efficiency_reason='Task not complete' if not summary['task_completed'] else 'No frozen JH reference passage time',
        maximum_longitudinal_deceleration_mps2=max([0.]+[-r['actual_acceleration_mps2'] for r in controls]),
        planning_cycles=len(plans),planning_solver_failure_cycles=sum(not p['solver_success'] for p in plans),
        planning_original_emergency_sequence_cycles=sum(not p['solver_success'] for p in plans),
        backup_selected_cycles=sum(p['selected_candidate_id']==1 for p in plans),
        strategy_override_steps=sum(r['policy_overrode_tracker'] for r in controls),
        control_steps=len(controls),background_count=summary['all_background_participants_retained'],excluded_original_ids=';'.join(summary['excluded_background_original_ids']),
        perception_cycles=summary['perception_cycles'],hocbf_enabled=enabled,hocbf_calls=len(called),
        hocbf_filter_output_changed_steps=h['filter_output_changed_steps'],hocbf_actual_control_changed_steps=h['executed_acceleration_changed_steps'],
        hocbf_inequality_binding_steps=h['hocbf_inequality_binding_steps'],hocbf_slack_max_mps2=h['slack_max_mps2'],
        hocbf_raw_filter_violation_steps=h['original_raw_filter_violation_steps'],hocbf_soft_qp_violation_steps=h['softened_qp_violation_steps'],
        hocbf_raw_actual_violation_steps=h['original_raw_actual_violation_steps'],
        hocbf_raw_actual_violation_discrete_duration_s=h['original_raw_actual_violation_discrete_duration_s'],
        hocbf_negative_h_steps=h['h_negative_steps'],hocbf_negative_psi1_steps=h['psi1_negative_steps'],
        hocbf_original_qp_failure_steps=h['original_qp_failure_steps'],hocbf_transport_failure_steps=h['transport_failure_steps'],
        hocbf_actual_constraint_ids=';'.join(h['actual_constraint_original_ids']),
        planning_budget_ms=1000*load(path/'frozen_config.json')['request']['planning_wall_time_budget_s'],
        planning_budget_misses=sum(p['deadline_exceeded'] for p in plans),
        qp_budget_misses=h['qp_budget_misses'],filter_transport_budget_misses=h['filter_transport_budget_misses'],
        loop_wall_s=summary['total_loop_wall_s'],new_run_total_wall_s=summary.get('total_new_run_wall_s'),
        simulate_computation_delay=False,source_summary_risk_type=summary['risk_input_type'],
        legacy_generic_metadata_note='Raw plan risk type labels name the causal transport interface. Method-specific mapped belief/evidence in planner_context and this risk_input_rule are authoritative; old raw logs are unmodified.')
    for name,stats in [('planning',statistics([p['solve_s'] for p in plans])),
        ('planner_transport',statistics([p['transport_wall_s'] for p in plans])),
        ('nlp',statistics([p['original_solve_time_ms']/1000 for p in plans])),
        ('qp',h['qp_timing']),('filter_transport',h['filter_transport_timing']),
        ('inference_or_diagnostic',summary['timing']['risk_inference'])]:
        for k in ('mean_ms','p95_ms','max_ms','samples'):row[name+'_'+k]=stats[k]
    # Additional observed stage deadlines: pipeline serial execution cannot
    # meet wall-clock schedules merely because its simulated calls are periodic.
    senses=rows(path/'perception_timing.csv')
    risks=[r for r in lines(path/'risk_inputs_and_updates.jsonl.gz') if r['phase']=='runtime']
    assert len(senses)==len(risks)
    sense_risk=[float(s['perception_and_background_s'])+r['inference_wall_s'] for s,r in zip(senses,risks)]
    combined=statistics(sense_risk)
    for k in ('mean_ms','p95_ms','max_ms'):row['perception_plus_inference_'+k]=combined[k]
    row['perception_plus_inference_budget_misses']=sum(t>scene.dt for t in sense_risk)
    row['control_budget_misses']=sum(r['control_s']>r['dt_s'] for r in controls)
    row['real_time_satisfied']=not(row['planning_budget_misses'] or row['planner_transport_max_ms']>row['planning_budget_ms']
        or row['perception_plus_inference_budget_misses'] or row['control_budget_misses'] or (row['qp_budget_misses'] or 0))
    if case is not None:
        row['minimum266_outline_gap_m']=summary['diagnostic_minimum_obb_gaps_m'].get('266')
        row.update(case_id=case['case']['id'],ego_original_id=case['roles']['ego_id'],target_original_id=case['roles']['target_id'],
            minimum_target_outline_gap_m=summary['target_minimum_obb_gap_m'],diagnostic_minimum_obb_gaps_m=summary['diagnostic_minimum_obb_gaps_m'])
        row['minimum'+case['roles']['target_id']+'_outline_gap_m']=summary['diagnostic_minimum_obb_gaps_m'].get(case['roles']['target_id'])
        emergence=load(path/'occlusion_events.json')
        reappeared=[r for r in emergence if r.get('visibility_history')=='REAPPEARANCE' and r.get('raw_first_visible_time_s') is not None]
        row['target_reappearance_original_time_s']=min((r['raw_first_visible_time_s'] for r in reappeared),default=None)
        row['target_reappearance_confirmation_time_s']=min((r['stable_visible_confirmation_time_s'] for r in reappeared if r.get('stable_visible_confirmation_time_s') is not None),default=None)
        row['target_pre_takeover_legal_measurements']=load(path/'initialization.json')['target_measurement_count']
        row['target_emergence_interpretation']='REAPPEARANCE_ONLY_AFTER_FULL_OCCLUSION; prior acquired history retained; null=no qualified transition observed before termination'
    save_json(Path(entry['export_dir'])/'unified_metrics.json',row)
    return row


def render(out,scene,entries,table,*,case=None):
    from datasets.jh_online_rendering import setup,patch
    plt=setup();task=load(out/'frozen_task.json');corridor=wkt.loads(task['assumed_corridor']['wkt'])
    region=wkt.loads(task['offline_interaction_region_wkt']);start=task['start_time_s']
    data={e['method_key']:dict(states=rows(Path(e['result_source'])/'states.csv'),
        controls=list(lines(Path(e['result_source'])/'execution_steps.jsonl.gz')),
        risk=[r for r in lines(Path(e['result_source'])/'risk_inputs_and_updates.jsonl.gz') if r['phase']=='runtime'],
        visibility=rows(Path(e['result_source'])/'visibility_frames.csv')) for e in entries}
    labels={e['method_key']:e['method'] for e in entries};end=max(t['terminal_original_time_s'] for t in table)
    ego_id='276' if case is None else case['roles']['ego_id']
    target_id='266' if case is None else case['roles']['target_id']
    key_background=[('257','#c59b35'),('266','#8053a5'),('293','#5c5051'),('294','#7a8d7e')] if case is None else list(zip(dict.fromkeys([case['roles']['occluder_id'],target_id,*case['evaluation']['diagnostic_ids']]),['#c59b35','#8053a5','#5c5051','#7a8d7e']))
    for item in table:
        oid=item['first_overlap_original_id']
        if oid and oid not in {k for k,_ in key_background}:key_background.append((oid,'#707878'))
    fig,axes=plt.subplots(1,2,figsize=(15,7),constrained_layout=True)
    for ax in axes:
        if hasattr(scene,'map_scenario'):
            for lane in scene.map_scenario.lanelet_network.lanelets:
                for vv in (lane.left_vertices,lane.right_vertices):ax.plot(vv[:,0],vv[:,1],color='#aab0b2',lw=.55,alpha=.65,zorder=0)
        patch(ax,corridor,fc='#e9ddc5',ec='#a58d67',alpha=.25,lw=.8)
        patch(ax,region,fc='#ecd3b0',ec='#b0a185',alpha=.18,lw=.8)
        xy=scene.tracks[ego_id].xy;ax.plot(xy[:,0],xy[:,1],':',color='.5',label=ego_id+' original reference (not executed)')
        for oid,col in key_background:
            if oid not in scene.tracks:continue
            tr=scene.tracks[oid];mask=(np.asarray(tr.times)>=start)&(np.asarray(tr.times)<=end);xy=tr.xy[mask]
            if len(xy):ax.plot(xy[:,0],xy[:,1],color=col,lw=1.2,alpha=.75,label=oid+' replay')
        for e,t in zip(entries,table):
            k=e['method_key'];s=data[k]['states'];x=[float(r['x_m']) for r in s];y=[float(r['y_m']) for r in s]
            ax.plot(x,y,color=COLORS[k],ls=STYLES[k],lw=2,label=labels[k])
            if t['first_overlap_original_id']:
                ax.plot(x[-1],y[-1],'x',ms=9,mew=1.8,color=COLORS[k])
                target=independent_source_state(scene.tracks[t['first_overlap_original_id']],t['first_overlap_original_time_s'],scene.dt,scene.config['sweep'])
                patch(ax,Polygon(vertices(target['xy'],target['yaw'],target['length'],target['width'])),fc='none',ec=COLORS[k],lw=1.1)
                # Identical endpoints are annotated once; the four-method
                # result table retains every independent run separately.
                if k in ('reactive_only','full'):
                    ax.annotate(f"{t['first_overlap_original_id']} overlap @ {t['first_overlap_original_time_s']:.2f}s",(x[-1],y[-1]),xytext=(10,-20 if k=='full' else 22),textcoords='offset points',fontsize=8,color=COLORS[k],arrowprops=dict(arrowstyle='->',color=COLORS[k],lw=.7))
            initial=task['initial_state'];body=Polygon(vertices((x[-1],y[-1]),float(s[-1]['body_yaw_model_rad']),initial['length'],initial['width']))
            patch(ax,body,fc='none',ec=COLORS[k],lw=1.2)
        ax.set_aspect('equal');ax.grid(alpha=.15);ax.set(xlabel='x / m',ylabel='y / m')
    from matplotlib.patches import Circle
    goal=task['goal'];center=(goal['center_x_m'],goal['center_y_m'])
    for ax in axes:
        ax.add_patch(Circle(center,goal['radius_m'],fill=False,ec='#505050',lw=1.2,ls='--'))
    axes[0].annotate('Frozen goal region',center,xytext=(center[0]+3,center[1]+3),fontsize=8,arrowprops=dict(arrowstyle='->',color='.4'))
    if center is None and 'wkt' in goal:patch(axes[0],wkt.loads(goal['wkt']),fc='none',ec='#555555',lw=1)
    # The frozen goal schema itself is displayed by exact geometry, not fitted
    # again from these outcomes.
    for k,v in goal.items():
        if 'wkt' in k and isinstance(v,str):
            for ax in axes:patch(ax,wkt.loads(v),fc='none',ec='#555555',lw=1.1)
    axes[0].legend(fontsize=7,loc='best');axes[0].set_title('Frozen assumed corridor; each curve stops at own termination')
    last_xy=np.array([[float(data[k]['states'][-1]['x_m']),float(data[k]['states'][-1]['y_m'])] for k in data])
    axes[1].set_xlim(last_xy[:,0].min()-8,last_xy[:,0].max()+8);axes[1].set_ylim(last_xy[:,1].min()-8,last_xy[:,1].max()+8)
    axes[1].set_title('First template OBB overlaps (crosses); no safety ranking')
    fig.suptitle('JH01 four methods — current migration / synthetic removal of 284' if case is None else case['case']['id']+' / four NEW independent closed loops')
    fig.savefig(out/'figure1_trajectories_contact.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(14,10),sharex=True,constrained_layout=True)
    for e,t in zip(entries,table):
        k=e['method_key'];col=COLORS[k];d=data[k];ss=d['states'];rr=d['risk'];cc=d['controls']
        axes[0].plot([float(r['original_time_s']) for r in ss],[float(r['speed_mps']) for r in ss],color=col,ls=STYLES[k],label=labels[k])
        axes[1].step([r['source_time_s'] for r in rr],[r['planner_context']['final_belief'] for r in rr],where='post',color=col,ls=STYLES[k])
        vv=d['visibility']
        axes[2].step([float(v['original_time_s']) for v in vv],[float(v['visible_sample_fraction']) if v.get('visible_sample_fraction','')!='' else np.nan for v in vv],where='post',color=col,ls=STYLES[k],label=labels[k])
        emergence=load(Path(e['result_source'])/'occlusion_events.json')
        for event in emergence:
            for field,marker,height in [('raw_first_visible_time_s','^',.08),('first_fully_visible_time_s','s',.92),('stable_visible_confirmation_time_s','D',.18)]:
                if event.get(field) is not None:axes[2].plot(event[field],height,marker,ms=5,color=col)
        brakes=[r['source_time_s'] for r in cc if r['actual_acceleration_mps2']<-.05]
        if brakes:axes[0].plot(brakes[0],next(float(s['speed_mps']) for s in ss if float(s['original_time_s'])>=brakes[0]),'v',color=col,ms=5)
        if t['first_overlap_original_time_s'] is not None:
            for ax in axes:ax.axvline(t['first_overlap_original_time_s'],color=col,ls=':',lw=.9,alpha=.75)
    axes[0].legend(fontsize=8,ncol=2);axes[0].set_ylabel('Speed / m/s');axes[1].set_ylabel('Risk used by planner\n(not calibrated probability)')
    axes[2].set_ylabel(target_id+' visible / eligible\ncontour samples');axes[2].set_xlabel('Original frame_time / s')
    axes[1].set_ylim(-.04,1.04);axes[2].set_ylim(-.04,1.04)
    for ax in axes:ax.grid(alpha=.18)
    axes[2].text(.98,.45,'Visibility markers: triangle=raw reveal; square=all samples; diamond=3-frame confirmation',transform=axes[2].transAxes,ha='right',fontsize=8)
    if not any(int(v.get('eligible_samples') or 0)>0 for d in data.values() for v in d['visibility']):
        axes[2].text(.5,.65,'No eligible '+target_id+' samples: occlusion / reappearance N/A',transform=axes[2].transAxes,ha='center',fontsize=10)
        end=float(scene.tracks[target_id].times[-1])
        axes[2].axvline(end,color='.5',ls=':',lw=1)
        axes[2].text(end,.08,'Source target track ends '+f'{end:.2f}s',rotation=90,fontsize=8,va='bottom',color='.4')
    fig.suptitle('Closed-loop speed, actual control risk and visibility; dotted lines = first overlap; speed triangles = first a < -0.05')
    fig.savefig(out/'figure2_speed_risk_events.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(4,1,figsize=(14,11),sharex=True,constrained_layout=True)
    for e in entries:
        k=e['method_key'];col=COLORS[k];cc=data[k]['controls'];t=[r['source_time_s'] for r in cc]
        axes[0].plot(t,[r['policy_acceleration_mps2'] for r in cc],color=col,ls=STYLES[k],label=labels[k])
        axes[1].plot(t,[r['actual_acceleration_mps2'] for r in cc],color=col,ls=STYLES[k])
        call=[r['hocbf'] for r in cc if r['hocbf_called']]
        if call:
            tc=[r['source_time_s'] for r in call]
            axes[0].plot(tc,[r['filter_output_mps2'] for r in call],'.',color=col,ms=4)
            axes[2].plot(tc,[r['h_m'] for r in call],'-',color=col,label=labels[k]+' h / m')
            axes[3].plot(tc,[r['raw_residual_actual_mps2'] for r in call],'-',color=col,label=labels[k]+' raw actual')
            axes[3].plot(tc,[r['qp_with_slack_residual_mps2'] if r['qp_with_slack_residual_mps2'] is not None else np.nan for r in call],'--',color=col,label=labels[k]+' softened QP')
            fail=[r for r in call if r['original_failure_handling'] or r['transport_failure_handling']]
            for r in fail:axes[3].plot(r['source_time_s'],r['raw_residual_actual_mps2'],'x',color=col)
        limited=[r for r in cc if r['acceleration_limited'] or r['motion_rate_limited']]
        if limited:axes[1].scatter([r['source_time_s'] for r in limited],[r['actual_acceleration_mps2'] for r in limited],s=3,color=col,alpha=.2)
    axes[0].legend(fontsize=8,ncol=2)
    for ax in axes[2:]:
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,ncol=2)
    if not any(r['hocbf_called'] for d in data.values() for r in d['controls']):
        axes[2].text(.5,.5,'HOCBF enabled where configured; no QP activation before termination',ha='center',transform=axes[2].transAxes)
        axes[3].text(.5,.5,'Constraint residual: N/A (no QP solve)',ha='center',transform=axes[3].transAxes)
    axes[0].set_ylabel('Strategy nominal a\nQP output dots / m/s²');axes[1].set_ylabel('Executed a / m/s²')
    axes[2].set_ylabel('Original h / m\ncalled ticks only');axes[3].set_ylabel('Residual / m/s²\ncalled ticks only');axes[3].set_xlabel('Original frame_time / s')
    axes[3].axhline(0,color='.4',lw=.7)
    for ax in axes:ax.grid(alpha=.18)
    fig.suptitle('Existing strategy -> original soft QP -> physical execution; blank constraint segments = not called')
    fig.savefig(out/'figure3_control_constraints.png',dpi=170);plt.close(fig)


def export(out,scene):
    out=Path(out);entries=load(out/'run_index.json');assert len(entries)==4
    table=[metrics(e,scene) for e in entries]
    save_json(out/'four_method_results.json',table);save_csv(out/'four_method_results.csv',table,rename=False)
    index=[]
    wanted=['frozen_config.json','frozen_task.json','initialization.json','participant_roles.csv',
        'history_measurements.csv','history_visibility.csv','visibility_frames.csv','measurements.csv',
        'risk_inputs_and_updates.jsonl.gz','risk_update_summary.csv','planning_cycles.jsonl.gz','planning_summary.csv',
        'controller_inputs.jsonl.gz','execution_steps.jsonl.gz','states.csv','background_consistency.csv',
        'first_contacts.csv','termination.json','occlusion_events.json','planner_worker_identity.json',
        'hocbf_events.jsonl.gz','hocbf_constraints.csv','hocbf_object_membership.csv','original_hocbf_identity.json','summary.json']
    from datasets.sind_native_commonroad import sha256
    for e in entries:
        source=Path(e['result_source'])
        for name in wanted:
            p=source/name
            index.append(dict(method=e['method'],method_key=e['method_key'],source_kind=e['source_kind'],
                artifact=name,exists=p.is_file(),absolute_path=str(p.resolve()),sha256=sha256(p) if p.is_file() else None,
                origin='ORIGINAL_SAVED_LOG' if p.is_file() else 'NOT_AVAILABLE_NOT_RECONSTRUCTED',
                note='Full constraint events are embedded in execution_steps even if no flat constraint CSV exists' if name in ('hocbf_constraints.csv','hocbf_object_membership.csv') else ''))
    save_csv(out/'log_index.csv',index,rename=False);save_json(out/'log_index.json',index)
    # Separate from original files: method-qualified events avoid legacy raw
    # scope labels accidentally conflating the four independent simulations.
    events=[]
    for e in entries:
        for item in load(Path(e['result_source'])/'occlusion_events.json'):
            events.append(dict(method=e['method'],method_key=e['method_key'],
                scenario_method_uid=load(out/'frozen_config.json')['common']['scene_uid']+'__'+e['method_key'],
                record_origin='SAVED_OCCLUSION_EVENT_NOT_RECOMPUTED',**item))
    save_csv(out/'visibility_events.csv',events,rename=False)
    render(out,scene,entries,table)
    from scripts.validate_jh01_four_methods import validate
    verdict=validate(out,scene=scene)
    write_report(out,table,verdict)
    print('FOUR_METHOD_RESULTS='+json.dumps([{k:r[k] for k in ('method','task_completed','first_overlap_original_id','first_overlap_original_time_s')} for r in table],ensure_ascii=False),flush=True)


def write_report(out,table,verdict):
    f=load(out/'frozen_config.json');bg=load(out/'run_index.json');texts=[]
    texts.append('# JH01四方法统一导出（当前JH迁移实现）\n')
    texts.append('本轮完成四方法独立闭环流程及统一导出。仅移除284，为合成消融；全部116名背景参与者保留，包括293、294。汽车类动态遮挡白名单保留257；NLP固定最近8个合法对象，其余对象仍参与全部背景模板OBB评价。没有碰撞修复、策略一致性整改、候选筛选、新约束或敏感性实验。\n')
    texts.append('| 方法 | 来源 | 任务 | 首次模板重叠（原始s／仿真s） | 全背景／266／293最小轮廓间距m | 规划均值／P95／最大ms | 超0.2s次数 | HOCBF调用／实际修正 |\n|---|---|---|---|---|---|---|---|')
    for r in table:
        contact=(f"{r['first_overlap_original_id']} @ {r['first_overlap_original_time_s']:.2f}／{r['first_overlap_simulation_time_s']:.2f}" if r['first_overlap_original_id'] else '无')
        texts.append(f"| {r['method']} | {'新跑' if r['result_source_kind']=='NEW_CLOSED_LOOP' else '核验复用'} | {'完成' if r['task_completed'] else '未完成'} | {contact} | {r['minimum_all_background_outline_gap_m']:.3f}／{r['minimum266_outline_gap_m']:.3f}／{r['minimum293_outline_gap_m']:.3f} | {r['planning_mean_ms']:.2f}／{r['planning_p95_ms']:.2f}／{r['planning_max_ms']:.2f} | {r['planning_budget_misses']} | {r['hocbf_calls']}／{r['hocbf_actual_control_changed_steps']} |")
    texts.append('\n方法定义来自398冻结resolved_method_configs及joint_simulator实际调用。Reactive-only控制风险与证据置零；Worst-case对当前有效隐藏冲突路径取1，无有效路径取0，并保留原HOCBF；另外两组用当前第三章在线更新，区别为原HOCBF关闭／启用。全部方法共享探索／后备规划、creep和执行边界，但各自从实际状态重算观测、记忆、风险和规划。诊断在线信念与实际控制输入分开保存。原JH迁移器尚无398独立弯道速度上限分支，本轮未补入；Reactive风险0时原隐藏速度上限阈值已使其不激活。\n')
    texts.append(f"共同配置指纹：`{f['common_fingerprint']}`。`method_definitions.csv`列开关、入口与来源；`run_index.json`和`log_index.csv`列出每组原始日志绝对路径及SHA256。复用组校验共同配置、原模块hash和数值运行内核AST；启用组历史标签修正只影响名称。无HOCBF逐步策略回放与已保存关键状态相同；复用没有冒充新的NLP实跑。\n")
    texts.append('统一评价为全部有效背景模板OBB间距与交集面积（面积阈值1e-6m²）。原398的1.8m仅仍存在于原软QP的内部间距映射，未用于主表碰撞判据。每条曲线截止于自身终止。未完成任务的完成／通过时间为空；无冻结JH参考通过时间，不计算效率，也不迁移398均速效率。第一次离散重叠时间不是连续接触真值。\n')
    texts.append('原软QP只在指定266的合法CV判断hard_stop或predicted_conflict时调用，仅过滤纵向加速度。293进入最近8不自动产生HOCBF约束；未加入新的293或潜在路径约束。h、psi1、原始残差、软化残差、最终控制残差分开计算，违反阈值沿用原epsilon=0.001。QP成功不等于原始约束满足。未调用的约束量和求解耗时为空，调用次数为0。\n')
    texts.append('计时范围：规划solve_s包含当前输入适配、候选rollout和NLP，不含外部感知、IPC和绘图；另列NLP、IPC、感知加推断、控制、QP。loop_wall包含原始循环内日志写入、评估与打印，不含预构建和后处理。新跑另列初始化至日志写完的墙钟时间；复用组没有该历史字段，保留空值。8槽NLP在循环前预构建，首次求解无丢弃，不重新热身；各组来自不同运行时段，耗时不是受控硬件基准。原生frame_time约0.04s感知及风险更新，0.2s规划，控制／积分／接触检查使用实际约0.01s；没有模拟计算延迟。\n')
    for r in table:
        q='不适用（无实际求解）' if r['qp_samples']==0 else f"{r['qp_mean_ms']:.3f}／{r['qp_p95_ms']:.3f}／{r['qp_max_ms']:.3f}ms"
        texts.append(f"- {r['method']}：终止原因`{r['termination_reason']}`；最大纵向减速度{r['maximum_longitudinal_deceleration_mps2']:.4f}m/s²；规划失败{r['planning_solver_failure_cycles']}，原求解器应急序列{r['planning_original_emergency_sequence_cycles']}；QP均值／P95／最大{q}；原始实际控制约束违反{r['hocbf_raw_actual_violation_steps'] if r['hocbf_raw_actual_violation_steps'] is not None else '不适用'}；感知+推断超0.04s {r['perception_plus_inference_budget_misses']}次；控制超实际dt {r['control_budget_misses']}次；实时性{'满足本次记录预算但非硬实时证明' if r['real_time_satisfied'] else '未满足记录预算'}。")
    texts.append(f"\n独立验收：`validation.json` passed={verdict['passed']}；逐步控制、动力学、规划初始状态、方法风险映射、原始／软化／执行残差及首次接触复算。保护文件{verdict['protected_files_checked']}项，无修改。新旧结果不改写。`test_results.json`保存本轮直接相关测试，不要求四方法具有预设优劣排序。\n")
    texts.append('仍缺少或受限：完整隐式风险网格未进入NLP（当前传max路径信念等标量）；人工假设潜在横穿路径、9m走廊和模板尺寸；Angle为运动方向代理；接管前仅1帧合法历史，无目标266观测，不能宣称时序热身充分；CV预测、非反应背景；NLP显式项为软中心势场而非全OBB硬避碰；探索／后备共同前缀及当前选择，creep可能覆盖规划加速度；原软HOCBF为静态墙局部代理，不能宣称动态VRU安全保证。信号和通行权UNKNOWN。未经校准信念不是真实VRU存在概率。\n')
    texts.append('后续事项仅登记，不在本轮实施：碰撞归因与修复、creep与规划一致性、候选几何筛选、预测适用性、动态HOCBF、完整风险网格接入与时序历史充分性。首次重叠延后或对象改变不自动解释为安全／效率改善。\n')
    texts.append('复现（项目根目录PowerShell；已有目录自动加后缀）：\n```powershell\n& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 scripts/run_jh01_four_methods.py\n& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 scripts/validate_jh01_four_methods.py --output-dir outputs/jh01_four_method_export\n& .\\.venv-sind-commonroad\\Scripts\\python.exe -X utf8 -m unittest tests.test_jh_four_methods -v\n```\n可选`--rerun-all`只在需要重新生成四组时使用；默认严格核验复用已有两组。输出路径以后打印的OUTPUT_DIR为准。本轮未运行其余案例或敏感性。')
    (out/'report.md').write_text('\n'.join(texts)+'\n',encoding='utf-8')
