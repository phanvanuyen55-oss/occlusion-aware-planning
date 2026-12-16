"""CLI: three exact-source JH packages and five baseline relationships."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import unittest
import csv

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

import numpy as np
from datasets.jh_scene import scan_source,JHScene,export_pb
from datasets.jh_original_audit import analyse_scene,path_turn
from datasets.sind_native_commonroad import sha256,environment_inventory
from datasets.visibility_2d import VisibilityConfig,probe_backend


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,set,np.ndarray)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,Path):return str(value)
    return value


def save_json(path,value):
    Path(path).write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def external_row(row):
    # Legacy interval kernels use source_frame_* internally. JH has no frame ID.
    out={}
    for key,value in row.items():
        key={'target_source_first_frame':'target_first_observed_analysis_sample_index',
             'next_full_occlusion_frame':'next_full_occlusion_analysis_sample_index'}.get(key,key)
        key=key.replace('source_frame_id','analysis_sample_index').replace('source_frame','analysis_sample_index')
        if isinstance(value,dict):value=external_row(value)
        elif isinstance(value,list):value=[external_row(v) if isinstance(v,dict) else v for v in value]
        out[key]=value
    return out


def save_csv(path,rows,fields=None,rename=True):
    rows=[external_row(r) if rename else r for r in rows];keys=fields or list(dict.fromkeys(k for r in rows for k in r)) or ['scene_uid','relation_uid','status']
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,keys);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(clean(v),ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list,tuple,np.ndarray)) else clean(v) for k,v in row.items()})


def protected_inventory(output,source):
    output=output.resolve();paths={source.resolve()}
    for root in (ROOT/'outputs',ROOT/'configs'):
        for base,dirs,files in os.walk(root,followlinks=False):
            dirs[:]=[d for d in dirs if d not in ('node_modules','__pycache__') and not Path(base,d).is_junction() and not Path(base,d).resolve().is_relative_to(output)]
            for name in files:
                p=Path(base,name)
                if not p.resolve().is_relative_to(output):paths.add(p.resolve())
    for name in ('datasets/visibility_2d.py','datasets/sind_case_visibility.py','datasets/sind_interaction_audit.py',
        'datasets/sind_controlled_scene.py','planning_control/controlled_ego_336.py','scripts/replay_sind_manual.py'):
        p=ROOT/name
        if p.exists():paths.add(p.resolve())
    extra=ROOT/'data/unused_legacy_interaction'
    for name in ('archive/Intersection/Intersection/OSM/JH.osm','jh_replay_tool/jh_replay_data.py','jh_intersection_visualizer.py'):
        p=extra/name
        if p.exists():paths.add(p.resolve())
    return {str(p):sha256(p) for p in sorted(paths)}


def run_tests(output):
    names=['tests.test_jh_original_scene','tests.test_sind_controlled_ego_336','tests.test_visibility_2d',
        'tests.test_sind_case_visibility','tests.test_sind_dynamic_commonroad','tests.test_sind_interaction_audit']
    buffer=io.StringIO();result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    (output/'tests.txt').write_text(buffer.getvalue(),encoding='utf-8')
    if not result.wasSuccessful():raise RuntimeError('Related tests failed: see tests.txt')
    return dict(passed=True,tests_run=result.testsRun,suites=names)


def implementation_inventory():
    names=['configs/jh_original_scene_audit.json','datasets/jh_scene.py','datasets/jh_original_audit.py',
        'datasets/jh_rendering.py','scripts/audit_jh_original_scenes.py','scripts/validate_jh_original_scenes.py',
        'tests/test_jh_original_scene.py','docs/jh_original_scene_audit.md',
        'datasets/visibility_2d.py','datasets/sind_case_visibility.py','datasets/sind_interaction_audit.py',
        'datasets/occlusion_screening.py','datasets/sind_controlled_scene.py','planning_control/controlled_ego_336.py']
    return dict(files={str(ROOT/name):sha256(ROOT/name) for name in names},
        reused_interfaces=['Body','TruthAgent','Detection','ObservationMemory'],
        changed_accepted_SinD_modules=False,controlled_JH_simulation_run=False)


def package_scene(scene,directory):
    directory.mkdir(parents=True,exist_ok=True)
    mapping,pb_check=export_pb(scene,directory)
    save_csv(directory/'participant_id_mapping.csv',mapping);save_json(directory/'participant_id_mapping.json',dict(participants=mapping))
    save_csv(directory/'source_observations.csv',scene.raw_rows,rename=False)
    save_csv(directory/'model_samples.csv',scene.samples,rename=False)
    save_csv(directory/'invalid_geometry_observations.csv',scene.invalid_rows,rename=False)
    raw_time_strings={}
    for row in scene.raw_rows:raw_time_strings.setdefault(float(row['frame_time']),set()).add(row['frame_time'])
    save_csv(directory/'time_mapping.csv',[dict(scene_uid=scene.uid,analysis_sample_index=step,cr_time_step=step,raw_frame_id=None,
        original_frame_time_s=time,relative_time_s=time-scene.group['start_time_s'],
        delta_from_previous_observed_time_s=time-scene.times[previous] if previous is not None else None,
        raw_frame_time_strings=sorted(raw_time_strings[time]))
        for previous,step in zip([None,*sorted(scene.times)[:-1]],sorted(scene.times)) for time in [scene.times[step]]])
    life=[]
    for oid in scene.ids:
        rr=[r for r in scene.samples if r['original_id']==oid];source=scene.lifetimes[oid]
        role='original_observer_reference' if oid==scene.group['observer'] else 'designated_blocker_pending_geometric_check' if oid==scene.group['designated_occluder'] else 'selected_target' if oid in scene.group['targets'] else 'background'
        life.append(dict(scene_uid=scene.uid,original_id=oid,simulation_actor_id=scene.ids[oid],role=role,**source,
            package_valid_geometry_samples=len(rr),package_first_valid_time_s=rr[0]['original_time_s'] if rr else None,package_last_valid_time_s=rr[-1]['original_time_s'] if rr else None,
            package_raw_samples=sum(r['vehicle_id'].strip()==oid for r in scene.raw_rows),package_invalid_geometry_samples=sum(r['vehicle_id'].strip()==oid for r in scene.invalid_rows),
            source_class_preserved=True,dimensions_source='template_not_measured'))
    save_csv(directory/'participant_lifetimes.csv',life)
    save_json(directory/'package_check.json',pb_check)
    save_json(directory/'scene_config.json',dict(scene_uid=scene.uid,group={k:v for k,v in scene.group.items() if k not in ('rows','times')},
        coordinates=scene.config['coordinates'],orientation=scene.config['orientation'],dimensions=scene.config['dimensions'],
        time=scene.config['time'],scenario_dt=scene.dt,raw_input_unchanged=True,source_identity=['JH',scene.config['video_id'],'original_id'],
        original_observer_still_in_baseline=True,controlled_ego_replacement_performed=False,all_context_retained=True))
    return pb_check


def report(output,all_summaries,packages,checks,source_audit):
    lines=['# JH 三组原始场景与五条关系验收','',
        '本轮为原始轨迹基线，尚未替换受控自车。保留全部背景与真实进出；低风险、无完全遮挡或无碰撞均不自动删除。3组场景对应5条关系，JH03的三个目标共享交通场景，不能计作三个独立场景。','',
        '**数据限制：CSV没有实测尺寸、独立车身朝向或原始frame_id。**尺寸全部为既有JH类别模板（行人0.7方形）；运动方向仅作为OBB与视场的朝向代理。米制沿用既有适配器的1:1工程解释，缺少独立尺度标定，距离、面积及50米视距结论受此约束。无已验证JH地图配准，PB中道路网络为空，图不伪造道路。信号保护与通行权UNKNOWN。','',
        '依据：[官方论文4.2节](https://arxiv.org/html/2503.23365v3#S4.SS2)将world_x/world_y定义为检测框中心、Angle定义为运动方向角；[作者数据页](https://www.kaggle.com/datasets/zcyan2/mixed-traffic-trajectory-dataset-in-from-shanghai)。本机原始字段、单位证据与数值一致性记录于source_audit.json。','',
        '## 时间与协议','',
        '使用原始frame_time。选定窗口核对0.04秒网格，CommonRoad步号/analysis_sample_index从各包起点派生，绝非原始帧号。录制开头存在0.001及0.039秒间隔，未强行全录制重采样。缺失/无效状态保存在独立表，PB按连续片段分ID，未插值补齐。',
        '50米、120°、几何中心、0.5米边界采样及容差均继承原配置。全部有效类别作为不透明二维遮挡物，排除观察者及当前目标。完整轮廓均在量程/视场内且有效采样点全部受阻才记为完全遮挡；有裁切另记。比例是离散边界采样比例，不是面积比例。稳定显现确认=连续3个无裁切时刻至少一个采样点可见，确认时刻为第3时刻。',
        '扫掠复用相邻OBB四子步凸包片段，跨缺帧断开，不对整条轨迹做凸包。占用边界分辨率约0.01秒，使用“交汇区域占用间隔”，不称PET；交汇区域同时占用不等于同时刻OBB重叠。原始时刻和子步插值的重叠分开保存。','',
        '## 场景包','', '| 组别 | 原始时间范围(s) | 全部参与者 | 原始观测 | 有效几何 | PB连续片段 | 原始自车与背景OBB重叠记录 |','|---|---:|---:|---:|---:|---:|---:|']
    for p in packages:
        lines.append(f"|{p['group_id']}|{p['start_time_s']:.2f}–{p['end_time_s']:.2f}|{p['all_raw_participants']}|{p['raw_observations']}|{p['valid_geometry_samples']}|{p['dynamic_segment_count']}|{p['ego_background_overlap_records']}|")
    lines+=['','## 五条关系','', '| 关系 | 同时在场样本 | 无裁切完全遮挡样本/段 | 最长跨度/离散覆盖(s) | 观测显现次数 | 交汇组件/最小占用间隔(s) | 同时刻最小OBB距离 |','|---|---:|---:|---:|---:|---:|---:|']
    notes=[]
    for s in all_summaries:
        fmt=lambda v:'—' if v is None else f'{v:.3f}'
        lines.append(f"|{s['group_id']} {s['observer_original_id']}—{s['designated_occluder_original_id']}—{s['target_original_id']}|{s['common_observed_samples']}|{s['model_full_occlusion_frames']}/{s['full_subinterval_count']}|{fmt(s['longest_full_sample_time_span_s'])}/{fmt(s['longest_full_discrete_coverage_s'])}|{s['observed_adjacent_reveals']}|{s['positive_area_intersection_components']}/{fmt(s['minimum_region_occupancy_gap_s'])}|{fmt(s['minimum_obb_distance_m'])}|")
        notes.append(f"- {s['group_id']} {s['observer_original_id']}→{s['target_original_id']}：完全遮挡段中实际有效遮挡者{','.join(s['full_hidden_effective_blocker_original_ids']) or '无无裁切完全遮挡'}；指定遮挡者实际阻挡边界采样的时刻数{s['designated_blocker_effective_frames']}。这些时刻的前后关系{s['designated_blocker_relative_positions_during_effective_occlusion']}，同步运动方向{s['simultaneous_motion_directions_during_designated_occlusion']}。")
    lines+=['',*notes]
    lines+=['','## 转向补查','']
    for gid in dict.fromkeys(s['group_id'] for s in all_summaries):
        s=next(s for s in all_summaries if s['group_id']==gid);turn=s['observer_turn']
        lines.append(f"- {gid} 观察车{s['observer_original_id']}：{turn['full_turn']}，{turn['full_turn_reason']}；路径长度{turn['path_length_original_units']:.3f}，端点方向变化{turn.get('signed_endpoint_change_deg')}°。仅为原坐标系完整/局部轨迹证据，不能推出无保护左转。")
    lines+=['','## 逐关系证据及截断','']
    for s in all_summaries:
        directory=output/s['group_id'];prefix=s['observer_original_id']+'—'+s['target_original_id']
        with (directory/'full_occlusion_and_reveals.csv').open(encoding='utf-8-sig',newline='') as f:events=[e for e in csv.DictReader(f) if e.get('target_original_id')==s['target_original_id']]
        with (directory/'visibility_frames.csv').open(encoding='utf-8-sig',newline='') as f:frames=[r for r in csv.DictReader(f) if r['target_original_id']==s['target_original_id'] and r['observer_presence']==r['target_presence']=='observed']
        statuses=dict(Counter(r['occlusion_class'] for r in frames))
        lines.append(f"- {prefix} 同时在场状态统计：{statuses}。")
        longest=max(events,key=lambda e:int(e['sampled_frame_count']),default=None)
        if longest:
            lines.append(f"  最长观测完全遮挡段 {longest['start_time_s']}–{longest['end_time_s']}秒，{longest['sampled_frame_count']}个采样；左/右截断={longest['left_censored']}/{longest['right_censored']}，结束原因={longest['end_reason']}。截断段的离散覆盖不是完整物理遮挡持续时间。")
        for event in events:
            if event['emergence_observed']=='True':lines.append(f"  观测显现 {event['raw_first_visible_time_s']}秒；在同一连续完整覆盖跟踪段内，全部采样点可见={event['first_fully_visible_time_s'] or '未观测'}，连续3次至少一点可见确认={event['stable_visible_confirmation_time_s'] or '未确认'}；历史={event['visibility_history']}。")
        if not s['observed_adjacent_reveals']:lines.append('  没有可认定的连续遮挡到可见转换；量程/视场覆盖恢复、首次进入记录不替代显现。')
        lines.append(f"  观测有限轨迹扫掠正面积交汇组件={s['positive_area_intersection_components']}；没有交汇只表示现有观测路径范围，不对轨迹结束之后外推。")
    independent=output/'independent_validation.json';validation_line='- 独立产物复核尚未完成。'
    if independent.exists():
        v=json.loads(independent.read_text(encoding='utf-8'));validation_line=f"- 独立产物复核通过：逐行比对{v['source_rows_compared']}条原始观测；重读{v['pb_observations_compared']}个PB状态；重算{v['visibility_pairs_recomputed']}个有效关系、{v['boundary_samples_and_hit_lists_checked']}个轮廓点/命中列表、{v['full_hidden_intervals_recomputed']}个完全遮挡区间。详见independent_validation.json。"
    lines+=['','## 验证与复现','',f"- 前置及回归测试：{checks['tests']['tests_run']}项通过。",f"- 三包PB重新读取逐样本比较位置、速度、朝向及占用几何，结果见package_checks.json。",f"- 保护文件：{checks['protected_count']}个，SHA256改变{len(checks['changed_protected_files'])}个。",validation_line,
        '- 逐时刻、所有遮挡者贡献/共同遮挡、完全遮挡与显现、区域占用和原始OBB重叠均保存在各组目录；空表保留标题与原因，不制造事件。',
        '- 原始角度与速度方向误差包含显著长尾，故未把Angle当作实测车身朝向。低速方向代理、尺寸模板、尺度、无地图及二维高度忽略均限制结论；模板OBB重叠不证明真实碰撞。',
        '- JH03三轮车Tuk-Tuk原始类别与几何保留；当前IO不支持tricycle枚举，PB类型显式UNKNOWN，映射表保留原类别，所有有效三轮车仍参与遮挡与重叠检查。',
        '- 本阶段不根据结果修改阈值，不输出论文主实验资格或驾驶避让因果；同向只指同步运动方向和几何前后，不证明同车道跟随。','',
        '在项目根目录PowerShell运行：','', '```powershell',
        '& .\\.venv-sind-commonroad\\Scripts\\python.exe scripts/audit_jh_original_scenes.py --output-dir outputs/jh_original_scene_audit_reproduction',
        '& .\\.venv-sind-commonroad\\Scripts\\python.exe scripts/validate_jh_original_scenes.py --output-dir outputs/jh_original_scene_audit_reproduction',
        '```','', '单组可加 `--group JH01`。输出目录必须为空，避免覆盖既有验收结果。使用已有独立环境，不安装或升级依赖。']
    (output/'acceptance_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,default=ROOT/'configs/jh_original_scene_audit.json')
    parser.add_argument('--source',type=Path);parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/jh_original_scene_audit')
    parser.add_argument('--group',choices=['JH01','JH02','JH03']);parser.add_argument('--no-animation',action='store_true',help='Diagnostic-only run without renders; not full visual acceptance')
    parser.add_argument('--resume',action='store_true',help='Continue incomplete groups only after exact source/config/protected-file checks; completed groups are not overwritten')
    args=parser.parse_args();config=json.loads(args.config.read_text(encoding='utf-8'));source=args.source or Path(config['source_csv']);output=args.output_dir.resolve()
    existing=output.exists() and any(output.iterdir())
    if existing and not args.resume:raise FileExistsError('Output must be new/empty, or --resume matching incomplete work; accepted results are never overwritten: '+str(output))
    if sha256(source)!=config['source_sha256']:raise ValueError('JH source hash differs from fixed accepted source; inspect release before use')
    output.mkdir(parents=True,exist_ok=True)
    if existing:
        previous=json.loads((output/'actual_config.json').read_text(encoding='utf-8'))
        if previous['config']!=config or Path(previous['source']).resolve()!=source.resolve():raise ValueError('Resume source/config mismatch')
        before=json.loads((output/'protected_inputs_before.json').read_text(encoding='utf-8'))
        changed=[p for p,h in before.items() if not Path(p).is_file() or sha256(Path(p))!=h]
        if changed:raise ValueError('Protected input changed before resume '+str(changed))
    else:
        before=protected_inventory(output,source);save_json(output/'protected_inputs_before.json',before)
    checks=dict(tests=run_tests(output));print('Geometry/adapter/control regressions passed',flush=True)
    groups,life,audit=scan_source(source,config)
    save_json(output/'actual_config.json',dict(config=config,visibility=json.loads((ROOT/config['visibility_config']).read_text(encoding='utf-8')),
        JH_interpretation_overrides=dict(orientation=config['orientation'],dimensions=config['dimensions'],
            note='Inherited SinD descriptive notes about measured body yaw and 0.6 m pedestrian size do not apply to JH. Numerical visibility settings are inherited unchanged; actual JH proxies/templates above take precedence.'),
        environment=environment_inventory(),backend=probe_backend(),source=str(source),source_sha256=sha256(source),created=datetime.now().isoformat()))
    save_json(output/'source_audit.json',audit);save_json(output/'source_lifetimes.json',life)
    vc=VisibilityConfig.from_dict(json.loads((ROOT/config['visibility_config']).read_text(encoding='utf-8')))
    summaries=[];packages=[];package_checks=[]
    if existing and (output/'scene_packages.csv').exists():
        with (output/'scene_packages.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                packages.append({k:(float(v) if k in ('start_time_s','end_time_s','dt_s') else int(v) if k not in ('scene_uid','group_id') else v) for k,v in row.items()})
        summaries=json.loads((output/'relation_summary.json').read_text(encoding='utf-8'))
        package_checks=json.loads((output/'package_checks.json').read_text(encoding='utf-8'))
    for group in groups:
        if args.group and group['group_id']!=args.group:continue
        if group['group_id'] in {p['group_id'] for p in packages}:
            print('Preserving completed package '+group['group_id'],flush=True);continue
        print('Packaging '+group['group_id'],flush=True);scene=JHScene.from_group(group,life,config,vc);directory=output/group['group_id'];pb=package_scene(scene,directory)
        print('PB roundtrip passed; baseline '+group['group_id'],flush=True);result=analyse_scene(scene,lambda s:print(s,flush=True))
        save_csv(directory/'visibility_frames.csv',[r for rr in result['rows'].values() for r in rr]);save_csv(directory/'occluder_contributions.csv',result['contributions'])
        save_csv(directory/'joint_occluder_contributions.csv',result['joint_contributions']);save_csv(directory/'full_occlusion_and_reveals.csv',result['events'])
        save_csv(directory/'interaction_regions.csv',result['regions']);save_csv(directory/'region_occupancy_visits.csv',result['visits'])
        save_csv(directory/'occlusion_region_phases.csv',result['event_regions']);save_csv(directory/'simultaneous_obb_distances.csv',result['distances'])
        save_csv(directory/'original_obb_overlaps.csv',result['overlaps']);save_json(directory/'relation_summary.json',result['relations'])
        with (directory/'target_boundary_samples.jsonl').open('w',encoding='utf-8') as f:
            for target,steps in result['samples'].items():
                for step,samples in steps.items():f.write(json.dumps(clean(dict(scene_uid=scene.uid,target_original_id=target,analysis_sample_index=step,original_frame_time_s=scene.times[step],samples=samples)),ensure_ascii=False,allow_nan=False)+'\n')
        save_csv(directory/'observer_turn_diagnostic.csv',[path_turn(scene.tracks[group['observer']],config['turn'])])
        render_check=dict(rendered=False)
        if not args.no_animation:
            from datasets.jh_rendering import render_scene
            print('Rendering '+group['group_id'],flush=True);render_check=render_scene(scene,result,directory/'figures',save_csv)
        save_json(directory/'render_check.json',render_check)
        package=dict(scene_uid=scene.uid,group_id=group['group_id'],start_time_s=group['start_time_s'],end_time_s=group['end_time_s'],
            all_raw_participants=len(scene.ids),raw_observations=len(scene.raw_rows),valid_geometry_samples=len(scene.samples),invalid_geometry_samples=len(scene.invalid_rows),
            timestamp_count=len(scene.times),dt_s=scene.dt,dynamic_segment_count=pb['dynamic_segment_count'],
            ego_background_overlap_records=sum(r['involves_original_ego'] for r in result['overlaps']),all_pair_overlap_records=len(result['overlaps']))
        packages.append(package);package_checks.append(dict(group_id=group['group_id'],**pb,**render_check));summaries.extend(result['relations'])
        save_json(output/'relation_summary.json',summaries);save_csv(output/'relationship_summary.csv',summaries);save_json(output/'package_checks.json',package_checks);save_csv(output/'scene_packages.csv',packages)
        print(group['group_id']+' complete: '+str([(s['target_original_id'],s['model_full_occlusion_frames'],s['observed_adjacent_reveals']) for s in result['relations']]),flush=True)
    changed=[p for p,h in before.items() if not Path(p).is_file() or sha256(Path(p))!=h];checks.update(protected_count=len(before),changed_protected_files=changed)
    save_json(output/'validation_checks.json',checks);save_json(output/'implementation_manifest.json',implementation_inventory());report(output,summaries,packages,checks,audit)
    if changed:raise RuntimeError('Protected input changed: '+str(changed))
    print(json.dumps(clean(dict(output=str(output),groups=len(packages),relations=len(summaries),tests=checks['tests']['tests_run'],protected_files=len(before),changed=changed)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
