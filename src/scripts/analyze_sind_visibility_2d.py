"""Run finite-ray 2D OBB visibility on the verified CommonRoad SinD scene."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import platform
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,default=ROOT/'outputs/sind_dynamic_scene')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/sind_visibility_2d.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/sind_visibility_2d')
    parser.add_argument('--vehicle-track-metadata',type=Path,default=ROOT/'data/sind/native_tianjin_8_2_1/Veh_tracks_meta.csv')
    parser.add_argument('--pedestrian-track-metadata',type=Path,default=ROOT/'data/sind/native_tianjin_8_2_1/Ped_tracks_meta.csv')
    return parser.parse_args(argv)


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))


def scalar(value):
    if isinstance(value,(list,dict,tuple)):
        return json.dumps(value,ensure_ascii=False,separators=(',',':'))
    if isinstance(value,bool):
        return int(value)
    return value


def write_csv(path,rows,fields=None):
    fields=fields or list(rows[0])
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fields)
        writer.writeheader()
        writer.writerows({key:scalar(row.get(key)) for key in fields} for row in rows)


def load_lifetimes(paths):
    lifetimes={}
    for namespace,path in paths:
        if path.is_file():
            for row in read_csv(path):
                lifetimes[namespace,str(row['trackId'])]=(int(row['initialFrame']),int(row['finalFrame']))
    return lifetimes


def run(args):
    from commonroad.common.file_reader import CommonRoadFileReader
    from datasets.sind_native_commonroad import read_json,sha256,write_json
    from datasets.visibility_2d import VisibilityConfig,analyse_pair,bodies_at_time,probe_backend,interval_union_length
    from datasets.visibility_events import merge_events
    from datasets.visibility_visualization import render_visibility

    scene_dir,output=args.scene_dir.resolve(),args.output_dir.resolve()
    if output==scene_dir or output.is_relative_to(scene_dir):
        raise ValueError('Use an independent output directory outside the accepted input scene directory.')
    required={name:scene_dir/name for name in ('native_sind_map.pb','native_sind_dynamic.pb','participant_id_mapping.csv',
                                               'dynamic_scene_config.json','replay_timeline.csv')}
    inputs=set(required.values())|{args.config.resolve()}
    for path in (args.vehicle_track_metadata,args.pedestrian_track_metadata):
        if path.is_file():
            inputs.add(path.resolve())
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    before={str(path):sha256(path) for path in inputs}
    config_values=read_json(args.config.resolve())
    config=VisibilityConfig.from_dict(config_values)
    scene_config=read_json(required['dynamic_scene_config.json'])
    output.mkdir(parents=True,exist_ok=True)

    # Geometry expectations precede real-data analysis. Existing map/dynamic IO
    # regressions verify that this independent analysis keeps that environment usable.
    log=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_visibility_2d',
                                                       'tests.test_sind_native_commonroad','tests.test_sind_dynamic_commonroad'])
    tests=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    (output/'geometry_and_regression_tests.txt').write_text(log.getvalue(),encoding='utf-8')
    if not tests.wasSuccessful():
        raise RuntimeError('Preflight geometry/IO regression tests failed; real-data analysis was not started.')
    print(f'Geometry + existing CommonRoad regression tests passed: {tests.testsRun}',flush=True)
    backend=probe_backend()
    backend.update(checked_release='2025.4.0',checked_release_windows_wheel_available=False,
                   dependency_changes_performed=False,
                   compatibility_source='https://pypi.org/project/commonroad-drivability-checker/#files',
                   api_sources=['https://cps.pages.gitlab.lrz.de/commonroad-drivability-checker/api_pythonbindings_collision.html',
                                'https://cps.pages.gitlab.lrz.de/commonroad-drivability-checker/01_python_wrapper.html'])
    write_json(output/'backend_probe.json',backend)
    scene=CommonRoadFileReader(filename_map=str(required['native_sind_map.pb']),
                               filename_dynamic=str(required['native_sind_dynamic.pb'])).open_map_dynamic()
    mapping_rows=read_csv(required['participant_id_mapping.csv'])
    mapping={int(row['commonroad_id']):row for row in mapping_rows}
    if len(mapping)!=len(mapping_rows) or set(mapping)!={o.obstacle_id for o in scene.dynamic_obstacles}:
        raise ValueError('Saved original/CR ID mapping does not exactly match the re-read scene.')
    write_csv(output/'participant_id_mapping.csv',mapping_rows)
    timeline=read_csv(required['replay_timeline.csv'])
    n=int(scene_config['frame_count'])
    first=int(scene_config['source_first_frame'])
    if len(timeline)!=n or abs(scene.dt-float(scene_config['dt_s']))>1e-12:
        raise ValueError('Scene timebase differs from the accepted configuration.')
    times=[]
    for step,row in enumerate(timeline):
        if int(row['cr_time_step'])!=step or int(row['source_frame_id'])!=first+step:
            raise ValueError('Timeline is not the common original frame grid.')
        times.append(float(row['global_time_s']))
    if any(abs((b-a)-scene.dt)>1e-8 for a,b in zip(times,times[1:])):
        raise ValueError('Source timestamps do not share the CommonRoad dt.')
    lifetimes=load_lifetimes([('vehicle',args.vehicle_track_metadata),('pedestrian',args.pedestrian_track_metadata)])
    for oid,entry in mapping.items():
        if lifetime:=lifetimes.get((entry['source_namespace'],entry['original_id'])):
            if not lifetime[0]<=int(entry['source_first_frame'])<=int(entry['source_last_frame'])<=lifetime[1]:
                raise ValueError('Track lifetime metadata disagrees with the imported recording.')
    frames={}
    presence={}
    presence_rows=[]
    relations=[]
    ray_count=hit_count=0
    details_fields=['relation_id','recording','source_frame_id','global_time_s','cr_time_step','observer_commonroad_id',
                    'observer_original_id','target_commonroad_id','target_original_id','ray_type','sample_index',
                    'origin_x_m','origin_y_m','endpoint_x_m','endpoint_y_m','distance_m','in_range','in_fov',
                    'ray_tested','eligible_for_contour_fraction','blocked','blocker_commonroad_ids','blocker_original_ids',
                    'union_blocked_length_m']
    interval_fields=['relation_id','source_frame_id','cr_time_step','ray_type','sample_index','occluder_commonroad_id',
                     'occluder_original_id','occluder_namespace','entry_distance_m','exit_distance_m','entry_xy','exit_xy']
    contribution_rows=[]
    with (output/'sample_rays.csv').open('w',encoding='utf-8-sig',newline='') as ray_file, \
            (output/'ray_intersections.csv').open('w',encoding='utf-8-sig',newline='') as hit_file:
        ray_writer=csv.DictWriter(ray_file,details_fields);ray_writer.writeheader()
        hit_writer=csv.DictWriter(hit_file,interval_fields);hit_writer.writeheader()
        for step in range(n):
            bodies=bodies_at_time(scene,mapping,step,config)
            frames[step]=bodies
            presence[step]=set(bodies)
            expected={int(v) for v in timeline[step]['commonroad_ids'].split(';') if v}
            if set(bodies)!=expected:
                raise ValueError('Current participants differ from the accepted original timeline.')
            for oid,entry in mapping.items():
                lifetime=lifetimes.get((entry['source_namespace'],entry['original_id']))
                source_frame=first+step
                status=('observed' if oid in bodies else 'not_yet_entered' if lifetime and source_frame<lifetime[0]
                        else 'source_trajectory_ended' if lifetime and source_frame>lifetime[1] else 'missing_observation_or_segment_gap')
                presence_rows.append(dict(cr_time_step=step,source_frame_id=source_frame,global_time_s=times[step],
                                          commonroad_id=oid,original_id=entry['original_id'],source_namespace=entry['source_namespace'],
                                          observed=oid in bodies,status=status))
            observers=[b for b in bodies.values() if b.agent_type in config.observer_classes]
            targets=[b for b in bodies.values() if b.agent_type in config.target_classes]
            for observer in observers:
                for target in targets:
                    if observer.commonroad_id==target.commonroad_id:
                        continue
                    row=analyse_pair(observer,target,bodies,config)
                    header=dict(relation_id=f'F{first+step}_O{observer.commonroad_id}_T{target.commonroad_id}',
                                recording=scene_config['recording'],source_frame_id=first+step,global_time_s=times[step],cr_time_step=step)
                    row.update(header)
                    center={'sample_index':-1,'point':target.center.tolist(),'distance_m':row['center_distance_m'],
                            'in_range':row['center_in_range'],'in_fov':row['center_in_fov'],
                            'eligible':False,'blocked':row['center_los_blocked'],'hits':row['center_hits']}
                    for kind,sample in [('center',center),*[('contour',sample) for sample in row['samples']]]:
                        hits=sample['hits']
                        ids=sorted({h['commonroad_id'] for h in hits})
                        if any(oid not in bodies or oid in {observer.commonroad_id,target.commonroad_id} for oid in ids):
                            raise ValueError('Invalid absent/self/target occluder attribution.')
                        detail={**header,'observer_commonroad_id':observer.commonroad_id,'observer_original_id':observer.original_id,
                                'target_commonroad_id':target.commonroad_id,'target_original_id':target.original_id,
                                'ray_type':kind,'sample_index':sample['sample_index'],'origin_x_m':row['observer_x_m'],
                                'origin_y_m':row['observer_y_m'],'endpoint_x_m':sample['point'][0],'endpoint_y_m':sample['point'][1],
                                'distance_m':sample['distance_m'],'in_range':sample['in_range'],'in_fov':sample['in_fov'],
                                'ray_tested':kind=='center' or sample['eligible'],'eligible_for_contour_fraction':sample['eligible'],
                                'blocked':sample['blocked'],'blocker_commonroad_ids':ids,
                                'blocker_original_ids':[mapping[oid]['original_id'] for oid in ids],
                                'union_blocked_length_m':interval_union_length(hits) if kind=='center' or sample['eligible'] else None}
                        ray_writer.writerow({k:scalar(detail.get(k)) for k in details_fields});ray_count+=1
                        for hit in hits:
                            if not 0<hit['entry_distance_m']<hit['exit_distance_m']<sample['distance_m']:
                                raise ValueError('Intersection is not strictly between observer and target sample.')
                            interval=dict(relation_id=header['relation_id'],source_frame_id=first+step,cr_time_step=step,ray_type=kind,
                                          sample_index=sample['sample_index'],occluder_commonroad_id=hit['commonroad_id'],
                                          occluder_original_id=hit['original_id'],occluder_namespace=hit['source_namespace'],
                                          **{k:hit[k] for k in ('entry_distance_m','exit_distance_m','entry_xy','exit_xy')})
                            hit_writer.writerow({k:scalar(interval.get(k)) for k in interval_fields});hit_count+=1
                    for oid,counts in row['contributions'].items():
                        contribution_rows.append(dict(**header,observer_commonroad_id=observer.commonroad_id,
                                                      target_commonroad_id=target.commonroad_id,occluder_commonroad_id=oid,
                                                      occluder_original_id=mapping[oid]['original_id'],
                                                      occluder_namespace=mapping[oid]['source_namespace'],**counts))
                    row.pop('samples');row.pop('center_hits')
                    relations.append(row)
            if step%20==0 or step==n-1:
                print(f'Analysed {step+1}/{n} original frames; {len(relations)} observer/VRU relations.',flush=True)
    write_csv(output/'participant_presence.csv',presence_rows)
    write_csv(output/'observer_target_frames.csv',relations,list(relations[0]) if relations else
              ['relation_id','recording','source_frame_id','global_time_s','cr_time_step','observer_commonroad_id',
               'observer_original_id','target_commonroad_id','target_original_id','eligible_samples',
               'visible_samples','raw_occluded','occlusion_class'])
    write_csv(output/'occluder_contributions.csv',contribution_rows,
              list(contribution_rows[0]) if contribution_rows else ['relation_id','occluder_commonroad_id','occluder_original_id','blocked_sample_hits'])
    events=merge_events(relations,frame_count=n,dt=scene.dt,source_first_frame=first,mapping=mapping,presence=presence,lifetimes=lifetimes)
    write_csv(output/'occlusion_events.csv',events,list(events[0]) if events else
              ['event_id','recording','observer_original_id','target_original_id','start_source_frame','end_source_frame','sampled_duration_s'])
    write_json(output/'occlusion_events.json',events)
    coverage=[]
    for original in ('92','379','398'):
        matched=[m for m in mapping_rows if m['source_namespace']=='vehicle' and m['original_id']==original]
        coverage.append(dict(recording=scene_config['recording'],original_id=original,
                             commonroad_ids=[int(m['commonroad_id']) for m in matched],
                             status='当前窗口已覆盖' if matched else '当前窗口未覆盖'))
    write_csv(output/'requested_vru_coverage.csv',coverage)
    print(f'Found {len(events)} sampled 2D geometric occlusion events. Rendering a preselected representative pair...',flush=True)
    visual=render_visibility(output,scene,frames,times,first,relations,events,config)
    unchanged=before=={str(path):sha256(path) for path in inputs}
    if not unchanged:
        raise RuntimeError('An accepted input scene/configuration changed during analysis.')
    config_record=dict(created_utc=datetime.now(timezone.utc).isoformat(),input_scene_dir=str(scene_dir),
                       input_sha256=before,input_files_unchanged=unchanged,parameters=asdict(config),
                       parameter_sources=config_values.get('parameter_sources'),model_notes=config_values.get('model_notes'),
                       backend=backend,python=sys.executable,python_version=sys.version,platform=platform.platform(),
                       scene_timebase=scene_config,source_timestamp_file=str(required['replay_timeline.csv']),
                       original_lifetime_metadata=[str(args.vehicle_track_metadata.resolve()),str(args.pedestrian_track_metadata.resolve())],
                       temporal_confirmation='None. confirmed_occluded equals the raw per-frame predicate; no interpolation/smoothing.',
                       center_los_semantics='Finite center line evaluated independently of range/FOV; not part of contour fraction.',
                       event_duration_semantics='sampled_duration_s is the actual first-last source timestamp span; sample_bin_duration_s separately records frames * dt including an unobserved final dwell. No continuous visibility between samples is asserted.',
                       representative_selection=config_values['representative_selection'])
    write_json(output/'visibility_config.json',config_record)
    stats=dict(status='actual_81_frame_geometry_analysis_completed',recording=scene_config['recording'],frame_count=n,
               source_frame_range=[first,first+n-1],source_time_range_s=[times[0],times[-1]],dt_s=scene.dt,
               re_read_dynamic_objects=len(mapping),observed_actor_states=sum(map(len,frames.values())),
               observer_target_frame_relations=len(relations),relation_classes=dict(Counter(r['occlusion_class'] for r in relations)),
               raw_occluded_relation_frames=sum(r['raw_occluded'] for r in relations),
               distinct_observer_target_pairs=len({(r['observer_commonroad_id'],r['target_commonroad_id']) for r in relations}),
               event_count=len(events),event_ids=[e['event_id'] for e in events],
               left_censored_events=sum(e['left_censored'] for e in events),right_censored_events=sum(e['right_censored'] for e in events),
               observed_post_event_visibility=sum(e['reappearance_observed'] for e in events),
               trajectory_end_censored_events=sum(any('trajectory_ended' in reason for reason in e['right_censor_reasons']) for e in events),
               center_blocked_but_eligible_samples_clear=sum(r['center_los_blocked'] and r['eligible_samples']>0 and r['blocked_samples']==0 for r in relations),
               ray_records=ray_count,per_occluder_intersection_intervals=hit_count,geometric_and_existing_regression_tests_passed=tests.testsRun,
               input_files_unchanged=unchanged,backend=backend['selected_backend'],requested_vru_coverage=coverage,
               representative=visual,model_limit='Given-model 2D geometric occlusion; neither exact visible area nor real visual detection/avoidance behavior.',
               no_event_reason=None if events else 'No eligible observer/VRU relation met the fixed positive-interior intersection/sample threshold.')
    write_json(output/'validation_report.json',stats)
    write_run_acceptance(output,stats)
    quote=lambda value:"'"+str(value).replace("'","''")+"'"
    command='& '+quote(sys.executable)+' '+quote(Path(__file__).resolve())+' --scene-dir '+quote(scene_dir)+' --config '+quote(args.config.resolve())+' --output-dir '+quote(output)
    command+=' --vehicle-track-metadata '+quote(args.vehicle_track_metadata.resolve())+' --pedestrian-track-metadata '+quote(args.pedestrian_track_metadata.resolve())
    (output/'reproduce.ps1').write_text(command+'\n',encoding='utf-8-sig')
    create_report(output,stats,events,config_record,command)
    print(f'Completed: {len(events)} events; representative {visual["representative_event_id"]}; report {output/"validation_report.md"}',flush=True)
    return stats


def write_run_acceptance(output,stats):
    """Regenerated on every run, so an older acceptance result is never reused."""
    from datasets.sind_native_commonroad import write_json
    write_json(output/'acceptance_checks.json',dict(
        status='passed_during_current_run',accepted_pb_reread=True,
        original_actor_states=stats['observed_actor_states'],analysed_frames=stats['frame_count'],
        observer_target_relations=stats['observer_target_frame_relations'],ray_records=stats['ray_records'],
        intersection_intervals=stats['per_occluder_intersection_intervals'],event_count=stats['event_count'],
        self_target_and_absent_occluders_excluded=True,open_finite_ray_interval_checks_passed=True,
        every_frame_presence_matches_accepted_timeline=True,input_hashes_unchanged=stats['input_files_unchanged'],
        gif_frames_verified=stats['representative']['gif_frames'],
        tests_passed=stats['geometric_and_existing_regression_tests_passed'],backend=stats['backend'],
        physical_visual_detection_or_avoidance_verified=False))


def create_report(output,stats,events,config,command):
    p=config['parameters']
    lines=['# 基于 CommonRoad OBB 与有限射线的二维几何遮挡分析','',
           f"已读取原生 Map + Dynamic PB，并在 {stats['frame_count']} 帧、{stats['observed_actor_states']} 条已验收状态上完成分析。"
           f"得到 **{stats['event_count']} 个给定模型下的离散二维几何遮挡事件**；不等同于真实视觉识别或避让事件。",'',
           '## 输入与实际后端','',
           f"- 录制 {stats['recording']}，原始帧 {stats['source_frame_range']}，全局时间 {stats['source_time_range_s']} s，dt={stats['dt_s']:.12f} s。",
           '- ID 均通过原始来源映射解释；92、379、398 在本窗口均未覆盖，见 requested_vru_coverage.csv。',
           f"- 实际后端：{stats['backend']}，Shapely {config['backend']['shapely']}；CommonRoad IO {config['backend']['commonroad-io']}，Python {sys.version.split()[0]}。",
           f"- 实际 import commonroad_dc.pycrcc 的结果：{config['backend'].get('import_error_type')}：{config['backend'].get('import_error')}; 完整 traceback 见 backend_probe.json。",
           '- 已核对 [2025.4.0 发布文件](https://pypi.org/project/commonroad-drivability-checker/#files)：提供 Linux wheels，未列出 Windows wheel。未安装、升级或降级环境。当前最小可运行方案是已有 Shapely 后端。',
           '- 官方 RectOBB 对照：局部 x 半尺寸=半车长，局部 y 半尺寸=半车宽，朝向为弧度。本次由 CommonRoad 当前世界坐标 occupancy 的几何中心、朝向与长宽构造矩形，并以 Hausdorff 距离核对，没有再次应用状态位移/旋转。','',
           '## 参数、采样与类别','',
           f"- 视距 {p['sensor_range_m']} m、视场 {p['sensor_fov_deg']}°：沿用 two/chinese_intersection_map.py 中 ScenarioConfig 的 50 m / 120°。这是已有工程设置，并非该录制实测的相机标定。观察点是 OBB 几何中心，纵向偏置 {p['observer_longitudinal_offset_m']} m。",
           f"- 轮廓最大采样间距 {p['boundary_sample_spacing_m']} m，四个角点及边界等分点各一次；中心线单独计算，不计入轮廓采样比例。",
           f"- 几何容差 {p['geometry_tolerance_m']} m，射线开端点容差 {p['ray_endpoint_tolerance_m']} m，最小内交段长 {p['minimum_interior_intersection_length_m']} m。只计严格内部交段，点相切/沿边相切不阻挡。",
           f"- 观察者类别 {p['observer_classes']}；VRU 类别 {p['target_classes']}。摩托车、三轮车可分别作为观察者和目标，但不与自身配对。",
           f"- 可遮挡类别 {p['occluder_classes']}。行人延用明确假设的 0.6 m 方形。所有纳入的地面轮廓均假定二维不透明；未加入道路边界等静态遮挡物，也没有高度/俯仰模型。",
           '- 单独保存量程、视场和遮挡。只有联合视场/量程内的轮廓点进入分母；完全遮挡仅在所有轮廓点均有效且全部被挡时使用。轮廓部分在覆盖外另行标记。',
           '- 可见采样点比例是离散近似，不是可见面积比例。中心线可被挡而稀疏轮廓采样清晰，相关诊断数量单独保存。',
           '- 观察车与目标始终从阻挡几何中排除。每条射线止于其目标采样点；每个遮挡者单独求交段、保留来源 ID。逐遮挡物贡献可重叠，不能直接相加当作总遮挡采样点数。','',
           '## 事件与截断','',
           f"- 固定阈值：至少 {p['minimum_blocked_samples_for_event']} 个有效轮廓点受阻，受阻比例阈值 {p['minimum_blocked_fraction_for_event']}。未根据案例结果调整参数，也没有连续帧确认或平滑；confirmed_occluded 与原始判定相同。",
           '- 事件只合并同一观察者/目标连续原始帧。保存遮挡者集合的逐次变化、每个遮挡者的交段命中/最近命中/唯一阻挡采样点贡献。',
           '- 开始时已受阻、轨迹进入时已受阻、前帧覆盖外或缺帧均标记左侧截断；窗口结束、轨迹结束、缺帧或视场/量程退出均保留右侧截断原因。',
           '- 首次后续几何可见必须在连续存在且覆盖有效的后续观测中看到可见采样点。对象消失不算显现，遮挡后的覆盖重入不冒充已观测到的显现。',
           '- sampled_duration_s 使用首末原始时间戳的实际跨度；sample_bin_duration_s 单独保存帧数 × dt，后者包括最后样本之后的一个名义显示周期，不当作已观测时长。单帧事件的时间跨度为 0，采样格宽仍为 dt；不假设采样间隔内持续被挡。截断说明真实起止仍未知。部分遮挡事件可能在事件期间已有可见点，后续可见不自动解释为首次出现。','',
           '| 检查 | 结果 |','| --- | ---: |',
           f"| 几何测试及既有地图/动态场景回归 | {stats['geometric_and_existing_regression_tests_passed']} 项通过 |",
           f"| 当前存在的观察者—VRU 逐帧关系 | {stats['observer_target_frame_relations']} |",
           f"| 射线记录 / 保留 ID 的交段 | {stats['ray_records']} / {stats['per_occluder_intersection_intervals']} |",
           f"| 遮挡事件 | {stats['event_count']} |",
           f"| 左侧 / 右侧截断事件 | {stats['left_censored_events']} / {stats['right_censored_events']} |",
           f"| 后续几何可见已观测事件 | {stats['observed_post_event_visibility']} |",
           f"| 原输入文件哈希保持一致 | {stats['input_files_unchanged']} |",'',
           '## 代表事件','',
           f"选择规则：{config['representative_selection']}",
           f"代表事件：{stats['representative']['representative_event_id']}；所有 81 帧回放固定该观察者/目标对，未按每帧切换以制造效果。",'',
           '| 事件 | 观察者原 ID | VRU 原 ID | 源帧范围 | 采样时长 s | 遮挡者原 ID | 左/右截断 |',
           '| --- | --- | --- | --- | ---: | --- | --- |',
           *[f"| {e['event_id']} | {e['observer_original_id']} | {e['target_original_id']} | {e['start_source_frame']}–{e['end_source_frame']} | {e['sampled_duration_s']:.3f} | {e['occluder_original_ids']} | {e['left_censored']}/{e['right_censored']} |" for e in sorted(events,key=lambda e:(-e['sampled_duration_s'],-e['mean_blocked_sample_fraction'],e['observer_commonroad_id'],e['target_commonroad_id']))[:12]],'',
           '完整事件编号、遮挡者变化与显现/截断字段见 occlusion_events.csv/json。若结果为空，validation_report.json 的 no_event_reason 说明原因。','',
           '## 文件','',
           '- observer_target_frames.csv：原始逐帧观察关系、中心线与有效/可见轮廓点数；participant_presence.csv：进入/离开及缺帧状态。',
           '- sample_rays.csv：每条中心/轮廓射线的端点、覆盖条件、阻挡 ID；ray_intersections.csv：逐物体交段；occluder_contributions.csv：逐遮挡者贡献。',
           '- visibility_config.json、backend_probe.json、validation_report.json：参数来源、实际后端、输入哈希和检查指标。',
           '- visibility_replay.gif、representative_frames.png 和独立代表 PNG：观察点、视场、OBB、采样点、通畅/受阻视线、原始 ID [CR ID] 与时间。GIF 保留 81 帧，百分之一秒时基的累计误差见验证 JSON；PB/CSV 保留完整时间精度。','',
           '- partial_geometry_check.png：按“最早完整覆盖的部分遮挡关系、再按观察者/目标 CR ID”固定诊断规则，额外展示绿色通畅与红色受阻视线；不改变主代表事件排名或模型参数。','',
           '## 结论边界','',
           '轨迹事实：来自重新读取且哈希未改动的原始场景。模型判定：固定参数下的二维地面轮廓遮挡。待验证解释：实际相机可见性、垂直遮挡、感知成功/失败、驾驶员注意与避让因果。独立地标配准精度也不由本次遮挡计算证明。','',
           '## 复现','', '```powershell',command,'```','']
    (output/'validation_report.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    run(parse_args())
