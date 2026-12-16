"""Audit semantic shielding triplets without substituting another recording.

This module reads labels and file metadata only. It does not claim trajectory,
coordinate, visibility, or CommonRoad validation from annotation JSON alone.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def json_file(path: Path):
    with path.open(encoding='utf-8-sig') as file:
        return json.load(file)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def labels_list(path: Path) -> list[dict]:
    payload = json_file(path)
    records = payload.get('scenarios') if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError('Labels must be a list or have a scenarios list.')
    return records


def select_label(labels: list[dict], case: dict) -> dict:
    matches = []
    for label in labels:
        if label.get('source_scene_name') != case['source_scene_name'] or label.get('location') != case['location']:
            continue
        if 'visual_shielding' not in label.get('semantic_tags', []):
            continue
        agents = label.get('agents', {})
        if any(str(agents.get(key)) != str(case[key]) for key in ('ego_id', 'shielding_id', 'shielded_id')):
            continue
        window = label.get('time_window', {})
        if window.get('start_frame') != case['start_frame'] or window.get('end_frame') != case['end_frame']:
            continue
        matches.append(label)
    if len(matches) != 1:
        raise ValueError(f"Expected one exact scene/triplet/frame match for {case['source_scene_name']}; found {len(matches)}.")
    label = matches[0]
    if label.get('semantics', {}).get('shielded_vehicle_type') != case['shielded_vehicle_type']:
        raise ValueError('VRU class differs between the supplied case and the semantic label.')
    prefix = case['location'] + '_'
    if not case['source_scene_name'].startswith(prefix):
        raise ValueError('Source scene name lacks the exact location prefix.')
    if case['end_frame'] < case['start_frame'] or case['start_frame'] < 0:
        raise ValueError('Invalid inclusive label window.')
    return label


def inspect_asset(roots: list[Path], relative_paths: list[str]) -> dict[str, Any]:
    checked, available = [], []
    for root in roots:
        for relative in relative_paths:
            path = root / relative
            entry: dict[str, Any] = {'path': str(path), 'relative_path': relative, 'exists': path.is_file()}
            if path.is_file():
                with path.open('rb') as file:
                    is_lfs = file.read(200).startswith(b'version https://git-lfs.github.com/spec/v1')
                entry.update(bytes=path.stat().st_size, lfs_pointer=is_lfs)
                if not is_lfs and entry['bytes'] > 0:
                    entry['sha256'] = file_sha256(path)
                    available.append(str(path))
            checked.append(entry)
    return {'candidate_checks': checked, 'available_paths': available,
            'expected_relative_paths': relative_paths,
            'status': 'present_unopened' if available else 'missing_or_lfs_pointer',
            'content_validation_performed': False}


def audit_case(label: dict, roots: list[Path], extract_roots: list[Path]) -> dict:
    location = label['location']
    prefix = location + '_'
    source_name = label['source_scene_name']
    if not source_name.startswith(prefix):
        raise ValueError('Location does not match source scene name.')
    # Keep spaces and R suffixes. Do not resolve a scene by a potentially stale
    # scene_index, by a substring, or by the first record in the same city.
    scene_key = source_name[len(prefix):]
    window, semantics = label['time_window'], label['semantics']
    start, end = int(window['start_frame']), int(window['end_frame'])
    count = end - start + 1
    shielding_count = int(semantics['shielding_frame_length'])
    if not 0 <= shielding_count <= count:
        raise ValueError('Aggregate shielding-frame count is outside its labelled window.')
    roles = [str(label['agents'][name]) for name in ('ego_id', 'shielding_id', 'shielded_id')]
    if len(set(roles)) != 3:
        raise ValueError('Observer, occluder and target IDs must be distinct within the source scene.')
    assets = {
        'trajectory_tp_info': inspect_asset(roots, [f'{location}/tp_info_{location}.pkl']),
        'frame_data': inspect_asset(roots, [f'{location}/frame_data_{location}.pkl']),
        'lanelet2_map': inspect_asset(roots, [f'Lanelet_maps_SinD/lanelet2_{location}.osm']),
        'lightweight_json_map': inspect_asset(roots, [f'output_json/{location}_map.json', f'{location}/{location}_map.json']),
        'source_shielding_event': inspect_asset(extract_roots, [label['source']['path']]),
    }
    return dict(scenario_id=label['scenario_id'], source_scene_name=source_name, location=location,
                scene_key=scene_key, label_scene_index=label['scene_index'],
                source_event_relative_path=label['source']['path'],
                scene_resolution_rule='Exact tp_info dictionary scene key; label scene_index is metadata, never a fallback.',
                ego_id=roles[0], shielding_id=roles[1], shielded_id=roles[2],
                shielded_vehicle_type=semantics['shielded_vehicle_type'],
                start_frame=start, end_frame=end, inclusive_frame_count=count,
                label_duration_sec=float(window['duration_sec']),
                label_duration_per_inclusive_frame_s=float(window['duration_sec']) / count,
                shielding_frame_length=shielding_count,
                entire_window_declared_occluded=False, per_frame_occlusion_mask_known=False,
                per_frame_occlusion_reason='Only aggregate count/window in selected JSON; no per-frame list or visibility geometry was inspected.',
                timestamp_grid_verified=False, raw_video_frame_mapping_verified=False,
                absolute_time_s=None, coordinate_transform=None, coordinate_alignment_verified=False,
                assets=assets,
                status=('labels_verified_waiting_for_trajectory_data'
                        if not assets['trajectory_tp_info']['available_paths']
                        else 'labels_verified_trajectory_content_requires_inspection'),
                source_label_verified=True, trajectory_replay_verified=False,
                commonroad_export_verified=False, physical_occlusion_verified=False,
                avoidance_causality_verified=False)


def write_unknown_frame_index(path: Path, case: dict) -> None:
    fields = ['source_scene_name', 'processed_frame_id', 'window_time_step', 'ego_original_id',
              'shielding_original_id', 'shielded_original_id', 'occlusion_state', 'occlusion_state_basis']
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for frame in range(case['start_frame'], case['end_frame'] + 1):
            writer.writerow(dict(source_scene_name=case['source_scene_name'], processed_frame_id=frame,
                                 window_time_step=frame - case['start_frame'], ego_original_id=case['ego_id'],
                                 shielding_original_id=case['shielding_id'], shielded_original_id=case['shielded_id'],
                                 occlusion_state='unknown',
                                 occlusion_state_basis='semantic label aggregate only; no per-frame visibility verification'))


def audit_report(output: Path, cases: list[dict], provenance: dict, command: str) -> None:
    def save(name, value):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    role_records = []
    for case in cases:
        directory = output / case['scenario_id']
        directory.mkdir(exist_ok=True)
        write_unknown_frame_index(directory / 'annotation_frame_index.csv', case)
        (directory / 'case_manifest.json').write_text(json.dumps(case, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for role, key in [('observer', 'ego_id'), ('occluder', 'shielding_id'), ('shielded_vru', 'shielded_id')]:
            role_records.append(dict(scenario_id=case['scenario_id'], source_scene_name=case['source_scene_name'],
                                     role=role, original_id=case[key], commonroad_id='',
                                     mapping_status='pending actual scene import; no CommonRoad ID assigned'))
    columns = ['scenario_id', 'source_scene_name', 'location', 'scene_key', 'ego_id', 'shielding_id', 'shielded_id',
               'shielded_vehicle_type', 'start_frame', 'end_frame', 'inclusive_frame_count',
               'label_duration_sec', 'shielding_frame_length', 'timestamp_grid_verified',
               'per_frame_occlusion_mask_known', 'trajectory_replay_verified', 'status']
    with (output / 'case_summary.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows({k: c[k] for k in columns} for c in cases)
    with (output / 'participant_roles_pending.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, list(role_records[0]))
        writer.writeheader()
        writer.writerows(role_records)
    save('input_readiness.json', {'status': 'semantic_labels_audited; trajectory replay not yet validated',
                                  'provenance': provenance, 'cases': cases})
    save('missing_inputs.json', {
        'minimum_processed_trajectory_files': sorted({f"{c['location']}/tp_info_{c['location']}.pkl"
                                                     for c in cases if not c['assets']['trajectory_tp_info']['available_paths']}),
        'required_exact_scene_keys': {c['source_scene_name']: c['scene_key'] for c in cases},
        'optional_derived_frame_data_files': sorted({f"{c['location']}/frame_data_{c['location']}.pkl" for c in cases}),
        'event_extracts_for_finer_occlusion_annotation': sorted({c['source_event_relative_path'] for c in cases}),
        'raw_csv_alternative': 'Exact corresponding source-scene vehicle/pedestrian CSVs, recording metadata, processed-to-raw frame mapping and coordinate documentation; public 8_2_1 or 6_22_NR_1 samples cannot substitute.',
        'next_checks': ['Resolve exact scene keys and all three source IDs against actual trajectories; verify class and simultaneous coverage.',
                        'Verify common timestamp interval, processed/raw frame mapping and matching map coordinate transform from source evidence.',
                        'Replay every available background participant on the shared window; assign and save CommonRoad IDs only after importing the actual scene.',
                        'Re-read CommonRoad exports and compare states/occupancies. Reconstruct the observer view and record visibility assumptions before claiming physical occlusion.']})
    lines = ['# SinD 2.0 三方遮挡案例标注与输入检查', '',
             '**已核对语义标签；尚未导出或验证这三条场景的真实轨迹回放。**', '',
             '| 来源片段 | 观察车原 ID | 遮挡者原 ID | VRU 原 ID | 类别 | 包含端点的窗口 | 窗口帧数 | 标注时长 s | 遮挡帧数摘要 |',
             '| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |',
             *[f"| {c['source_scene_name']} | {c['ego_id']} | {c['shielding_id']} | {c['shielded_id']} | {c['shielded_vehicle_type']} | {c['start_frame']}–{c['end_frame']} | {c['inclusive_frame_count']} | {c['label_duration_sec']} | {c['shielding_frame_length']} |" for c in cases], '',
             '## 已确认与尚未确认', '',
             '- 三个来源片段、三方角色 ID、类别、帧区间与所选 visual_shielding 标签完全一致。标注三方 ID 都是来源场景内 ID；尚未分配 CommonRoad ID。P23 保留字符串前缀。',
             '- 场景键只删除 location_ 前缀，保留天津片段名称中的空格和 R20/R9；不按 scene_index 回退到同城市其它录制。',
             '- 窗口时长除以包含端点的帧数均为约 0.1 s，这是标签的名义时间约定，尚未通过实际轨迹时间戳验证。未套用先前 8_2_1 的 3/29.97 s，也未推导绝对采集时间或原视频帧号。',
             '- cqNR 窗口包含 416 帧，shielding_frame_length=290。该 JSON 没有给出每一帧的遮挡状态；三个案例的 annotation_frame_index.csv 均保留 unknown，未把窗口整体强制标为遮挡。',
             '- 标签确认意味着数据集标注了遮挡关系。实际观察者视角、轨迹几何与高度/视场等条件尚未复核；没有将它宣称为视频或物理可见性验证，也没有推断避让因果。', '',
             '## 输入可用性', '',
             '| 场景 | 轨迹 tp_info | Lanelet2 地图 | 轻量 JSON 地图 |', '| --- | --- | --- | --- |',
             *[f"| {c['source_scene_name']} | {c['assets']['trajectory_tp_info']['status']} | {c['assets']['lanelet2_map']['status']} | {c['assets']['lightweight_json_map']['status']} |" for c in cases], '',
             '- 轨迹可用性以本次指定根目录的逐文件检查为准；present_unopened 也不表示内容或回放已验证。详细路径、LFS 指针状态和已找到文件的哈希见 input_readiness.json。',
             '- 最少需要 tj/tp_info_tj.pkl（精确场景键 8_11_1 R20、8_6_2 R9）和 cqNR/tp_info_cqNR.pkl（精确场景键 6_22_NR_4）；或具有可确认帧映射和坐标说明的对应原始 CSV。',
             '- frame_data 可由完整 tp_info 派生。原遮挡事件 PKL 有助于进一步解释遮挡帧统计，但其存在不能代替完整参与者轨迹。',
             '- 已有地图不等于坐标对齐已经验证；尚未为这些处理后录制指定 CommonRoad 投影/旋转/平移。此前 hash 绑定到 8_2_1 的配置不适用于它们。', '',
             '## 文件与复现', '',
             '- case_summary.csv：案例整理表；participant_roles_pending.csv：角色和原始 ID，CommonRoad ID 留空待导入。',
             '- missing_inputs.json：最小数据清单及下一步验收条件。各 scenario_id 子目录：完整案例清单及标注帧索引。',
             '- selected_labels.json：所选三条原标签原样保存；provenance.json：本地标签来源、输入哈希和官方源码链接。', '',
             '```powershell', command, '```', '',
             '## 官方依据', '',
             '- [语义示例标签](https://github.com/SOTIF-AVLab/SinD/blob/main/datasets/SinD_dataset/Semantic_labels/scenarios_sample.json)',
             '- [数据布局](https://github.com/SOTIF-AVLab/SinD/blob/main/DATASETS.md)',
             '- [语义预览中的 scene key 与 frame_id 选择](https://github.com/SOTIF-AVLab/SinD/blob/main/semantic_preview/build_semantic_video_preview.py)',
             '- [完整数据申请说明](https://github.com/SOTIF-AVLab/SinD#-dataset-access)', '']
    (output / 'readiness_report.md').write_text('\n'.join(lines), encoding='utf-8')
