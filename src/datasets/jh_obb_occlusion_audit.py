"""Offline source/geometry and per-target visibility audit of saved JH loops."""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
from planning_control.independent_obb import vertices,compare,finite_slab_interval,signed_area
from planning_control.controlled_ego_336 import EgoState
from datasets.visibility_2d import Body,analyse_pair
from datasets.jh_closed_loop_scene import visibility_row
from datasets.jh_scene import CLASS_MAP
from datasets.sind_case_visibility import full_occlusion_intervals
from scripts.audit_jh_original_scenes import save_json,save_csv
from scripts.validate_jh01_legacy_planner_integration import csv_rows,json_lines


def independent_source_state(track,t,dt,sweep):
    """Reconstruct from source brackets without calling state_at/state_polygon."""
    times=np.asarray(track.times);nearest=int(np.argmin(abs(times-t)))
    if abs(times[nearest]-t)<=1e-7:
        i=j=nearest;f=0.
    else:
        indices=np.flatnonzero(times<t)
        if not len(indices) or indices[-1]+1>=len(times):return None
        i=int(indices[-1]);j=i+1;gap=times[j]-times[i]
        if track.frames[j]!=track.frames[i]+1 or abs(gap-dt)>sweep['timestamp_grid_tolerance_s'] or gap>dt*sweep['maximum_source_interval_dt_factor']:
            return None
        f=(t-times[i])/gap
    yaw0=float(track.yaw[i]);dyaw=math.atan2(math.sin(track.yaw[j]-yaw0),math.cos(track.yaw[j]-yaw0))
    return dict(xy=((1-f)*track.xy[i]+f*track.xy[j]).tolist(),yaw=yaw0+f*dyaw,
        length=float((1-f)*track.length[i]+f*track.length[j]),width=float((1-f)*track.width[i]+f*track.width[j]),
        velocity=((1-f)*track.velocity[i]+f*track.velocity[j]).tolist(),
        left_analysis_sample_index=int(track.frames[i]),right_analysis_sample_index=int(track.frames[j]),
        left_time_s=float(times[i]),right_time_s=float(times[j]),interpolation_fraction=float(f),interpolated=i!=j)


def class_and_orientation_audit(scene,out,diagnostics):
    counts=Counter(r['original_class'] for r in scene.samples);ids={k:set() for k in counts};mapping=[]
    for r in scene.samples:ids[r['original_class']].add(r['original_id'])
    for raw in sorted(set(CLASS_MAP)|set(counts)|{r['vehicle_type'].strip() for r in scene.raw_rows}):
        canonical=CLASS_MAP.get(raw)
        mapping.append(dict(original_class=raw,canonical_class=canonical,known=canonical is not None,
            raw_csv_label_variants=sorted({r['vehicle_type'] for r in scene.raw_rows if r['vehicle_type'].strip()==raw}),
            source_window_observations=counts[raw],source_window_unique_ids=len(ids.get(raw,set())),
            nominal_dimensions_m=scene.config['dimensions']['templates'].get(raw),
            original_rule_opaque=canonical in scene.visibility_config.occluder_classes,
            automobile_rule_opaque=canonical in ('car','bus','truck') if canonical else False,
            detection_prediction_collision_scope='RETAINED; opacity does not filter participation'))
    save_csv(out/'class_mapping.csv',mapping,rename=False)
    unknown=[r for r in mapping if not r['known'] and r['source_window_observations']]
    save_json(out/'unknown_classes.json',dict(unknown_classes=unknown,invalid_geometry_rows=len(scene.invalid_rows),
        invalid_class_rows=[r for r in scene.invalid_rows if 'unmapped_original_class' in r['invalid_geometry_reasons']]))
    jumps=[];previous={}
    for r in sorted(scene.samples,key=lambda r:(r['original_id'],r['original_time_s'])):
        old=previous.get(r['original_id']);previous[r['original_id']]=r
        if old is None:continue
        dt=r['original_time_s']-old['original_time_s'];a=float(r['Angle']);oa=float(old['Angle'])
        raw=math.degrees(math.atan2(math.sin(a-oa),math.cos(a-oa)))
        model=math.degrees(math.atan2(math.sin(r['yaw_proxy_rad']-old['yaw_proxy_rad']),math.cos(r['yaw_proxy_rad']-old['yaw_proxy_rad'])))
        speed=math.hypot(r['vx'],r['vy'])
        if abs(raw)>=diagnostics['direction_jump_deg'] or abs(model)>=diagnostics['direction_jump_deg']:
            jumps.append(dict(original_id=r['original_id'],original_class=r['original_class'],original_time_s=r['original_time_s'],
                dt_s=dt,source_gap=abs(dt-scene.dt)>1e-6,speed_mps=speed,low_speed=speed<diagnostics['low_speed_mps'],
                raw_angle_before_rad=oa,raw_angle_rad=a,raw_wrapped_jump_deg=raw,model_wrapped_jump_deg=model,
                model_yaw_before_rad=old['yaw_proxy_rad'],model_yaw_rad=r['yaw_proxy_rad'],orientation_source=r['orientation_source'],
                processing='AUDIT_ONLY_NO_NEW_SMOOTHING'))
    save_csv(out/'direction_jumps.csv',jumps,rename=False)
    # Check actual class templates and poses, not just toy rectangles.
    chosen=sorted(set(map(int,np.linspace(0,len(scene.samples)-1,min(diagnostics['source_pose_checks'],len(scene.samples))))))
    checks=[]
    for i in chosen:
        r=scene.samples[i];v=vertices([r['x'],r['y']],r['yaw_proxy_rad'],r['length'],r['width'])
        production=Body.rectangle(1,[r['x'],r['y']],r['yaw_proxy_rad'],r['length'],r['width'],scene.visibility_config).polygon
        p=np.array(production.exterior.coords)[:-1]
        error=max(min(np.linalg.norm(q-x) for x in p) for q in v)
        assert error<1e-10 and np.linalg.norm(v.mean(axis=0)-[r['x'],r['y']])<1e-10
        assert abs(production.area-r['length']*r['width'])<1e-10
        checks.append(dict(original_id=r['original_id'],original_time_s=r['original_time_s'],original_class=r['original_class'],
            length_m=r['length'],width_m=r['width'],yaw_rad=r['yaw_proxy_rad'],corner_max_error_m=error,
            production_signed_area_m2=signed_area(p),independent_signed_area_m2=signed_area(v)))
    save_csv(out/'source_pose_geometry_checks.csv',checks,rename=False)
    result=dict(class_mapping=mapping,unknown_class_count=len(unknown),source_pose_checks=len(checks),
        maximum_corner_error_m=max(x['corner_max_error_m'] for x in checks),angle_unit='rad',angle_semantics='movement course proxy, not independently measured body yaw',
        orientation_policy='Unchanged legacy: velocity course, causal displacement, then raw radian Angle fallback',
        orientation_config=scene.config['orientation'],direction_jump_events=len(jumps),
        raw_angle_jump_events=sum(abs(j['raw_wrapped_jump_deg'])>=diagnostics['direction_jump_deg'] for j in jumps),
        model_heading_jump_events=sum(abs(j['model_wrapped_jump_deg'])>=diagnostics['direction_jump_deg'] for j in jumps),
        low_speed_jump_events=sum(j['low_speed'] for j in jumps),
        centre_source='Publisher projected detection box centre; no new centre/rear offset; original observer_centre_bias=0',
        dimensions_source=scene.config['dimensions'],static_occluders='None registered in this JH01 scenario; unchanged')
    save_json(out/'geometry_source_audit.json',result)
    return result


def audit_contact293(scene,env,baseline_dir,out,context_s=2.):
    summary=json.loads((baseline_dir/'summary.json').read_text(encoding='utf-8'))
    assert summary['first_contact_original_id']=='293'
    contact=summary['first_contact_original_time_s'];logs=json_lines(baseline_dir/'execution_steps.jsonl.gz')
    rows=[];snapshots=[];first=None
    for log in logs:
        now=log['source_time_s']+log['dt_s']
        if now<contact-context_s-1e-7:continue
        ego=log['after_state'];bg=independent_source_state(scene.tracks['293'],now,scene.dt,scene.config['sweep'])
        if bg is None:continue
        a=vertices([ego['x'],ego['y']],ego['phi'],ego['length'],ego['width'])
        b=vertices(bg['xy'],bg['yaw'],bg['length'],bg['width'])
        result=compare(a,b)
        actual_ego=env.ego_body(EgoState(**ego)).polygon
        actual_bg=next(poly for oid,poly,_ in env.collision_background(float(now)) if oid=='293')
        area=actual_ego.intersection(actual_bg).area;gap=actual_ego.distance(actual_bg)
        assert abs(area-result['intersection_area_m2'])<1e-8 and abs(gap-result['minimum_outline_distance_m'])<1e-8
        assert (area>1e-6)==result['template_overlap']
        if result['template_overlap'] and first is None:first=now
        rows.append(dict(original_time_s=now,simulation_time_s=now-147.36,independent_overlap=result['template_overlap'],
            sat_closed_intersection=result['closed_intersection'],independent_intersection_area_m2=result['intersection_area_m2'],
            shapely_intersection_area_m2=area,independent_gap_m=result['minimum_outline_distance_m'],shapely_gap_m=gap))
        if abs(now-contact)<1e-7 or abs(now-contact+.01)<1e-7:
            snapshots.append(dict(original_time_s=now,ego_state=ego,background293_state=bg,
                ego_vertices=a.tolist(),background293_vertices=b.tolist(),independent=result,
                source_brackets=[scene.frames[step]['293'] for step in set((bg['left_analysis_sample_index'],bg['right_analysis_sample_index']))],
                production_intersection_area_m2=area,production_gap_m=gap))
    assert first is not None and abs(first-contact)<1e-7
    save_csv(out/'baseline293_contact_context.csv',rows,rename=False)
    result=dict(passed=True,original_time_s=contact,first_independent_overlap_time_s=first,
        saved_previous_and_contact_states=snapshots,context_checks=len(rows),
        conclusion='Confirmed template OBB overlap under independent SAT+convex clipping; not proof of real body collision.',
        overlap_area_threshold_m2=1e-6,contact_check_dt_s=.01,continuous_contact_time_exact=False,
        production_reference='Geometry centre for both ego and source; ego dynamic body yaw, background source course proxy',
        reference_rear_offset_m=1.4,offset_applied_to_collision_centre_m=0.)
    save_json(out/'baseline293_independent_contact.json',result)
    return result


def audit_finite_rays(scene,env,out,baseline_dir,limit=160):
    packets=[p for p in json_lines(baseline_dir/'controller_inputs.jsonl.gz')
        if abs(p['source_time_s']-scene.times[p['source_left_frame']])<1e-7];checks=[]
    picks=np.linspace(0,len(packets)-1,min(20,len(packets))).astype(int)
    for index in picks:
        snapshot_start=len(checks);quota=max(1,math.ceil(limit/len(picks)))
        packet=packets[int(index)];ego=EgoState(**packet['ego']);step=packet['source_left_frame']
        observer=env.ego_body(ego);background=env.background(step)
        bodies={k:a.body for k,a in background.items()};bodies[observer.commonroad_id]=observer
        for target in list(background.values()):
            pair=analyse_pair(observer,target.body,bodies,scene.visibility_config)
            for sample in pair['samples']:
                if not sample['eligible']:continue
                expected={h['commonroad_id'] for h in sample['hits']};independent=set()
                for oid,body in bodies.items():
                    if oid in (observer.commonroad_id,target.body.commonroad_id) or body.agent_type not in scene.visibility_config.occluder_classes:continue
                    hit=finite_slab_interval(observer.center,sample['point'],body.center,body.yaw,body.length,body.width)
                    if hit:independent.add(oid)
                assert independent==expected,(independent,expected)
                checks.append(dict(source_time_s=packet['source_time_s'],source_geometry_sample=step,target_original_id=target.body.original_id,
                    sample_index=sample['sample_index'],production_blockers=sorted(expected),independent_blockers=sorted(independent)))
                if len(checks)>=limit or len(checks)-snapshot_start>=quota:break
            if len(checks)>=limit or len(checks)-snapshot_start>=quota:break
        if len(checks)>=limit:break
    save_csv(out/'independent_finite_ray_checks.csv',checks,rename=False)
    return dict(passed=True,rays_checked=len(checks),backend='independent local-coordinate finite slab intervals versus Shapely eroded finite segments')


def saved_target_diagnostics(scene,env,variant_dir,mode,targets=('266','293'),confirmation_frames=3):
    """Recompute diagnostics offline at the ACTUAL saved sensor poses.

    Truth geometry stays here, not in the risk/controller interface. The actual
    measurements, memories and original NLP selection logs are cross-checked.
    """
    from scripts.run_jh01_closed_loop_comparison import public_events
    variant_dir=Path(variant_dir);states=csv_rows(variant_dir/'states.csv')
    state_by_time={round(float(r['original_time_s']),7):r for r in states}
    visibility=csv_rows(variant_dir/'visibility_frames.csv');history=csv_rows(variant_dir/'history_visibility.csv')
    packets=json_lines(variant_dir/'controller_inputs.jsonl.gz')
    packet_by_time={round(p['source_time_s'],7):p for p in packets}
    plans=json_lines(variant_dir/'planning_cycles.jsonl.gz');plan_times=np.array([p['source_time_s'] for p in plans])
    all_measurements=csv_rows(variant_dir/'measurements.csv')+csv_rows(variant_dir/'history_measurements.csv')
    measurement_keys={(round(float(d['measurement_time_s']),7),d['original_id']) for d in all_measurements}
    rows=[];contributions=[];summaries={};all_events={};recomputed=0;slab_checked=0
    for target_id in targets:
        target_rows=[];target_contributions=[]
        for entry in history+visibility:
            now=float(entry['original_time_s']);step=int(entry['analysis_sample_index']);phase=entry['phase']
            if phase=='history':
                raw=scene.frames[step]['276'];ego=EgoState(raw['x'],raw['y'],math.hypot(raw['vx'],raw['vy']),raw['yaw_proxy_rad'],length=raw['length'],width=raw['width'])
            else:
                raw=state_by_time[round(now,7)]
                ego=EgoState(float(raw['x_m']),float(raw['y_m']),float(raw['speed_mps']),float(raw['body_yaw_model_rad']))
            background=env.background(step);observer=env.ego_body(ego)
            bodies={k:a.body for k,a in background.items()};bodies[observer.commonroad_id]=observer
            target=next((a.body for a in background.values() if a.body.original_id==target_id),None)
            pair=analyse_pair(observer,target,bodies,scene.visibility_config) if target is not None else None
            row=visibility_row(scene,step,ego,pair,target_id,mode,phase,147.36)
            row['relation_uid']=scene.uid+'__276-'+target_id+'__'+mode
            row['observer_original_id']='276';row['target_original_id']=target_id
            row['actual_original_class']=scene.lifetimes[target_id]['classes']
            row['source_first_appearance_time_s']=scene.lifetimes[target_id]['first_time_s']
            row['source_last_appearance_time_s']=scene.lifetimes[target_id]['last_time_s']
            row['legal_measurement_now']=(round(now,7),target_id) in measurement_keys
            assert row['legal_measurement_now']==bool(pair and pair['visible_samples']>0),(mode,target_id,now)
            packet=packet_by_time.get(round(now,7));track=None
            if packet:track=next((t for t in packet['tracks'] if t['last_measurement']['original_id']==target_id),None)
            row['in_memory']=track is not None
            row['memory_last_measurement_time_s']=track['last_measurement']['measurement_time_s'] if track else None
            row['memory_history_count']=track['history_count'] if track else 0
            row['memory_status']=track['status'] if track else None
            row['causal_cv_valid']=bool(track and track['predicted_x'] is not None)
            if now<scene.lifetimes[target_id]['first_time_s']-1e-7:assert track is None
            pi=int(np.searchsorted(plan_times,now+1e-7,side='right'))-1
            plan=plans[pi] if phase!='history' and pi>=0 else None
            row['active_plan_index']=plan['plan_index'] if plan else None
            row['active_plan_time_s']=plan['source_time_s'] if plan else None
            row['nlp_legal_candidate']=bool(plan and any(x['original_id']==target_id for x in plan['allowed_predictions']))
            row['nlp_selected_nearest8']=bool(plan and any(x['original_id']==target_id for x in plan['nlp_selected_predictions']))
            row['centre_line_is_eligible']=bool(pair and pair['center_in_range'] and pair['center_in_fov'])
            row['all_contour_samples_visible']=bool(pair and pair['visible_samples']==pair['total_contour_samples'])
            row['center_line_blocker_query_is_geometric_only']=True
            reasons=[]
            if target is None:reasons.append(scene.presence(target_id,step))
            else:
                if row['range_clipped']:reasons.append('range_clipping')
                if row['fov_clipped']:reasons.append('fov_clipping')
                if not pair['center_in_range']:reasons.append('center_out_of_range')
                if not pair['center_in_fov']:reasons.append('center_out_of_fov')
                if pair['visible_samples']==0:reasons.append(pair['occlusion_class'])
                if pair['blocked_samples']>0:reasons.append('eligible_finite_rays_geometrically_blocked')
                delta=target.center-observer.center
                row.update(ego_forward_relative_m=float(delta@np.array([math.cos(ego.phi),math.sin(ego.phi)])),
                    ego_left_relative_m=float(delta@np.array([-math.sin(ego.phi),math.cos(ego.phi)])))
                for oid,counts in pair['contributions'].items():
                    b=bodies[oid];samples=[s['sample_index'] for s in pair['samples'] if any(h['commonroad_id']==oid for h in s['hits'])]
                    item=dict(scene_uid=scene.uid,relation_uid=row['relation_uid'],method=mode,target_original_id=target_id,
                        original_time_s=now,analysis_sample_index=step,occluder_original_id=b.original_id,
                        canonical_class=b.agent_type,original_class=scene.lifetimes[b.original_id]['classes'],
                        blocked_sample_indices=samples,**counts)
                    target_contributions.append(item)
                    assert b.original_id not in ('276',target_id) and b.agent_type in scene.visibility_config.occluder_classes
                # Sparse independent verification across the actual sensor timeline.
                if step%29==0:
                    for sample in pair['samples']:
                        if not sample['eligible']:continue
                        found=set()
                        for oid,b in bodies.items():
                            if oid in (observer.commonroad_id,target.commonroad_id) or b.agent_type not in scene.visibility_config.occluder_classes:continue
                            if finite_slab_interval(observer.center,sample['point'],b.center,b.yaw,b.length,b.width):found.add(oid)
                        assert found=={h['commonroad_id'] for h in sample['hits']}
                        slab_checked+=1;break
            row['reason_codes']=reasons;target_rows.append(row);recomputed+=1
        events=public_events(full_occlusion_intervals(target_rows,scene.dt,scene.uid+'__'+mode+'__276-'+target_id,confirmation_frames))
        observed=next((e for e in events if e['emergence_observed']),None)
        legal=[r['original_time_s'] for r in target_rows if r['legal_measurement_now']]
        selected={r['active_plan_index'] for r in target_rows if r['nlp_selected_nearest8']}
        eligible={r['active_plan_index'] for r in target_rows if r['nlp_legal_candidate']}
        c257=[c for c in target_contributions if c['occluder_original_id']=='257']
        summaries[target_id]=dict(source_class=scene.lifetimes[target_id]['classes'],
            source_first_time_s=scene.lifetimes[target_id]['first_time_s'],source_last_time_s=scene.lifetimes[target_id]['last_time_s'],
            presence_counts=dict(Counter(r['target_presence'] for r in target_rows)),
            visibility_counts=dict(Counter(r['occlusion_class'] for r in target_rows)),
            first_legal_measurement_time_s=min(legal) if legal else None,legal_measurement_frames=len(legal),
            memory_frames=sum(r['in_memory'] for r in target_rows),nlp_legal_plan_cycles=len(eligible),nlp_selected_plan_cycles=len(selected),
            full_occlusion_intervals=len(events),first_partial_emergence_time_s=observed['first_partial_visible_time_s'] if observed else None,
            first_full_visibility_time_s=observed['first_fully_visible_time_s'] if observed else None,
            stable_visible_confirmation_time_s=observed['stable_visible_confirmation_time_s'] if observed else None,
            emergence_quality=observed['visibility_history'] if observed else 'NO_VERIFIED_FULL_OCCLUSION_TO_VISIBLE_TRANSITION',
            blocker257_frames=len(c257),blocker257_sample_hits=sum(c['blocked_sample_hits'] for c in c257),
            blocker257_unique_sample_hits=sum(c['uniquely_blocked_samples'] for c in c257),
            actual_blockers=sorted({c['occluder_original_id'] for c in target_contributions}))
        rows.extend(target_rows);contributions.extend(target_contributions);all_events[target_id]=events
    from scripts.run_jh01_closed_loop_comparison import public_visibility
    save_csv(variant_dir/'target_visibility_audit.csv',public_visibility(rows),rename=False)
    save_csv(variant_dir/'occluder_contributions.csv',contributions,rename=False)
    save_json(variant_dir/'target_occlusion_events.json',all_events)
    save_json(variant_dir/'target_diagnostics.json',summaries)
    save_json(variant_dir/'visibility_audit_checks.json',dict(passed=True,pose_target_checks=recomputed,
        independent_runtime_slab_rays=slab_checked,sensor_measurement_gate_agrees=True,
        historical_memory_not_deleted=True,no_prebirth_true_geometry=True))
    return dict(rows=rows,contributions=contributions,summaries=summaries,events=all_events)


def same_pose_opacity_comparison(scene,env,variant_dir,out):
    """Opacity ablation at frozen original-loop poses, not another control run."""
    from dataclasses import replace
    cfg=scene.visibility_config;white=replace(cfg,occluder_classes=('car','bus','truck'))
    states={round(float(r['original_time_s']),7):r for r in csv_rows(variant_dir/'states.csv')}
    comparisons=[]
    for row in csv_rows(variant_dir/'target_visibility_audit.csv'):
        if row['phase']!='runtime':continue
        now=float(row['original_time_s']);step=int(row['analysis_sample_index']);target_id=row['target_original_id']
        state=states[round(now,7)];ego=EgoState(float(state['x_m']),float(state['y_m']),float(state['speed_mps']),float(state['body_yaw_model_rad']))
        observer=env.ego_body(ego);background=env.background(step)
        bodies={k:a.body for k,a in background.items()};bodies[observer.commonroad_id]=observer
        target=next((a.body for a in background.values() if a.body.original_id==target_id),None)
        if target is None:
            comparisons.append(dict(original_time_s=now,target_original_id=target_id,target_presence=row['target_presence'],
                original_status=row['occlusion_class'],automobile_status=row['occlusion_class'],visible_sample_increase=0,rule_can_change_current_absence_or_coverage=False));continue
        old=analyse_pair(observer,target,bodies,cfg);new=analyse_pair(observer,target,bodies,white)
        assert old['eligible_samples']==new['eligible_samples'] and old['center_in_range']==new['center_in_range'] and old['center_in_fov']==new['center_in_fov']
        assert new['visible_samples']>=old['visible_samples']
        comparisons.append(dict(original_time_s=now,target_original_id=target_id,target_presence='observed',
            original_status=old['occlusion_class'],automobile_status=new['occlusion_class'],
            original_visible_samples=old['visible_samples'],automobile_visible_samples=new['visible_samples'],
            visible_sample_increase=new['visible_samples']-old['visible_samples'],
            eligible_samples=old['eligible_samples'],center_in_range=old['center_in_range'],center_in_fov=old['center_in_fov'],
            removed_blocker_ids=sorted(set(old['occluder_original_ids'])-set(new['occluder_original_ids'])),
            rule_can_change_current_absence_or_coverage=False))
    save_csv(out/'same_pose_opacity_comparison.csv',comparisons,rename=False)
    summary={oid:dict(samples=sum(r['target_original_id']==oid for r in comparisons),
        samples_with_more_visible_points=sum(r['target_original_id']==oid and r['visible_sample_increase']>0 for r in comparisons),
        recovered_visible_samples=sum(r['visible_sample_increase'] for r in comparisons if r['target_original_id']==oid)) for oid in ('266','293')}
    save_json(out/'same_pose_opacity_summary.json',summary)
    return summary
