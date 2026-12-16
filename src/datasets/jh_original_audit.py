"""Original JH baseline; shared finite-ray, interval and finite-sweep kernels."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np
from shapely.strtree import STRtree

from datasets.jh_scene import wrap
from datasets.sind_case_visibility import is_complete, is_full, contribution_diagnostic, compare_scope
from datasets.sind_interaction_audit import actual_regions, simultaneous_distance, extended_occlusion_events, phase_and_remaining
from datasets.visibility_2d import analyse_pair


def relative_geometry(observer,blocker,observer_sample,blocker_sample,cfg):
    if observer is None or blocker is None:
        return dict(blocker_longitudinal_offset_m=None,blocker_lateral_offset_m=None,
                    blocker_relative_position='UNKNOWN',simultaneous_motion_direction='UNKNOWN')
    d=blocker.center-observer.center;unit=np.array([math.cos(observer.yaw),math.sin(observer.yaw)])
    longitudinal=float(d@unit);lateral=float(d@np.array([-unit[1],unit[0]]));tol=cfg['longitudinal_centre_tolerance']
    av=np.array([observer_sample['vx'],observer_sample['vy']]);bv=np.array([blocker_sample['vx'],blocker_sample['vy']])
    angle=None;direction='UNKNOWN'
    if np.isfinite(av).all() and np.isfinite(bv).all() and min(np.linalg.norm(av),np.linalg.norm(bv))>=cfg['minimum_motion_speed']:
        angle=abs(math.degrees(wrap(math.atan2(bv[1],bv[0])-math.atan2(av[1],av[0]))))
        direction='SAME' if angle<=cfg['same_direction_max_deg'] else 'OPPOSITE' if angle>=cfg['opposite_direction_min_deg'] else 'CROSSING_OR_TURNING'
    return dict(blocker_longitudinal_offset_m=longitudinal,blocker_lateral_offset_m=lateral,
        blocker_relative_position='AHEAD' if longitudinal>tol else 'BEHIND' if longitudinal<-tol else 'SIDE_BY_CENTRE',
        simultaneous_motion_direction=direction,simultaneous_motion_direction_difference_deg=angle,
        simultaneous_proxy_orientation_difference_deg=abs(math.degrees(wrap(blocker.yaw-observer.yaw))),
        observer_speed_mps=float(np.linalg.norm(av)) if np.isfinite(av).all() else None,
        designated_occluder_speed_mps=float(np.linalg.norm(bv)) if np.isfinite(bv).all() else None,
        relative_geometry_semantics='Same timestamp; centre projection in observer heading proxy, not lane/leader proof')


def overlap_rows(bodies,base,ego_id,tolerance):
    values=list(bodies.values());shapes=[b.polygon for b in values]
    if not values:return []
    tree=STRtree(shapes);out=[]
    for i,a in enumerate(values):
        for j in tree.query(a.polygon,predicate='intersects'):
            j=int(j)
            if j<=i:continue
            b=values[j];area=float(a.polygon.intersection(b.polygon).area)
            if area<=tolerance:continue
            out.append(dict(**base,actor_a_original_id=a.original_id,actor_b_original_id=b.original_id,
                actor_a_commonroad_id=a.commonroad_id,actor_b_commonroad_id=b.commonroad_id,
                actor_a_class=a.agent_type,actor_b_class=b.agent_type,overlap_area_m2=area,
                involves_original_ego=ego_id in (a.original_id,b.original_id),
                interpretation='Positive intersection of template OBBs and course proxies; not verified physical collision'))
    return out


def path_turn(track,cfg):
    """Adapt existing JH spatial endpoint rule without its pandas/GUI imports."""
    xy=track.xy;times=track.times;arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    result=dict(original_id=track.original_id,source_first_time_s=float(times[0]),source_last_time_s=float(times[-1]),
        source_samples=len(times),path_length_original_units=float(arc[-1]),full_turn='UNKNOWN',
        full_turn_reason='insufficient_path_or_endpoint_support',signed_endpoint_change_deg=None,
        coordinate_convention='Signed turn in raw right-handed xy only; no geographic map/signal assumption',
        signal_protection='UNKNOWN',right_of_way='UNKNOWN',orientation_is_proxy=True)
    if np.any(np.diff(times)>cfg['maximum_gap_s']) or np.any(np.diff(track.frames)!=1):return dict(result,full_turn_reason='source_time_or_sample_gap')
    keep=np.r_[True,np.diff(arc)>1e-9];arc=arc[keep];xy=xy[keep]
    if arc[-1]<2*cfg['endpoint_window']:return result
    s=np.unique(np.r_[np.arange(0,arc[-1],cfg['sample_spacing']),arc[-1]])
    points=np.column_stack([np.interp(s,arc,xy[:,axis]) for axis in (0,1)]);headings=[]
    for end in (False,True):
        mask=s>=s[-1]-cfg['endpoint_window'] if end else s<=cfg['endpoint_window'];p=points[mask];ss=s[mask]
        if len(p)<4 or ss[-1]-ss[0]<.8*cfg['endpoint_window']:return result
        q=ss-ss.mean();slope=q@p/(q@q);fit=p.mean(0)+q[:,None]*slope
        rms=float(np.sqrt(np.mean(np.sum((p-fit)**2,axis=1))));ratio=float(np.linalg.norm(p[-1]-p[0])/(ss[-1]-ss[0]))
        label='outgoing' if end else 'incoming';result[label+'_fit_rms']=rms;result[label+'_progress_ratio']=ratio
        if rms>cfg['endpoint_max_line_rms'] or ratio<cfg['endpoint_min_progress_ratio']:
            return dict(result,full_turn_reason=label+'_direction_unstable')
        headings.append(math.atan2(slope[1],slope[0]));result[label+'_heading_deg']=math.degrees(headings[-1])
    delta=math.degrees(wrap(headings[1]-headings[0]));result['signed_endpoint_change_deg']=delta
    if arc[-1]<cfg['minimum_path_length']:
        return dict(result,full_turn_reason='path_below_existing_35_unit_full_turn_requirement',supplemental_local_curve='LEFT_CURVE' if delta>=cfg['turn_min_deg'] else 'RIGHT_CURVE' if delta<=-cfg['turn_min_deg'] else 'NEAR_STRAIGHT_OR_AMBIGUOUS')
    turn='STRAIGHT' if abs(delta)<=cfg['straight_max_deg'] else ('LEFT' if delta>0 else 'RIGHT') if cfg['turn_min_deg']<=abs(delta)<=cfg['turn_max_deg'] else 'U_TURN' if abs(delta)>=cfg['uturn_min_deg'] else 'UNKNOWN'
    return dict(result,full_turn=turn,full_turn_reason='existing_full_path_endpoint_rule' if turn!='UNKNOWN' else 'angle_ambiguity_band')


def analyse_scene(scene,progress=None):
    group=scene.group;observer_id=group['observer'];blocker_id=group['designated_occluder'];targets=group['targets']
    rows={target:[] for target in targets};contributions=[];joints=[];overlaps=[];sample_details={target:{} for target in targets}
    all_steps=sorted(scene.times)
    for ordinal,step in enumerate(all_steps):
        time=scene.times[step];bodies=scene.bodies(step);by_raw={b.original_id:b for b in bodies.values()}
        base=dict(scene_uid=scene.uid,group_id=group['group_id'],video_id=scene.config['video_id'],original_frame_time_s=time,
            analysis_sample_index=step,cr_time_step=step,original_frame_id=None)
        overlaps.extend(overlap_rows(bodies,base,observer_id,scene.config['sweep']['positive_area_tolerance_m2']))
        for target in targets:
            relation_uid=f'{scene.uid}__{observer_id}-{blocker_id}-{target}'
            row=dict(**base,relation_uid=relation_uid,source_frame_id=step,global_time_s=time,
                observer_original_id=observer_id,target_original_id=target,designated_occluder_original_id=blocker_id,
                observer_presence=scene.presence(observer_id,step),target_presence=scene.presence(target,step),
                designated_occluder_presence=scene.presence(blocker_id,step),
                observer_class=scene.lifetimes[observer_id]['classes'],target_original_classes=scene.lifetimes[target]['classes'],
                designated_occluder_original_classes=scene.lifetimes[blocker_id]['classes'],
                actual_context_participants=len(bodies),eligible_samples=None,visible_samples=None,blocked_samples=None,
                visible_sample_fraction=None,complete_contour_in_coverage=False,occlusion_class='relation_not_observed',
                occluder_commonroad_ids=[],occluder_original_ids=[],range_clipped=None,fov_clipped=None,
                target_source_first_frame=round((scene.lifetimes[target]['first_time_s']-group['start_time_s'])/scene.dt))
            ob=by_raw.get(observer_id);bl=by_raw.get(blocker_id);ta=by_raw.get(target)
            row.update(relative_geometry(ob,bl,scene.frames.get(step,{}).get(observer_id),scene.frames.get(step,{}).get(blocker_id),scene.config['relative_geometry']))
            if ob is not None and ta is not None:
                pair=analyse_pair(ob,ta,bodies,scene.visibility_config)
                row.update({k:v for k,v in pair.items() if k not in ('samples','center_hits','contributions','observer_class')})
                row.update(range_clipped=pair['in_range_samples']<pair['total_contour_samples'],
                    fov_clipped=pair['in_fov_samples']<pair['total_contour_samples'],
                    observer_orientation_source=scene.frames[step][observer_id]['orientation_source'],
                    target_orientation_source=scene.frames[step][target]['orientation_source'])
                # Scene-level stable actor ID remains available if the source blocker is absent.
                remove=bl.commonroad_id if bl is not None else scene.ids[blocker_id]
                diag,cc,jj=contribution_diagnostic(pair,ob,ta,bodies,remove,scene.visibility_config);row.update(diag)
                row['designated_occluder_effective_boundary_blocker']=bl is not None and bl.commonroad_id in pair['occluder_commonroad_ids']
                contributions.extend(dict(**base,relation_uid=relation_uid,target_original_id=target,**c) for c in cc)
                joints.extend(dict(**base,relation_uid=relation_uid,target_original_id=target,**j) for j in jj)
                sample_details[target][step]=pair['samples']
            rows[target].append(row)
        if progress and ordinal%250==0:progress(f'{group["group_id"]}: {ordinal+1}/{len(all_steps)} timestamps')
    relations=[];regions_all=[];visits_all=[];distances_all=[];events_all=[];event_regions=[];geometries={}
    for target in targets:
        rr=rows[target];relation_uid=rr[0]['relation_uid']
        events=extended_occlusion_events(rr,scene.dt,relation_uid,scene.config['emergence']['confirmation_frames'])
        for event in events:
            event.update(scene_uid=scene.uid,group_id=group['group_id'],relation_uid=relation_uid,
                observer_original_id=observer_id,target_original_id=target,designated_occluder_original_id=blocker_id,
                index_semantics='Derived analysis sample indices, not original frame IDs')
        region_data,a,b=actual_regions(scene.tracks[observer_id],scene.tracks[target],scene.dt,scene.config['sweep'])
        distance_summary,dd=simultaneous_distance(scene.tracks[observer_id],scene.tracks[target],scene.dt,scene.config['sweep'])
        distances_all.extend(dict(scene_uid=scene.uid,relation_uid=relation_uid,**d) for d in dd)
        for reg in region_data:
            region_id=f'{relation_uid}__REG{reg["region_index"]:03d}';geometries[region_id]=reg['geometry']
            row={k:v for k,v in reg.items() if k not in ('geometry','observer_visits','target_visits')}
            regions_all.append(dict(scene_uid=scene.uid,relation_uid=relation_uid,region_id=region_id,observer_original_id=observer_id,
                target_original_id=target,**row,geometry_wkt=reg['geometry'].wkt,
                time_metric='Intersection-component occupancy interval gap, NOT PET; overlap in a component is not simultaneous OBB collision'))
            for role in ('observer','target'):
                for visit_index,visit in enumerate(reg[role+'_visits'],1):
                    visits_all.append(dict(scene_uid=scene.uid,relation_uid=relation_uid,region_id=region_id,role=role,visit_index=visit_index,**visit))
            for event in events:
                item=dict(scene_uid=scene.uid,relation_uid=relation_uid,event_id=event['event_id'],region_id=region_id)
                for label,t in [('hidden_start',event['start_time_s']),('hidden_end',event['end_time_s']),('reveal',event['raw_first_visible_time_s'])]:
                    for role in ('observer','target'):
                        item[role+'_'+label]=phase_and_remaining(scene.tracks[observer_id if role=='observer' else target],reg[role+'_visits'],t,scene.dt,scene.config['sweep'])
                event_regions.append(item)
        scope=compare_scope(rr,[dict(e,interval_id=e['event_id']) for e in events],relation_uid)
        full=[r for r in rr if is_full(r)];designated=[r for r in rr if r.get('designated_occluder_effective_boundary_blocker')]
        relations.append(dict(scene_uid=scene.uid,group_id=group['group_id'],relation_uid=relation_uid,
            observer_original_id=observer_id,designated_occluder_original_id=blocker_id,target_original_id=target,
            observer_original_class=scene.lifetimes[observer_id]['classes'],target_original_class=scene.lifetimes[target]['classes'],
            observer_source_first_time_s=scene.lifetimes[observer_id]['first_time_s'],observer_source_last_time_s=scene.lifetimes[observer_id]['last_time_s'],
            target_source_first_time_s=scene.lifetimes[target]['first_time_s'],target_source_last_time_s=scene.lifetimes[target]['last_time_s'],
            common_observed_samples=sum(r['observer_presence']==r['target_presence']=='observed' for r in rr),
            **scope,**distance_summary,spatial_intersection_components=len(region_data),
            positive_area_intersection_components=sum(reg['area_m2']>scene.config['sweep']['positive_area_tolerance_m2'] for reg in region_data),
            minimum_region_occupancy_gap_s=min((reg['closest_visit_pair']['gap_s'] for reg in region_data if reg['closest_visit_pair']),default=None),
            observed_adjacent_reveals=sum(e['emergence_observed'] for e in events),
            earliest_observed_reveal_time_s=min((e['raw_first_visible_time_s'] for e in events if e['emergence_observed']),default=None),
            full_hidden_effective_blocker_original_ids=sorted({i for r in full for i in r['occluder_original_ids']}),
            designated_blocker_effective_frames=len(designated),
            designated_blocker_relative_positions_during_effective_occlusion=dict(Counter(r['blocker_relative_position'] for r in designated)),
            simultaneous_motion_directions_during_designated_occlusion=dict(Counter(r['simultaneous_motion_direction'] for r in designated)),
            designated_blocker_positions_during_full_hidden=dict(Counter(r['blocker_relative_position'] for r in full)),
            simultaneous_directions_during_full_hidden=dict(Counter(r['simultaneous_motion_direction'] for r in full)),
            observer_turn=path_turn(scene.tracks[observer_id],scene.config['turn']),
            signal_protection='UNKNOWN',right_of_way='UNKNOWN',retained_irrespective_of_risk=True,
            dimensions_status='ALL TEMPLATE, NOT MEASURED',orientation_status='COURSE PROXY, NOT MEASURED BODY YAW',map_status='NO VALIDATED MAP'))
        events_all.extend(events)
    return dict(rows=rows,samples=sample_details,contributions=contributions,joint_contributions=joints,overlaps=overlaps,
        relations=relations,regions=regions_all,visits=visits_all,distances=distances_all,events=events_all,event_regions=event_regions,geometries=geometries)
