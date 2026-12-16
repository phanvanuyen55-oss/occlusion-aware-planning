"""Finite source-grounded sweeps and causal offline diagnostics.

The old visibility predicates, coordinates and observations are unchanged.
Region occupancy gaps are deliberately not called PET. Interpolated geometry
is used only in offline sweeps/diagnostics, never to fill replay lifetimes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from datasets.occlusion_screening import Track, merge_intervals, region_gap, sweep_segments
from datasets.sind_case_visibility import adjacent, full_occlusion_intervals, is_complete, is_full
from datasets.sind_native_validation import vehicle_corners


def actor_key(raw):
    return ('pedestrian' if str(raw).startswith('P') else 'vehicle', str(raw))


def source_blocks(track, dt, cfg):
    """A timestamp jump is a break even if consecutive frame IDs were supplied."""
    if len(track.frames) == 0:
        return []
    delta = np.diff(track.times)
    valid = ((np.diff(track.frames) == 1) & (delta > 0) &
             (delta <= dt*cfg['maximum_source_interval_dt_factor']) &
             (np.abs(delta-dt) <= cfg['timestamp_grid_tolerance_s']))
    return [block for block in np.split(np.arange(len(track.frames)), np.flatnonzero(~valid)+1) if len(block)]


def take_track(track, indices):
    return Track(track.namespace, track.original_id, track.frames[indices], track.times[indices],
                 track.xy[indices], track.velocity[indices], track.yaw[indices], track.length[indices],
                 track.width[indices], track.classes, track.metadata, track.quality)


@dataclass
class Sweep:
    geometry: object
    # Every piece retains its original contiguous block. Instantaneous measured
    # rectangles also cover isolated observations, without inventing a duration.
    pieces: list
    blocks: list


def guarded_sweep(track, dt, cfg):
    pieces = []
    blocks = source_blocks(track, dt, cfg)
    for block_id, ii in enumerate(blocks):
        part = take_track(track, ii)
        measured, segments, _ = sweep_segments(part, cfg['substeps_per_source_interval'])
        pieces.extend((float(t), float(t), p, block_id) for t,p in zip(part.times, measured))
        pieces.extend((a,b,p,block_id) for a,b,p in segments)
    if not pieces:
        raise ValueError('No observed OBBs for finite sweep.')
    return Sweep(unary_union([p[2] for p in pieces]), pieces, blocks)


def geometry_components(shape):
    """Keep every component, including tiny polygons and zero-area contacts."""
    if shape.is_empty:
        return []
    if shape.geom_type in ('Polygon','LineString','Point','LinearRing'):
        return [shape]
    return [p for child in shape.geoms for p in geometry_components(child)]


def occupancy_visits(sweep, region, tolerance):
    output = []
    for block_id in sorted({p[3] for p in sweep.pieces}):
        pp = [p for p in sweep.pieces if p[3] == block_id]
        spans = [(a,b) for a,b,shape,_ in pp if shape.intersection(region).area > tolerance]
        for start,end in merge_intervals(spans):
            output.append(dict(enter_time_s=start, exit_time_s=end, source_block=block_id,
                               left_censored=abs(start-min(p[0] for p in pp)) < 1e-8,
                               right_censored=abs(end-max(p[1] for p in pp)) < 1e-8,
                               instantaneous=start == end))
    return sorted(output, key=lambda v:(v['enter_time_s'],v['exit_time_s']))


def actual_regions(observer, target, dt, cfg):
    a = guarded_sweep(observer,dt,cfg); b = guarded_sweep(target,dt,cfg)
    all_parts = geometry_components(a.geometry.intersection(b.geometry))
    parts = sorted(all_parts, key=lambda p:(-p.area,p.centroid.x,p.centroid.y,p.geom_type))
    regions = []
    for index,shape in enumerate(parts,1):
        av = occupancy_visits(a,shape,cfg['positive_area_tolerance_m2'])
        bv = occupancy_visits(b,shape,cfg['positive_area_tolerance_m2'])
        gap = region_gap([[v['enter_time_s'],v['exit_time_s']] for v in av],
                         [[v['enter_time_s'],v['exit_time_s']] for v in bv])
        regions.append(dict(region_index=index, geometry=shape, area_m2=float(shape.area),
                            geometry_type=shape.geom_type, safety_margin_m=0.0,
                            quality=('zero_area_contact' if shape.area == 0 else
                                     'small_positive_region' if shape.area < cfg['small_region_quality_area_m2'] else 'positive_area_region'),
                            observer_visits=av, target_visits=bv, closest_visit_pair=gap))
    return regions, a,b


def state_at(track, time, dt, cfg):
    j = int(np.searchsorted(track.times,time))
    if j < len(track.times) and abs(float(track.times[j])-time) <= 1e-7:
        return dict(xy=track.xy[j].copy(), yaw=float(track.yaw[j]), length=float(track.length[j]),
                    width=float(track.width[j]), velocity=track.velocity[j].copy(), interpolated=False)
    if j == 0 or j == len(track.times):
        return None
    i = j-1
    delta = float(track.times[j]-track.times[i])
    if (track.frames[j] != track.frames[i]+1 or delta <= 0 or
            delta > dt*cfg['maximum_source_interval_dt_factor'] or
            abs(delta-dt)>cfg['timestamp_grid_tolerance_s']):
        return None
    f = (time-track.times[i])/delta
    angle = math.atan2(math.sin(track.yaw[j]-track.yaw[i]),math.cos(track.yaw[j]-track.yaw[i]))
    return dict(xy=(1-f)*track.xy[i]+f*track.xy[j],yaw=float(track.yaw[i]+f*angle),
                length=float((1-f)*track.length[i]+f*track.length[j]),
                width=float((1-f)*track.width[i]+f*track.width[j]),
                velocity=(1-f)*track.velocity[i]+f*track.velocity[j],interpolated=True)


def state_polygon(state):
    return Polygon(vehicle_corners(state['xy'],state['length'],state['width'],state['yaw']))


def simultaneous_distance(observer,target,dt,cfg):
    """Compare same timestamps; never compare two unrelated visit times."""
    times=set(map(float,observer.times)) | set(map(float,target.times))
    for track in (observer,target):
        for block in source_blocks(track,dt,cfg):
            for i,j in zip(block,block[1:]):
                times.update(map(float,np.linspace(track.times[i],track.times[j],cfg['substeps_per_source_interval']+1)))
    rows=[]
    for t in sorted(times):
        a=state_at(observer,t,dt,cfg);b=state_at(target,t,dt,cfg)
        if a is None or b is None:continue
        pa,pb=state_polygon(a),state_polygon(b)
        rows.append(dict(time_s=t,distance_m=float(pa.distance(pb)),overlap_area_m2=float(pa.intersection(pb).area),
                         interpolated=a['interpolated'] or b['interpolated']))
    best=min(rows,key=lambda r:(r['distance_m'],r['time_s']),default=None)
    positive=[r for r in rows if r['overlap_area_m2']>cfg['positive_area_tolerance_m2']]
    measured=[r for r in rows if not r['interpolated']]
    measured_overlap=[r for r in measured if r['overlap_area_m2']>cfg['positive_area_tolerance_m2']]
    return dict(minimum_obb_distance_m=best['distance_m'] if best else None,
                minimum_distance_time_s=best['time_s'] if best else None, evaluated_times=len(rows),
                observed_source_positive_obb_overlap=bool(measured_overlap),
                source_first_overlap_time_s=measured_overlap[0]['time_s'] if measured_overlap else None,
                interpolated_positive_obb_overlap=bool(positive),
                first_interpolated_overlap_time_s=positive[0]['time_s'] if positive else None,
                maximum_intersection_area_m2=max((r['overlap_area_m2'] for r in rows),default=None)),rows


def phase_and_remaining(track, visits, time, dt, cfg):
    result=dict(phase='UNKNOWN',next_entry_time_s=None,actual_remaining_arrival_s=None,
                offline_along_observed_path_distance_m=None,
                information_status='OFFLINE actual future track, not an online estimate')
    if time is None:return result
    state=state_at(track,time,dt,cfg)
    if state is None:return dict(result,reason='actor_not_observed_at_anchor')
    current=[v for v in visits if v['enter_time_s']-1e-8<=time<=v['exit_time_s']+1e-8]
    if current:
        return dict(result,phase='OCCUPYING',next_entry_time_s=time,actual_remaining_arrival_s=0.,
                    offline_along_observed_path_distance_m=0.,reason='within_observed_region_visit')
    future=[v for v in visits if v['enter_time_s']>time]
    if not future:
        return dict(result,phase='PASSED_IN_OBSERVED_TRACK' if visits else 'UNKNOWN',
                    reason='after_last_observed_visit' if visits else 'no_positive_area_visit')
    end=future[0]['enter_time_s']; arrival=state_at(track,end,dt,cfg)
    ii=np.flatnonzero((track.times>time+1e-8)&(track.times<end-1e-8))
    points=[state['xy'],*[track.xy[i] for i in ii],arrival['xy'] if arrival else state['xy']]
    # The whole distance must belong to ONE actual contiguous source block.
    supported=any(track.times[block[0]]-1e-7<=time and end<=track.times[block[-1]]+1e-7
                  for block in source_blocks(track,dt,cfg))
    if not supported or arrival is None:return dict(result,reason='gap_before_next_visit')
    distance=sum(float(np.linalg.norm(b-a)) for a,b in zip(points,points[1:]))
    return dict(result,phase='BETWEEN_VISITS' if any(v['exit_time_s']<time for v in visits) else 'APPROACHING',
                next_entry_time_s=end,actual_remaining_arrival_s=end-time,
                offline_along_observed_path_distance_m=distance,reason='finite_contiguous_actual_path_to_next_visit')


def extended_occlusion_events(rows,dt,scope,confirmation_frames):
    events=full_occlusion_intervals(rows,dt,scope,confirmation_frames)
    index={r['source_frame_id']:i for i,r in enumerate(rows)}
    for event in events:
        event['event_id']=event.pop('interval_id')
        event['stable_confirmation_predicate']='consecutive complete-coverage frames with >=1 visible boundary sample'
        event['reocclusion_observed']=False;event['next_full_occlusion_frame']=None
        previous=rows[index[event['end_source_frame']]]
        for row in rows[index[event['end_source_frame']]+1:]:
            if not adjacent(previous,row,dt) or not is_complete(row):break
            if is_full(row):
                if event['emergence_observed']:
                    event['reocclusion_observed']=True;event['next_full_occlusion_frame']=row['source_frame_id']
                break
            previous=row
        # Explicitly distinguish track termination from an arbitrary scope edge.
        for side,frame in [('left',event['start_source_frame']-1),('right',event['end_source_frame']+1)]:
            row=rows[index[frame]] if frame in index else None
            event[side+'_observer_track_boundary']=bool(row and row['observer_presence'] in ('not_yet_entered','source_trajectory_ended'))
            event[side+'_target_track_boundary']=bool(row and row['target_presence'] in ('not_yet_entered','source_trajectory_ended'))
    return events


def prediction_parameters(track,anchor_frame,dt,sweep_cfg,pred_cfg):
    matches=np.flatnonzero(track.frames==anchor_frame)
    if len(matches)!=1:raise ValueError('Prediction anchor must be an actual unique source observation.')
    i=int(matches[0]);anchor=float(track.times[i])
    block=next(block for block in source_blocks(track,dt,sweep_cfg) if i in block)
    ii=block[(block<=i)&(track.times[block]>=anchor-pred_cfg['history_s']-1e-8)]
    # This assertion is intentionally adjacent to the fit, not merely metadata.
    assert np.all(track.frames[ii]<=anchor_frame) and np.all(track.times[ii]<=anchor+1e-9)
    moving=ii[np.linalg.norm(track.velocity[ii],axis=1)>=pred_cfg['minimum_moving_speed_mps']]
    flags=[];motion_rate=0.;body_rate=0.
    if track.namespace=='pedestrian':flags.append('pedestrian_CV_fixed_square_orientation')
    elif len(moving)>=pred_cfg['minimum_rate_fit_samples']:
        times=track.times[moving]-anchor
        course=np.unwrap(np.arctan2(track.velocity[moving,1],track.velocity[moving,0]))
        motion_rate=float(np.polyfit(times,course,1)[0])
        body_rate=float(np.polyfit(times,np.unwrap(track.yaw[moving]),1)[0])
    else:flags.append('insufficient_moving_past_support_CV_zero_rates')
    return dict(anchor_source_frame=int(anchor_frame),anchor_time_s=anchor,
                history_first_frame=int(track.frames[ii[0]]),history_last_frame=int(track.frames[ii[-1]]),
                history_first_time_s=float(track.times[ii[0]]),history_last_time_s=float(track.times[ii[-1]]),
                history_samples=len(ii),moving_fit_samples=len(moving),
                motion_turn_rate_rad_s=motion_rate,body_yaw_rate_rad_s=body_rate,
                xy=track.xy[i].tolist(),velocity=track.velocity[i].tolist(),yaw=float(track.yaw[i]),
                length=float(track.length[i]),width=float(track.width[i]),quality_flags=flags,
                original_id=track.original_id,namespace=track.namespace)


def predicted_state(parameters,elapsed):
    velocity=np.asarray(parameters['velocity']);w=parameters['motion_turn_rate_rad_s']
    if abs(w)<1e-10:delta=velocity*elapsed
    else:
        sine=math.sin(w*elapsed);cosine=math.cos(w*elapsed)
        delta=np.array([[sine,-(1-cosine)],[1-cosine,sine]])@velocity/w
    return dict(xy=np.asarray(parameters['xy'])+delta,
                yaw=parameters['yaw']+parameters['body_yaw_rate_rad_s']*elapsed,
                length=parameters['length'],width=parameters['width'])


def predict_pair(observer,target,anchor_frame,dt,sweep_cfg,pred_cfg):
    a=prediction_parameters(observer,anchor_frame,dt,sweep_cfg,pred_cfg)
    b=prediction_parameters(target,anchor_frame,dt,sweep_cfg,pred_cfg)
    if abs(a['anchor_time_s']-b['anchor_time_s'])>1e-6:raise ValueError('Prediction participants disagree on time.')
    times=np.arange(0,pred_cfg['horizon_s']+pred_cfg['step_s']*.25,pred_cfg['step_s'])
    distances=[];overlaps=[]
    for t in times:
        pa=state_polygon(predicted_state(a,float(t)));pb=state_polygon(predicted_state(b,float(t)))
        distances.append(float(pa.distance(pb)));overlaps.append(float(pa.intersection(pb).area))
    minimum=int(np.argmin(distances));positive=np.flatnonzero(np.asarray(overlaps)>sweep_cfg['positive_area_tolerance_m2'])
    return dict(anchor_source_frame=int(anchor_frame),anchor_time_s=a['anchor_time_s'],
                horizon_s=pred_cfg['horizon_s'],prediction_step_s=pred_cfg['step_s'],
                minimum_predicted_obb_distance_m=distances[minimum],minimum_at_elapsed_s=float(times[minimum]),
                predicted_positive_obb_overlap=bool(len(positive)),
                first_predicted_overlap_elapsed_s=float(times[positive[0]]) if len(positive) else None,
                maximum_predicted_overlap_area_m2=max(overlaps),
                observer_parameters=a,target_parameters=b,
                information_status='OFFLINE using hidden VRU ground truth; not information available to the observer')


def event_prediction_anchors(event,rows,offsets):
    full=[r for r in rows if event['start_source_frame']<=r['source_frame_id']<=event['end_source_frame'] and is_full(r)]
    reveal=event['raw_first_visible_time_s']
    if reveal is None:
        return [(full[-1]['source_frame_id'],'censored_last_hidden_no_observed_reveal',None)] if full else []
    chosen={}
    for offset in offsets:
        valid=[r for r in full if r['global_time_s']<reveal-1e-8 and r['global_time_s']<=reveal-offset+1e-8]
        if valid:
            row=valid[-1];chosen.setdefault(row['source_frame_id'],([],row['global_time_s']-reveal))[0].append(offset)
    return [(f,'pre_reveal_offsets_'+','.join(map(str,offset)),relative) for f,(offset,relative) in sorted(chosen.items())]


def motion_facts(track,dt,sweep_cfg):
    rows=[]
    for block in source_blocks(track,dt,sweep_cfg):
        for i,j in zip(block,block[1:]):
            speed0=float(np.linalg.norm(track.velocity[i]));speed1=float(np.linalg.norm(track.velocity[j]))
            delta=float(track.times[j]-track.times[i])
            course0=math.atan2(track.velocity[i,1],track.velocity[i,0]);course1=math.atan2(track.velocity[j,1],track.velocity[j,0])
            rate=math.atan2(math.sin(course1-course0),math.cos(course1-course0))/delta
            rows.append(dict(source_frame=int(track.frames[j]),time_s=float(track.times[j]),speed_mps=speed1,
                             speed_change_rate_mps2=(speed1-speed0)/delta,
                             motion_course_rate_rad_s=rate if min(speed0,speed1)>=.5 else None))
    return rows


def association(event,region,observer,target,predictions,dt,cfg):
    phases={}
    for moment,time in [('hidden_start',event['start_time_s']),('hidden_end',event['end_time_s']),
                        ('reveal',event['raw_first_visible_time_s'])]:
        for role,track in [('observer',observer),('target',target)]:
            phases[role+'_'+moment]=phase_and_remaining(track,region[role+'_visits'],time,dt,cfg['sweep'])
    # Associate visits to THIS episode, not a time-close pair on an unrelated
    # later pass through the same component. All visits remain in the export.
    chosen={}
    for role in ('observer','target'):
        relevant=[v for v in region[role+'_visits'] if v['exit_time_s']>=event['start_time_s']-1e-8]
        chosen[role]=relevant[0] if relevant else None
    pair=region_gap([[v['enter_time_s'],v['exit_time_s']] for v in [chosen['observer']] if v],
                    [[v['enter_time_s'],v['exit_time_s']] for v in [chosen['target']] if v])
    gap=pair['gap_s'] if pair else None
    close=gap is not None and gap<=cfg['association']['actual_region_gap_time_close_s']
    potential=any(p['predicted_positive_obb_overlap'] for p in predictions)
    censored=any(v and (v['left_censored'] or v['right_censored']) for v in chosen.values())
    pad=cfg['association']['event_visit_padding_s']
    episode_end=event['raw_first_visible_time_s'] or event['end_time_s']
    near=all(v is not None and v['enter_time_s']<=episode_end+pad and
             v['exit_time_s']>=event['start_time_s']-pad for v in chosen.values())
    start=[phases[role+'_hidden_start']['phase'] for role in ('observer','target')]
    reveal=[phases[role+'_reveal']['phase'] for role in ('observer','target')]
    reason=[]
    if not event['emergence_observed']:
        conclusion='UNKNOWN';reason.append('adjacent_hidden_to_visible_not_observed:'+str(event['emergence_reason']))
    elif 'UNKNOWN' in start+reveal or censored:
        conclusion='UNKNOWN';reason.append('region_visit_or_phase_support_missing_or_censored')
    elif 'PASSED_IN_OBSERVED_TRACK' in start or 'PASSED_IN_OBSERVED_TRACK' in reveal:
        conclusion='WEAK';reason.append('at_least_one_actor_already_passed_region_during_hidden_or_reveal')
    elif pair is None:
        conclusion='UNKNOWN';reason.append('corresponding_visit_pair_not_supported')
    elif near and any(p in ('APPROACHING','BETWEEN_VISITS') for p in start) and (close or potential):
        conclusion='CLEAR';reason.append('observed_reveal_before_passage_and_actual_time_close_or_causal_predicted_obb_overlap')
    else:
        conclusion='WEAK'
        if not near:reason.append('at_least_one_corresponding_visit_outside_fixed_5s_episode_context')
        if not close:reason.append('actual_region_occupancy_gap_exceeds_inherited_2s_setting')
        if not potential:reason.append('no_positive_obb_overlap_in_fixed_4s_causal_offline_prediction')
    return dict(association_suggestion=conclusion,
                association_suggestion_zh={'CLEAR':'关联明确','WEAK':'关联较弱','UNKNOWN':'无法确认'}[conclusion],
                reasons=reason,actual_region_gap_s=gap,actual_time_close='UNKNOWN' if gap is None else 'YES' if close else 'NO',
                pre_reveal_predicted_obb_overlap=potential,phases=phases,
                associated_visits=chosen,visits_near_episode=near,
                signal_protection='UNKNOWN',right_of_way='UNKNOWN',
                qualification='Association only; not experiment qualification or causal yielding evidence')
