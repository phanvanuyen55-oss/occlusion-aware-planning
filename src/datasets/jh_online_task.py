"""Offline, auditable goal extraction and explicitly assumed JH corridor."""
from __future__ import annotations
import math
import numpy as np
from shapely.geometry import Point, LineString, Polygon
from planning_control.controlled_ego_336 import wrap


def segment_diagnostics(track, end_index, window_s, cfg):
    end=float(track.times[end_index]);indices=np.flatnonzero((track.times>=end-window_s-1e-7)&(np.arange(len(track.times))<=end_index))
    if len(indices)<2:return dict(accepted=False,reasons=['INSUFFICIENT_SAMPLES'])
    times=track.times[indices];xy=track.xy[indices];speed=np.linalg.norm(track.velocity[indices],axis=1)
    dt=float(np.median(np.diff(track.times)));stride=max(1,round(cfg['displacement_direction_interval_s']/dt))
    samples=np.unique(np.r_[np.arange(0,len(indices),stride),len(indices)-1]).astype(int)
    d=np.diff(xy[samples],axis=0);lengths=np.linalg.norm(d,axis=1)
    headings=np.unwrap(np.arctan2(d[:,1],d[:,0]));displacement=xy[-1]-xy[0]
    spread=float(np.rad2deg(np.ptp(headings))) if len(headings) else None
    heading=math.atan2(displacement[1],displacement[0]);reasons=[]
    if times[-1]-times[0]<window_s-1e-6:reasons.append('HISTORY_TOO_SHORT')
    if np.max(np.diff(times))>dt*1.5:reasons.append('SOURCE_GAP')
    if np.min(speed)<cfg['minimum_speed_mps']:reasons.append('LOW_SPEED_DIRECTION_UNRELIABLE')
    if np.linalg.norm(displacement)<cfg['minimum_displacement_m']:reasons.append('INSUFFICIENT_DISPLACEMENT')
    if not len(headings) or spread>cfg['maximum_segment_direction_spread_deg']:reasons.append('TURNING_OR_UNSTABLE_EXIT_DIRECTION')
    return dict(accepted=not reasons,reasons=reasons,start_original_time_s=float(times[0]),end_original_time_s=end,
        sample_count=len(indices),source_indices=indices.tolist(),center_x_m=float(xy[-1,0]),center_y_m=float(xy[-1,1]),
        displacement_m=float(np.linalg.norm(displacement)),minimum_speed_mps=float(np.min(speed)),
        displacement_heading_rad=heading,segment_direction_spread_deg=spread,
        continuous_displacement_heading_samples_rad=headings.tolist(),last_source_speed_mps=float(speed[-1]))


def extract_goal(track, region, cfg):
    terminal=segment_diagnostics(track,len(track.times)-1,cfg['terminal_inspection_s'],cfg)
    diagnostics=[];selected=None
    for i in range(len(track.times)-1,-1,-1):
        if track.times[-1]-track.times[i]>cfg['maximum_tail_search_s']+1e-6:break
        row=segment_diagnostics(track,i,cfg['stable_window_s'],cfg)
        if row['accepted']:
            from planning_control.jh_online_planner import corners
            body=Polygon(corners(track.xy[i,0],track.xy[i,1],row['displacement_heading_rad'],track.length[i],track.width[i]))
            row['full_obb_distance_to_intersection_m']=body.distance(region)
            if body.distance(region)<cfg['minimum_obb_clearance_from_intersection_m']:
                row['accepted']=False;row['reasons'].append('FOOTPRINT_NOT_CLEAR_OF_INTERACTION_REGION')
        diagnostics.append(row)
        if row['accepted']:
            selected=row;break
        if not cfg['allow_earlier_stable_exit']:break
    if selected is None:raise ValueError('No supported stable exit segment: refuse to invent a final-point goal')
    goal=dict(center_x_m=selected['center_x_m'],center_y_m=selected['center_y_m'],heading_rad=selected['displacement_heading_rad'],
        radius_m=cfg['radius_m'],heading_tolerance_rad=math.radians(cfg['heading_tolerance_deg']),
        minimum_arrival_speed_mps=cfg['minimum_arrival_speed_mps'],maximum_arrival_speed_mps=cfg['maximum_arrival_speed_mps'],
        reference_point='MODEL_GEOMETRY_CENTER',arrival_time_constraint=None,
        source_interval_s=[selected['start_original_time_s'],selected['end_original_time_s']],
        final_record_point_used=abs(selected['end_original_time_s']-float(track.times[-1]))<1e-7,
        terminal_two_seconds_accepted=terminal['accepted'],
        reason='LAST_SUPPORTED_STABLE_EXIT_BEFORE_TERMINAL_TURN_OR_LOW_SPEED' if not terminal['accepted'] else 'STABLE_TERMINAL_EXIT',
        heading_method='Net continuous position displacement of accepted window, not averaged positions or low-speed Angle',
        full_obb_source_clearance_m=selected['full_obb_distance_to_intersection_m'])
    return goal,dict(terminal_inspection=terminal,selected_segment=selected,reverse_search=diagnostics)


def make_corridor(track,cfg):
    line=LineString(track.xy)
    return line.buffer(cfg['half_width_m'],quad_segs=cfg['round_buffer_quad_segs'],cap_style=1,join_style=1)


def goal_status(state,body,goal,region,clearance):
    dist=math.hypot(state.x-goal['center_x_m'],state.y-goal['center_y_m'])
    angle=abs(wrap(state.phi-goal['heading_rad']))
    e=np.array([math.cos(goal['heading_rad']),math.sin(goal['heading_rad'])])
    parts=list(region.geoms) if hasattr(region,'geoms') else [region]
    xy=np.vstack([np.asarray(p.exterior.coords) for p in parts if p.geom_type=='Polygon'])
    exit_projection=float(np.min(np.asarray(body.exterior.coords)@e)-np.max(xy@e))
    passed=bool(exit_projection>=clearance and body.distance(region)>=clearance)
    return dict(goal_distance_m=dist,goal_heading_error_rad=angle,position_met=dist<=goal['radius_m'],
        heading_met=angle<=goal['heading_tolerance_rad'],speed_met=goal['minimum_arrival_speed_mps']<=state.v<=goal['maximum_arrival_speed_mps'],
        whole_obb_past_interaction=passed,minimum_body_exit_projection_m=exit_projection,
        task_completed=bool(dist<=goal['radius_m'] and angle<=goal['heading_tolerance_rad'] and
            goal['minimum_arrival_speed_mps']<=state.v<=goal['maximum_arrival_speed_mps'] and passed))
