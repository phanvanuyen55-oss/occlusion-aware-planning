"""JH unit/reference-point bridge to the accepted 336 numerical controller.

Nominal calculations are supported but labelled u, not SI performance. The
existing static-wall HOCBF core is only a dimension/adapter check here.
"""
from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np

from datasets.jh_geometry_contract import ReferenceGeometry
from four.hocbf_constraint_core import static_wall_constraint
from planning_control.controlled_ego_336 import (
    DemoSpeedPathController,ObservationMemory,SpatialRoute,initialize_ego,propagate,
)


def hocbf_packet(units,*,speed,clearance,buffer,p1,p2,distance_semantics,physical=True):
    if distance_semantics!='front_to_static_wall_along_route':
        raise ValueError('Existing HOCBF core requires front-to-static-wall longitudinal clearance, not a moving-VRU or Euclidean OBB gap')
    if physical:units.require_metric('HOCBF SI constraint')
    if not np.isfinite([speed,clearance,buffer,p1,p2]).all() or speed<0 or clearance<0 or buffer<0 or p1<=0 or p2<=0:
        raise ValueError('Invalid static-wall diagnostic parameters')
    A,rhs=static_wall_constraint(speed,clearance,buffer,p1,p2)
    return dict(A=A,acceleration_upper_bound_value=rhs,acceleration_unit=units.length_unit+'/s^2',
        speed_value=speed,speed_unit=units.length_unit+'/s',clearance_value=clearance,clearance_unit=units.length_unit,
        p1_unit='1/s',p2_unit='1/s',unit_status=units.status,
        purpose='Static-wall formula/interface check only; no QP or moving-VRU safety assertion')


def front_clearance_from_center_distance(distance_to_wall,body_length):
    if not np.isfinite([distance_to_wall,body_length]).all() or body_length<=0:raise ValueError('Invalid body/front reference')
    return max(0.,float(distance_to_wall)-body_length/2)


def run_control_smoke(scene,units,existing_config,audit_config):
    """Two-second numerical A/B check on real JH timestamps and route geometry.

    Measurements and source future speed never enter the demo controller. This
    deliberately exercises only the dynamics/route/unit/reference interface.
    """
    if scene.geometry_policy is not None and scene.geometry_policy.observer_centre_bias!=0:
        raise ValueError('Footprint centre bias is geometry-only; dynamics needs a reference-point velocity/acceleration conversion with supported angular rates')
    oid=scene.group['observer'];track=scene.tracks[oid];cfg=audit_config['control_smoke']
    indices=[i for i,t in enumerate(track.times) if np.linalg.norm(track.velocity[i])>=.5 and track.times[-1]-t>=cfg['duration_s']]
    if not indices:raise ValueError('No supported reliable moving start for interface smoke')
    i=indices[0];start_step=int(track.frames[i]);start_time=float(track.times[i]);route=SpatialRoute(track.xy,**{k:existing_config['path'][k] for k in ('duplicate_distance_m','arc_resample_spacing_m')})
    vehicle=existing_config['vehicle'];path=existing_config['path'];ref=ReferenceGeometry(vehicle['wheelbase_m'],vehicle['rear_axle_to_center_fraction'])
    initial=initialize_ego(*track.xy[i],*track.velocity[i],track.yaw[i],track.length[i],track.width[i],route,vehicle)
    body=scene.bodies(start_step);source_body=next(b for b in body.values() if b.original_id==oid)
    background=scene.background(start_step,[oid])
    if any(a.body.original_id==oid for a in background.values()):raise ValueError('Original observer duplicated in background')
    restored=ref.center_position(ref.rear_position(source_body.center,source_body.yaw),source_body.yaw)
    if np.linalg.norm(restored-source_body.center)>1e-10:raise ValueError('Center/rear reference roundtrip moved the vehicle')
    selected=[int(s) for s,t in zip(track.frames,track.times) if start_time-1e-8<=t<=start_time+cfg['duration_s']+1e-8]
    if any(b!=a+1 for a,b in zip(selected,selected[1:])):raise ValueError('Control smoke does not bridge source gaps')
    rows=[];runs={}
    for name in ('A_track','B_slowdown'):
        demo=dict(name=name,target_speed_mps=cfg['target_speed'])
        if name=='B_slowdown':demo.update(slowdown_at_sim_time_s=cfg['slowdown_at_s'],slowdown_target_mps=cfg['slowdown_target_speed'],resume_at_sim_time_s=100.)
        controller=DemoSpeedPathController(route,vehicle,path,demo);state=initial;memory=ObservationMemory(4.);last_a=0.;last_delta=state.steering
        for j,step in enumerate(selected):
            if j:
                previous=selected[j-1];left=scene.times[previous];right=scene.times[step]
                n=math.ceil((right-left)/vehicle['maximum_internal_step_s']-1e-10);dt=(right-left)/n
                for k in range(n):
                    now=left+k*dt
                    packet=memory.packet(scene_uid=scene.uid,ego=state,source_time_s=now,sim_time_s=now-start_time,source_left_frame=previous,measurements=())
                    command=controller.command(packet,dt);state=propagate(state,command,dt,vehicle,route);last_a=command.acceleration;last_delta=command.steering
            r=dict(scene_uid=scene.uid,group_id=scene.group['group_id'],run=name,original_observer_id=oid,analysis_sample_index=step,
                original_time_s=scene.times[step],simulation_time_s=scene.times[step]-start_time,
                x_value=state.x,y_value=state.y,speed_value=state.v,acceleration_value=last_a,steering_rad=last_delta,
                body_yaw_model_rad=state.phi,slip_model_rad=state.slip_angle,path_progress_value=state.p_e,
                length_unit=units.length_unit,velocity_unit=units.length_unit+'/s',acceleration_unit=units.length_unit+'/s^2',
                unit_status=units.status,reference_point='model_geometry_center_not_measured_CG',orientation_is_proxy=True,
                controller_scope='route/speed interface only, no risk controller or traffic safety assessment')
            rows.append(r)
        runs[name]=rows[-1]
    return rows,dict(scene_uid=scene.uid,group_id=scene.group['group_id'],start_analysis_sample_index=start_step,start_time_s=start_time,
        start_selection_not_pre_occlusion_experiment=True,source_state_exact_at_initialization=True,original_observer_excluded_once=True,
        background_at_start=len(background),center_rear_roundtrip_error=float(np.linalg.norm(restored-source_body.center)),
        A_final_speed=runs['A_track']['speed_value'],B_final_speed=runs['B_slowdown']['speed_value'],
        final_speed_difference=runs['A_track']['speed_value']-runs['B_slowdown']['speed_value'],
        final_position_difference=float(math.hypot(runs['A_track']['x_value']-runs['B_slowdown']['x_value'],runs['A_track']['y_value']-runs['B_slowdown']['y_value'])),
        unit_schema=units.schema(),uses_future_source_speed=False,uses_offline_reference_path=True)
