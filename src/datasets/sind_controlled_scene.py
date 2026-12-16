"""Truth-side SinD scene replacement and visibility gate.

Complete scene objects remain on this side of the boundary. The only sensor
objects crossing into planning_control are frozen Detection values.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from datasets.sind_case_visibility import presence_status, read_case_pb
from datasets.sind_manual_replay import csv_rows
from datasets.sind_native_commonroad import read_json, sha256
from datasets.visibility_2d import Body, analyse_pair, bodies_at_time
from planning_control.controlled_ego_336 import Detection


@dataclass(frozen=True)
class TruthAgent:
    body: Body
    vx: float
    vy: float
    ax: float = 0.
    ay: float = 0.


class SourceScene:
    def __init__(self,directory,scene_uid,visibility_config,*,recording='tj_8_7_1 R1',ego_original_id='336'):
        self.directory=Path(directory).resolve();self.uid=scene_uid;self.visibility_config=visibility_config
        self.config=read_json(self.directory/'reconstruction_config.json')
        if self.config['scene_uid']!=scene_uid or self.config['source_scene_name']!=recording:raise ValueError('Exact source scene identity mismatch.')
        self.ego_original_id=str(ego_original_id)
        for name,key in [('native_sind_map.pb','native_map_sha256'),('native_sind_dynamic.pb','native_dynamic_sha256')]:
            if sha256(self.directory/name)!=self.config[key]:raise ValueError('Accepted source PB hash changed: '+name)
        self.mappings=csv_rows(self.directory/'participant_id_mapping.csv')
        self.mapping_by_id={int(m['commonroad_id']):m for m in self.mappings}
        self.scenario=read_case_pb(self.directory/'native_sind_map.pb',self.directory/'native_sind_dynamic.pb',self.mappings,self.config['dt_s'])
        self.first_frame,self.last_frame=self.config['source_frame_range'];self.dt=self.scenario.dt
        self.time_rows=csv_rows(self.directory/'time_mapping.csv')
        self.times={int(r['source_frame_id']):float(r['global_time_s']) for r in self.time_rows}
        if set(self.times)!=set(range(self.first_frame,self.last_frame+1)):raise ValueError('Missing source time mapping.')
        if any(abs(self.times[f+1]-self.times[f]-self.dt)>1e-6 for f in range(self.first_frame,self.last_frame)):
            raise ValueError('Source grid is not supported by the already accepted no-resampling PB.')
        self.raw_samples=csv_rows(self.directory/'dynamic_samples.csv')
        self.raw_by_key={(r['source_namespace'],r['original_id'],int(float(r['frame_id']))):r for r in self.raw_samples}
        if len(self.raw_by_key)!=len(self.raw_samples):raise ValueError('Duplicate source observations.')
        self.ego_source_ids={oid for oid,m in self.mapping_by_id.items() if m['source_namespace']=='vehicle' and m['original_id']==self.ego_original_id}
        if not self.ego_source_ids:raise ValueError('Original '+self.ego_original_id+' is missing; no identity guess is permitted.')
        own=[m for oid,m in self.mapping_by_id.items() if oid in self.ego_source_ids]
        if len(own)!=1:raise ValueError('Original 336 has gaps/segments; this takeover requires one verified continuous source path.')
        self.original_ego_mapping=own[0]
        self.ego_first=int(own[0]['source_first_frame']);self.ego_last=int(own[0]['source_last_frame'])
        self.original_ego_rows=[self.raw_by_key['vehicle',self.ego_original_id,f] for f in range(self.ego_first,self.ego_last+1)]
        self.background_scenario=deepcopy(self.scenario)
        # IO 2026.1 native map/dynamic readers omit scenario tags, while the
        # writer requires a non-None set. Restore the source converter's URBAN
        # serialization tag only on this derivative, without changing geometry.
        if self.background_scenario.tags is None:
            from commonroad.scenario.scenario import Tag
            self.background_scenario.tags={Tag.URBAN}
        for oid in self.ego_source_ids:self.background_scenario.remove_obstacle(self.background_scenario.obstacle_by_id(oid))
        self.background_mappings=[m for m in self.mappings if int(m['commonroad_id']) not in self.ego_source_ids]
        self.ego_id=int(self.background_scenario.generate_object_id())
        if self.ego_id in self.mapping_by_id:raise ValueError('Derived ego ID collides with source participants.')
        self.frames={};self.original_ego_bodies={};self.original_velocities={};self.sample_count=0
        for f in range(self.first_frame,self.last_frame+1):
            bodies=bodies_at_time(self.scenario,self.mapping_by_id,f-self.first_frame,visibility_config)
            agents={}
            for oid,body in bodies.items():
                row=self.raw_by_key[body.namespace,body.original_id,f]
                velocity=(float(row['vx']),float(row['vy']))
                if oid in self.ego_source_ids:
                    self.original_ego_bodies[f]=body;self.original_velocities[f]=velocity;continue
                agents[oid]=TruthAgent(body,*velocity,float(row['ax']),float(row['ay']))
                self.sample_count+=1
            self.frames[f]=agents
        expected=sum(r['original_id']!=self.ego_original_id or r['source_namespace']!='vehicle' for r in self.raw_samples)
        if self.sample_count!=expected:raise ValueError('Background sample count changed during replacement.')

    def ego_body(self,state):
        return Body.rectangle(self.ego_id,[state.x,state.y],state.phi,state.length,state.width,self.visibility_config,
                              original_id=self.ego_original_id,namespace='controlled_ego',agent_type='car')

    def background(self,frame):
        # No fallback, nearest sample or interpolation for missing frames.
        return self.frames.get(frame,{})

    def lifetime(self,namespace,raw):
        entries=[m for m in self.mappings if m['source_namespace']==namespace and m['original_id']==raw]
        return (min(int(m['source_first_frame']) for m in entries),max(int(m['source_last_frame']) for m in entries)) if entries else None


def sense(observer,agents,config,scene_uid,frame,time_s,*,retain_pairs=False):
    """An ideal, explicitly declared visibility-gated detector, not a camera."""
    if any(a.body.original_id=='336' and a.body.namespace=='vehicle' for a in agents.values()):
        raise ValueError('Original 336 is still an active background obstacle.')
    bodies={oid:a.body for oid,a in agents.items()}
    if observer.commonroad_id in bodies:raise ValueError('Duplicate ego in active geometry.')
    bodies[observer.commonroad_id]=observer
    detections=[];pairs={};diagnostics=[]
    for oid,agent in sorted(agents.items()):
        b=agent.body;pair=analyse_pair(observer,b,bodies,config)
        allowed=pair['visible_samples']>0
        diagnostics.append(dict(source_namespace=b.namespace,original_id=b.original_id,agent_type=b.agent_type,
            commonroad_id=oid,detected=allowed,eligible_samples=pair['eligible_samples'],visible_samples=pair['visible_samples'],
            occlusion_class=pair['occlusion_class'],complete_contour_in_coverage=pair['complete_contour_in_coverage']))
        if allowed:
            detections.append(Detection(scene_uid,b.namespace,b.original_id,b.agent_type,float(time_s),int(frame),
                float(b.center[0]),float(b.center[1]),agent.vx,agent.vy,b.yaw,b.length,b.width))
        if retain_pairs or (b.namespace,b.original_id)==('vehicle','355'):pairs[b.namespace,b.original_id]=pair
    return tuple(detections),pairs,diagnostics


def visibility_row(scene,observer,frame,pair,*,sim_time=None):
    body=next((a.body for a in scene.background(frame).values() if (a.body.namespace,a.body.original_id)==('vehicle','355')),None)
    presence=presence_status(frame,scene.lifetime('vehicle','355'),body is not None)
    row=dict(scene_uid=scene.uid,source_scene_name='tj_8_7_1 R1',observer_original_id='336',target_original_id='355',
        source_frame_id=int(frame),cr_time_step=int(frame-scene.first_frame),global_time_s=scene.times[frame],sim_time_s=sim_time,
        observer_presence='observed',target_presence=presence,target_source_first_frame=scene.lifetime('vehicle','355')[0],
        observer_x_m=float(observer.center[0]),observer_y_m=float(observer.center[1]),observer_yaw_rad=observer.yaw,
        observer_commonroad_id=observer.commonroad_id,target_commonroad_id=body.commonroad_id if body else None,
        occlusion_class=pair['occlusion_class'] if pair else 'participants_absent_or_missing')
    for name in ['total_contour_samples','in_range_samples','in_fov_samples','eligible_samples','visible_samples','blocked_samples',
                 'visible_sample_fraction','complete_contour_in_coverage','center_in_range','center_in_fov','center_los_blocked',
                 'occluder_commonroad_ids','occluder_original_ids']:
        row[name]=pair[name] if pair else ([] if name.startswith('occluder_') else None)
    row.update(range_clipped=bool(pair and pair['in_range_samples']<pair['total_contour_samples']),
        fov_clipped=bool(pair and pair['in_fov_samples']<pair['total_contour_samples']),
        all_target_samples_visible=bool(pair and pair['complete_contour_in_coverage'] and pair['visible_samples']==pair['total_contour_samples']),
        partial_visible_full_coverage=bool(pair and pair['complete_contour_in_coverage'] and 0<pair['visible_samples']<pair['total_contour_samples']),
        strict_sampled_full_occlusion=bool(pair and pair['occlusion_class']=='full_occlusion'),
        measurement_allowed=bool(pair and pair['visible_samples']>0))
    return row


def source_background_check(scene,derived):
    errors=dict(position_m=0.,velocity_mps=0.,yaw_rad=0.,dimension_m=0.)
    expected_ids={int(m['commonroad_id']) for m in scene.background_mappings}
    if {o.obstacle_id for o in derived.dynamic_obstacles}!=expected_ids:raise ValueError('Derived background IDs changed.')
    count=0
    for f,agents in scene.frames.items():
        step=f-scene.first_frame
        present={o.obstacle_id for o in derived.dynamic_obstacles if o.state_at_time(step) is not None}
        if present!=set(agents):raise ValueError('Background presence/lifetime mismatch at '+str(f))
        for oid,agent in agents.items():
            obstacle=derived.obstacle_by_id(oid);state=obstacle.state_at_time(step);occ=obstacle.occupancy_at_time(step)
            if occ is None:raise ValueError('Background state without occupancy.')
            b=agent.body
            velocity=state.velocity*np.array([math.cos(state.orientation+state.slip_angle),math.sin(state.orientation+state.slip_angle)])
            errors['position_m']=max(errors['position_m'],float(np.linalg.norm(np.array(occ.center.coords[0])-b.center)))
            errors['velocity_mps']=max(errors['velocity_mps'],float(np.linalg.norm(velocity-[agent.vx,agent.vy])))
            errors['yaw_rad']=max(errors['yaw_rad'],abs(math.atan2(math.sin(occ.orientation-b.yaw),math.cos(occ.orientation-b.yaw))))
            errors['dimension_m']=max(errors['dimension_m'],abs(occ.length-b.length),abs(occ.width-b.width))
            if obstacle.obstacle_type.value!=scene.scenario.obstacle_by_id(oid).obstacle_type.value:raise ValueError('Background class changed.')
            count+=1
    if max(errors.values())>1e-8:raise ValueError('Background state changed: '+str(errors))
    return dict(passed=True,compared_observations=count,compared_frames=len(scene.frames),background_participants=len(expected_ids),
                errors=errors,all_lifetimes_and_active_sets_equal=True,original_336_absent=True)
