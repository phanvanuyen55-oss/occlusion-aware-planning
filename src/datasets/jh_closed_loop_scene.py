"""Truth-side exact JH replay and guarded internal-step collision evaluation."""
from __future__ import annotations
from functools import lru_cache
import math
import numpy as np
from shapely.geometry import box
from shapely.strtree import STRtree
from datasets.visibility_2d import (Body,analyse_pair,boundary_samples,coverage,
    observer_point,ray_intervals)
from datasets.sind_interaction_audit import state_at,state_polygon
from planning_control.controlled_ego_336 import Detection


def terminal_event(time_s,start,hits,at_goal,region_passed,duration,source_missing=False):
    """Collision precedes goal, target disappearance is not a terminal input."""
    if hits:reason='FIRST_EGO_BACKGROUND_OBB_OVERLAP';completed=False
    elif at_goal and region_passed:reason='ENDPOINT_AND_INTERSECTION_PASSED';completed=True
    elif time_s-start>=duration-1e-8:reason='TASK_TIME_LIMIT';completed=False
    elif source_missing:reason='NECESSARY_SOURCE_TIME_GAP';completed=False
    else:return None
    return dict(reason=reason,task_completed=completed,original_time_s=time_s,
        simulation_time_s=time_s-start,objects=[h['original_id'] for h in hits])


def any_visible_sample(observer,target,bodies,cfg):
    """Same fixed boundary predicate as analyse_pair, early exit after success."""
    origin=observer_point(observer,cfg);exclude={observer.commonroad_id,target.commonroad_id}
    for point in boundary_samples(target,cfg.boundary_sample_spacing_m):
        _,_,in_range,in_fov=coverage(origin,point,observer.yaw,cfg)
        if in_range and in_fov and not ray_intervals(origin,point,bodies,exclude,cfg):return True
    return False


def sensed_detections(observer,background,cfg,scene_uid,step,time_s,target_id,*,namespace_prefix='OnSiteVRU_JH_',diagnostics=None,free_space_output=None):
    bodies={k:a.body for k,a in background.items()}
    if observer.commonroad_id in bodies or any(b.original_id==observer.original_id for b in bodies.values()):
        raise ValueError('Original ego remains active or controlled ego duplicated')
    bodies[observer.commonroad_id]=observer
    keys=list(bodies);tree=STRtree([bodies[k].polygon for k in keys])
    origin=observer_point(observer,cfg);detections=[];target_pair=None
    for key,agent in sorted(background.items()):
        b=agent.body;bounds=b.polygon.bounds
        # Every centre/boundary ray lies in this envelope. STRtree only removes
        # geometries that cannot intersect any ray; attribution is unchanged.
        envelope=box(min(origin[0],bounds[0]),min(origin[1],bounds[1]),
                     max(origin[0],bounds[2]),max(origin[1],bounds[3]))
        candidates={keys[int(i)]:bodies[keys[int(i)]] for i in tree.query(envelope)}
        candidates.update({observer.commonroad_id:observer,b.commonroad_id:b})
        if b.original_id==target_id or diagnostics is not None:
            pair=analyse_pair(observer,b,candidates,cfg)
            if b.original_id==target_id:target_pair=pair
            if diagnostics is not None:diagnostics[b.original_id]=pair
            visible=pair['visible_samples']>0
        else:visible=any_visible_sample(observer,b,candidates,cfg)
        if not visible or not math.isfinite(agent.vx+agent.vy):continue
        detections.append(Detection(scene_uid,namespace_prefix+b.namespace,b.original_id,b.agent_type,
            float(time_s),int(step),float(b.center[0]),float(b.center[1]),agent.vx,agent.vy,b.yaw,b.length,b.width))
    if free_space_output is not None:
        from datasets.depth_free_space import sense_free_space
        free_space_output['observation']=sense_free_space(observer,background,cfg,scene_uid,step,time_s,detections)
    return tuple(detections),target_pair


class ReplayEnvironment:
    def __init__(self,scene,ego_id):
        self.scene=scene;self.ego_original_id=ego_id;self.ego_sim_id=max(scene.ids.values())+1
        self.cfg=scene.visibility_config

    def ego_body(self,state):
        return Body.rectangle(self.ego_sim_id,(state.x,state.y),state.phi,state.length,state.width,
            self.cfg,original_id=self.ego_original_id,namespace='controlled_ego',agent_type='car')

    def background(self,step):
        agents=self.scene.background(step,[self.ego_original_id])
        if any(a.body.original_id==self.ego_original_id for a in agents.values()):
            raise ValueError('Reference-only original ego is active')
        return agents

    @lru_cache(maxsize=96)
    def collision_background(self,time_s):
        result=[]
        for oid,track in self.scene.tracks.items():
            if oid==self.ego_original_id or time_s<track.times[0]-1e-7 or time_s>track.times[-1]+1e-7:continue
            state=state_at(track,time_s,self.scene.dt,self.scene.config['sweep'])
            if state is not None:result.append((oid,state_polygon(state),state['interpolated']))
        return result

    def evaluate(self,state,time_s,tolerance):
        body=self.ego_body(state);nearest=None;collisions=[]
        for oid,shape,interpolated in self.collision_background(float(time_s)):
            distance=float(body.polygon.distance(shape))
            if nearest is None or distance<nearest['distance_m']:
                nearest=dict(original_id=oid,distance_m=distance,background_interpolated=interpolated)
            if distance<=1e-10:
                common=body.polygon.intersection(shape);area=float(common.area)
                if area>tolerance:
                    point=common.centroid
                    collisions.append(dict(original_id=oid,overlap_area_m2=area,
                        intersection_centroid_x_m=point.x,intersection_centroid_y_m=point.y,
                        background_interpolated=interpolated))
        return nearest,sorted(collisions,key=lambda r:r['original_id'])


def visibility_row(scene,step,state,pair,target_id,method,phase,start_time,*,relation=None):
    relation=('276','257','266') if relation is None else tuple(relation)
    row=dict(scene_uid=scene.uid,relation_uid=scene.uid+'__'+'-'.join(relation),method=method,phase=phase,
        analysis_sample_index=step,original_frame_id=scene.original_frame_id(step) if hasattr(scene,'original_frame_id') else None,original_time_s=scene.times[step],
        simulation_time_s=scene.times[step]-start_time,ego_x_m=state.x,ego_y_m=state.y,
        ego_body_yaw_model_rad=state.phi,ego_speed_mps=state.v,
        observer_presence='observed',target_presence=scene.presence(target_id,step),
        occlusion_class='participant_absent_or_missing',eligible_samples=0,visible_samples=0,blocked_samples=0,
        total_contour_samples=0,complete_contour_in_coverage=False,visible_sample_fraction=None,
        occluder_commonroad_ids=[],occluder_original_ids=[],range_clipped=None,fov_clipped=None,
        source_frame_id=step,global_time_s=scene.times[step],cr_time_step=step-getattr(scene,'first_frame',0),
        target_source_first_frame=int(scene.tracks[target_id].frames[0]) if hasattr(scene,'original_frame_id') else round((scene.lifetimes[target_id]['first_time_s']-min(scene.times.values()))/scene.dt))
    if pair:
        row.update({k:v for k,v in pair.items() if k not in ('samples','center_hits','contributions')})
        row['range_clipped']=pair['in_range_samples']<pair['total_contour_samples']
        row['fov_clipped']=pair['in_fov_samples']<pair['total_contour_samples']
    return row
