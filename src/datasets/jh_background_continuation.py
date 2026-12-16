"""Environment-only last-real-state constant-velocity synthetic continuation.

Original raw records/tracks remain intact. A uniform simulation clock and
truth-side synthetic frame rows extend backgrounds, never the controlled ego.
No controller, planner, risk inference, road following or position clipping.
"""
from __future__ import annotations
from copy import copy
from functools import lru_cache
import math

from datasets.jh_background_ablation import FixedIdAblationEnvironment
from datasets.visibility_2d import Body

SCHEMA=dict(enabled=bool,model=str,actor_ids=[str],simulation_clock=str,nonzero_heading=str,zero_speed=str)
LABEL='真实轨迹＋末状态恒速直线续接的合成实验'
SPEED_OVERRIDE_MODEL='LAST_REAL_STATE_FIXED_DIRECTION_SPEED_OVERRIDE'
SPEED_OVERRIDE_LABEL='258、232续接速率10 m/s的合成场景变体'
DEPARTURE_MODEL='LAST_REAL_STATE_CV_WITH_FIXED_CAR_DEPARTURES'
DEPARTURE_LABEL='真实轨迹驱动、背景离场假设的简化场景'
SOURCE_DEPARTURE_MODEL='LAST_REAL_STATE_FIXED_SOURCE_DEPARTURES'
SOURCE_DEPARTURE_LABEL='真实轨迹驱动、背景离场假设的简化任务场景'


def continuation_schema(value):
    schema=dict(SCHEMA)
    if 'speed_overrides' in value:schema['speed_overrides']=[dict(original_id=str,speed_mps=float)]
    if 'departures' in value:schema['departures']=[dict(original_id=str,after_time_s=float)]
    return schema


def resolve_continuation(value,case):
    if value is None or not value['enabled']:return None
    if case['case']['adapter']!='jh_package_v1':raise ValueError('Continuation requires the JH source adapter')
    if value['model'] not in ('LAST_REAL_STATE_CONSTANT_VELOCITY',SPEED_OVERRIDE_MODEL,DEPARTURE_MODEL,SOURCE_DEPARTURE_MODEL) or (
        value['simulation_clock'],value['nonzero_heading'],value['zero_speed'])!=(
        'INDEPENDENT_UNIFORM_SOURCE_DT','VELOCITY_COURSE','HOLD_POSITION_AND_LAST_HEADING'):
        raise ValueError('Unsupported background continuation model')
    ids=value['actor_ids']
    if not ids or len(ids)!=len(set(ids)) or case['roles']['ego_id'] in ids:raise ValueError('Continue unique background IDs only; never ego')
    if case['background']['excluded_ids']:raise ValueError('This continuation experiment retains every configured background')
    overrides=value.get('speed_overrides',[])
    if value['model']==SPEED_OVERRIDE_MODEL:
        if len(overrides)!=2 or {r['original_id'] for r in overrides}!={'258','232'} or any(r['speed_mps']!=10. for r in overrides):
            raise ValueError('This variant overrides only backgrounds258/232 to10m/s')
        if set(ids)!={'258','287','232'}:raise ValueError('Speed variant requires the same three backgrounds')
    elif overrides:raise ValueError('Speed overrides require the explicit synthetic override model')
    departures=value.get('departures',[])
    if value['model']==DEPARTURE_MODEL:
        if len(departures)!=2 or {r['original_id']:r['after_time_s'] for r in departures}!={'232':173.32,'258':179.6}:
            raise ValueError('Fixed source departures require232 after173.32 and258 after179.60')
        if set(ids)!={'258','287','232'}:raise ValueError('Departure variant requires the same three source backgrounds')
    elif value['model']==SOURCE_DEPARTURE_MODEL:
        if (len(departures)!=len(ids) or {r['original_id'] for r in departures}!=set(ids)
                or any(not math.isfinite(r['after_time_s']) for r in departures)):
            raise ValueError('Fixed source departures must cover every retained background exactly once')
    elif departures:raise ValueError('Departures require the explicit environment-only departure model')
    t=case['time']
    if abs(t['deadline_s']-t['takeover_s']-t['maximum_duration_s'])>1e-7:raise ValueError('Deadline and task duration disagree')
    for stamp in (t['takeover_s'],t['deadline_s']):
        phase=(stamp-case['data']['window_s'][0])/t['source_dt_s']
        if abs(phase-round(phase))>1e-6:raise ValueError('Simulation clock must align with the original source grid')
    return dict(value)


def has_departed(scene,oid,time_s):
    """Source-clock rule only; normalize arithmetic noise at grid boundaries."""
    deadline=getattr(scene,'departure_times',{}).get(oid)
    return deadline is not None and round(float(time_s),8)>deadline


def continuation_velocity(last,config):
    """Freeze a truth-side tail velocity; never overwrite the real endpoint."""
    vx,vy=last['vx'],last['vy']
    for override in config.get('speed_overrides',[]):
        if override['original_id']!=last['original_id']:continue
        speed=math.hypot(vx,vy)
        if not math.isfinite(speed) or speed==0.:raise ValueError('Speed override needs a finite nonzero last-real velocity direction')
        return (override['speed_mps']*vx/speed,override['speed_mps']*vy/speed)
    return (vx,vy)


def continued_row(last,time_s,step,scene_uid,*,velocity=None):
    """Pure formula; apply only strictly after the endpoint, without clipping."""
    t0=last['original_time_s'];vx,vy=(last['vx'],last['vy']) if velocity is None else velocity
    if time_s<=t0:raise ValueError('Synthetic continuation cannot replace a real record')
    if not all(math.isfinite(x) for x in (vx,vy,last['x'],last['y'])):raise ValueError('Last real state has no finite velocity/position')
    yaw=math.atan2(vy,vx) if vx!=0. or vy!=0. else last['yaw_proxy_rad']
    return dict(scene_uid=scene_uid,original_id=last['original_id'],source_namespace=last['source_namespace'],
        canonical_class=last['canonical_class'],commonroad_id=last['commonroad_id'],
        original_time_s=float(time_s),analysis_sample_index=step,cr_time_step=step,
        x=last['x']+vx*(time_s-t0),y=last['y']+vy*(time_s-t0),vx=vx,vy=vy,ax=0.,ay=0.,
        yaw_proxy_rad=yaw,length=last['length'],width=last['width'],
        orientation_source='SYNTHETIC_VELOCITY_COURSE' if vx!=0. or vy!=0. else 'SYNTHETIC_ZERO_SPEED_LAST_HEADING',
        truth_source=('SYNTHETIC_FIXED_DIRECTION_SPEED_OVERRIDE' if (vx,vy)!=(last['vx'],last['vy']) else
                      'SYNTHETIC_LAST_REAL_STATE_CONSTANT_VELOCITY'),last_real_time_s=t0)


def extend_scene(real_scene,ego_id,config,deadline):
    """Keep raw source and spatial-guide tracks; extend the environment clock."""
    ids=set(config['actor_ids'])
    if ids!=set(real_scene.tracks)-{ego_id}:raise ValueError('Continuation IDs must equal all retained backgrounds')
    last={oid:dict(max((r for r in real_scene.samples if r['original_id']==oid),key=lambda r:r['original_time_s'])) for oid in ids}
    for oid,r in last.items():r['commonroad_id']=r.get('commonroad_id',real_scene.ids[oid])
    if any(not all(math.isfinite(r[k]) for k in ('x','y','vx','vy','yaw_proxy_rad','length','width')) for r in last.values()):
        raise ValueError('Invalid last real state; no invented replacement velocity')
    velocities={oid:continuation_velocity(r,config) for oid,r in last.items()}
    departures={r['original_id']:r['after_time_s'] for r in config.get('departures',[])}
    for oid,stamp in departures.items():
        if stamp!=last[oid]['original_time_s']:raise ValueError('Departure must be strictly after the original last real sample; never cut real records')
    override_model=config['model']==SPEED_OVERRIDE_MODEL
    departure_model=config['model'] in (DEPARTURE_MODEL,SOURCE_DEPARTURE_MODEL)
    scene=copy(real_scene);scene.real_source_scene=real_scene;scene.continuation_config=dict(config)
    scene.departure_times=departures
    tag='FIXED_BACKGROUND_DEPARTURE' if departure_model else 'CARS258_232_SPEED10_CV' if override_model else 'LAST_STATE_CV'
    scene.uid=real_scene.uid+f'__SYNTHETIC_{tag}_TO_{deadline:.2f}'
    origin=real_scene.group['start_time_s'];dt=real_scene.dt;n=round((deadline-origin)/dt)
    if abs(origin+n*dt-deadline)>1e-7:raise ValueError('Unaligned continuation deadline')
    scene.times={step:round(origin+step*dt,8) for step in range(n+1)}
    if any(abs(scene.times[s]-t)>1e-7 for s,t in real_scene.times.items()):raise ValueError('Original timestamps changed')
    scene.frames={step:dict(real_scene.frames.get(step,{})) for step in scene.times}
    for step,time_s in scene.times.items():
        for oid,r in last.items():
            if has_departed(scene,oid,time_s):
                scene.frames[step].pop(oid,None)
                continue
            if time_s>r['original_time_s']+1e-7:
                scene.frames[step][oid]=continued_row(r,time_s,step,scene.uid,velocity=velocities[oid])
    scene.continuation_last_states=last
    scene.continuation_velocities=velocities
    endpoints=[]
    for oid,r in sorted(last.items()):
        vx,vy=velocities[oid]
        yaw=math.atan2(vy,vx) if vx!=0. or vy!=0. else r['yaw_proxy_rad']
        endpoints.append(dict(original_id=oid,last_real_time_s=r['original_time_s'],x=r['x'],y=r['y'],vx=r['vx'],vy=r['vy'],
            speed_mps=math.hypot(r['vx'],r['vy']),length_m=r['length'],width_m=r['width'],
            last_real_yaw_proxy_rad=r['yaw_proxy_rad'],continuation_yaw_rad=yaw,
            boundary_yaw_difference_rad=math.atan2(math.sin(yaw-r['yaw_proxy_rad']),math.cos(yaw-r['yaw_proxy_rad'])),
            first_synthetic_source_time_s=round(r['original_time_s']+dt,8),zero_speed=(vx==0. and vy==0.),
            continuation_vx_mps=vx,continuation_vy_mps=vy,continuation_speed_mps=math.hypot(vx,vy),
            boundary_velocity_jump_mps=[vx-r['vx'],vy-r['vy']],boundary_speed_jump_mps=math.hypot(vx,vy)-math.hypot(r['vx'],r['vy'])))
        endpoints[-1]['post_record_rule']='ABSENT_STRICTLY_AFTER_LAST_REAL_SAMPLE' if oid in departures else 'FROZEN_CONSTANT_VELOCITY'
        if oid in departures:
            endpoints[-1].update(departure_after_time_s=departures[oid],first_absent_control_time_s=round(departures[oid]+.01,8),
                first_absent_sensor_time_s=round(departures[oid]+dt,8))
            for key in ('continuation_vx_mps','continuation_vy_mps','continuation_speed_mps','continuation_yaw_rad',
                        'boundary_yaw_difference_rad','boundary_velocity_jump_mps','boundary_speed_jump_mps','first_synthetic_source_time_s'):
                endpoints[-1][key]=None
    scene.continuation_manifest=dict(experiment_label=SOURCE_DEPARTURE_LABEL if config['model']==SOURCE_DEPARTURE_MODEL else DEPARTURE_LABEL if departure_model else SPEED_OVERRIDE_LABEL if override_model else LABEL,raw_scene_uid=real_scene.uid,scene_uid=scene.uid,
        model=config['model'],original_source_clock_range_s=[min(real_scene.times.values()),max(real_scene.times.values())],
        simulation_clock_range_s=[origin,deadline],simulation_clock_dt_s=dt,independent_clock=True,
        background_original_ids=sorted(ids),ego_never_continued=ego_id,raw_records_unchanged=True,
        endpoints=endpoints,position_rule='p_last+v_continuation*(t-t_last)' if override_model else 'p_last+v_last*(t-t_last)',
        speed_overrides=config.get('speed_overrides',[]),real_endpoint_velocity_preserved=True,
        velocity_jump_is_synthetic_and_intentional=override_model,position_clipping=False,road_following=False,
        orientation_rule='Keep every real orientation; after endpoint use course of any nonzero velocity, otherwise hold last real heading',
        low_speed_orientation_note='A source yaw proxy may differ from the very small nonzero velocity course; no yaw smoothing or rewrite of real records')
    if departure_model:
        scene.continuation_manifest.update(departures=config['departures'],departure_rule='PRESENT_AT_LAST_REAL_TIME_ABSENT_STRICTLY_AFTER',
            departure_time_comparison='round source time to8 decimal places only to remove floating-point grid arithmetic noise',
            continued_original_ids=sorted(ids-set(departures)),position_rule='287:p_last+v_last*(t-t_last);232/258:ABSENT_AFTER_OWN_ENDPOINT',
            online_departure_schedule_provided=False,truth_based_memory_or_risk_clearing=False)
        if config['model']==SOURCE_DEPARTURE_MODEL:
            scene.continuation_manifest['position_rule']='ALL_CONFIGURED_BACKGROUNDS:ABSENT_STRICTLY_AFTER_OWN_LAST_REAL_SAMPLE'
    return scene


class ConstantVelocityEnvironment(FixedIdAblationEnvironment):
    """Same sensing interface and all-background OBB checker, with analytic tails."""
    @lru_cache(maxsize=96)
    def collision_background(self,time_s):
        result=[item for item in super().collision_background(float(time_s)) if not has_departed(self.scene,item[0],time_s)]
        for oid,last in self.scene.continuation_last_states.items():
            if oid in self.scene.departure_times:continue
            if time_s<=last['original_time_s']+1e-7:continue
            row=continued_row(last,float(time_s),-1,self.scene.uid,velocity=self.scene.continuation_velocities[oid])
            body=Body.rectangle(self.scene.ids[oid],(row['x'],row['y']),row['yaw_proxy_rad'],row['length'],row['width'],
                self.scene.visibility_config,original_id=oid,namespace=row['source_namespace'],agent_type=row['canonical_class'])
            result.append((oid,body.polygon,False))
        return sorted(result,key=lambda r:r[0])


def make_environment(scene,ego_id,excluded_ids):
    cls=ConstantVelocityEnvironment if hasattr(scene,'continuation_last_states') else FixedIdAblationEnvironment
    return cls(scene,ego_id,excluded_ids)
