"""SinD package -> existing replay/observation interfaces; no planner here.

The initial supported package is the accepted tj_8_7_1 R1 / 336 recording.
Native PB is reread with the existing SourceScene verifier. Vehicle body yaw
and measured dimensions remain distinct from motion heading; P IDs survive.
"""
from collections import defaultdict
from pathlib import Path
import csv
import math
import numpy as np
from datasets.sind_controlled_scene import SourceScene,TruthAgent
from datasets.visibility_2d import Body,VisibilityConfig
from datasets.occlusion_screening import Track
from datasets.sind_case_visibility import presence_status
from planning_control.controlled_ego_336 import SpatialRoute


class SinDPackageScene:
    sensor_namespace_prefix=''

    def __init__(self,case,resolved):
        if (case['case']['recording'],case['roles']['ego_id']) not in {('tj_8_7_1 R1','336'),('tj_8_8_1 R13','347')}:
            raise ValueError('sind_package_v1 supports verified R1/336 and R13/347 contracts; no ID/recording substitution')
        self.visibility_config=VisibilityConfig.from_dict(resolved['sensor'])
        from datasets.sind_native_commonroad import sha256
        for table in ('raw_files_sha256','package_files_sha256'):
            for name,expected in resolved['unit_evidence'][table].items():
                if sha256(Path(name))!=expected:raise ValueError('SinD raw/package source hash changed: '+name)
        source=SourceScene(case['data']['scene_package'],resolved['unit_evidence']['scene_uid'],self.visibility_config,
            recording=case['case']['recording'],ego_original_id=case['roles']['ego_id'])
        self.source=source;self.uid=source.uid;self.dt=source.dt;self.first_frame=source.first_frame
        if abs(self.dt-case['time']['source_dt_s'])>1e-10:raise ValueError('Configured SinD dt differs from native PB/time mapping')
        lo,hi=case['data']['window_s']
        if lo<min(source.times.values())-1e-7 or hi>max(source.times.values())+1e-7:raise ValueError('SinD window exceeds verified package')
        self.times={f:t for f,t in source.times.items() if lo-1e-7<=t<=hi+1e-7}
        self.frames={f:{} for f in self.times};self.ids={};self.samples=[];self.raw_rows=[];self.lifetimes={};self.tracks={}
        self.group=dict(group_id=case['case']['group_id'],observer=case['roles']['ego_id'],
            designated_occluder=case['roles']['occluder_id'],targets=[case['roles']['target_id']],start_time_s=lo,end_time_s=hi)
        self.config=dict(video_id=case['case']['recording'],sweep=resolved['unit_evidence']['sweep'],
            dimensions=dict(source='Measured SinD vehicle dimensions; pedestrian0.6m model',templates=resolved['templates']),orientation=resolved['orientation'])
        by_id=defaultdict(list);namespace={}
        for raw in source.raw_samples:
            f=int(float(raw['frame_id']));oid=raw['original_id'];ns=raw['source_namespace']
            if f not in self.times:continue
            if oid in namespace and namespace[oid]!=ns:raise ValueError('Cross-namespace original ID collision: '+oid)
            namespace[oid]=ns;self.ids.setdefault(oid,int(raw['commonroad_id']))
            if self.ids[oid]!=int(raw['commonroad_id']):raise ValueError('Segment-ID mapping requires explicit multi-segment support')
            model=source.original_ego_bodies[f] if oid==case['roles']['ego_id'] and ns=='vehicle' else source.frames[f][int(raw['commonroad_id'])].body
            row=dict(original_id=oid,source_namespace=ns,original_class=raw['agent_type'],agent_type=raw['agent_type'],
                x=float(raw['cr_x']),y=float(raw['cr_y']),vx=float(raw['cr_vx']),vy=float(raw['cr_vy']),
                ax=float(raw['cr_ax']),ay=float(raw['cr_ay']),yaw_proxy_rad=float(raw['cr_body_yaw_rad']) if ns=='vehicle' else model.yaw,
                length=float(raw['length']) if ns=='vehicle' else model.length,width=float(raw['width']) if ns=='vehicle' else model.width,analysis_sample_index=f,
                original_time_s=self.times[f],orientation_source='measured_vehicle_body_yaw_rad' if ns=='vehicle' else 'pedestrian_square_model',
                commonroad_id=int(raw['commonroad_id']),frame_id=f)
            if oid in self.frames[f]:raise ValueError('Duplicate SinD original ID/frame')
            self.frames[f][oid]=row;self.samples.append(row);self.raw_rows.append(raw);by_id[oid].append(row)
        for oid,rr in by_id.items():
            rr.sort(key=lambda r:r['analysis_sample_index']);classes=sorted({r['agent_type'] for r in rr})
            self.lifetimes[oid]=dict(first_time_s=rr[0]['original_time_s'],last_time_s=rr[-1]['original_time_s'],classes=classes)
            self.tracks[oid]=Track(namespace[oid],oid,np.array([r['analysis_sample_index'] for r in rr]),
                np.array([r['original_time_s'] for r in rr]),np.array([[r['x'],r['y']] for r in rr]),
                np.array([[r['vx'],r['vy']] for r in rr]),np.array([r['yaw_proxy_rad'] for r in rr]),
                np.array([r['length'] for r in rr]),np.array([r['width'] for r in rr]),classes,{},[])
        self.invalid_rows=[]
        for key in ('ego_id','occluder_id','target_id'):
            if case['roles'][key] not in self.tracks:raise ValueError('SinD configured role missing: '+case['roles'][key])
        self.map_scenario=source.scenario
        # The accepted PB and raw dynamic sidecar must describe identical
        # source geometry/kinematics before the ego is replaced.
        maximum=0.;checked=0
        for f,agents in source.frames.items():
            if f not in self.frames:continue
            for agent in agents.values():
                r=self.frames[f][agent.body.original_id];b=agent.body
                maximum=max(maximum,abs(r['x']-b.center[0]),abs(r['y']-b.center[1]),
                    abs(math.atan2(math.sin(r['yaw_proxy_rad']-b.yaw),math.cos(r['yaw_proxy_rad']-b.yaw))),
                    abs(r['length']-b.length),abs(r['width']-b.width),abs(r['vx']-agent.vx),abs(r['vy']-agent.vy));checked+=1
        if maximum>1e-8:raise ValueError('SinD sidecar/PB geometry discrepancy')
        self.adapter_checks=dict(passed=True,pb_reread=True,compared_background_observations=checked,
            maximum_background_state_error=maximum,source_participants=len(self.tracks),
            source_frames=len(self.times),raw_frame_ids_preserved=True,body_yaw_not_motion_heading=True)

    def original_frame_id(self,step):return int(step)

    def background(self,step,excluded=()):
        return {self.ids[oid]:TruthAgent(Body.rectangle(self.ids[oid],(r['x'],r['y']),r['yaw_proxy_rad'],r['length'],r['width'],
            self.visibility_config,original_id=oid,namespace=r['source_namespace'],agent_type=r['agent_type']),r['vx'],r['vy'],r['ax'],r['ay'])
            for oid,r in self.frames.get(step,{}).items() if oid not in excluded}

    def presence(self,oid,step):
        tr=self.tracks.get(oid)
        lifetime=None if tr is None else (int(tr.frames[0]),int(tr.frames[-1]))
        return presence_status(step,lifetime,oid in self.frames.get(step,{}))


def construct_scene(case,resolved):
    scene=SinDPackageScene(case,resolved);track=scene.tracks[case['roles']['ego_id']]
    route=SpatialRoute(track.xy,**case['geometry']['path'])
    return scene,route,dict(source_version='2.0',unit_provenance=resolved['unit_evidence'],adapter_checks=scene.adapter_checks)
