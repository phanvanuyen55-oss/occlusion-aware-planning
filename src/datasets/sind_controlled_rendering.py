"""Agg/Pillow plots and timestamped replay; no GUI or manual acceptance hooks."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg',force=True)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as PolygonPatch, Wedge
import numpy as np
from PIL import Image

from datasets.sind_native_commonroad import RigidTransform, parse_native_map, read_json, sha256
from datasets.sind_native_validation import draw_map

ROOT=Path(__file__).resolve().parents[1]


def figure(size=(12,9)):
    fig=Figure(figsize=size,dpi=100);FigureCanvasAgg(fig);return fig


def load_native(scene):
    accepted=read_json(ROOT/'outputs/sind_v2_case_169_160_170/actual_config.json')
    asset=next(v for v in accepted['selected_source_assets'].values() if v['archive_member'].endswith('/Maps/lanelet2/lanelet2_tj.osm'))
    path=Path(asset['selected_local_path'])
    if sha256(path)!=scene.config['coordinate_profile']['map_sha256']:raise ValueError('Native display map version mismatch.')
    return parse_native_map(path,scene.config['coordinate_profile'],RigidTransform())


def view_extent(scene,route,results,native):
    xy=[*native.nodes.values(),*route.points]
    first=min(r['states'][0]['source_frame_id'] for r in results);last=max(r['states'][-1]['source_frame_id'] for r in results)
    for f in range(first,last+1):
        for a in scene.background(f).values():
            bounds=a.body.polygon.bounds;xy.extend([(bounds[0],bounds[1]),(bounds[2],bounds[3])])
    points=np.asarray(xy);return points.min(axis=0)-4,points.max(axis=0)+4


def comparisons(scene,route,results,output,native,extent):
    fig=figure((13,9));ax=fig.add_subplot(111);draw_map(ax,scene.background_scenario,native,extent)
    ref=np.asarray(route.points);ax.plot(*ref.T,'--',color='#555',lw=2,label='Original 336 spatial route (reference only)')
    for result,color in zip(results,['#1768ad','#11805a']):
        rows=result['states'];ax.plot([r['x_m'] for r in rows],[r['y_m'] for r in rows],color=color,lw=1.6,label=result['name'])
        ax.scatter(rows[0]['x_m'],rows[0]['y_m'],color=color,marker='o',s=55,zorder=20)
        ax.scatter(rows[-1]['x_m'],rows[-1]['y_m'],color=color,marker='s',s=40,zorder=20)
    ax.scatter(*route.points[-1],marker='x',s=70,color='black',label='Finite route endpoint',zorder=21)
    ax.legend(fontsize=9);ax.set_title('tj_8_7_1 R1 | Controlled 336: shared initial state, different commands\nRecorded background does not react; dashed reference is not an active vehicle')
    fig.tight_layout();fig.savefig(output/'trajectory_comparison.png',dpi=140);fig.clear()
    fig=figure((13,9));axes=fig.subplots(3,1,sharex=True)
    start=results[0]['states'][0]['global_time_s']
    for result,color in zip(results,['#1768ad','#11805a']):
        rows=result['states'];times=[r['sim_time_s'] for r in rows]
        axes[0].plot(times,[r['speed_mps'] for r in rows],label=result['name'],color=color)
        axes[1].plot(times,[r['path_progress_m'] for r in rows],color=color)
        axes[2].plot(times,[r['route_lateral_error_m'] for r in rows],color=color)
    raw=[r for r in scene.original_ego_rows if float(r['global_time_s'])>=start-1e-8]
    axes[0].plot([float(r['global_time_s'])-start for r in raw],[math.hypot(float(r['vx']),float(r['vy'])) for r in raw],
                 '--',color='#777',label='Original 336 time-speed (offline comparison only)')
    for ax in axes:ax.axvspan(1,4,color='#e3ac37',alpha=.12);ax.grid(alpha=.2)
    axes[0].set_ylabel('Speed / m/s');axes[1].set_ylabel('Path progress / m');axes[2].set_ylabel('Route distance error / m');axes[2].set_xlabel('Simulation time from takeover / s')
    axes[0].legend(fontsize=9);fig.suptitle('Actual controlled rollout; shade = configured B slowdown interval')
    fig.tight_layout();fig.savefig(output/'speed_progress_comparison.png',dpi=140);fig.clear()
    fig=figure((13,10));axes=fig.subplots(4,1,sharex=True)
    for result,color in zip(results,['#1768ad','#11805a']):
        controls=result['controls'];times=[r['sim_time_s'] for r in controls]
        for ax,key in zip(axes,['acceleration_command_mps2','steering_command_rad','body_yaw_rate_rad_s','requested_target_speed_mps']):
            ax.plot(times,[r[key] for r in controls],label=result['name'],color=color,lw=1)
    for ax in axes:ax.axvspan(1,4,color='#e3ac37',alpha=.12);ax.grid(alpha=.2)
    for ax,label in zip(axes,['Acceleration / m/s2','Steering / rad','Body yaw rate / rad/s','Requested speed / m/s']):ax.set_ylabel(label)
    axes[0].legend(fontsize=9);axes[-1].set_xlabel('Simulation time / s');fig.suptitle('Internal-step commands and body response; not a safety policy')
    fig.tight_layout();fig.savefig(output/'control_comparison.png',dpi=140);fig.clear()
    fig=figure((13,7));axes=fig.subplots(2,1,sharex=True)
    for ax,result in zip(axes,results):
        rows=result['visibility'];times=[r['global_time_s'] for r in rows]
        values=[r['visible_sample_fraction'] if r['visible_sample_fraction'] is not None else np.nan for r in rows]
        ax.plot(times,values,color='#1768ad')
        for row in rows:
            if row['strict_sampled_full_occlusion']:ax.axvspan(row['global_time_s']-scene.dt/2,row['global_time_s']+scene.dt/2,color='#bd2f3d',alpha=.2,lw=0)
            elif row['range_clipped'] or row['fov_clipped']:ax.axvspan(row['global_time_s']-scene.dt/2,row['global_time_s']+scene.dt/2,color='#aa74b7',alpha=.2,lw=0)
        ax.axvline(scene.times[6789],ls='--',color='#555',lw=.8,label='Original 6789: reference only')
        ax.set(ylim=(-.05,1.05),title=result['name'],ylabel='Visible / eligible samples');ax.grid(alpha=.15);ax.legend(fontsize=8)
    axes[-1].set_xlabel('Original source time / s');fig.suptitle('355 visibility recomputed from controlled ego; red=full hidden, purple=clipped\nDiscrete boundary sample ratio, not visible area')
    fig.tight_layout();fig.savefig(output/'visibility_comparison.png',dpi=140);fig.clear()


def frame_figure(scene,route,result,index,native,extent):
    row=result['states'][index];frame=row['source_frame_id'];agents=scene.background(frame)
    fig=figure((12,9));ax=fig.add_subplot(111);draw_map(ax,scene.background_scenario,native,extent)
    ref=np.asarray(route.points);ax.plot(*ref.T,color='#555',ls='--',lw=1.2,zorder=4)
    ax.plot([r['x_m'] for r in result['states'][:index+1]],[r['y_m'] for r in result['states'][:index+1]],color='#1768ad',lw=1.6,zorder=6)
    pair=result['rays'].get(frame)
    yaw=math.degrees(row['body_yaw_rad']);config=scene.visibility_config;center=[row['x_m'],row['y_m']]
    ax.add_patch(Wedge(center,config.sensor_range_m,yaw-config.sensor_fov_deg/2,yaw+config.sensor_fov_deg/2,
        facecolor='#1768ad',edgecolor='#1768ad',ls='--',alpha=.075,zorder=2))
    overlapping={c['background_commonroad_id'] for c in result['collisions'] if c['source_frame_id']==frame}
    for oid,agent in agents.items():
        b=agent.body;key=(b.namespace,b.original_id)
        color={('vehicle','337'):'#e18a0c',('vehicle','355'):'#d52e35',('pedestrian','P42'):'#894db5',('vehicle','364'):'#805628'}.get(key,'#8c989f')
        ax.add_patch(PolygonPatch(np.asarray(b.polygon.exterior.coords),facecolor=color,edgecolor='black' if oid in overlapping else color,
            lw=2 if oid in overlapping else .6,alpha=.55 if key[1] in ('337','355','P42','364') else .27,zorder=9))
        ax.annotate(b.original_id+' '+b.agent_type,b.center,xytext=(2,5),textcoords='offset points',fontsize=7 if key[1] in ('337','355','P42','364') else 5.5,color=color,zorder=16)
        ax.arrow(*b.center,math.cos(b.yaw)*min(1.2,b.length*.35),math.sin(b.yaw)*min(1.2,b.length*.35),color=color,width=.02,zorder=10)
    from datasets.sind_native_validation import vehicle_corners
    ax.add_patch(PolygonPatch(vehicle_corners(np.asarray(center),row['length_m'],row['width_m'],row['body_yaw_rad']),
        facecolor='#1768ad',edgecolor='black',lw=1.2,alpha=.65,zorder=12))
    ax.scatter(*center,marker='*',s=65,color='#1768ad',zorder=18)
    ax.annotate('336 CONTROLLED EGO',center,xytext=(4,-14),textcoords='offset points',color='#07548f',fontsize=8,zorder=19)
    if pair:
        for sample in pair['samples']:
            color='#b9bec2' if not sample['eligible'] else '#c3313b' if sample['blocked'] else '#24926d'
            ax.plot([center[0],sample['point'][0]],[center[1],sample['point'][1]],color=color,lw=.65,alpha=.7,zorder=5)
            ax.scatter(*sample['point'],s=8,color=color,zorder=17)
    vis=result['visibility'][index]
    a=row['next_acceleration_command_mps2'];delta=row['next_steering_command_rad']
    controls='terminal sample' if a is None else f'next a={a:.3f} m/s2; delta={delta:.3f} rad'
    text=(f"{result['name']} | tj_8_7_1 R1 | raw frame {frame}\n"
          f"source {row['global_time_s']:.6f} s | sim {row['sim_time_s']:.6f} s | speed {row['speed_mps']:.3f} m/s | {controls}\n"
          f"355: {vis['occlusion_class']}; visible {vis['visible_samples']}/{vis['eligible_samples']} | clipped FOV={vis['fov_clipped']}, range={vis['range_clipped']}\n"
          f"sampled OBB overlap: {','.join(str(scene.mapping_by_id[i]['original_id']) for i in sorted(overlapping)) or 'none'} | background does not react")
    ax.set_title(text,fontsize=9)
    ax.legend(handles=[Line2D([0],[0],color='#1768ad',lw=3,label='Controlled ego'),
        Line2D([0],[0],color='#555',ls='--',lw=2,label='Original 336 route: reference only'),
        Line2D([0],[0],color='#e18a0c',lw=3,label='337 replay'),Line2D([0],[0],color='#d52e35',lw=3,label='355 replay')],
        loc='lower left',fontsize=7)
    fig.tight_layout()
    metadata=dict(run_id=result['run_id'],source_frame_id=frame,global_time_s=row['global_time_s'],sim_time_s=row['sim_time_s'],
        ego_x_m=row['x_m'],ego_y_m=row['y_m'],ego_speed_mps=row['speed_mps'],next_acceleration_command_mps2=a,
        visibility_class=vis['occlusion_class'],visible_samples=vis['visible_samples'],eligible_samples=vis['eligible_samples'],
        background_commonroad_ids=sorted(agents),background_original_ids=sorted(a.body.namespace+':'+a.body.original_id for a in agents.values()),
        ego_unique_commonroad_id=scene.ego_id,original_336_reference_only=True)
    return fig,metadata


def keyframe_indices(result,config):
    frames={r['source_frame_id']:i for i,r in enumerate(result['states'])}
    selected={0,len(frames)-1}
    for event in result['events']:
        for key in ['start_source_frame','end_source_frame','raw_first_visible_source_frame','first_fully_visible_source_frame','stable_visible_confirmation_source_frame']:
            if event[key] in frames:selected.add(frames[event[key]])
        if event['end_source_frame']+1 in frames:selected.add(frames[event['end_source_frame']+1])
    for collision in result['collisions'][:1]:selected.add(frames[collision['source_frame_id']])
    if result['summary']['scheduled_slowdown_first_sim_time_s'] is not None:
        requested=result['summary']['scheduled_slowdown_first_sim_time_s']
        selected.add(next(i for i,r in enumerate(result['states']) if r['sim_time_s']>=requested-1e-8))
    # This is only an offline visual comparison marker, never a sensor switch.
    reference=config['reference_information_only']['original_reappearance_frame']
    if reference in frames:selected.add(frames[reference])
    return selected


def render_results(scene,route,results,output,config,*,animations=True):
    from scripts.audit_sind_interactions import save_csv, save_json
    native=load_native(scene);extent=view_extent(scene,route,results,native)
    comparisons(scene,route,results,output,native,extent)
    reports=[]
    for result in results:
        print('Headless figures/replay: '+result['name'],flush=True)
        directory=output/'runs'/result['name'];selected=keyframe_indices(result,config)
        images=[];manifest=[]
        for i,row in enumerate(result['states']):
            if not animations and i not in selected:continue
            if animations and (i%25==0 or i+1==len(result['states'])):
                print(f"  {result['name']} animation frame {i+1}/{len(result['states'])}",flush=True)
            fig,meta=frame_figure(scene,route,result,i,native,extent)
            if i in selected:
                name=f"keyframe_{row['source_frame_id']}.png"
                fig.savefig(directory/name,dpi=100,metadata={'Description':json.dumps(meta,ensure_ascii=False)})
                meta['keyframe_file']=name
            if animations:
                fig.canvas.draw();rgba=np.asarray(fig.canvas.buffer_rgba())
                img=Image.fromarray(rgba).convert('RGB').convert('P',palette=Image.Palette.ADAPTIVE,colors=128)
                meta['quantized_rgb_sha256']=hashlib.sha256(img.convert('RGB').tobytes()).hexdigest()
                images.append(img)
            manifest.append(meta);fig.clear()
        info=dict(name=result['name'],headless_backend='FigureCanvasAgg + Pillow',keyframe_count=len(selected),
                  raw_source_frame_ids=[r['source_frame_id'] for r in result['states']],animation_generated=animations)
        if animations:
            times=np.array([r['global_time_s'] for r in result['states']]);edges=np.r_[times-times[0],times[-1]-times[0]+scene.dt]
            ticks=np.rint(edges*100).astype(int);durations=np.diff(ticks)*10
            path=directory/'replay.gif'
            images[0].save(path,save_all=True,append_images=images[1:],duration=durations.tolist(),loop=0,disposal=2,optimize=False,
                comment=f'{result["run_id"]}; original frame/time printed; last frame held for one source dt'.encode('utf-8'))
            read_durations=[]
            with Image.open(path) as reopened:
                if reopened.n_frames!=len(images):raise ValueError('GIF merged or lost source samples.')
                for j,m in enumerate(manifest):
                    reopened.seek(j);read_durations.append(reopened.info['duration'])
                    digest=hashlib.sha256(reopened.convert('RGB').tobytes()).hexdigest()
                    if digest!=m['quantized_rgb_sha256']:raise ValueError('GIF decoded frame differs from rendered CSV-backed image.')
                    m['gif_frame_index']=j;m['gif_duration_ms']=read_durations[-1]
            if read_durations!=durations.tolist():raise ValueError('GIF timing changed.')
            info.update(gif_frames=len(images),gif_durations_ms=read_durations,
                maximum_cumulative_timestamp_quantization_error_ms=float(np.max(np.abs(ticks/100-edges))*1000),
                last_source_frame_held_for_one_dt=True,pixel_exact_decode_check=True,gif_sha256=sha256(path))
            for image in images:image.close()
        save_csv(directory/'rendered_frame_manifest.csv',manifest)
        save_json(directory/'rendering_checks.json',info);reports.append(info)
    return dict(headless=True,no_gui_required=True,comparison_plots=4,runs=reports,
        gif_timing_note='GIF uses 10 ms ticks; cumulative rounding preserves actual source timing within 5 ms; final state held for one source dt')
