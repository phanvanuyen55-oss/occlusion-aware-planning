"""Render the selected observer/VRU relationship from re-read scene occupancies."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as PolygonPatch
import numpy as np
from PIL import Image

from datasets.sind_native_validation import draw_map
from datasets.visibility_2d import analyse_pair, observer_point


def render_visibility(output: Path, scenario, frames: dict, times: list[float], source_first: int,
                      rows: list[dict], events: list[dict], config):
    if events:
        chosen = sorted(events,key=lambda e:(-e['sampled_duration_s'],-e['mean_blocked_sample_fraction'],
                                            e['observer_commonroad_id'],e['target_commonroad_id']))[0]
        pair=(chosen['observer_commonroad_id'],chosen['target_commonroad_id'])
        selected=[r for r in rows if (r['observer_commonroad_id'],r['target_commonroad_id'])==pair]
        worst=min((r for r in selected if r['raw_occluded']),key=lambda r:(r['visible_sample_fraction'],r['cr_time_step']))
        proposed=[chosen['start_time_step'],(chosen['start_time_step']+chosen['end_time_step'])//2,
                  worst['cr_time_step'],chosen['end_time_step']]
        if chosen['first_post_event_visible_source_frame'] is not None:
            proposed.append(chosen['first_post_event_visible_source_frame']-source_first)
    else:
        chosen=None
        counts={}
        for r in rows:
            key=r['observer_commonroad_id'],r['target_commonroad_id']
            counts[key]=counts.get(key,0)+int(r['eligible_samples']>0)
        pair=sorted(counts,key=lambda key:(-counts[key],*key))[0] if counts else None
        proposed=[]
    steps=list(dict.fromkeys(proposed))
    for step in np.linspace(0,len(times)-1,5).round().astype(int).tolist():
        if len(steps)>=5:
            break
        if step not in steps:
            steps.append(step)
    steps=sorted(steps[:5])
    lane_points=np.vstack([v for lane in scenario.lanelet_network.lanelets for v in (lane.left_vertices,lane.right_vertices)])
    ext=[lane_points.min(axis=0),lane_points.max(axis=0)]
    angles=np.linspace(-np.deg2rad(config.sensor_fov_deg)/2,np.deg2rad(config.sensor_fov_deg)/2,100)
    for bodies in frames.values():
        if pair and pair[0] in bodies:
            observer=bodies[pair[0]]
            origin=observer_point(observer,config)
            arc=origin+config.sensor_range_m*np.column_stack((np.cos(angles+observer.yaw),np.sin(angles+observer.yaw)))
            ext.extend([arc.min(axis=0),arc.max(axis=0)])
    extent=(np.min(ext,axis=0)-3,np.max(ext,axis=0)+3)
    # Reuse existing native-map drawing with stop lines from the re-read PB.
    proxy=SimpleNamespace(ways={str(i):dict(tags={'type':'stop_line'},xy=np.array([s.start,s.end]))
                                for i,s in enumerate(scenario.lanelet_network.stop_lines)})
    legend=[Line2D([0],[0],color='#2675B8',lw=5,label='Observer'),Line2D([0],[0],color='#C81F62',lw=5,label='VRU target'),
            Line2D([0],[0],color='#DB8425',lw=5,label='Blocking participant'),
            Line2D([0],[0],color='#19995A',lw=1.5,label='Clear eligible sample ray'),
            Line2D([0],[0],color='#CC3838',lw=1.5,label='Blocked sample ray')]

    def plot(ax,step,labels=True):
        bodies=frames[step]
        draw_map(ax,scenario,proxy,extent)
        result=None
        if pair and pair[0] in bodies and pair[1] in bodies:
            result=analyse_pair(bodies[pair[0]],bodies[pair[1]],bodies,config)
        blockers=set(result['occluder_commonroad_ids']) if result else set()
        for oid,body in bodies.items():
            color=('#2675B8' if pair and oid==pair[0] else '#C81F62' if pair and oid==pair[1]
                   else '#DB8425' if oid in blockers else '#89959F')
            ax.add_patch(PolygonPatch(np.asarray(body.polygon.exterior.coords),facecolor=color,edgecolor='#263442',alpha=.8,lw=.7,zorder=8))
            if labels:
                ax.text(body.center[0]+.3,body.center[1]+.3,f'{body.original_id} [{oid}]',fontsize=5.5,zorder=18)
        if pair and pair[0] in bodies:
            observer=bodies[pair[0]]
            origin=observer_point(observer,config)
            arc=origin+config.sensor_range_m*np.column_stack((np.cos(angles+observer.yaw),np.sin(angles+observer.yaw)))
            ax.add_patch(PolygonPatch(np.vstack((origin,arc,origin)),facecolor='#5DA4CF',edgecolor='#3E7A9D',alpha=.09,lw=.8,zorder=3))
            for endpoint in (arc[0],arc[-1]):
                ax.plot([origin[0],endpoint[0]],[origin[1],endpoint[1]],color='#3E7A9D',lw=.8,ls='--',zorder=4)
            ax.scatter(*origin,marker='*',s=90,c='black',zorder=20)
            if result:
                for sample in result['samples']:
                    endpoint=np.array(sample['point'])
                    color='#CC3838' if sample['blocked'] else '#19995A' if sample['eligible'] else '#7D8790'
                    ax.scatter(*endpoint,c=color,s=9,zorder=17)
                    if sample['eligible']:
                        ax.plot([origin[0],endpoint[0]],[origin[1],endpoint[1]],color=color,lw=.6,alpha=.65,zorder=10)
                        for hit in sample['hits']:
                            segment=np.array([hit['entry_xy'],hit['exit_xy']])
                            ax.plot(*segment.T,color='#A40C16',lw=2,zorder=19)
                center=bodies[pair[1]].center
                ax.plot([origin[0],center[0]],[origin[1],center[1]],color='black',ls=':',lw=1,zorder=11)
        detail=(f"{result['occlusion_class']} | visible {result['visible_samples']}/{result['eligible_samples']} eligible contour samples"
                if result else 'Observer or target absent; visibility is undefined')
        ax.set_title(f'Frame {source_first+step} | recording {times[step]:.3f} s | {detail}',fontsize=9)
        return result

    pair_label=(f"raw {next(b[pair[0]].original_id for b in frames.values() if pair[0] in b)} -> "
                f"raw {next(b[pair[1]].original_id for b in frames.values() if pair[1] in b)}") if pair else 'no valid pair'
    panel,axes=plt.subplots(2,3,figsize=(18,11),layout='constrained')
    filenames=[]
    for index,step in enumerate(steps):
        plot(axes.flat[index],step)
        figure,ax=plt.subplots(figsize=(12,8),layout='constrained')
        plot(ax,step)
        figure.suptitle(f'2D OBB visibility | {pair_label} | original ID [CommonRoad ID]',fontsize=12)
        filename=f'representative_{index+1:02d}_frame_{source_first+step}.png'
        figure.savefig(output/filename,dpi=140)
        filenames.append(filename)
        plt.close(figure)
    for ax in list(axes.flat)[len(steps):]:
        ax.axis('off')
    axes.flat[5].legend(handles=legend,loc='center',frameon=False)
    panel.suptitle(f'Given-model 2D geometric occlusion | {pair_label}\n'
                   f'range {config.sensor_range_m:g} m, FOV {config.sensor_fov_deg:g} deg; contour fraction is not visible area',fontsize=13)
    panel.savefig(output/'representative_frames.png',dpi=150)
    plt.close(panel)
    images=[]
    figure,ax=plt.subplots(figsize=(12,8),layout='constrained',dpi=90)
    for step in range(len(times)):
        ax.clear()
        plot(ax,step,labels=True)
        figure.suptitle(f'2D geometric visibility | {pair_label} | center observer | raw ID [CR ID]',fontsize=11)
        figure.canvas.draw()
        images.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[:,:,:3].copy()).convert('P',palette=Image.Palette.ADAPTIVE))
    plt.close(figure)
    edges=np.rint(np.arange(len(images)+1)*scenario.dt*100).astype(int)*10
    duration=np.diff(edges).tolist()
    images[0].save(output/'visibility_replay.gif',save_all=True,append_images=images[1:],duration=duration,loop=0,optimize=False,disposal=2)
    with Image.open(output/'visibility_replay.gif') as gif:
        if gif.n_frames!=len(times):
            raise ValueError('Visibility replay lost frames.')
    partial_check=render_partial_check(output,scenario,frames,times,source_first,rows,config)
    return dict(representative_event_id=chosen['event_id'] if chosen else None,
                observer_commonroad_id=pair[0] if pair else None,target_commonroad_id=pair[1] if pair else None,
                representative_steps=steps,representative_source_frames=[source_first+s for s in steps],
                representative_images=filenames,gif_frames=len(images),gif_durations_ms=duration,
                gif_max_cumulative_timing_error_ms=float(np.max(abs(edges-np.arange(len(images)+1)*scenario.dt*1000))),
                partial_geometry_check=partial_check,
                extent_m=[e.tolist() for e in extent],selection_rule='Longest sampled duration, then highest mean blocked fraction, then numeric CR IDs; same pair for all 81 frames')


def render_partial_check(output,scenario,frames,times,source_first,rows,config):
    """Fixed diagnostic rule: earliest fully in-coverage partial relation.

    This category check does not change the representative-event ranking,
    geometry parameters, thresholds, or any event classification.
    """
    candidates=[r for r in rows if r['occlusion_class']=='partial_occlusion' and r['complete_contour_in_coverage']]
    rule='Earliest fully in-coverage partial relation, then observer/target CR ID; diagnostic only.'
    if not candidates:
        return dict(selection_rule=rule,status='No fully in-coverage partial relation exists.')
    row=min(candidates,key=lambda r:(r['cr_time_step'],r['observer_commonroad_id'],r['target_commonroad_id']))
    step=row['cr_time_step'];bodies=frames[step]
    observer=bodies[row['observer_commonroad_id']];target=bodies[row['target_commonroad_id']]
    result=analyse_pair(observer,target,bodies,config)
    origin=observer_point(observer,config)
    angles=observer.yaw+np.linspace(-np.deg2rad(config.sensor_fov_deg)/2,np.deg2rad(config.sensor_fov_deg)/2,100)
    arc=origin+config.sensor_range_m*np.column_stack((np.cos(angles),np.sin(angles)))
    roads=np.vstack([v for lane in scenario.lanelet_network.lanelets for v in (lane.left_vertices,lane.right_vertices)])
    all_xy=np.vstack((roads,arc,origin))
    extent=(all_xy.min(axis=0)-3,all_xy.max(axis=0)+3)
    proxy=SimpleNamespace(ways={str(i):dict(tags={'type':'stop_line'},xy=np.array([s.start,s.end]))
                                for i,s in enumerate(scenario.lanelet_network.stop_lines)})
    figure,ax=plt.subplots(figsize=(13,9),layout='constrained')
    draw_map(ax,scenario,proxy,extent)
    ax.add_patch(PolygonPatch(np.vstack((origin,arc,origin)),facecolor='#5DA4CF',edgecolor='#3E7A9D',alpha=.1,zorder=3))
    for oid,body in bodies.items():
        color=('#2675B8' if oid==observer.commonroad_id else '#C81F62' if oid==target.commonroad_id
               else '#DB8425' if oid in result['occluder_commonroad_ids'] else '#89959F')
        ax.add_patch(PolygonPatch(np.asarray(body.polygon.exterior.coords),facecolor=color,edgecolor='#263442',alpha=.8,zorder=8))
        ax.text(body.center[0]+.3,body.center[1]+.3,f'{body.original_id} [{oid}]',fontsize=7,zorder=18)
    for sample in result['samples']:
        endpoint=np.asarray(sample['point']);color='#CC3838' if sample['blocked'] else '#19995A'
        ax.plot([origin[0],endpoint[0]],[origin[1],endpoint[1]],color=color,lw=1,zorder=12)
        ax.scatter(*endpoint,c=color,s=25,zorder=19)
        for hit in sample['hits']:
            ax.plot(*np.array([hit['entry_xy'],hit['exit_xy']]).T,color='#A40C16',lw=3,zorder=20)
    ax.scatter(*origin,marker='*',s=140,c='black',zorder=21)
    ax.set_title(f'2D partial-occlusion diagnostic | raw {observer.original_id} -> raw {target.original_id}\n'
                 f"Frame {source_first+step}, {times[step]:.3f} s | visible {result['visible_samples']}/{result['eligible_samples']} contour samples (not area)",fontsize=12)
    ax.legend(handles=[Line2D([0],[0],color='#19995A',lw=2,label='Clear sample ray'),
                       Line2D([0],[0],color='#CC3838',lw=2,label='Blocked sample ray')],loc='upper right')
    filename='partial_geometry_check.png'
    figure.savefig(output/filename,dpi=150);plt.close(figure)
    return dict(selection_rule=rule,status='rendered',filename=filename,source_frame_id=source_first+step,
                observer_original_id=observer.original_id,observer_commonroad_id=observer.commonroad_id,
                target_original_id=target.original_id,target_commonroad_id=target.commonroad_id,
                visible_samples=result['visible_samples'],eligible_samples=result['eligible_samples'])
