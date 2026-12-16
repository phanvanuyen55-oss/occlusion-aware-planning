"""Headless raw-coordinate views; no unverified JH map is drawn."""
from __future__ import annotations

from io import BytesIO
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon, Wedge
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image


COLORS=dict(observer='#1766bc',blocker='#e88b23',target='#ce2738',background='#999999')


def load_render_result(directory):
    """Read checked baseline outputs for reproducible headless figure revisions."""
    from shapely import wkt
    directory=Path(directory)
    def read(name):
        with (directory/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    rows={}
    for row in read('visibility_frames.csv'):
        for key in ('analysis_sample_index','eligible_samples','visible_samples','blocked_samples'):
            row[key]=int(row[key]) if row[key] else None
        for key in ('global_time_s','visible_sample_fraction','blocker_longitudinal_offset_m'):
            row[key]=float(row[key]) if row.get(key) else None
        row['complete_contour_in_coverage']=row['complete_contour_in_coverage']=='True'
        rows.setdefault(row['target_original_id'],[]).append(row)
    events=[]
    for row in read('full_occlusion_and_reveals.csv'):
        if not row.get('event_id'):continue
        for new,old in [('start_source_frame','start_analysis_sample_index'),('end_source_frame','end_analysis_sample_index'),('raw_first_visible_source_frame','raw_first_visible_analysis_sample_index')]:
            row[new]=int(row[old]) if row.get(old) else None
        for key in ('start_time_s','end_time_s','raw_first_visible_time_s','stable_visible_confirmation_time_s'):
            row[key]=float(row[key]) if row.get(key) else None
        row['sampled_frame_count']=int(row['sampled_frame_count']);events.append(row)
    regions=read('interaction_regions.csv');geometries={r['region_id']:wkt.loads(r['geometry_wkt']) for r in regions if r.get('region_id')}
    visits=read('region_occupancy_visits.csv')
    for r in visits:
        if r.get('enter_time_s'):
            r['enter_time_s']=float(r['enter_time_s']);r['exit_time_s']=float(r['exit_time_s'])
    samples={k:{} for k in rows}
    with (directory/'target_boundary_samples.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line);samples[r['target_original_id']][r['analysis_sample_index']]=r['samples']
    return dict(rows=rows,events=events,regions=regions,geometries=geometries,visits=visits,samples=samples)


def draw_frame(ax,scene,result,step,target=None,regions=True,rays=True):
    group=scene.group;time=scene.times[step];bodies=scene.bodies(step);by_raw={b.original_id:b for b in bodies.values()}
    observer=by_raw.get(group['observer']);target_ids=[target] if target else group['targets']
    if regions:
        for row in result['regions']:
            if row['target_original_id'] not in target_ids:continue
            geom=result['geometries'][row['region_id']]
            if geom.geom_type=='Polygon':ax.add_patch(Polygon(np.asarray(geom.exterior.coords),facecolor='#8dd7da',edgecolor='#127a86',alpha=.3))
    for oid in [group['observer'],*target_ids]:
        track=scene.tracks[oid];ax.plot(*track.xy.T,color=COLORS['observer' if oid==group['observer'] else 'target'],lw=1,alpha=.5)
    if observer is not None:
        ax.add_patch(Wedge(observer.center,50,math.degrees(observer.yaw)-60,math.degrees(observer.yaw)+60,facecolor='#579bda',alpha=.08,edgecolor='#1766bc',lw=.5))
        ax.scatter(*observer.center,s=20,color='blue',zorder=9)
    for body in bodies.values():
        role='observer' if body.original_id==group['observer'] else 'blocker' if body.original_id==group['designated_occluder'] else 'target' if body.original_id in group['targets'] else 'background'
        ax.add_patch(Polygon(np.asarray(body.polygon.exterior.coords),facecolor=COLORS[role],edgecolor=COLORS[role] if role!='background' else '#777777',alpha=.85 if role!='background' else .35,lw=1))
        ax.arrow(*body.center,.7*body.length*math.cos(body.yaw),.7*body.length*math.sin(body.yaw),head_width=.3,color=COLORS[role],length_includes_head=True,zorder=6)
        if role=='background':
            ax.text(body.center[0]+.3,body.center[1]+.5,body.original_id,fontsize=5,color=COLORS[role],zorder=10)
        else:
            offset=(7,10)
            if role=='target':offset=(8,[22,5,-15][group['targets'].index(body.original_id)%3])
            if role=='observer':offset=(-30,-15)
            ax.annotate(body.original_id+' '+body.agent_type,body.center,xytext=offset,textcoords='offset points',
                fontsize=8,color=COLORS[role],zorder=10,arrowprops=dict(arrowstyle='-',color=COLORS[role],lw=.6),
                bbox=dict(facecolor='white',alpha=.65,edgecolor='none',pad=.3))
    status=[]
    for oid in target_ids:
        row=next(r for r in result['rows'][oid] if r['analysis_sample_index']==step)
        status.append(f"{oid}: {row['occlusion_class']} ({row.get('visible_samples')}/{row.get('eligible_samples')})")
        if observer is not None and rays:
            for sample in result['samples'][oid].get(step,[]):
                point=sample['point'];color='#999999' if not sample['eligible'] else '#c22738' if sample['blocked'] else '#008e4b'
                if sample['eligible']:ax.plot([observer.center[0],point[0]],[observer.center[1],point[1]],color=color,lw=.55,alpha=.7)
                ax.scatter(*point,s=7,color=color,zorder=8)
    xy=np.array([[r['x'],r['y']] for r in scene.samples]);lo=xy.min(0)-4;hi=xy.max(0)+4
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal',xlabel='raw world x (provisional m)',ylabel='raw world y (provisional m)')
    ax.grid(alpha=.15)
    ax.set_title(f"{group['group_id']} JH/C00021 | {group['observer']}-{group['designated_occluder']}-{'/'.join(target_ids)}\nframe_time={time:.2f}s | derived index={step} | context={len(bodies)} actors",fontsize=10)
    ax.text(.01,.01,'NO VALIDATED MAP | template sizes / course proxy\n'+'\n'.join(status),transform=ax.transAxes,fontsize=7,va='bottom',bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))


def render_scene(scene,result,output,save_csv):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);manifest=[]
    fig,ax=plt.subplots(figsize=(9,7))
    for oid,track in scene.tracks.items():
        role='observer' if oid==scene.group['observer'] else 'blocker' if oid==scene.group['designated_occluder'] else 'target' if oid in scene.group['targets'] else 'background'
        ax.plot(*track.xy.T,color=COLORS[role],lw=1.8 if role!='background' else .5,alpha=.9 if role!='background' else .18)
        if role!='background':
            ax.scatter(*track.xy[0],color=COLORS[role],s=24);ax.text(*track.xy[0],oid,fontsize=9)
    for row in result['regions']:
        g=result['geometries'][row['region_id']]
        if g.geom_type=='Polygon':ax.add_patch(Polygon(np.asarray(g.exterior.coords),color='#53bec5',alpha=.35))
    ax.set(aspect='equal',xlabel='raw world x (provisional m)',ylabel='raw world y (provisional m)',title=f"{scene.uid}\nAll traffic retained; finite swept intersections; NO VALIDATED MAP")
    ax.legend(handles=[Line2D([0],[0],color=COLORS[r],label=r) for r in COLORS],loc='best');ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(output/'scene_overview.png',dpi=150);plt.close(fig)
    for target in scene.group['targets']:
        rows=result['rows'][target];events=[e for e in result['events'] if e['target_original_id']==target];prefix=f"{scene.group['observer']}_{scene.group['designated_occluder']}_{target}"
        t=[r['global_time_s'] for r in rows];v=[r.get('visible_sample_fraction') if r.get('visible_sample_fraction') is not None else np.nan for r in rows]
        fig,axes=plt.subplots(3,1,figsize=(12,7),sharex=True,gridspec_kw={'height_ratios':[2,1,1]})
        axes[0].plot(t,v,lw=1,label='Visible eligible boundary samples / eligible samples')
        clipped=[r['global_time_s'] for r in rows if r.get('eligible_samples') and not r.get('complete_contour_in_coverage')]
        axes[0].scatter(clipped,[1.08]*len(clipped),s=3,color='orange',label='range/FOV clipping')
        for i,event in enumerate(events):
            for ax in axes:ax.axvspan(event['start_time_s'],event['end_time_s']+scene.dt,color='#8e1c38',alpha=.15)
            if event['raw_first_visible_time_s'] is not None:axes[0].axvline(event['raw_first_visible_time_s'],color='green',ls='--',lw=.8,label='adjacent reveal' if i==0 else None)
            if event['stable_visible_confirmation_time_s'] is not None:axes[0].scatter([event['stable_visible_confirmation_time_s']],[.05],marker='*',color='green',s=45)
        axes[0].set(ylim=(-.05,1.16),ylabel='Discrete sample fraction',title=f"{scene.group['group_id']} {prefix} | red spans: full hidden (unclipped); stars: 3-frame ANY-visible confirmation")
        axes[0].legend(fontsize=7,loc='best')
        visit_rows=[r for r in result['visits'] if r['relation_uid']==rows[0]['relation_uid']]
        for i,r in enumerate(visit_rows):
            level=i%10;axes[1].plot([r['enter_time_s'],r['exit_time_s']],[level,level],lw=3,color=COLORS['observer' if r['role']=='observer' else 'target'])
        axes[1].set(ylabel='Region visits\nblue ego / red target')
        axes[2].plot(t,[r.get('blocker_longitudinal_offset_m',np.nan) for r in rows],label='designated blocker longitudinal centre offset')
        axes[2].axhline(0,color='gray',lw=.5);axes[2].set(xlabel='Original frame_time (seconds)',ylabel='Ahead (+) / behind (-)');axes[2].legend(fontsize=7)
        for ax in axes:ax.grid(alpha=.15)
        fig.tight_layout();fig.savefig(output/(prefix+'_timeline.png'),dpi=140);plt.close(fig)
        longest=max(events,key=lambda e:(e['sampled_frame_count'],-e['start_time_s']),default=None)
        if longest:
            keys=[longest['start_source_frame'],longest['end_source_frame'],longest['raw_first_visible_source_frame']]
        else:
            common=[r for r in rows if r['observer_presence']==r['target_presence']=='observed']
            keys=[common[0]['analysis_sample_index'],common[len(common)//2]['analysis_sample_index'],common[-1]['analysis_sample_index']] if common else []
        for order,step in enumerate(dict.fromkeys(k for k in keys if k is not None)):
            fig,ax=plt.subplots(figsize=(9,7));draw_frame(ax,scene,result,step,target);fig.tight_layout()
            name=prefix+f'_key{order+1}_t{scene.times[step]:.2f}.png';fig.savefig(output/name,dpi=130);plt.close(fig)
            manifest.append(dict(scene_uid=scene.uid,relation_uid=rows[0]['relation_uid'],kind='keyframe',file=name,analysis_sample_index=step,original_frame_time_s=scene.times[step]))
    # One shared-context preview per group, not independent copies for JH03.
    longest=max(result['events'],key=lambda e:(e['sampled_frame_count'],-e['start_time_s']),default=None)
    if longest:
        lo=longest['start_time_s']-scene.config['render']['context_each_side_s'];hi=longest['end_time_s']+scene.config['render']['context_each_side_s']
        anchor=longest['raw_first_visible_time_s'] or longest['end_time_s']
    else:
        common=[r for rr in result['rows'].values() for r in rr if r['observer_presence']==r['target_presence']=='observed']
        anchor=min((r for r in common),key=lambda r:(r.get('center_distance_m',float('inf')),r['global_time_s']))['global_time_s'] if common else min(scene.times.values())
        lo=anchor-3;hi=anchor+3
    limit=scene.config['render']['maximum_animation_seconds']
    if hi-lo>limit:lo=max(lo,anchor-limit+2);hi=lo+limit
    selected=[]
    for step,time in sorted(scene.times.items()):
        if lo-1e-8<=time<=hi+1e-8 and (not selected or time-scene.times[selected[-1]]>=scene.config['render']['minimum_frame_interval_s']-1e-8):selected.append(step)
    images=[]
    for order,step in enumerate(selected):
        fig,ax=plt.subplots(figsize=(9,7));draw_frame(ax,scene,result,step);fig.tight_layout();buf=BytesIO();fig.savefig(buf,format='png',dpi=100);plt.close(fig);buf.seek(0)
        images.append(Image.open(buf).convert('RGB'));manifest.append(dict(scene_uid=scene.uid,kind='animation_frame',file='context_replay.gif',animation_frame=order,analysis_sample_index=step,original_frame_time_s=scene.times[step]))
    if images:
        durations=[max(10,round(1000*(scene.times[b]-scene.times[a]))) for a,b in zip(selected,selected[1:])]+[max(10,round(scene.dt*1000))]
        images[0].save(output/'context_replay.gif',save_all=True,append_images=images[1:],duration=durations,loop=0)
        for im in images:im.close()
    save_csv(output/'visualization_manifest.csv',manifest)
    return dict(keyframes=sum(m['kind']=='keyframe' for m in manifest),animation_frames=len(selected),
        animation_first_time_s=scene.times[selected[0]] if selected else None,animation_last_time_s=scene.times[selected[-1]] if selected else None,
        animation_scope='Deterministic longest full-hidden episode + context, capped at 12 s around end/reveal; otherwise closest observed target. Entire scene remains in PB/CSV.',
        time_semantics='Actual selected source timestamps; GIF duration follows their differences, no interpolated actor states',gui_required=False)
