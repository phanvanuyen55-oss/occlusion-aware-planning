"""Static audit figures from re-read PB poses, finite sweeps and source times."""
from __future__ import annotations

import math

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as PolygonPatch, Wedge

from datasets.sind_interaction_audit import source_blocks
from datasets.sind_native_validation import draw_map


COLORS={'full_occlusion':'#b72d3c','partial_occlusion':'#e7ac39','geometrically_clear':'#238967',
        'all_eligible_samples_blocked_partial_coverage':'#b67cc4','out_of_fov':'#89939f','out_of_range':'#adb6bf'}


def new_figure(*,figsize):
    fig=Figure(figsize=figsize);FigureCanvasAgg(fig);return fig


def add_region(ax,shape,label=None):
    if shape.geom_type=='Polygon':
        ax.add_patch(PolygonPatch(np.asarray(shape.exterior.coords),facecolor='#ad68b6',edgecolor='#6e367b',alpha=.32,lw=1.1,zorder=3))
        for ring in shape.interiors:
            ax.add_patch(PolygonPatch(np.asarray(ring.coords),facecolor='white',edgecolor='#6e367b',alpha=.8,zorder=3))
    elif shape.geom_type in ('LineString','LinearRing'):ax.plot(*shape.xy,color='#6e367b',lw=2,zorder=4)
    elif shape.geom_type=='Point':ax.scatter(shape.x,shape.y,color='#6e367b',s=25,zorder=4)
    if label:ax.annotate(label,(shape.centroid.x,shape.centroid.y),fontsize=7,color='#62286d',zorder=15)


def base_map(ax,record,extent):
    if record.map_layer.scenario is not None and record.map_layer.native is not None:
        draw_map(ax,record.map_layer.scenario,record.map_layer.native,extent)
    else:
        ax.set(xlim=(extent[0][0],extent[1][0]),ylim=(extent[0][1],extent[1][1]),aspect='equal',xlabel='Raw x / m',ylabel='Raw y / m')
        ax.text(.01,.98,'NO MAP; raw metric trajectories',transform=ax.transAxes,va='top',color='#a33')


def region_figure(path,record,relation,observer,target,regions,events,dt,cfg):
    fig=new_figure(figsize=(12,9));ax=fig.add_subplot(111)
    xy=np.vstack((observer.xy,target.xy));extent=(xy.min(axis=0)-10,xy.max(axis=0)+10)
    base_map(ax,record,extent)
    for track,color,label in [(observer,'#1768ad','observer '+observer.original_id),(target,'#cf3039','VRU '+target.original_id)]:
        for block in source_blocks(track,dt,cfg['sweep']):
            ax.plot(*track.xy[block].T,color=color,lw=1.7,label=label);label=None
        for i in range(0,len(track.frames),max(1,len(track.frames)//8)):
            from datasets.sind_native_validation import vehicle_corners
            ax.add_patch(PolygonPatch(vehicle_corners(track.xy[i],track.length[i],track.width[i],track.yaw[i]),
                                      facecolor=color,edgecolor=color,alpha=.15,lw=.7,zorder=4))
        ax.scatter(*track.xy[0],color=color,marker='o',s=18,zorder=12)
    for region in regions:add_region(ax,region['geometry'],region['region_id'].rsplit('_',1)[-1])
    for event in events:
        frame=event['raw_first_visible_source_frame']
        if frame is None:continue
        for track,color in [(observer,'#1768ad'),(target,'#cf3039')]:
            ii=np.flatnonzero(track.frames==frame)
            if len(ii):
                i=ii[0];ax.scatter(*track.xy[i],marker='*',s=70,color=color,zorder=15)
                ax.annotate('reveal '+str(frame),track.xy[i],xytext=(4,5),textcoords='offset points',color=color,fontsize=7)
                ax.arrow(*track.xy[i],1.8*math.cos(track.yaw[i]),1.8*math.sin(track.yaw[i]),color=color,width=.04,zorder=14)
    ax.legend(loc='upper left',fontsize=8)
    ax.set_title(f'{record.name} | {observer.original_id} -> {target.original_id}\n'
                 f'Finite raw OBB sweeps: {len(regions)} intersection components; margin = 0 m\n'
                 'Purple = shared spatial region; stars = observed hidden-to-visible transition (not a collision label)',fontsize=10)
    fig.tight_layout();fig.savefig(path,dpi=160);fig.clear()


def timeline_figure(path,relation,rows,regions,events,dt):
    n=max(1,len(regions));fig=new_figure(figsize=(15,5+1.15*n))
    grid=fig.add_gridspec(3,1,height_ratios=[1.1,1.2,max(1,1.1*n)])
    axes=[fig.add_subplot(grid[i]) for i in range(3)]
    active=[r for r in rows if r['observer_presence']=='observed']
    lo=(active[0] if active else rows[0])['global_time_s']-dt
    hi=(active[-1] if active else rows[-1])['global_time_s']+dt
    top,ratio,visits=axes
    for row in rows:
        color=COLORS.get(row['occlusion_class'],'#d7dce1')
        if row['eligible_samples'] and not row['complete_contour_in_coverage']:color='#b67cc4'
        top.broken_barh([(row['global_time_s']-dt/2,dt)],(0,1),facecolors=color,lw=0)
    top.set(yticks=[],ylim=(0,1),ylabel='Visibility state')
    ratio.plot([r['global_time_s'] for r in rows],
               [r['visible_sample_fraction'] if r['visible_sample_fraction'] is not None else np.nan for r in rows],color='#1768ad',lw=1.)
    ratio.set(ylim=(-.05,1.05),ylabel='Visible / eligible\nboundary samples')
    labels=[];ticks=[]
    for index,region in enumerate(regions):
        for offset,role,color in [(0,'observer','#1768ad'),(.65,'target','#cf3039')]:
            y=index*1.7+offset
            for v in region[role+'_visits']:
                visits.broken_barh([(v['enter_time_s'],max(.015,v['exit_time_s']-v['enter_time_s']))],(y,.52),facecolors=color)
            ticks.append(y+.26);labels.append(f"R{region['region_index']} {role}")
    visits.set(yticks=ticks,yticklabels=labels,xlabel='Original source timestamp / s (measured grid; no 10 Hz assumption)')
    for event in events:
        for field,color,style in [('raw_first_visible_time_s','#2e9860','--'),('first_fully_visible_time_s','#111','-.'),
                                  ('stable_visible_confirmation_time_s','#6951a7',':')]:
            if event[field] is not None:
                for ax in axes:ax.axvline(event[field],color=color,ls=style,lw=1.)
        top.text((event['start_time_s']+event['end_time_s'])/2,.5,event['event_id'].rsplit('_',1)[-1],ha='center',va='center',fontsize=7,color='white')
    a,b=relation['anchor']
    matching=[r for r in rows if r['source_frame_id'] in (a,b)]
    if len(matching)==2:
        for ax in axes:ax.axvspan(matching[0]['global_time_s']-dt/2,matching[1]['global_time_s']+dt/2,color='#479acc',alpha=.10)
    for ax in axes:ax.set_xlim(lo,hi);ax.grid(alpha=.15)
    if not regions:visits.text(.02,.5,'No positive spatial intersection components',transform=visits.transAxes)
    fig.suptitle(f"{relation['scene']} | {relation['observer']} -> {relation['target']} | shared source timeline\n"
                 'red=full hidden; amber=partial; green=ALL samples clear; purple=range/FOV clipped; gray=outside/absent\n'
                 'vertical: green=first visible sample, black=all samples visible, purple=3-frame ANY-visible online confirmation',fontsize=10)
    fig.tight_layout(rect=(0,0,1,.9));fig.savefig(path,dpi=160);fig.clear()


def snapshot(path,record,relation,frame,pair,bodies,regions,config):
    fig=new_figure(figsize=(12,9));ax=fig.add_subplot(111)
    base_map(ax,record,record.extent(frame,frame))
    roles=[('vehicle',relation['observer']),('vehicle',relation['occluder']),
           ('pedestrian' if relation['target'].startswith('P') else 'vehicle',relation['target'])]
    palette=['#1768ad','#e18a0c','#d52e35'];lookup={(b.namespace,b.original_id):b for b in bodies.values()}
    observer=lookup.get(roles[0])
    for region in regions:add_region(ax,region['geometry'],f"R{region['region_index']}")
    if observer:
        yaw=math.degrees(observer.yaw)
        ax.add_patch(Wedge(observer.center,config.sensor_range_m,yaw-config.sensor_fov_deg/2,yaw+config.sensor_fov_deg/2,
                           facecolor='#1768ad',edgecolor='#1768ad',ls='--',alpha=.08,zorder=2))
        ax.scatter(*observer.center,marker='*',s=75,color=palette[0],zorder=16)
    for body in bodies.values():
        key=body.namespace,body.original_id;color=palette[roles.index(key)] if key in roles else '#89949d'
        ax.add_patch(PolygonPatch(np.asarray(body.polygon.exterior.coords),facecolor=color,edgecolor=color,alpha=.46 if key in roles else .28,zorder=8))
        ax.annotate(body.original_id+' '+body.agent_type,body.center,xytext=(3,5),textcoords='offset points',fontsize=8 if key in roles else 6,color=color,zorder=12)
        ax.arrow(*body.center,math.cos(body.yaw)*min(1.3,body.length*.4),math.sin(body.yaw)*min(1.3,body.length*.4),
                 color=color,width=.025,zorder=11)
    if pair and observer:
        for sample in pair['samples']:
            color='#abb1b7' if not sample['eligible'] else '#c3313b' if sample['blocked'] else '#24926d'
            ax.plot([observer.center[0],sample['point'][0]],[observer.center[1],sample['point'][1]],lw=.65,color=color,alpha=.65,zorder=5)
            ax.scatter(*sample['point'],s=10,color=color,zorder=15)
    text=(f"{pair['occlusion_class']}; visible {pair['visible_samples']}/{pair['eligible_samples']}; blockers {pair['occluder_original_ids']}"
          if pair else 'Observer or target absent/missing: no visibility decision')
    ax.set_title(f"{record.name} | {relation['observer']} - {relation['occluder']} - {relation['target']}\n"
                 f'Raw frame {frame} | original time {record.source_time(frame):.6f} s | full traffic context\n'+text,fontsize=10)
    fig.tight_layout();fig.savefig(path,dpi=160);fig.clear()
