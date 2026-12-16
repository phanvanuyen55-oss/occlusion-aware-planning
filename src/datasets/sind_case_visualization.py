"""Scientific replay artifacts from the re-read case PB and fixed ray results."""
from __future__ import annotations

from pathlib import Path
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as PolygonPatch, Wedge
import numpy as np
from PIL import Image

from datasets.sind_native_validation import draw_map
from datasets.sind_case_visibility import is_complete


ROLE_COLORS = {'169':'#1766a3', '160':'#d88705', '170':'#a41e73'}


def render_case(output: Path, scene, native, frames, rows, details, intervals, case, config, dt):
    from scripts.analyze_sind_visibility_2d import write_csv
    official = case['start_frame'], case['end_frame']
    by_step = {r['cr_time_step']:r for r in rows}
    all_points = np.array([b.center for values in frames.values() for b in values.values()])
    map_points = np.array(list(native.nodes.values()))
    world_points = np.vstack((all_points, map_points))
    lo, hi = world_points.min(axis=0)-4, world_points.max(axis=0)+4
    extent = lo, hi
    reconstructed = [r for r in intervals if r['scope']=='reconstructed']
    longest = max(reconstructed, key=lambda r:(r['sampled_frame_count'],-r['start_source_frame']), default=None)
    full_steps = {r['cr_time_step'] for r in rows if r.get('occlusion_class')=='full_occlusion'}

    def draw(ax, step, *, zoom=False, labels=True):
        row, bodies = by_step[step], frames[step]
        target = next((b for b in bodies.values() if b.namespace=='vehicle' and b.original_id==case['shielded_id']),None)
        observer = next((b for b in bodies.values() if b.namespace=='vehicle' and b.original_id==case['ego_id']),None)
        if zoom and target is not None:
            current_extent = target.center-7, target.center+7
        else:
            current_extent = extent
        draw_map(ax, scene, native, current_extent)
        pair = details.get(step)
        if observer is not None:
            yaw_deg = math.degrees(observer.yaw)
            ax.add_patch(Wedge(observer.center, config.sensor_range_m,
                               yaw_deg-config.sensor_fov_deg/2, yaw_deg+config.sensor_fov_deg/2,
                               facecolor='#62a9d8', edgecolor='#1766a3', linestyle='--', lw=.9, alpha=.14,zorder=3))
            for angle in (observer.yaw-math.radians(config.sensor_fov_deg)/2,
                          observer.yaw+math.radians(config.sensor_fov_deg)/2):
                end=observer.center+config.sensor_range_m*np.array([math.cos(angle),math.sin(angle)])
                ax.plot([observer.center[0],end[0]],[observer.center[1],end[1]],'--',color='#1766a3',lw=.8,alpha=.8,zorder=4)
        if pair:
            origin = np.array([pair['observer_x_m'],pair['observer_y_m']])
            for sample in pair['samples']:
                color = '#b5b5b5' if not sample['eligible'] else '#c62e35' if sample['blocked'] else '#27966c'
                point = np.array(sample['point'])
                ax.plot([origin[0],point[0]],[origin[1],point[1]],color=color,lw=.65,alpha=.65,
                        linestyle=':' if not sample['eligible'] else '-',zorder=5)
                for hit in sample['hits']:
                    a,b=hit['entry_xy'],hit['exit_xy']
                    ax.plot([a[0],b[0]],[a[1],b[1]],color='#7d1023',lw=1.8,zorder=7)
                ax.scatter(*point,color=color,s=13 if zoom else 7,zorder=14)
            ax.plot([origin[0],target.center[0]],[origin[1],target.center[1]],color='#514175',
                    lw=.85,ls='--',zorder=6)
            ax.scatter(*origin,marker='*',s=72,color='#1766a3',edgecolor='white',lw=.5,zorder=17)
        actual = set(row.get('occluder_commonroad_ids',[]))
        for body in bodies.values():
            is_role = body.namespace=='vehicle' and body.original_id in ROLE_COLORS
            color = ROLE_COLORS[body.original_id] if is_role else '#78459a' if body.commonroad_id in actual else '#79858f'
            ax.add_patch(PolygonPatch(np.array(body.polygon.exterior.coords),closed=True,facecolor=color,
                                      edgecolor=color,alpha=.32 if is_role else .17,lw=1.4 if is_role else .7,zorder=10))
            arrow = min(body.length*.4,1.5)*np.array([math.cos(body.yaw),math.sin(body.yaw)])
            ax.annotate('',body.center+arrow,body.center,arrowprops=dict(arrowstyle='->',color=color,lw=.8),zorder=12)
            inside = np.all(body.center>=current_extent[0]) and np.all(body.center<=current_extent[1])
            if labels and inside:
                text = f'{body.original_id} [CR{body.commonroad_id}]' if is_role else body.original_id
                ax.annotate(text,body.center,xytext=(4,7 if is_role else 3),textcoords='offset points',
                            fontsize=8 if is_role else 5.3,color=color,weight='bold' if is_role else 'normal',
                            bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=.7) if is_role else None,zorder=18)
        ax.set_aspect('equal',adjustable='box')
        ax.set_title('Target contour detail (14 m square)' if zoom else 'All observed traffic / native CommonRoad map',fontsize=9)

    def decorate(fig, axes, step):
        row=by_step[step]
        draw(axes[0],step)
        draw(axes[1],step,zoom=True)
        fraction=row.get('visible_sample_fraction')
        text='not evaluable' if fraction is None else f"{row['visible_samples']}/{row['eligible_samples']} ({fraction:.3f})"
        before='inside' if row['in_official_window'] else 'outside'
        state=row['occlusion_class']
        fig.suptitle(f"tj_8_5_3 R7 | raw observer 169 / labelled occluder 160 / motorcycle 170\n"
                     f"source frame {row['source_frame_id']} | t={row['global_time_s']:.6f} s | CR step {step} | {before} official window\n"
                     f"{state} | visible eligible boundary samples: {text} | coverage: {row['full_target_quality']}",fontsize=10)
        fig.legend(handles=[Line2D([0],[0],color=c,lw=2,label=label) for c,label in
                            [('#1766a3','169 observer / FOV'),('#d88705','160 official occluder'),('#a41e73','170 target'),
                             ('#27966c','clear ray/sample'),('#c62e35','blocked ray/sample'),('#b5b5b5','outside coverage')]],
                   loc='lower center',ncol=3,fontsize=8,frameon=False)

    # Fixed reproducible frame selection: annotation anchors, longest full run
    # endpoints and its raw/confirmed emergence / all-clear observations.
    key_frames = {official[0],(official[0]+official[1])//2,official[1]}
    if longest:
        key_frames.update([longest['start_source_frame'],longest['end_source_frame']])
        key_frames.update(longest[key] for key in ('raw_first_visible_source_frame',
            'stable_visible_confirmation_source_frame','first_fully_visible_source_frame') if longest[key] is not None)
    source_first=rows[0]['source_frame_id']
    registry=[]
    for frame in sorted(key_frames):
        step=frame-source_first
        fig,axes=plt.subplots(1,2,figsize=(13,6.8),dpi=140)
        fig.subplots_adjust(top=.79,bottom=.14,wspace=.25)
        decorate(fig,axes,step)
        filename=f'key_frame_{frame}.png'
        fig.savefig(output/filename,dpi=140)
        plt.close(fig)
        registry.append(dict(source_frame_id=frame,cr_time_step=step,global_time_s=by_step[step]['global_time_s'],
            in_official_window=by_step[step]['in_official_window'],model_full_occlusion=step in full_steps,filename=filename))
    write_csv(output/'key_frames.csv',registry)

    fig,axes=plt.subplots(2,3,figsize=(16,10),layout='constrained')
    chosen=sorted(key_frames)[:6]
    for ax,frame in zip(axes.flat,chosen):
        row=by_step[frame-source_first]
        draw(ax,frame-source_first)
        ax.set_title(f"frame {frame} | {row['global_time_s']:.3f} s\n{row['occlusion_class']}",fontsize=9)
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis('off')
    fig.suptitle('Fixed source time / equal axes | blue 169 / orange 160 / magenta 170',fontsize=12)
    fig.savefig(output/'key_frames.png',dpi=150)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,8),layout='constrained')
    draw_map(ax,scene,native,extent)
    for obstacle in scene.dynamic_obstacles:
        states=[]
        for step in frames:
            state=obstacle.state_at_time(step)
            if state is not None:
                states.append(state.position)
        if not states:continue
        body=next(b for values in frames.values() for b in values.values() if b.commonroad_id==obstacle.obstacle_id)
        path=np.array(states)
        role=body.namespace=='vehicle' and body.original_id in ROLE_COLORS
        color=ROLE_COLORS[body.original_id] if role else '#8a969f'
        ax.plot(*path.T,color=color,lw=2.0 if role else .6,alpha=1 if role else .35,
                label=f'{body.original_id} [CR{body.commonroad_id}]' if role else None)
        if role:
            ax.scatter(*path[0],s=20,color=color)
            ax.annotate(body.original_id,path[len(path)//2],fontsize=10,color=color,weight='bold')
    ax.legend(loc='upper left')
    ax.set_title('Re-read PB paths / complete source context\nOriginal metric coordinates, dimensions, body yaw and timing retained')
    fig.savefig(output/'map_trajectories_overlay.png',dpi=170)
    plt.close(fig)

    times=np.array([r['global_time_s'] for r in rows])
    fractions=np.array([np.nan if r.get('visible_sample_fraction') is None else r['visible_sample_fraction'] for r in rows])
    removed=np.array([np.nan if r.get('without_designated_visible_sample_fraction') is None else r['without_designated_visible_sample_fraction'] for r in rows])
    official_times=[r['global_time_s'] for r in rows if r['in_official_window']]
    fig,axes=plt.subplots(2,1,figsize=(14,6.8),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[2,1]})
    for ax in axes:
        ax.axvspan(official_times[0]-dt/2,official_times[-1]+dt/2,color='#6aa9d6',alpha=.18,label='official 34-frame window')
        for i,run in enumerate(reconstructed):
            ax.axvspan(run['start_time_s']-dt/2,run['end_time_s']+dt/2,color='#ac4065',alpha=.18,
                       label='recomputed full-hidden sample bins' if i==0 else None)
        ax.grid(alpha=.2)
    axes[0].step(times,fractions,where='mid',color='#a41e73',label='all current occluders',lw=1.4)
    axes[0].step(times,removed,where='mid',color='#d88705',label='fixed state / remove only 160',lw=1.3,ls='--')
    axes[0].set(ylabel='Visible / eligible boundary samples\n(discrete fraction, not area)',ylim=(-.05,1.08))
    axes[0].legend(loc='upper left',ncol=2,fontsize=8)
    status_colors={'full_occlusion':'#a41e73','partial_occlusion':'#e3a13a','geometrically_clear':'#27966c',
                   'clipped':'#8660a1','outside':'#9cabb4','absent':'#c9cdd0'}
    for row in rows:
        kind=('absent' if row.get('eligible_samples') is None else 'outside' if not row['eligible_samples']
              else 'clipped' if not is_complete(row) else row['occlusion_class'])
        axes[1].bar(row['global_time_s'],1,width=dt,align='center',color=status_colors[kind],edgecolor='none')
    if longest:
        annotations={}
        for key,color,label in [('raw_first_visible_time_s','#d27912','First visible boundary sample'),
                                ('stable_visible_confirmation_time_s','#1766a3','Online 3-frame confirmation'),
                                ('first_fully_visible_time_s','#16805b','All boundary samples clear')]:
            if longest[key] is not None:
                point=round(longest[key],6)
                annotations.setdefault(point,dict(time=longest[key],labels=[],color=color))['labels'].append(label)
        for i,annotation in enumerate(annotations.values()):
            t,color=annotation['time'],annotation['color']
            label='\n'.join(annotation['labels'])+f'\n{t:.6f} s'
            axes[0].axvline(t,color=color,lw=.9,ls=':')
            axes[0].annotate(label,(t,.10 if i==0 else .98),xytext=(t+1.1,.28+i*.35),
                fontsize=8,color=color,ha='left',va='center',
                bbox=dict(boxstyle='round,pad=.4',facecolor='white',edgecolor=color,alpha=.94),
                arrowprops=dict(arrowstyle='->',color=color,lw=.8))
    axes[1].set(yticks=[],xlabel='Original recording time / s',ylabel='Per-frame\nquality / state')
    axes[1].legend(handles=[Line2D([0],[0],color=c,lw=6,label=k) for k,c in status_colors.items()],
                   loc='upper center',bbox_to_anchor=(.5,-.23),ncol=6,fontsize=8)
    fig.suptitle('Official window and recomputed full-hidden subintervals are separate annotations\nOfficial 25-frame summary supplies no per-frame mask')
    fig.savefig(output/'visibility_timeline.png',dpi=160)
    plt.close(fig)

    images=[]
    fig,axes=plt.subplots(1,2,figsize=(12,6.6),dpi=90)
    for step in frames:
        for ax in axes:ax.clear()
        # Figure-level legends otherwise accumulate across animation frames.
        for legend in list(fig.legends):legend.remove()
        fig.subplots_adjust(top=.78,bottom=.14,wspace=.25)
        decorate(fig,axes,step)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()).convert('P',palette=Image.Palette.ADAPTIVE))
    plt.close(fig)
    ticks=np.round(np.arange(len(images)+1)*dt*100).astype(int)
    durations=np.diff(ticks)*10
    images[0].save(output/'case_replay.gif',save_all=True,append_images=images[1:],duration=durations.tolist(),loop=0,optimize=False)
    with Image.open(output/'case_replay.gif') as check:
        actual_count=check.n_frames
    if actual_count!=len(rows):
        raise ValueError('Saved GIF dropped original source frames.')
    return dict(gif_frame_count=actual_count,gif_max_cumulative_timing_error_ms=float(np.max(abs(ticks/100-np.arange(len(ticks))*dt))*1000),
                key_frames=registry,overview_axes_equal_and_fixed=True,target_detail_window_m=14,
                representative_rule='Official start/middle/end plus longest reconstructed full-run endpoints and its emergence/clear/confirmation frames; earliest run breaks duration ties',
                animation_last_sample_displays_one_nominal_dt=True,rendered_from_reread_pb=True)
