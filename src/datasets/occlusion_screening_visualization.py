"""Audit figures: measured OBB rays, finite conflict regions, and visibility time."""
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as Patch
import numpy as np

from datasets.sind_native_validation import draw_map
from datasets.visibility_2d import analyse_pair, observer_point


def render_screening(output: Path, *, scenario, frames, times, first, relations, events,
                     geometries, chosen_ids, config):
    directory=output/'representatives'
    directory.mkdir(parents=True,exist_ok=True)
    road_points=np.vstack([v for lane in scenario.lanelet_network.lanelets for v in (lane.left_vertices,lane.right_vertices)])
    proxy=SimpleNamespace(ways={str(i):dict(tags={'type':'stop_line'},xy=np.array([s.start,s.end]))
        for i,s in enumerate(scenario.lanelet_network.stop_lines)})
    audit=[]
    for eid in chosen_ids:
        row=events[eid]
        pair=(row['observer_commonroad_id'],row['target_commonroad_id'])
        transition=row['emergence_transitions'][0] if row['emergence_transitions'] else None
        steps=[transition['preceding_hidden_step'] if transition else row['start_time_step'],
               transition['raw_visible_step'] if transition else row['end_time_step']]
        figure,axes=plt.subplots(2,2,figsize=(18,13),layout='constrained')
        recomputed_samples=0
        for ax,step in zip(axes[0],steps):
            bodies=frames[step]
            extent=(road_points.min(axis=0)-7,road_points.max(axis=0)+7)
            draw_map(ax,scenario,proxy,extent)
            result=analyse_pair(bodies[pair[0]],bodies[pair[1]],bodies,config) if all(i in bodies for i in pair) else None
            saved=relations[pair].get(step)
            if result is not None:
                for key in ('eligible_samples','visible_samples','blocked_samples','occlusion_class'):
                    if result[key]!=saved[key]:
                        raise ValueError('Representative recomputation disagrees with fixed saved visibility.')
                recomputed_samples+=result['total_contour_samples']
            blockers=set(result['occluder_commonroad_ids']) if result else set()
            for oid,body in bodies.items():
                color='#2675B8' if oid==pair[0] else '#C81F62' if oid==pair[1] else '#DB8425' if oid in blockers else '#9DA5AB'
                ax.add_patch(Patch(np.asarray(body.polygon.exterior.coords),facecolor=color,edgecolor='#30404A',alpha=.78,lw=.7,zorder=7))
                ax.text(body.center[0]+.25,body.center[1]+.25,f'{body.original_id} [{oid}]',fontsize=5.7,zorder=15)
            if pair[0] in bodies:
                observer=bodies[pair[0]]
                origin=observer_point(observer,config)
                angles=observer.yaw+np.linspace(-np.deg2rad(config.sensor_fov_deg)/2,np.deg2rad(config.sensor_fov_deg)/2,90)
                arc=origin+config.sensor_range_m*np.column_stack((np.cos(angles),np.sin(angles)))
                ax.add_patch(Patch(np.vstack((origin,arc,origin)),facecolor='#5DA4CF',edgecolor='#397894',alpha=.10,zorder=3))
                for endpoint in (arc[0],arc[-1]):
                    ax.plot(*np.array([origin,endpoint]).T,color='#397894',ls='--',lw=.8,zorder=4)
                ax.scatter(*origin,marker='*',c='black',s=90,zorder=20)
                if result:
                    for sample in result['samples']:
                        point=np.array(sample['point'])
                        color='#CC3838' if sample['blocked'] else '#19995A' if sample['eligible'] else '#929AA1'
                        ax.scatter(*point,c=color,s=11,zorder=17)
                        if sample['eligible']:
                            ax.plot(*np.array([origin,point]).T,c=color,lw=.6,alpha=.8,zorder=10)
            description=(f"{result['occlusion_class']}; visible {result['visible_samples']}/{result['eligible_samples']}"
                         if result else 'Observer / target not observed')
            ax.set_title(f'Frame {first+step} | {times[step]:.3f} s\n{description}',fontsize=11)
        handles=[Line2D([0],[0],color=c,lw=4,label=s) for s,c in
            [('Observer','#2675B8'),('Target','#C81F62'),('Blocker','#DB8425'),('Clear ray','#19995A'),('Blocked ray','#CC3838')]]
        axes[0,0].legend(handles=handles,fontsize=7,loc='lower left',ncols=3)
        ax=axes[1,0]
        geometry=geometries[eid]
        if geometry:
            all_points=np.vstack([road_points,geometry['observer'].xy,geometry['target'].xy])
            extent=(all_points.min(axis=0)-5,all_points.max(axis=0)+5)
            draw_map(ax,scenario,proxy,extent)
            for role,color in [('observer','#2675B8'),('target','#C81F62')]:
                t=geometry[role]
                # Break lines at missing source frames.
                cuts=np.flatnonzero(np.diff(t.frames)!=1)+1
                for segment in np.split(np.arange(len(t.frames)),cuts):
                    ax.plot(*t.xy[segment].T,c=color,lw=2,alpha=.85)
                ax.scatter(*t.xy[0],c=color,marker='o',s=32,label=f'{role} start {t.times[0]:.3f} s')
                ax.scatter(*t.xy[-1],c=color,marker='^',s=45,label=f'{role} end {t.times[-1]:.3f} s')
            for region,info in zip(geometry['regions'],row['conflict_regions']):
                ax.add_patch(Patch(np.asarray(region.exterior.coords),facecolor='#E8AE38',edgecolor='#986300',alpha=.55,zorder=9))
                point=region.representative_point()
                ax.text(point.x,point.y,info['region_id'],fontsize=8,zorder=15)
            ax.legend(fontsize=7,loc='lower left')
        else:
            draw_map(ax,scenario,proxy,(road_points.min(axis=0)-5,road_points.max(axis=0)+5))
        gap=f"{row['region_gap_s']:.3f} s" if row['region_gap_s'] is not None else 'not available'
        ax.set_title(f"Complete finite source paths | {row['spatial_relation']}\nRegion gap {gap}; time close {row['temporal_close']}; event association {row['conflict_in_event_context']}",fontsize=11)
        ax=axes[1,1]
        fractions=[]
        outside_t=[];missing_t=[];partial_coverage_t=[]
        for s,time in enumerate(times):
            relation=relations[pair].get(s)
            if relation is None:
                fractions.append(np.nan);missing_t.append(time)
            elif not relation['eligible_samples']:
                fractions.append(np.nan);outside_t.append(time)
            else:
                value=relation['visible_samples']/relation['eligible_samples']
                fractions.append(value)
                if not relation['complete_contour_in_coverage']:
                    partial_coverage_t.append((time,value))
        ax.plot(times,fractions,color='#7C878D',lw=.9,zorder=1)
        for s,value in enumerate(fractions):
            if np.isfinite(value):
                ax.scatter(times[s],value,c='#CC3838' if value==0 else '#19995A',s=18,zorder=3)
        if outside_t:
            ax.scatter(outside_t,[-.11]*len(outside_t),marker='x',color='#D98A19',s=22,label='Outside range/FOV')
        if missing_t:
            ax.scatter(missing_t,[-.20]*len(missing_t),marker='x',color='#6E6589',s=22,label='State not observed')
        if partial_coverage_t:
            ax.scatter(*np.array(partial_coverage_t).T,marker='o',facecolors='none',edgecolors='#D98A19',s=60,label='Partial contour coverage',zorder=7)
        ax.axvspan(row['start_global_time_s'],row['end_global_time_s'],color='#7A95BA',alpha=.13,label='Original any-blocked event')
        for i,t in enumerate(row['emergence_transitions']):
            ax.axvline(t['raw_visible_time_s'],c='#C81F62',ls='--',lw=1.1,label='Raw hidden -> visible' if i==0 else None)
            if t['online_confirmation_time_s'] is not None:
                ax.axvline(t['online_confirmation_time_s'],c='#2675B8',ls=':',lw=1.4,label='Online confirmation' if i==0 else None)
        ax.set(xlabel='Original recording time [s]',ylabel='Visible / eligible contour samples (discrete)',ylim=(-.28,1.12))
        ax.set_xlim(times[0]-.1,times[-1]+.1)
        ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7,loc='best')
        ax.set_title(f"Original event censored L/R: {row['left_censored']}/{row['right_censored']}\nLocal release {row['local_emergence']}; first-emergence data {row['first_emergence_warning_data']}",fontsize=11)
        figure.suptitle(f"{eid} | raw {row['observer_original_id']} -> {row['target_original_id']} ({row['target_class']}) | maneuver {row['maneuver']}\n"
            f"Given-model 2D geometry | {config.sensor_range_m:g} m / {config.sensor_fov_deg:g} deg / center observer | raw ID [CR ID]",fontsize=15)
        filename=directory/f'{eid}.png'
        figure.savefig(filename,dpi=150)
        plt.close(figure)
        audit.append(dict(event_id=eid,source_frames=[first+s for s in steps],
                          original_times_s=[times[s] for s in steps],recomputed_contour_samples=recomputed_samples,
                          saved_visibility_counts_match=True,filename=str(filename.resolve())))
    return audit
