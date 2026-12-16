"""Chapter 3 equations, isolated from scene readers and background truth.

Only ControllerInput, a permitted static XY guide, frozen hypothetical crossing
paths and an already-issued ego plan enter this module. It cannot query CSVs,
future actors, visibility truth labels or event times. The old398 implementation
is deliberately untouched: its capped/piecewise formulas differ from the draft.
"""
from __future__ import annotations
from dataclasses import asdict
import gzip
import json
import math
import time
import numpy as np
from shapely import contains_xy, distance, points
from shapely.geometry import GeometryCollection, LineString, Point, Polygon
from shapely.ops import substring, unary_union
from three.belief.geometric_prior import GeometricPriorConfig, GeometricPriorEstimator
from planning_control.occluder_policy import dynamic_occluder_allowed,ORIGINAL_OPAQUE_CLASSES
from planning_control.perception_coverage import (is_union,coverage_origin,coverage_polygon,circular_occlusion_shadow)


def sigmoid(x):
    return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))


def paper_update(prior,evidence,previous,dt,valid,config):
    """Draft(39)--(41), no belief cap, prior regression or repeated odds fusion."""
    if dt<0 or not all(math.isfinite(x) for x in (prior,evidence,previous,dt)):
        raise ValueError(f'Invalid Bayesian update inputs: prior={prior}, evidence={evidence}, previous={previous}, dt={dt}')
    lr=math.exp(config['lambda_e']*max(0.,evidence-config['evidence_threshold']))
    posterior=lr*prior/(lr*prior+1-prior)
    decayed=2**(-dt/config['half_life_s'])*previous
    return dict(likelihood_ratio=lr,instantaneous_posterior=posterior,decayed_memory=decayed,
                final_belief=max(posterior,decayed) if valid else 0.)


def validate_planner_risk(context,now,*,max_age_s=.061):
    allowed={'source_time_s','update_id','final_belief','evidence_max','path_beliefs','strongest_source'}
    if set(context) not in (allowed,allowed|{'valid_hidden_path_ids'}):raise ValueError('Risk interface whitelist violation')
    if not 0<=context['final_belief']<=1 or not 0<=context['evidence_max']<=1:
        raise ValueError('Risk input outside unit interval')
    if context['source_time_s']>now+1e-7 or now-context['source_time_s']>max_age_s:
        raise ValueError('Future/stale risk update; no fixed-risk fallback')
    if context['path_beliefs'] and abs(max(context['path_beliefs'].values())-context['final_belief'])>1e-10:
        raise ValueError('Path max aggregation mismatch')
    if 'valid_hidden_path_ids' in context:
        ids=context['valid_hidden_path_ids'];beliefs=context['path_beliefs']
        if not isinstance(ids,list) or any(not isinstance(key,str) for key in ids) or len(set(ids))!=len(ids):
            raise ValueError('Invalid geometry-valid hidden path IDs')
        if any(key not in beliefs for key in ids):raise ValueError('Unknown hidden conflict path')
        if not all(math.isfinite(float(v)) and 0<=v<=1 for v in beliefs.values()):
            raise ValueError('Nonfinite/out-of-range path belief')
        if any(v>0 and key not in ids for key,v in beliefs.items()):
            raise ValueError('Positive hidden belief without valid geometry')
        if not all(math.isfinite(float(context[key])) for key in ('source_time_s','final_belief','evidence_max')):
            raise ValueError('Nonfinite backup risk context')


def box(x,y,yaw,length,width):
    c,s=math.cos(yaw),math.sin(yaw)
    return Polygon([(x+c*a-s*b,y+s*a+c*b) for a,b in
                    ((-length/2,-width/2),(length/2,-width/2),(length/2,width/2),(-length/2,width/2))])


def area_domain(geometry):
    """Remove zero-area debris before boundary-distance evidence queries."""
    return geometry.buffer(0)


def frozen_crossings(route,config):
    """Explicit artificial bidirectional strips, never taken from a VRU track."""
    result=[];g=config['geometry']
    for i,s in enumerate(np.arange(g['first_station_m'],route.length,g['station_spacing_m'])):
        a=np.array(route.point(max(0.,s-.5)));b=np.array(route.point(min(route.length,s+.5)))
        unit=(b-a)/np.linalg.norm(b-a);normal=np.array([-unit[1],unit[0]])
        center=np.array(route.point(s));half=g['crossing_half_length_m']
        ends=[center-half*normal,center+half*normal]
        for sign in (1,-1):
            xy=ends if sign==1 else ends[::-1]
            result.append(dict(path_id=f'HYP{i:02d}_{"plus" if sign==1 else "minus"}',
                guide_station_m=float(s),points=[list(map(float,p)) for p in xy],
                direction_rad=math.atan2(sign*normal[1],sign*normal[0]),
                provenance='ARTIFICIAL_TRANSVERSE_STATIC_GUIDE_HYPOTHESIS_NOT_VRU_TRUTH'))
    return result


class PaperRiskInference:
    def __init__(self,config,paths,visibility_config):
        self.config=config;self.paths=paths;self.visibility_config=visibility_config
        self.geo=GeometricPriorEstimator(GeometricPriorConfig(**config['geometric_prior']))
        self.previous={p['path_id']:0. for p in paths};self.history={}
        self.last_time=None;self.records=[];self.latest=None
        self.lines={p['path_id']:LineString(p['points']) for p in paths}
        self.strips={k:l.buffer(config['geometry']['vru_corridor_radius_m'],cap_style=2) for k,l in self.lines.items()}
        self.roi=unary_union(list(self.strips.values()))
        self.field_grids={}
        for k,strip in self.strips.items():
            lo,bo,hi,to=strip.bounds;res=config['geometry']['grid_resolution_m']
            xx,yy=np.meshgrid(np.arange(lo+res/2,hi,res),np.arange(bo+res/2,to,res))
            keep=contains_xy(strip,xx,yy)
            self.field_grids[k]=(xx[keep],yy[keep])

    def _kinematics(self,d):
        """Backward differences only; never differentiate across an interruption."""
        h=self.history.setdefault(d.key,[])
        if h and d.measurement_time_s<=h[-1].measurement_time_s+1e-9:
            raise ValueError('Repeated or noncausal measurement in evidence')
        h.append(d);cfg=self.config;maxgap=cfg['maximum_derivative_gap_s']
        out=dict(namespace=d.namespace,original_id=d.original_id,agent_type=d.agent_type,
            measurement_time_s=d.measurement_time_s,history_count=len(h),history_used=[asdict(x) for x in h[-3:]],
            acceleration_valid=False,jerk_valid=False,a_long=0.,a_lat=0.,jerk=0.,kinematic_score=0.,
            response_direction_rad=None,quality='HISTORY_INSUFFICIENT')
        if len(h)<2:return out
        last=h[-2];dt=d.measurement_time_s-last.measurement_time_s
        if dt>maxgap+1e-8:out['quality']='OBSERVATION_GAP_RESET';return out
        v=np.array([d.vx,d.vy]);norm=float(np.linalg.norm(v))
        if norm<cfg['minimum_direction_speed_mps']:
            out['quality']='LOW_SPEED_DIRECTION_UNRELIABLE';return out
        u=v/norm;a=(v-np.array([last.vx,last.vy]))/dt
        al=float(a@u);at=float(a@np.array([-u[1],u[0]]))
        out.update(acceleration_valid=True,a_long=al,a_lat=at,dt_s=dt,quality='ACCELERATION_ONLY')
        if np.linalg.norm(a)>cfg['minimum_response_acceleration_mps2']:
            out['response_direction_rad']=math.atan2(a[1],a[0])
        if len(h)>=3:
            old=h[-3];pdt=last.measurement_time_s-old.measurement_time_s
            pv=np.array([last.vx,last.vy]);pn=float(np.linalg.norm(pv))
            if pdt<=maxgap+1e-8 and pn>=cfg['minimum_direction_speed_mps']:
                pa=float(((pv-np.array([old.vx,old.vy]))/pdt)@(pv/pn))
                out.update(jerk=(al-pa)/dt,jerk_valid=True,quality='CAUSAL_ACCELERATION_AND_JERK')
        e=cfg['abnormal_evidence']
        out['brake_score']=sigmoid(e['k_brake']*(max(0.,-al)-e['brake_threshold']))
        out['jerk_score']=sigmoid(e['k_jerk']*(abs(out['jerk'])-e['jerk_threshold'])) if out['jerk_valid'] else 0.
        out['lateral_score']=sigmoid(e['k_lat']*(abs(at)-e['lat_threshold']))
        weights=[e['weight_brake'],e['weight_jerk'],e['weight_lat']]
        out['kinematic_score']=sum(w*out[n] for w,n in zip(weights,['brake_score','jerk_score','lateral_score']))/sum(weights)
        return out

    def _prediction_corridor(self,packet,previous_plan):
        e=packet.ego;g=self.config['geometry'];used=None
        if (previous_plan is not None and previous_plan.get('candidates')
                and previous_plan.get('selected_candidate_id') is not None):
            # Already-issued causal plan only, shifted by its actual age.
            age=packet.source_time_s-previous_plan['source_time_s'];dt=previous_plan['grid_dt_s']
            allq=previous_plan['candidates'][previous_plan['selected_candidate_id']]['states']
            q=[r for i,r in enumerate(allq) if i*dt>=age-1e-7]
            used=previous_plan['plan_index']
        else:
            psi=e.phi+e.slip_angle
            q=[[e.x+e.v*t*math.cos(psi),e.y+e.v*t*math.sin(psi),e.v,psi]
               for t in np.arange(0,g['prediction_horizon_s']+1e-8,g['ego_sweep_dt_s'])]
        footprints=[box(e.x,e.y,e.phi,e.length,e.width)]
        footprints.extend(box(r[0],r[1],r[3],e.length,e.width) for r in q)
        return unary_union(footprints),used,q

    def update(self,packet,previous_plan=None,phase='runtime'):
        now=packet.source_time_s
        if self.last_time is not None and abs(now-self.last_time)<1e-8:
            return self.latest  # repeated control calls do not consume evidence twice
        if self.last_time is not None and now<self.last_time:raise ValueError('Risk clock went backward')
        start=time.perf_counter();dt=0. if self.last_time is None else now-self.last_time
        ds=packet.current_measurements
        if len({d.key for d in ds})!=len(ds):raise ValueError('Duplicate evidence identities')
        for d in ds:
            if abs(d.measurement_time_s-now)>1e-7 or d.scene_uid!=packet.scene_uid:
                raise ValueError('Only current ideal visible measurements are evidence')
        kin=[self._kinematics(d) for d in ds]
        e=packet.ego;g=self.config['geometry'];vconf=self.visibility_config
        if is_union(vconf):
            sensor_origin=coverage_origin(e,vconf)
            sector=coverage_polygon(sensor_origin,e.phi,vconf)
        else:
            # Exact historical construction, including its96-point arc.
            angles=np.linspace(e.phi-math.radians(vconf.sensor_fov_deg)/2,e.phi+math.radians(vconf.sensor_fov_deg)/2,96)
            sector=Polygon([(e.x,e.y)]+[(e.x+vconf.sensor_range_m*math.cos(a),e.y+vconf.sensor_range_m*math.sin(a)) for a in angles])
        occupied=[];shadows=[];shadow_sources=[]
        # Adaptation of two/scenario_builder.py:_build_occlusion_shadow: legal
        # visible polygons only, multiple occluders, no hidden occupancy query.
        for d in ds:
            poly=box(d.x,d.y,d.body_yaw,d.length,d.width);occupied.append(poly)
            # All observed physical footprints still leave free space. Only
            # configured opaque classes cast a shadow beyond that footprint.
            if not dynamic_occluder_allowed(d.agent_type,vconf):continue
            if is_union(vconf):
                shadow=circular_occlusion_shadow(poly,sensor_origin,sector,vconf.sensor_range_m)
                if not shadow.is_empty:
                    shadows.append(shadow)
                    shadow_sources.append(dict(original_id=d.original_id,namespace=d.namespace,agent_type=d.agent_type))
                continue
            clip=poly.intersection(sector)
            if clip.is_empty or clip.geom_type!='Polygon':continue
            vertices=list(clip.exterior.coords)[:-1]
            values=[(math.atan2(math.sin(math.atan2(y-e.y,x-e.x)-e.phi),math.cos(math.atan2(y-e.y,x-e.x)-e.phi)),(x,y)) for x,y in vertices]
            if len(values)<2:continue
            amin,pmin=min(values);amax,pmax=max(values)
            far=lambda a:(e.x+vconf.sensor_range_m*math.cos(e.phi+a),e.y+vconf.sensor_range_m*math.sin(e.phi+a))
            shadow=Polygon([pmin,pmax,far(amax),far(amin)]).buffer(0)
            shadows.append(shadow.intersection(sector).difference(poly))
            shadow_sources.append(dict(original_id=d.original_id,namespace=d.namespace,agent_type=d.agent_type))
        occ=unary_union(occupied);hidden=unary_union(shadows)
        visible=sector.difference(unary_union([occ,hidden]))
        blind=self.roi.difference(occ).difference(visible)
        corridor,planid,q=self._prediction_corridor(packet,previous_plan)
        rows=[];ev=self.config['abnormal_evidence'];field=self.config['field']
        for path in self.paths:
            key=path['path_id'];line=self.lines[key];strip=self.strips[key]
            conflict=corridor.intersection(strip);effective=GeometryCollection();risk=GeometryCollection()
            if not conflict.is_empty:
                # Projection bounds of the real intersection, not infinite lines.
                hull=conflict.convex_hull
                coords=list(hull.exterior.coords) if hull.geom_type=='Polygon' else list(hull.coords)
                ss=[line.project(Point(p)) for p in coords]
                lo=max(0.,min(ss)-g['vru_speed_max_mps']*g['prediction_horizon_s']);hi=min(line.length,max(ss))
                if hi>lo:
                    # Area domains may otherwise retain isolated touching lines
                    # inside a GeometryCollection, whose boundary is undefined.
                    # buffer(0) keeps polygonal area and removes zero-area debris.
                    effective=area_domain(substring(line,lo,hi).buffer(g['vru_corridor_radius_m'],cap_style=2).intersection(strip).difference(occ))
                    risk=area_domain(effective.intersection(blind))
            ea=float(effective.area);ra=float(risk.area)
            valid=ea>=self.geo.config.area_threshold and not risk.is_empty and ra>0.
            rho=self.geo.compute_geometric_occlusion_ratio(ra,ea)
            prior=self.geo.compute_prior(rho) if ea>=self.geo.config.area_threshold else 0.
            individual=[]
            for d,k in zip(ds,kin):
                pos=Point(d.x,d.y)
                dc=float(pos.distance(conflict)) if not conflict.is_empty else None
                dr=float(pos.distance(risk.boundary)) if not risk.is_empty else None
                response=k['response_direction_rad']
                eta=max(0.,math.cos(response-path['direction_rad'])) if response is not None else 0.
                spatial=eta*math.exp(-dc*dc/(2*ev['sigma_corridor']**2)-dr*dr/(2*ev['sigma_boundary']**2)) if valid else 0.
                individual.append(dict(namespace=d.namespace,original_id=d.original_id,
                    kinematic_score=k['kinematic_score'],distance_to_collision_m=dc,distance_to_risk_boundary_m=dr,
                    direction_cosine_positive=eta,spatial_score=spatial,evidence=k['kinematic_score']*spatial))
            best=max(individual,key=lambda x:x['evidence']) if individual else None
            evidence=best['evidence'] if best else 0.
            prev=self.previous[key];upd=paper_update(prior,evidence,prev,dt,valid,self.config)
            self.previous[key]=upd['final_belief']
            xx,yy=self.field_grids[key];mask=contains_xy(risk,xx,yy)
            xy=points(xx,yy);dp=distance(xy,line);dc=distance(xy,conflict)
            # Transparent arrival estimate from CURRENT ego CV / potential speed,
            # not measured VRU state. No prior adapter's zero-arrival placeholder.
            ego_arrival=Point(e.x,e.y).distance(conflict)/max(e.v,g['arrival_ego_speed_floor_mps']) if not conflict.is_empty else 0.
            tv=distance(xy,conflict)/g['vru_speed_nominal_mps'] if not conflict.is_empty else np.zeros_like(xx)
            raw=mask*np.exp(-dp**2/(2*field['sigma_reach']**2)-dc**2/(2*field['sigma_conf']**2)-(ego_arrival-tv)**2/(2*field['sigma_time']**2)) if valid else np.zeros_like(xx)
            maximum=float(max(raw,default=0.));normalized=raw/(maximum+field['epsilon'])
            rows.append(dict(path_id=key,effective_area_m2=ea,risk_area_m2=ra,rho=rho,geometric_prior=prior,
                effective_valid=ea>=self.geo.config.area_threshold,blind_valid=valid,previous_final=prev,
                evidence_max=evidence,strongest_source=best['original_id'] if best and evidence>0 else None,
                individual_evidence=individual,**upd,effective_wkt=effective.wkt,risk_wkt=risk.wkt,
                conflict_wkt=conflict.wkt,field_grid_sample_count=len(xx),field_mask_count=int(sum(mask)),
                field_raw_max=maximum,implicit_field_max=float(max(normalized,default=0.))*upd['final_belief'],
                implicit_field_integral=float(sum(normalized))*g['grid_resolution_m']**2*upd['final_belief']))
        final=max([r['final_belief'] for r in rows],default=0.);best=max(rows,key=lambda r:r['evidence_max']) if rows else None
        self.latest=dict(source_time_s=now,update_id=len(self.records),final_belief=final,
            evidence_max=best['evidence_max'] if best else 0.,path_beliefs=dict(self.previous),
            strongest_source=best['strongest_source'] if best else None)
        row=dict(scene_uid=packet.scene_uid,phase=phase,update_id=len(self.records),source_time_s=now,dt_s=dt,
            ego_state=asdict(e),source_left_analysis_sample_index=packet.source_left_frame,
            current_measurements=[asdict(d) for d in ds],kinematics=kin,
            dynamic_occluder_classes=list(getattr(vconf,'occluder_classes',ORIGINAL_OPAQUE_CLASSES)),
            dynamic_shadow_sources=shadow_sources,
            evidence_set_count=len(ds),prediction_plan_index=planid,ego_prediction_states=q,
            ego_collision_corridor_wkt=corridor.wkt,blind_region_wkt=blind.wkt,
            path_results=rows,planner_context=dict(self.latest),final_belief=final,
            evidence_max=self.latest['evidence_max'],strongest_source=self.latest['strongest_source'],
            valid_path_count=sum(r['blind_valid'] for r in rows),inference_wall_s=time.perf_counter()-start)
        if is_union(vconf):
            row.update(sensor_coverage_mode='sector_union',sensor_origin_xy=list(sensor_origin),
                sensor_coverage_wkt=sector.wkt,visible_free_region_wkt=visible.wkt,
                observed_occupied_region_wkt=occ.wkt,observed_occlusion_shadow_wkt=hidden.wkt,
                out_of_coverage_roi_wkt=self.roi.difference(sector).wkt,
                in_coverage_blind_roi_wkt=blind.intersection(sector).wkt,
                geometry_source='Current lawful observations only; no hidden truth geometry')
        self.records.append(row);self.last_time=now
        return self.latest

    def planner_context(self):
        if self.latest is None:raise ValueError('No initialized causal risk; no .25 fallback')
        return dict(self.latest)

    def save(self,out):
        from scripts.audit_jh_original_scenes import save_csv,clean
        with gzip.open(out/'risk_inputs_and_updates.jsonl.gz','wt',encoding='utf-8') as f:
            for r in self.records:f.write(json.dumps(clean(r),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        summaries=[];paths=[];evidence=[]
        for r in self.records:
            head={k:r[k] for k in ('scene_uid','phase','update_id','source_time_s','dt_s','final_belief','evidence_max','strongest_source','valid_path_count','evidence_set_count','inference_wall_s')}
            summaries.append(head)
            for p in r['path_results']:
                paths.append({**head,**{k:v for k,v in p.items() if not k.endswith('_wkt') and k!='individual_evidence'}})
                for item in p['individual_evidence']:evidence.append(dict(scene_uid=r['scene_uid'],update_id=r['update_id'],source_time_s=r['source_time_s'],path_id=p['path_id'],**item))
        save_csv(out/'risk_update_summary.csv',summaries,rename=False)
        save_csv(out/'path_belief_updates.csv',paths,rename=False)
        save_csv(out/'evidence_by_visible_participant.csv',evidence,rename=False)
