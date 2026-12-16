"""Causal future-occupancy interaction cost; no scene/data reader."""
import math,time,os,json
from pathlib import Path
import numpy as np
from shapely import wkt
from shapely.geometry import LineString,Point

PARAMETERS=dict(mode='ADVECTED_HIDDEN_OCCUPANCY_V1',quadrature_points=8,smooth_max_epsilon=1e-8)
def enable(config,paths,risk_config):
    config['conflict_field']=dict(PARAMETERS,paths=paths,
        vru_speed_mps=risk_config['geometry']['vru_speed_nominal_mps'],
        path_radius_m=risk_config['geometry']['vru_corridor_radius_m'])
def support_payload(record):
    # Legal inference geometry, already computed from lawful measurements and
    # issued ego plan. No evaluator object or truth sample crosses this boundary.
    return dict(source_time_s=record['source_time_s'],paths=[dict(path_id=r['path_id'],
        risk_wkt=r['risk_wkt'],conflict_wkt=r['conflict_wkt'],blind_valid=r['blind_valid']) for r in record['path_results']])
def build(options,context,payload,now):
    start=time.perf_counter();samples=options['quadrature_points'];values=[];records=[]
    assert payload['source_time_s']==context['source_time_s']
    by_id={r['path_id']:r for r in payload['paths']}
    for path in options['paths']:
        key=path['path_id'];p=float(context['path_beliefs'][key]);line=LineString(path['points']);r=by_id[key]
        support=line.intersection(wkt.loads(r['risk_wkt']).buffer(options['path_radius_m'])) if r['blind_valid'] else LineString()
        pieces=([support] if support.geom_type=='LineString' else [g for g in getattr(support,'geoms',[]) if g.geom_type=='LineString'])
        pieces=[g for g in pieces if g.length>1e-12];total=sum(g.length for g in pieces)
        points=[]
        for i in range(samples):
            station=(i+.5)*total/samples
            if not pieces:points.append([0.,0.]);continue
            for g in pieces:
                if station<=g.length:break
                station-=g.length
            point=g.interpolate(station);points.append([point.x,point.y])
        speed=options['vru_speed_mps'];vx=speed*math.cos(path['direction_rad']);vy=speed*math.sin(path['direction_rad'])
        age=now-context['source_time_s'];points=np.asarray(points)+[vx*age,vy*age]
        mass=p if total>0 else 0.
        values.extend([mass,*points.ravel()])
        conflict=wkt.loads(r['conflict_wkt']);arrivals=[]
        for point in points:
            ray=LineString([point,point+np.asarray([vx,vy])*3.0]);hit=ray.intersection(conflict)
            arrivals.append(float(Point(point).distance(hit)/speed) if not hit.is_empty else None)
        records.append(dict(path_id=key,belief=p,used_mass=mass,current_support_length_m=total,
            nominal_conflict_intersection_time_s=arrivals,
            points_xy=points.tolist(),velocity_xy=[vx,vy],quadrature_weight=1/samples))
    record=dict(source_time_s=now,information_time_s=context['source_time_s'],paths=records,
        construction_wall_s=time.perf_counter()-start,belief_prediction='CURRENT_BELIEFS_HELD_OVER_HORIZON',
        no_future_observation_assumed=True)
    # This record is persisted before any speed-reference/NLP failure can occur.
    log=Path(os.environ.get('PEERJ_RUN_OUTPUT','.'))/'field_builds.jsonl'
    with log.open('a',encoding='utf-8') as stream:stream.write(json.dumps(record,separators=(',',':'))+'\n')
    return np.asarray(values),record
def symbolic(ca,options,parameters,x,y,tau):
    s=options['quadrature_points'];stride=1+2*s;maximum=0.;eps=options['smooth_max_epsilon']
    for j,path in enumerate(options['paths']):
        at=j*stride;p=parameters[at];speed=options['vru_speed_mps']
        vx=speed*math.cos(path['direction_rad']);vy=speed*math.sin(path['direction_rad'])
        value=0.
        for i in range(s):
            qx=parameters[at+1+2*i]+vx*tau;qy=parameters[at+2+2*i]+vy*tau
            value+=ca.exp(-.3*ca.sqrt((x-qx)**2+(y-qy)**2+1e-3))/s
        value*=p
        maximum=.5*(maximum+value+ca.sqrt((maximum-value)**2+eps**2)-eps)
    return maximum
def numeric(options,record,x,y,tau):
    maximum=0.;eps=options['smooth_max_epsilon']
    for path in record['paths']:
        points=np.asarray(path['points_xy'])+np.asarray(path['velocity_xy'])*tau
        value=path['used_mass']*float(np.exp(-.3*np.sqrt(np.sum((points-[x,y])**2,axis=1)+1e-3)).mean())
        maximum=.5*(maximum+value+math.sqrt((maximum-value)**2+eps**2)-eps)
    return maximum
