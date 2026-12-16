"""Offline geometry/forecast checks; never imported by the online controller."""
from __future__ import annotations
import math
import numpy as np
import shapely
from planning_control.jh_legacy_geometry import rectangle_vertices


def sample_candidate(candidate, grid_dt=.1, sample_dt=.01):
    q=np.asarray(candidate['states'],dtype=float)
    horizon=(len(q)-1)*grid_dt
    offsets=np.arange(int(round(horizon/sample_dt))+1,dtype=float)*sample_dt
    knots=np.arange(len(q))*grid_dt
    # This is interpolation of saved reference knots, not a new physics rollout.
    out=np.column_stack([np.interp(offsets,knots,q[:,j]) for j in range(4)])
    out[:,3]=np.interp(offsets,knots,np.unwrap(q[:,3]))
    return offsets,out


def polygons(states,length,width):
    q=np.asarray(states,dtype=float)
    return shapely.polygons(rectangle_vertices(q[:,0],q[:,1],q[:,3],length,width))


def cv_states(prediction,offsets):
    d=prediction;t=np.asarray(offsets)
    return np.column_stack((d['x']+d['vx']*t,d['y']+d['vy']*t,
        np.full(len(t),math.hypot(d['vx'],d['vy'])),np.full(len(t),d['body_yaw'])))


def contacts(a,b,offsets,*,area_tolerance=1e-6):
    gaps=np.asarray(shapely.distance(a,b),dtype=float)
    areas=np.asarray(shapely.area(shapely.intersection(a,b)),dtype=float)
    valid=np.isfinite(gaps)&np.isfinite(areas)
    hit=valid&(gaps<=1e-10)&(areas>area_tolerance)
    indices=np.flatnonzero(hit)
    return dict(valid_samples=int(valid.sum()),minimum_gap_m=float(np.min(gaps[valid])) if valid.any() else None,
        first_overlap_offset_s=float(offsets[indices[0]]) if len(indices) else None,
        first_overlap_area_m2=float(areas[indices[0]]) if len(indices) else None,
        overlap_samples=int(hit.sum()),gaps=gaps,areas=areas,hit=hit)


def verify_payload(plan,packet,target_id='293'):
    """Reconstruct the actual slot ordering and causal current CV numerically."""
    selected=plan['nlp_selected_predictions'];payload=plan['nlp_prediction_payload']
    index=next(i for i,d in enumerate(selected) if d['original_id']==target_id)
    d=selected[index];time=float(plan['source_time_s'])
    assert abs(packet['source_time_s']-time)<1e-8
    estimate=next(t for t in packet['tracks'] if t['last_measurement']['original_id']==target_id)
    measured=estimate['last_measurement'];age=time-measured['measurement_time_s']
    assert age>=-1e-8
    assert d['last_measurement_time_s']==measured['measurement_time_s']
    for key in ('length','width','body_yaw','vx','vy'):
        assert abs(d[key]-measured[key])<1e-10,(key,d[key],measured[key])
    xy=np.array([measured['x']+measured['vx']*age,measured['y']+measured['vy']*age])
    assert np.max(abs(xy-[d['x'],d['y']]))<1e-9
    assert payload['enabled'] and plan['nlp_capacity']==8 and payload['mask'][index]==1
    n=len(payload['x_m'][index]);dt=payload['grid_dt_s'];offsets=np.arange(1,n+1)*dt
    assert abs(payload['first_prediction_offset_s']-dt)<1e-12
    expected=xy+offsets[:,None]*np.array([d['vx'],d['vy']])
    actual=np.column_stack((payload['x_m'][index],payload['y_m'][index]))
    error=float(np.max(abs(actual-expected)));assert error<1e-9,error
    # Geometry dimensions and IDs remain metadata; the graph schema contains
    # only one enable bit, masks and centre x/y series, NOT shape constraints.
    return dict(slot_index_zero_based=index,slot_mask=payload['mask'][index],
        last_measurement_time_s=measured['measurement_time_s'],measurement_age_s=age,
        payload_max_error_m=error,current_state_error_m=float(np.linalg.norm(xy-[d['x'],d['y']])),
        length_m=d['length'],width_m=d['width'],body_yaw_proxy_rad=d['body_yaw'],
        dimensions_consumed_by_nlp=False,id_binding='ORDERED_SLOT_METADATA',prediction=d)


def independent_execution_step(row,vehicle):
    before=row['before_state'];a=row['actual_acceleration_mps2'];delta=row['actual_steering_rad'];dt=row['dt_s']
    beta=math.atan(vehicle['rear_axle_to_center_fraction']*math.tan(delta))
    v=float(np.clip(before['v']+a*dt,0.,vehicle['maximum_speed_mps']))
    rate=v/(vehicle['wheelbase_m']*vehicle['rear_axle_to_center_fraction'])*math.sin(beta)
    phi=before['phi']+rate*dt
    expected=dict(x=before['x']+v*math.cos(phi+beta)*dt,y=before['y']+v*math.sin(phi+beta)*dt,
        v=v,phi=phi,slip_angle=beta,a=a,steering=delta,omega=rate)
    error=max(abs(value-row['after_state'][key]) for key,value in expected.items())
    assert error<1e-9,error
    assert vehicle['minimum_acceleration_mps2']-1e-9<=a<=vehicle['maximum_acceleration_mps2']+1e-9
    assert abs(delta)<=vehicle['maximum_steering_rad']+1e-9
    assert abs(delta-before['steering'])<=vehicle['maximum_steering_rate_rad_s']*dt+1e-8
    return error


def scalar_soft_cost(plan,prediction,weight):
    """Independent value of this actor's additive point potential, both branches."""
    total=0.
    for candidate in plan['candidates']:
        q=np.asarray(candidate['states']);offsets=np.arange(1,len(q))*plan['grid_dt_s']
        xy=np.column_stack((prediction['x']+prediction['vx']*offsets,prediction['y']+prediction['vy']*offsets))
        distance=np.sqrt(np.sum((q[1:,:2]-xy)**2,axis=1)+1e-3)
        total+=float(np.sum(weight*10.*np.exp(-.5*distance)))
    return total
