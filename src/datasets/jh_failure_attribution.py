"""Read-only contact and scalar-HOCBF diagnostic algebra; no control mutations."""
from __future__ import annotations
import math
import numpy as np
from shapely.geometry import Point


def angle_difference(a,b):
    return math.atan2(math.sin(a-b),math.cos(a-b))


def local_contact_features(point,center,yaw,length,width,tolerance):
    d=np.asarray(point)-np.asarray(center);c=math.cos(yaw);s=math.sin(yaw)
    x=float(d@np.array([c,s]));y=float(d@np.array([-s,c]))
    distances=dict(front=abs(x-length/2),rear=abs(x+length/2),left=abs(y-width/2),right=abs(y+width/2))
    best=min(distances.values())
    # Allow two adjacent faces at a corner, preserving the raw coordinates.
    faces=[k for k,v in distances.items() if v<=best+tolerance]
    return dict(local_x_m=x,local_y_m=y,nearest_faces=faces,minimum_face_distance_m=best)


def pair_geometry(ego,other,reference_line,cfg):
    """Positions, velocity projections, finite-route corridor and body overlap."""
    phi=ego['yaw'];ep=np.asarray(ego['xy']);op=np.asarray(other['xy'])
    ev=np.asarray(ego['velocity']);ov=np.asarray(other['velocity'])
    axis=np.array([math.cos(phi),math.sin(phi)]);normal=np.array([-axis[1],axis[0]])
    delta=op-ep;rel=ov-ev;long=float(delta@axis);lat=float(delta@normal)
    ds=abs(angle_difference(other['yaw'],phi))
    long_extent=.5*other['length']*abs(math.cos(ds))+.5*other['width']*abs(math.sin(ds))
    lat_extent=.5*other['length']*abs(math.sin(ds))+.5*other['width']*abs(math.cos(ds))
    a_speed=float(np.linalg.norm(ev));b_speed=float(np.linalg.norm(ov))
    motion_valid=min(a_speed,b_speed)>=cfg['minimum_motion_speed_mps']
    direction=abs(math.degrees(angle_difference(math.atan2(ov[1],ov[0]),math.atan2(ev[1],ev[0])))) if motion_valid else None
    route_distance=float(reference_line.distance(Point(op)))
    corridor_limit=.5*(ego['width']+other['width'])+cfg['corridor_extra_margin_m']
    return dict(other_longitudinal_offset_m=long,other_lateral_offset_m=lat,
        relative_velocity_longitudinal_mps=float(rel@axis),relative_velocity_lateral_mps=float(rel@normal),
        rotating_frame_longitudinal_rate_mps=float(rel@axis)+ego['yaw_rate']*lat if ego.get('yaw_rate') is not None else None,
        rotating_frame_lateral_rate_mps=float(rel@normal)-ego['yaw_rate']*long if ego.get('yaw_rate') is not None else None,
        ego_speed_mps=a_speed,other_speed_mps=b_speed,motion_directions_valid=motion_valid,
        motion_direction_difference_deg=direction,proxy_body_direction_difference_deg=math.degrees(ds),
        directions_same=motion_valid and direction<=cfg['same_direction_max_deg'],
        other_centre_behind=long < -cfg['behind_centre_tolerance_m'],
        rear_longitudinal_projection_gap_m=-ego['length']/2-(long+long_extent),
        lateral_projection_gap_m=abs(lat)-(ego['width']/2+lat_extent),
        other_distance_to_original_ego_finite_path_m=route_distance,
        centre_in_shared_geometric_path_corridor=route_distance<=corridor_limit,
        corridor_half_width_sum_m=corridor_limit,
        other_original_path_progress_m=float(reference_line.project(Point(op))),
        ego_original_path_projection_m=float(reference_line.project(Point(ep))))


def following_evidence(rows,ego_faces,other_faces,cfg):
    """Finite geometric evidence only; behind alone can never pass this rule."""
    scope=sum(r['duration_to_next_sample_s'] for r in rows)
    total=sum(r['duration_to_next_sample_s'] for r in rows if r.get('relation_metrics_valid',True))
    valid=sum(r['duration_to_next_sample_s'] for r in rows if r['motion_directions_valid'])
    same=sum(r['duration_to_next_sample_s'] for r in rows if r['directions_same'])
    behind=sum(r['duration_to_next_sample_s'] for r in rows if r['other_centre_behind'])
    corridor=sum(r['duration_to_next_sample_s'] for r in rows if r['centre_in_shared_geometric_path_corridor'])
    direction_fraction=same/valid if valid else None
    enough=valid>=cfg['minimum_following_evidence_s']
    rear_front='rear' in ego_faces and 'front' in other_faces
    candidate=(enough and direction_fraction>=cfg['required_following_fraction'] and
        behind/max(total,1e-12)>=cfg['required_following_fraction'] and
        corridor/max(total,1e-12)>=cfg['required_following_fraction'] and rear_front)
    verdict=('GEOMETRIC_FOLLOWING_CANDIDATE_NOT_VERIFIED_LANE' if candidate else
        'UNKNOWN_INSUFFICIENT_MOVING_DIRECTION_HISTORY' if not enough else
        'SAME_FOLLOWING_CORRIDOR_NOT_CONFIRMED')
    run=longest=0.
    for r in rows:
        aligned=(r.get('relation_metrics_valid',True) and r['directions_same'] and
                 r['other_centre_behind'] and r['centre_in_shared_geometric_path_corridor'])
        run=run+r['duration_to_next_sample_s'] if aligned else 0.
        longest=max(longest,run)
    return dict(following_verdict=verdict,geometric_following_candidate=candidate,
        moving_direction_evidence_s=valid,aligned_direction_fraction_of_valid=direction_fraction,
        behind_fraction_of_window=behind/total if total else None,
        centre_corridor_fraction_of_window=corridor/total if total else None,
        rear_front_face_pair_observed=rear_front,window_sample_span_s=total,
        requested_window_sample_span_s=scope,joint_geometry_observed_duration_s=total,
        unavailable_geometry_duration_s=scope-total,
        ending_joint_corridor_same_direction_span_s=run,longest_joint_corridor_same_direction_span_s=longest,
        map_lane_semantics='UNKNOWN_NO_REGISTERED_MAP')


def hard_feasibility(rows,lower,upper,zero_tolerance=1e-10):
    """Exact one-variable interval plus minimum shared slack, no new QP run.

    Slack lower envelope is convex piecewise linear; all its breakpoints and
    physical endpoints suffice to find the minimum. This does not optimize a
    future controller or change the saved soft-QP result.
    """
    lo=float(lower);hi=float(upper);lower_ids=[];upper_ids=[];zero_bad=[]
    if lo>hi:raise ValueError('Invalid physical acceleration interval')
    for r in rows:
        a=float(r['A']);b=float(r['b']);oid=r.get('original_id','unknown')
        if a>zero_tolerance:
            bound=b/a
            if bound<hi:hi=bound;upper_ids=[oid]
        elif a < -zero_tolerance:
            bound=b/a
            if bound>lo:lo=bound;lower_ids=[oid]
        elif b<0:zero_bad.append(oid)
    feasible=not zero_bad and lo<=hi
    lines=[(0.,0.)]+[(float(r['A']),-float(r['b'])) for r in rows]
    candidates=[float(lower),float(upper)]
    for i,(ai,bi) in enumerate(lines):
        for aj,bj in lines[i+1:]:
            if abs(ai-aj)<=zero_tolerance:continue
            x=(bj-bi)/(ai-aj)
            if lower<=x<=upper:candidates.append(x)
    values=[(max(a*x+b for a,b in lines),x) for x in candidates]
    minimum_slack,best=min(values,key=lambda v:(v[0],abs(v[1])))
    return dict(hard_feasible=feasible,physical_lower_mps2=float(lower),physical_upper_mps2=float(upper),
        hard_required_lower_mps2=lo,hard_required_upper_mps2=hi,
        lower_limiting_original_ids=lower_ids,upper_limiting_original_ids=upper_ids,
        impossible_zero_coefficient_original_ids=zero_bad,minimum_required_shared_slack_mps2=max(0.,minimum_slack),
        minimum_violation_acceleration_mps2=float(best))


def decompose_residual(row,qp_acceleration,actual_acceleration):
    aq=float(row['qp_A_before_actuator']);bq=float(row['qp_b_before_actuator'])
    aa=float(row['A']);ba=float(row['b'])
    initial=bq-aq*qp_acceleration
    acceleration_effect=-aq*(actual_acceleration-qp_acceleration)
    steering_effect=(ba-bq)-(aa-aq)*actual_acceleration
    actual=ba-aa*actual_acceleration
    return dict(qp_raw_residual_mps2=initial,acceleration_limit_residual_change_mps2=acceleration_effect,
        steering_limit_residual_change_mps2=steering_effect,actual_raw_residual_mps2=actual,
        decomposition_error_mps2=actual-(initial+acceleration_effect+steering_effect))


def scalar_soft_optimum(rows,lower,upper,nominal,weight,zero_tolerance=1e-10):
    """Exact scalar soft-QP minimizer by active-envelope segments, not OSQP."""
    lines=[(0.,0.)]+[(float(r['A']),-float(r['b'])) for r in rows]
    cuts={float(lower),float(upper)}
    for i,(a,b) in enumerate(lines):
        for c,d in lines[i+1:]:
            if abs(a-c)>zero_tolerance:
                x=(d-b)/(a-c)
                if lower<x<upper:cuts.add(x)
    cuts=sorted(cuts);candidates=list(cuts)
    for lo,hi in zip(cuts,cuts[1:]):
        middle=(lo+hi)/2;a,b=max(lines,key=lambda z:z[0]*middle+z[1])
        stationary=(nominal-weight*a*b)/(1+weight*a*a)
        if lo<=stationary<=hi:candidates.append(stationary)
    def evaluate(a):
        slack=max(x*a+y for x,y in lines)
        return .5*(a-nominal)**2+.5*weight*slack**2,slack
    best=min(candidates,key=lambda a:evaluate(a)[0]);cost,slack=evaluate(best)
    return dict(analytic_soft_acceleration_mps2=float(best),analytic_soft_slack_mps2=float(slack),analytic_soft_objective=float(cost))


def numeric_barrier(ego,target,a,steering_rate,vehicle,radius,radius_rate,radius_acceleration,epsilon,substeps,p1,p2):
    """Independent RK4 finite differences of the continuous bicycle clearance.

    Uses only the anchor and causal CV target supplied; never calls the analytic
    HOCBF kernel. Negative time is local derivative evaluation, not observation.
    """
    lr=vehicle['wheelbase_m']*vehicle['rear_axle_to_center_fraction'];ratio=vehicle['rear_axle_to_center_fraction']
    initial=np.array([ego.x,ego.y,ego.v,ego.phi,ego.steering],dtype=float)
    def rhs(q):
        x,y,v,phi,delta=q;beta=math.atan(ratio*math.tan(delta))
        return np.array([v*math.cos(phi+beta),v*math.sin(phi+beta),a,v/lr*math.sin(beta),steering_rate])
    def at(t):
        q=initial.copy();dt=t/substeps
        for _ in range(substeps):
            k1=rhs(q);k2=rhs(q+.5*dt*k1);k3=rhs(q+.5*dt*k2);k4=rhs(q+dt*k3)
            q=q+dt*(k1+2*k2+2*k3+k4)/6
        op=np.array([target['x'],target['y']])+np.array([target['vx'],target['vy']])*t+.5*np.array([target.get('ax',0.),target.get('ay',0.)])*t*t
        return float(np.linalg.norm(q[:2]-op)-(radius+radius_rate*t+.5*radius_acceleration*t*t))
    h0=at(0.);hm=at(-epsilon);hp=at(epsilon)
    hd=(hp-hm)/(2*epsilon);hdd=(hp-2*h0+hm)/(epsilon*epsilon)
    return dict(numeric_h_m=h0,numeric_hdot_mps=hd,numeric_hddot_mps2=hdd,
        numeric_cascade_residual_mps2=hdd+(p1+p2)*hd+p1*p2*h0)


def contiguous_groups(rows,index_key='control_index',time_key='original_time_s',dt_key='dt_s',tolerance=1e-7):
    groups=[]
    for row in sorted(rows,key=lambda r:int(r[index_key])):
        if (groups and int(row[index_key])==int(groups[-1][-1][index_key])+1 and
            abs(float(row[time_key])-float(groups[-1][-1][time_key])-float(groups[-1][-1][dt_key]))<=tolerance):
            groups[-1].append(row)
        else:groups.append([row])
    return groups
