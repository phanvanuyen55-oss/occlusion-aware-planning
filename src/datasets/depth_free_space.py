"""Evaluator-side current-frame ideal depth, using the shared opacity/FOV rules.

This is continuous geometric depth, not interpolation between sampled beams.
Only coverage minus conservative first-surface shadows/occupied returns leaves
the sensor. Actor IDs, full bodies behind shadows, velocities and future states
are never included in its public observation.
"""
import math
import numpy as np
from shapely.geometry import GeometryCollection,MultiPoint,Point
from shapely.ops import unary_union

from planning_control.free_space_observation import FreeSpaceObservation,configured_coverage,sensor_signature
from planning_control.occluder_policy import dynamic_occluder_allowed


def _shadow(origin,body,radius,guard):
    body=body.convex_hull
    if body.distance(Point(origin))<=guard:return Point(origin).buffer(2*radius+guard)
    coordinates=np.asarray(body.exterior.coords)[:-1];o=np.asarray(origin)
    angles=np.sort(np.mod(np.arctan2(coordinates[:,1]-o[1],coordinates[:,0]-o[0]),2*math.pi))
    gaps=np.diff(np.r_[angles,angles[0]+2*math.pi]);cut=int(np.argmax(gaps))
    start=float(angles[(cut+1)%len(angles)]);span=2*math.pi-float(gaps[cut])
    if span>=math.pi-1e-6:return Point(origin).buffer(2*radius+guard)
    far=max(radius+guard,float(np.max(np.linalg.norm(coordinates-o,axis=1))))*2/math.cos(span/2)
    ends=[o+far*np.array([math.cos(a),math.sin(a)]) for a in (start,start+span)]
    return MultiPoint(np.vstack((coordinates,ends))).convex_hull


def sense_free_space(observer,background,config,scene_uid,frame,time_s,measurements):
    from datasets.visibility_2d import observer_point
    origin=tuple(map(float,observer_point(observer,config)))
    coverage=configured_coverage(origin,observer.yaw,config)
    guard=max(config.geometry_tolerance_m,config.ray_endpoint_tolerance_m)
    occupied=[]
    for agent in background.values():
        body=agent.body
        if dynamic_occluder_allowed(body.agent_type,config):
            padded=body.polygon.buffer(guard,join_style=2)
            occupied.append(_shadow(origin,padded,config.sensor_range_m,guard))
    # Nonopaque detected objects still supply occupied returns. No hidden
    # nonopaque object's ID/pose is consulted to punch an oracle-shaped hole.
    for d in measurements:
        from shapely.geometry import Polygon
        c,s=math.cos(d.body_yaw),math.sin(d.body_yaw)
        occupied.append(Polygon([(d.x+c*x-s*y,d.y+s*x+c*y) for x,y in
            ((-d.length/2,-d.width/2),(d.length/2,-d.width/2),(d.length/2,d.width/2),(-d.length/2,d.width/2))]).buffer(guard,join_style=2))
    blocked=unary_union(occupied) if occupied else GeometryCollection()
    # Inward erosion is deliberately conservative for EMPTY-space evidence.
    free=coverage.difference(blocked).buffer(-guard)
    if not free.is_valid:raise ArithmeticError('Invalid depth-free geometry; no geometric repair permitted')
    return FreeSpaceObservation(scene_uid,float(time_s),int(frame),origin,float(observer.yaw),
        sensor_signature(config),coverage.wkb_hex,free.wkb_hex)
