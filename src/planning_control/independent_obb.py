"""Independent numerical OBB audit: no Shapely or production corner/ray calls.

Counterclockwise axes/half extents, separating axes, convex polygon clipping,
point/segment distance and a finite local-coordinate slab ray test.
"""
from __future__ import annotations
import math
import numpy as np


def vertices(center,yaw,length,width):
    x,y=map(float,center);c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[x+c*a-s*b,y+s*a+c*b] for a,b in
        ((-length/2,-width/2),(length/2,-width/2),(length/2,width/2),(-length/2,width/2))])


def signed_area(p):
    p=np.asarray(p,dtype=float)
    if len(p)<3:return 0.
    # Translate first: robust for large projected world coordinates.
    q=p-p[0]
    return float(sum(q[i,0]*q[(i+1)%len(q),1]-q[i,1]*q[(i+1)%len(q),0] for i in range(len(q)))/2)


def cross(a,b):return float(a[0]*b[1]-a[1]*b[0])


def separating_axes(a,b,tolerance=1e-12):
    a,b=np.asarray(a),np.asarray(b);overlaps=[]
    for p in (a,b):
        for start,end in zip(p,np.roll(p,-1,axis=0)):
            d=end-start;n=np.array([-d[1],d[0]])/np.linalg.norm(d)
            aa=a@n;bb=b@n
            overlaps.append(float(min(max(aa),max(bb))-max(min(aa),min(bb))))
    return dict(closed_intersection=min(overlaps)>=-tolerance,minimum_axis_overlap_m=min(overlaps))


def convex_intersection(subject,clip,tolerance=1e-12):
    poly=[np.array(p,dtype=float) for p in subject]
    clip=np.asarray(clip,dtype=float)
    if signed_area(clip)<0:clip=clip[::-1]
    for a,b in zip(clip,np.roll(clip,-1,axis=0)):
        if not poly:break
        output=[];old=poly[-1];cs=cross(b-a,old-a)
        for new in poly:
            ce=cross(b-a,new-a);inside_new=ce>=-tolerance;inside_old=cs>=-tolerance
            if inside_new!=inside_old:
                den=cs-ce
                if abs(den)>1e-20:output.append(old+(new-old)*(cs/den))
            if inside_new:output.append(new)
            old=new;cs=ce
        poly=output
    dedup=[]
    for q in poly:
        if not dedup or np.linalg.norm(q-dedup[-1])>1e-12:dedup.append(q)
    if len(dedup)>1 and np.linalg.norm(dedup[0]-dedup[-1])<1e-12:dedup.pop()
    return np.array(dedup).reshape((-1,2))


def point_segment_distance(p,a,b):
    d=b-a;t=float(np.clip((p-a)@d/(d@d),0,1))
    return float(np.linalg.norm(p-a-t*d))


def compare(a,b,collision_area_tolerance=1e-6):
    a,b=np.asarray(a),np.asarray(b);sat=separating_axes(a,b)
    intersection=convex_intersection(a,b);area=abs(signed_area(intersection))
    gap=0. if sat['closed_intersection'] else min(point_segment_distance(p,x,y)
        for source,other in ((a,b),(b,a)) for p in source for x,y in zip(other,np.roll(other,-1,axis=0)))
    return dict(**sat,intersection_area_m2=area,intersection_vertices=intersection.tolist(),
        minimum_outline_distance_m=gap,template_overlap=area>collision_area_tolerance)


def finite_slab_interval(origin,endpoint,center,yaw,length,width,*,erosion=1e-7,endpoint_tolerance=1e-6,minimum_length=1e-6):
    origin=np.asarray(origin,dtype=float);endpoint=np.asarray(endpoint,dtype=float)
    ray=endpoint-origin;distance=float(np.linalg.norm(ray))
    if distance<=2*endpoint_tolerance:return None
    c,s=math.cos(yaw),math.sin(yaw);delta=origin-np.asarray(center)
    q=np.array([c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1]])
    d=np.array([c*ray[0]+s*ray[1],-s*ray[0]+c*ray[1]])
    half=np.array([length/2-erosion,width/2-erosion])
    if min(half)<=0:return None
    lo=endpoint_tolerance/distance;hi=1-lo
    for position,direction,extent in zip(q,d,half):
        if abs(direction)<1e-15:
            if abs(position)>extent:return None
        else:
            ts=sorted(((-extent-position)/direction,(extent-position)/direction))
            lo=max(lo,ts[0]);hi=min(hi,ts[1])
            if hi<lo:return None
    start,end=lo*distance,hi*distance
    return (float(start),float(end)) if end-start>minimum_length else None
