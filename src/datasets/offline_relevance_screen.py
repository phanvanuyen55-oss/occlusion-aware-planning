"""Offline-only conservative broad/narrow phase for lawful shared occupancies.

Not imported by online planners. No scene, raw CSV, object lifetime, risk or
special-role ID input. Every skip has a whole-time-interval separation proof.
"""
from __future__ import annotations
import math
import time
import numpy as np
import shapely
from shapely.geometry import Point
from planning_control.jh_legacy_geometry import rectangle_vertices


def path_length_bound(v0,t,amax,vmax,integration_step_s):
    """Any steering: displacement <= travelled length. Includes Euler excess."""
    if v0<0 or amax<=0 or vmax<=0 or integration_step_s<=0:
        raise ValueError('Invalid physical envelope parameters')
    t=np.asarray(t,float)
    if np.any(t<0):raise ValueError('Negative prediction time')
    limit=max(vmax,v0)  # Initial overspeed is reported, never silently clipped.
    cap=max(0.,(limit-v0)/amax)
    first=np.minimum(t,cap)
    return v0*first+.5*amax*first**2+limit*np.maximum(t-cap,0.)+amax*integration_step_s*t


class IntervalGeometryCache:
    """Lazy per-cycle geometry from package arrays; no re-prediction or truth."""
    def __init__(self,package,fine_step_s):
        self.package=package;self.step=fine_step_s;self.store={}
        n=round(package.grid_dt_s/fine_step_s)
        if n<1 or abs(n*fine_step_s-package.grid_dt_s)>1e-9:
            raise ValueError('Fine grid must divide the unchanged prediction grid')
        self.subdivisions=n
        self.fine_times=np.arange(package.step_count*n+1)*fine_step_s
        q=np.arange(len(self.fine_times));self.lo=np.minimum(q//n,package.step_count)
        self.hi=np.minimum(self.lo+1,package.step_count);self.alpha=(q%n)/n
        self.build_s=0.;self.read_s=0.;self.misses=0;self.hits=0

    def get(self,j):
        start=time.perf_counter()
        if j in self.store:
            self.hits+=1;value=self.store[j];self.read_s+=time.perf_counter()-start;return value
        self.misses+=1;a=self.package.actors[j]
        if not a.geometry_valid:
            value=None
        else:
            c=self.package.obb_corners_xy[j]
            # With the frozen constant-yaw CV, the hull of both endpoint OBBs
            # is exactly their complete translated spatial sweep on an interval.
            endpoints=np.concatenate((c[:-1],c[1:]),axis=1)
            sweeps=shapely.convex_hull(shapely.multipoints(endpoints))
            fine=c[self.lo]*(1-self.alpha[:,None,None])+c[self.hi]*self.alpha[:,None,None]
            polygons=shapely.polygons(fine)
            value=(sweeps,polygons)
        self.store[j]=value;self.build_s+=time.perf_counter()-start
        return value


class ScreenContext:
    """All motion directions allowed. Old unregistered corridor is NOT a cull."""
    def __init__(self,packet,package,vehicle,settings):
        start=time.perf_counter();self.packet=packet;self.package=package;self.settings=settings
        self.center=Point(packet.ego.x,packet.ego.y)
        self.body_radius=math.hypot(packet.ego.length/2,packet.ego.width/2)
        self.radius=self.body_radius+path_length_bound(packet.ego.v,package.relative_times_s,
            vehicle['maximum_acceleration_mps2'],vehicle['maximum_speed_mps'],settings['fine_step_s'])
        self.initial_speed_exceeds_limit=packet.ego.v>vehicle['maximum_speed_mps']
        c=package.obb_corners_xy
        # Endpoint extrema cover CV translations over the WHOLE interval.
        self.target_lo=np.minimum(c[:,:-1].min(axis=2),c[:,1:].min(axis=2))
        self.target_hi=np.maximum(c[:,:-1].max(axis=2),c[:,1:].max(axis=2))
        pos=np.array([packet.ego.x,packet.ego.y]);r=self.radius[1:,None]
        self.ego_lo=pos-r;self.ego_hi=pos+r
        self.invalid=np.array([not a.geometry_valid for a in package.actors],bool)
        self.build_s=time.perf_counter()-start

    def broad(self):
        start=time.perf_counter();eps=self.settings['geometry_tolerance_m']
        separation=np.any((self.target_hi<self.ego_lo[None]-eps)|
                          (self.target_lo>self.ego_hi[None]+eps),axis=2)
        possible=~separation
        possible[self.invalid,:]=True # Unknown is retained, never assumed clear.
        keep=np.any(possible,axis=1)
        return keep,possible,time.perf_counter()-start

    def probe(self,cache):
        e=self.packet.ego;t=cache.fine_times;vx,vy=e.velocity
        corners=rectangle_vertices(e.x+vx*t,e.y+vy*t,np.full(len(t),e.phi),e.length,e.width)
        return shapely.polygons(corners)

    def fine(self,indices,cache,ego_probe):
        """Conservative interval relevance + separate sampled OBB CV probe.

        Relevance may overestimate simultaneous conflict inside 0.1s intervals.
        The probe is NOT a selected/valid issued trajectory. Positive area uses
        the frozen1e-6m2 template rule; 10ms sampling is not continuous contact.
        """
        start=time.perf_counter();result={};eps=self.settings['geometry_tolerance_m']
        for j in indices:
            shapes=cache.get(int(j))
            if shapes is None:
                result[int(j)]=dict(complete=False,planning_related=True,
                    reason='INVALID_OCCUPANCY_RETAINED_UNKNOWN',minimum_envelope_gap_m=None,
                    first_relevant_offset_s=None,probe_overlap=None,probe_first_overlap_offset_s=None,
                    probe_minimum_gap_m=None)
                continue
            sweeps,polygons=shapes
            gap=shapely.distance(sweeps,self.center)-self.radius[1:]
            hits=np.flatnonzero(gap<=eps)
            area=shapely.area(shapely.intersection(ego_probe,polygons))
            overlaps=np.flatnonzero(area>self.settings['overlap_area_tolerance_m2'])
            distances=shapely.distance(ego_probe,polygons)
            result[int(j)]=dict(complete=True,planning_related=bool(len(hits)),
                reason='POSSIBLE_IN_COMMON_TIME_INTERVAL' if len(hits) else 'CONTINUOUS_INTERVAL_DISJOINT_PROVED',
                minimum_envelope_gap_m=float(gap.min()),
                first_relevant_offset_s=float(self.package.relative_times_s[hits[0]]) if len(hits) else None,
                probe_overlap=bool(len(overlaps)),
                probe_first_overlap_offset_s=float(cache.fine_times[overlaps[0]]) if len(overlaps) else None,
                probe_minimum_gap_m=float(distances.min()))
        return result,time.perf_counter()-start


def rank_related(predictions,results,ego):
    indices=[j for j,r in results.items() if r['planning_related']]
    def order(j):
        r=results[j];p=predictions[j]
        return (r['first_relevant_offset_s'] if r['first_relevant_offset_s'] is not None else -1.,
                r['minimum_envelope_gap_m'] if r['minimum_envelope_gap_m'] is not None else -float('inf'),
                math.hypot(p['x']-ego.x,p['y']-ego.y),p['namespace'],p['original_id'])
    return sorted(indices,key=order)
