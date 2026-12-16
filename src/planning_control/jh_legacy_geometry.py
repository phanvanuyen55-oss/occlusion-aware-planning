"""Batch report-only candidate geometry from saved lawful CV predictions.

No dataset or hidden-truth reader is available here. Candidate footprint yaw
remains the original motion-heading proxy and thresholds are unchanged.
"""
from __future__ import annotations
import time
import numpy as np
import shapely


def rectangle_vertices(x,y,yaw,length,width,*,return_rotations=False):
    x,y,yaw,length,width=np.broadcast_arrays(x,y,yaw,length,width)
    sx=np.array([-1.,1.,1.,-1.]);sy=np.array([-1.,-1.,1.,1.])
    lx=length[...,None]*sx/2.;ly=width[...,None]*sy/2.
    c=np.cos(yaw)[...,None];s=np.sin(yaw)[...,None]
    vertices=np.stack((x[...,None]+c*lx-s*ly,y[...,None]+s*lx+c*ly),axis=-1)
    if not return_rotations:return vertices
    # Reuse the SAME sin/cos values, rather than computing a second OBB/rotation.
    rotations=np.stack((np.stack((c[...,0],-s[...,0]),axis=-1),
                        np.stack((s[...,0],c[...,0]),axis=-1)),axis=-2)
    return rotations,vertices


class CandidateGeometryBatch:
    """Build each actor/time OBB once and reuse across both candidate branches."""
    def __init__(self,predictions,time_count,dt):
        begin=time.perf_counter();self.predictions=predictions;self.dt=dt
        self.time_count=time_count;self.actor_count=len(predictions)
        times=np.arange(time_count,dtype=float)[:,None]*dt
        self.background=None
        if predictions:
            x=np.array([p['x'] for p in predictions])+times*np.array([p['vx'] for p in predictions])
            y=np.array([p['y'] for p in predictions])+times*np.array([p['vy'] for p in predictions])
            yaw=np.array([p['body_yaw'] for p in predictions])
            length=np.array([p['length'] for p in predictions]);width=np.array([p['width'] for p in predictions])
            self.background=shapely.polygons(rectangle_vertices(x,y,yaw,length,width))
        self.construction_s=time.perf_counter()-begin

    @classmethod
    def from_prediction_package(cls,package):
        """Only borrow prebuilt polygons; never rebuild CV, R or OBB corners."""
        begin=time.perf_counter();package=package.for_branch('diagnostic')
        if any(not a.geometry_valid for a in package.actors):raise ValueError('Invalid prediction OBB metadata')
        result=object.__new__(cls);result.dt=package.grid_dt_s;result.time_count=package.step_count+1
        result.actor_count=len(package.actors);result.predictions=tuple(dict(original_id=a.original_id) for a in package.actors)
        result.background=np.asarray(package.shapes_by_step,dtype=object) if package.actors else None
        if result.background is not None:result.background.setflags(write=False)
        result.prediction_package=package;result.construction_s=time.perf_counter()-begin
        return result

    def check(self,candidate,length,width,corridor):
        begin=time.perf_counter();q=np.asarray(candidate['states'],dtype=float)
        if len(q)!=self.time_count:raise ValueError('Mismatched prediction grid')
        bodies=shapely.polygons(rectangle_vertices(q[:,0],q[:,1],q[:,3],length,width))
        outside=shapely.area(shapely.difference(bodies,corridor))
        overlaps=[];minimum=None
        if self.actor_count:
            gaps=shapely.distance(bodies[:,None],self.background)
            minimum=float(np.min(gaps))
            ti,ai=np.nonzero(gaps<=1e-10)
            if len(ti):
                area=shapely.area(shapely.intersection(bodies[ti],self.background[ti,ai]))
                for k,a,v in zip(ti,ai,area):
                    if v>1e-6:
                        overlaps.append(dict(grid_index=int(k),relative_time_s=float(k*self.dt),
                            original_id=self.predictions[a]['original_id'],overlap_area_m2=float(v)))
        maximum=float(np.max(outside))
        return dict(candidate_id=candidate['candidate_id'],branch=candidate['branch'],
            corridor_max_outside_area_m2=maximum,predicted_obb_overlaps=overlaps,
            feasible_diagnostic=maximum<=1e-6 and not overlaps,
            minimum_predicted_obb_gap_m=minimum,geometry_diagnostic_status='COMPUTED_OFFLINE_BATCH',
            geometry_s=time.perf_counter()-begin)


def diagnose_plan(plan,corridor,*,prediction_package=None):
    begin=time.perf_counter();candidates=plan['candidates'];state=plan['initial_state']
    if prediction_package is None and 'prediction_occupancy_package' in plan:
        from planning_control.prediction_occupancy import PredictionOccupancyPackage
        prediction_package=PredictionOccupancyPackage.from_record(plan['prediction_occupancy_package'])
    batch=(CandidateGeometryBatch(plan['allowed_predictions'],len(candidates[0]['states']),plan['grid_dt_s'])
        if prediction_package is None else CandidateGeometryBatch.from_prediction_package(prediction_package))
    result=[batch.check(c,state['length'],state['width'],corridor) for c in candidates]
    return dict(plan_index=plan['plan_index'],source_time_s=plan['source_time_s'],
        candidates=result,selected_candidate_id=plan['selected_candidate_id'],
        actor_count=batch.actor_count,time_count=batch.time_count,
        background_obbs_constructed=batch.actor_count*batch.time_count,
        background_obbs_if_rebuilt_per_branch=batch.actor_count*batch.time_count*len(candidates),
        ego_obbs_constructed=batch.time_count*len(candidates),
        construction_s=batch.construction_s,total_geometry_s=time.perf_counter()-begin,
        changes_online_controls=False,uses_saved_lawful_cv_only=True,
        reused_prediction_package=prediction_package is not None,
        rebuilt_background_obbs=0 if prediction_package is not None else batch.actor_count*batch.time_count)
