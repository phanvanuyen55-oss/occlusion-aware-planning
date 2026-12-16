"""Truth-side vector OBB evaluation; identical lifetime/interpolation rules."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import shapely
from datasets.jh_closed_loop_scene import ReplayEnvironment


class VectorizedReplayEnvironment(ReplayEnvironment):
    @lru_cache(maxsize=8)
    def ego_body(self,state):
        # EgoState is frozen, Shapely2 geometry is immutable; dimensions and
        # orientation are part of the key. Sensor/geometry users only read it.
        return super().ego_body(state)

    @lru_cache(maxsize=96)
    def geometry_array(self,time_s):
        # Reuse the accepted state_at, gaps and lifetime checks unchanged.
        items=self.collision_background(float(time_s))
        return items,np.asarray([item[1] for item in items],dtype=object)

    def evaluate(self,state,time_s,tolerance):
        body=self.ego_body(state).polygon;items,shapes=self.geometry_array(float(time_s))
        if not items:return None,[]
        gaps=shapely.distance(body,shapes);i=int(np.argmin(gaps))
        nearest=dict(original_id=items[i][0],distance_m=float(gaps[i]),background_interpolated=items[i][2])
        indices=np.flatnonzero(gaps<=1e-10);collisions=[]
        if len(indices):
            common=shapely.intersection(body,shapes[indices]);areas=shapely.area(common)
            valid=np.flatnonzero(areas>tolerance)
            if len(valid):
                points=shapely.centroid(common[valid]);xs=shapely.get_x(points);ys=shapely.get_y(points)
                for j,x,y in zip(valid,xs,ys):
                    oid,shape,interpolated=items[int(indices[j])]
                    collisions.append(dict(original_id=oid,overlap_area_m2=float(areas[j]),
                        intersection_centroid_x_m=float(x),intersection_centroid_y_m=float(y),
                        background_interpolated=interpolated))
        return nearest,sorted(collisions,key=lambda r:r['original_id'])
