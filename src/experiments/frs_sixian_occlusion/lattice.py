# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2021, The Trustees of Princeton University and The Regents of the
# University of California. All rights reserved.
# Derived from SafeRoboticsLab/Safe_Occlusion_Aware_Planning (Zhang--Fisac 2021).
# See LICENSE and source_manifest.json for original snapshots and exact changes.
"""Integer spatial/time keys, bounded velocity buckets and reopenable A* records."""
from __future__ import annotations

import math
import numpy as np

from .interfaces import RouteLike as Route

GRID_TOLERANCE = 1e-8


def grid_index(value, spacing, origin=0., tolerance=GRID_TOLERANCE):
    if not all(math.isfinite(x) for x in (value,spacing,origin,tolerance)) or spacing <= 0 or not 0 < tolerance < spacing/2:
        raise ValueError('Invalid grid coordinate, spacing or tolerance')
    index = int(round((value-origin)/spacing))
    if abs(value-(origin+index*spacing)) > tolerance:
        raise ValueError('Coordinate is off the declared grid')
    return index


def _axis(low, high, spacing):
    if not all(math.isfinite(x) for x in (low,high,spacing)) or high < low or spacing <= 2*GRID_TOLERANCE:
        raise ValueError('Invalid grid axis')
    count = int(math.floor((high-low+GRID_TOLERANCE)/spacing))+1
    return low+np.arange(count)*spacing


class Lattice:
    def __init__(self, route: Route, dp, dl, dv, dt, V_range, t_range):
        self.route = route
        self.dp,self.dl,self.dv,self.dt = map(float,(dp,dl,dv,dt))
        for spacing in (self.dp,self.dl,self.dv,self.dt):
            if not math.isfinite(spacing) or spacing <= 2*GRID_TOLERANCE:
                raise ValueError('Grid spacings must be finite and positive')
        self.V_range,self.t_range = tuple(V_range),tuple(t_range)
        _axis(*self.V_range,self.dv);_axis(*self.t_range,self.dt)
        self.p_list = None
        self.origin = None
        self.lateral_origin = 0.
        self.stations = {}

    def reset(self,p0,lateral_origin=0.,*,maximum_progress=None,lazy=False):
        end = float(self.route.total_length)
        if maximum_progress is not None:end=min(end,float(maximum_progress))
        if not math.isfinite(p0) or not math.isfinite(end) or not 0 <= p0 <= end:
            raise ValueError('Progress origin must lie on the route')
        self.origin = float(p0)
        if not math.isfinite(lateral_origin):
            raise ValueError('Lateral origin must be finite')
        self.lateral_origin = float(lateral_origin)
        self.p_list = _axis(self.origin,end,self.dp)
        self.stations = {}
        self._lazy=bool(lazy)
        if self._lazy:return
        for index,p in enumerate(self.p_list):
            section = self.route.get_route_section(float(p))
            self.stations[index] = Station(float(p),section.l_left[0],section.l_right[-1],
                self.dl,self.dv,self.dt,self.t_range,self.V_range,lateral_origin=self.lateral_origin)

    def _station(self,p):
        if self.origin is None:
            raise RuntimeError('Reset the lattice before querying it')
        try:
            index = grid_index(p,self.dp,self.origin)
        except ValueError:
            return None
        if self._lazy and 0<=index<len(self.p_list) and index not in self.stations:
            position=float(self.p_list[index]);section=self.route.get_route_section(position)
            self.stations[index]=Station(position,section.l_left[0],section.l_right[-1],
                self.dl,self.dv,self.dt,self.t_range,self.V_range,lateral_origin=self.lateral_origin)
        return self.stations.get(index)

    def add_node(self,node):
        station = self._station(node.p)
        return False if station is None else station.add_node(node)

    def lattice_exist(self,p,l):
        station = self._station(p)
        return station is not None and station.vertex(l) is not None

    def lattice_2_global(self,p,l):
        station = self._station(p)
        vertex = None if station is None else station.vertex(l)
        if vertex is None:
            return self.route.find_global_position(p,l)
        if vertex.global_transform is None:
            vertex.global_transform = self.route.find_global_position(station.p,vertex.l)
        return vertex.global_transform

    def lattice_2_lane(self,p,l):
        station = self._station(p)
        vertex = None if station is None else station.vertex(l)
        if vertex is None:
            raise ValueError('Requested lane coordinate is outside the lattice')
        if vertex.lane_info is None:
            vertex.lane_info = self.route.find_nominal_lane(station.p)
        return vertex.lane_info

    def best_node(self,p,l,t,v):
        station = self._station(p)
        vertex = None if station is None else station.vertex(l)
        return None if vertex is None else vertex.best_node(t,v)


class Station:
    def __init__(self,p,l_min,l_max,dl,dv,dt,t_range,V_range,*,lateral_origin=0.):
        if not all(math.isfinite(x) for x in (p,l_min,l_max)):
            raise ValueError('Station geometry must be finite')
        self.p,self.l_min,self.l_max,self.dl = float(p),float(l_min),float(l_max),float(dl)
        self.lateral_origin = float(lateral_origin)
        if not math.isfinite(dl) or dl <= 2*GRID_TOLERANCE:
            raise ValueError('Invalid lateral spacing')
        first = math.ceil((l_min-self.lateral_origin-GRID_TOLERANCE)/dl)
        last = math.floor((l_max-self.lateral_origin+GRID_TOLERANCE)/dl)
        self.l_list = self.lateral_origin+np.arange(first,last+1,dtype=int)*dl
        self.vertices = {index:Vertex(p,self.lateral_origin+index*dl,dv,dt,t_range,V_range) for index in range(first,last+1)}

    def vertex(self,l):
        try:
            index = grid_index(l,self.dl,self.lateral_origin)
        except ValueError:
            return None
        return self.vertices.get(index)

    def add_node(self,node):
        vertex = self.vertex(node.l)
        return False if vertex is None else vertex.add_node(node)


class Vertex:
    def __init__(self,p,lateral_dis,dv,dt,t_range,V_range):
        self.p,self.l,self.dv,self.dt = p,lateral_dis,float(dv),float(dt)
        self.t_range,self.V_range = tuple(t_range),tuple(V_range)
        self.t_list = _axis(*self.t_range,self.dt)
        self.v_list = _axis(*self.V_range,self.dv)
        self.n_t,self.n_v = len(self.t_list),len(self.v_list)
        # Keep distinct continuous speeds within a coarse dv bucket. They have
        # different successors and must not be pruned merely for sharing a bin.
        self.node_list = {}
        self.global_transform = None
        self.lane_info = None
        self.reopened_nodes = 0
        self.rejected_duplicates = 0

    def get_idx(self,t,v):
        low_t,high_t = self.t_range;low_v,high_v = self.V_range
        if not math.isfinite(t) or not math.isfinite(v) or not low_t-GRID_TOLERANCE <= t <= high_t+GRID_TOLERANCE or not low_v-GRID_TOLERANCE <= v <= high_v+GRID_TOLERANCE:
            raise ValueError('Node time/speed outside configured ranges')
        t = min(high_t,max(low_t,t));v = min(high_v,max(low_v,v))
        it = grid_index(t,self.dt,low_t)
        if not 0 <= it < self.n_t:
            raise ValueError('Node time is not represented by this grid')
        q = (v-low_v)/self.dv
        if abs(q-round(q))*self.dv <= GRID_TOLERANCE:
            q = round(q)
        iv = min(int(math.floor(q)),self.n_v-1)
        return it,iv,iv*self.n_t+it

    def _key(self,t,v,acceleration=0.):
        it,iv,_ = self.get_idx(t,v)
        velocity = min(self.V_range[1],max(self.V_range[0],v))
        return it,iv,int(round(velocity/GRID_TOLERANCE)),int(round(acceleration/GRID_TOLERANCE))

    def best_node(self,t,v):
        try:
            prefix=self._key(t,v)[:3]
            return min((node for key,node in self.node_list.items() if key[:3]==prefix),
                key=lambda node:node.cost2come,default=None)
        except ValueError:
            return None

    def add_node(self,node):
        try:
            key = self._key(node.t,node.v,node.acceleration)
        except ValueError:
            return False
        previous = self.node_list.get(key)
        if previous is not None and node.cost2come >= previous.cost2come:
            self.rejected_duplicates += 1
            return False
        if previous is not None:
            self.reopened_nodes += 1
        # Replace the complete record, including parent. Never mutate an old
        # parent in place: already-expanded descendants retain their valid path.
        self.node_list[key] = node
        return True


class Node:
    def __init__(self,p,l,t,v,parent,cost2come,cost2go,*,acceleration=None):
        if not all(math.isfinite(x) for x in (p,l,t,v,cost2come,cost2go)):
            raise ValueError('Node state/cost must be finite')
        if t < 0 or v < 0:
            raise ValueError('Node time/speed must be nonnegative')
        self.p,self.l,self.t,self.v = map(float,(p,l,t,v))
        self.parent = parent
        self.acceleration=(0. if parent is None else (v-parent.v)/(t-parent.t)) if acceleration is None else float(acceleration)
        if not math.isfinite(self.acceleration):raise ValueError('Nonfinite incoming acceleration')
        self.cost2come,self.cost2go = float(cost2come),float(cost2go)
        self.cost = self.cost2come+self.cost2go
        if not math.isfinite(self.cost):
            raise ValueError('Combined node priority must be finite')
        self.predicted_shadows = None

    def add_predict_shadow(self,predicted_shadows):
        self.predicted_shadows = predicted_shadows

    def __lt__(self,other):
        return (self.cost,self.cost2come,self.t,self.p,self.l,self.v) < (
            other.cost,other.cost2come,other.t,other.p,other.l,other.v)
