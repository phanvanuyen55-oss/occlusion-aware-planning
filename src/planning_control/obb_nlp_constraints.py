"""Opt-in differentiable OBB separation; inputs are a lawful package only.

Shapely is confined to the initial-overlap diagnostic. Symbolic constraints
use unit normals and geometry-centre BODY-yaw corners, never motion heading.
The centre point potentials and the existing independent checker are retained.
"""
from __future__ import annotations
from collections import OrderedDict
import math
import time
import numpy as np
from planning_control.jh_legacy_geometry import rectangle_vertices

MODE='OBB_CONSTRAINED_NLP_V1'
SCHEMA=dict(mode=str,safety_margin_m=float,residual_tolerance_m=float,maximum_refinement_rounds=int)
DEFAULT=dict(mode=MODE,safety_margin_m=0.,residual_tolerance_m=1e-6,maximum_refinement_rounds=2)


def resolve_obb_constraints(value,request):
    if value is None:return None
    if set(value)!=set(SCHEMA) or value['mode']!=MODE:raise ValueError('Unsupported OBB NLP mode/options')
    if not request.get('kinematic_consistency',{}).get('enabled'):
        raise ValueError('OBB NLP requires the geometry-centre bicycle model')
    if not request.get('candidate_validation',{}).get('enabled'):
        raise ValueError('OBB NLP requires the independent candidate checker')
    if value['maximum_refinement_rounds']!=2:raise ValueError('V1 allows at most two supplemental solves')
    for k in ('safety_margin_m','residual_tolerance_m'):
        if not math.isfinite(value[k]) or value[k]<0:raise ValueError('Invalid '+k)
    if value['residual_tolerance_m']<=0:raise ValueError('Positive OBB numerical tolerance required')
    return dict(value)


def line_gap(ego,other,theta):
    normal=np.array([math.cos(theta),math.sin(theta)])
    return float(np.min(other@normal)-np.max(ego@normal))


def separating_line_seed(ego,other):
    """Best signed SAT gap among both rectangles' face normals, either side.

    An overlapping seed selects the least penetrating orientation; optimization
    remains free to rotate it or change the vehicle controls. No passing side
    or stopping policy is encoded here.
    """
    axes=[]
    for body in (np.asarray(ego),np.asarray(other)):
        for edge in (body[1]-body[0],body[3]-body[0]):
            normal=np.array([-edge[1],edge[0]]);norm=np.linalg.norm(normal)
            if norm>1e-14:axes.extend([normal/norm,-normal/norm])
    if not axes:raise ValueError('Degenerate OBB seed')
    gaps=[float(np.min(other@n)-np.max(ego@n)) for n in axes]
    normal=axes[int(np.argmax(gaps))];theta=math.atan2(normal[1],normal[0])
    return theta,float((np.max(ego@normal)+np.min(other@normal))/2.),max(gaps)


def finite_bounds(values):
    return [float(x) if np.isfinite(x) else None for x in values]


class BicycleOBBConstraints:
    def __init__(self,owner,options):
        self.owner=owner;self.options=options;self.cache=OrderedDict();self.previous_lines={}
        self.base_lbg=owner.lbg.copy();self.base_ubg=owner.ubg.copy()
        self.base_lbx=owner.lbx.copy();self.base_ubx=owner.ubx.copy();self.base_groups=list(owner.groups)

    def set_package(self,package):
        self.package=package;self.actor_indices=package.constraint_actor_indices()
        self.refined=set();self.round=0;self.attempts=[];self.initial_overlaps=[]
        self.total_engine_s=0.;self.total_graph_s=0.;self.last_initial_guess=None

    def _layout(self):
        n=self.owner.config.N;sub=self.owner.sub
        branches=range(getattr(self.owner,'branch_count',2))
        points={(b,r,k*sub) for b in branches for r in range(len(self.actor_indices)) for k in range(1,n+1)}
        points.update(self.refined)
        # A fixed overlapping anchor is reported and also constrained. It is
        # never shifted into a feasible starting pose by this module.
        for r in self.initial_overlap_ranks:
            points.update((b,r,0) for b in branches)
        return tuple(sorted(points))

    def _engine(self,layout):
        import casadi as ca
        o=self.owner;begin=time.perf_counter()
        if layout in self.cache:
            entry=self.cache.pop(layout);self.cache[layout]=entry
            return entry,False,0.
        U,P,f,g=o.obb_base_symbolic
        count=len(layout);L=ca.SX.sym('obb_separation_theta_b',2*count)
        # Two ego dimensions plus each already predicted obstacle's 4 corners.
        Q=ca.SX.sym('stored_obb_geometry',2+8*count)
        decisions=ca.vertcat(U,L);parameters=ca.vertcat(P,Q)
        extra=[]
        # Use the shared numeric corner method for ordering/centre offsets.
        unit=rectangle_vertices(0.,0.,0.,1.,1.)
        for p,(branch,rank,node) in enumerate(layout):
            x,y,phi=o.obb_fine_poses[branch][node]
            theta,b=L[2*p],L[2*p+1];cx,sy=ca.cos(theta),ca.sin(theta)
            c,s=ca.cos(phi),ca.sin(phi);margin=self.options['safety_margin_m']/2.
            for j,(ux,uy) in enumerate(unit):
                ex=x+c*ux*Q[0]-s*uy*Q[1];ey=y+s*ux*Q[0]+c*uy*Q[1]
                ox,oy=Q[2+8*p+2*j],Q[2+8*p+2*j+1]
                # b is expressed relative to the current ego origin, improving
                # numeric scaling without changing the separating-line model.
                extra.extend([cx*(ex-P[0])+sy*(ey-P[1])-b+margin,
                              b+margin-cx*(ox-P[0])-sy*(oy-P[1])])
        new_g=ca.vertcat(g,*extra)
        engine=ca.nlpsol('jh_obb_bicycle','ipopt',dict(x=decisions,p=parameters,f=f,g=new_g),o.solver_options)
        entry=dict(engine=engine,eval_fg=ca.Function('obb_f_g',[decisions,parameters],[f,new_g]),
            lbg=np.r_[self.base_lbg,np.full(8*count,-np.inf)],ubg=np.r_[self.base_ubg,np.zeros(8*count)],
            lbx=np.r_[self.base_lbx,np.tile([-math.pi,-np.inf],count)],
            ubx=np.r_[self.base_ubx,np.tile([math.pi,np.inf],count)],
            groups=self.base_groups+['OBB_SEPARATING_HYPERPLANE']*(8*count))
        self.cache[layout]=entry
        while len(self.cache)>4:self.cache.popitem(last=False)
        return entry,True,time.perf_counter()-begin

    def prepare(self,parameters,u0,endpoints):
        import shapely
        from planning_control.jh_bicycle_planner import rollout_bicycle
        o=self.owner;s=o.actual;pkg=self.package
        body=shapely.Polygon(rectangle_vertices(s.x,s.y,s.phi,s.length,s.width))
        self.initial_overlap_ranks=[];self.initial_overlaps=[]
        area_tol=o.request['candidate_validation']['overlap_area_tolerance_m2']
        for rank,ai in enumerate(self.actor_indices):
            area=float(body.intersection(pkg.shapes_by_step[0][ai]).area)
            if area>area_tol:
                self.initial_overlap_ranks.append(rank)
                self.initial_overlaps.append(dict(original_id=pkg.actors[ai].original_id,overlap_area_m2=area,
                    relative_time_s=0.,source_time_s=pkg.source_time_s,initial_pose_unchanged=True))
        self.layout=self._layout();entry,built,graph_s=self._engine(self.layout)
        for k in ('engine','eval_fg','lbg','ubg','lbx','ubx','groups'):setattr(o,k,entry[k])
        states=[np.asarray(rollout_bicycle(s,ep,o.config.dt,o.h,o.vehicle)['states']) for ep in endpoints]
        corners=[];lines=[];warm_count=0;origin=np.array([s.x,s.y])
        for branch,rank,node in self.layout:
            ai=self.actor_indices[rank];a=pkg.actors[ai];t=node*o.h
            other=pkg.corners_at_relative(ai,t);corners.extend(other.ravel())
            q=states[branch][node];ego=rectangle_vertices(q[0],q[1],q[3],s.length,s.width)
            theta,b,gap=separating_line_seed(ego,other)
            old=self.previous_lines.get((branch,a.namespace,a.original_id))
            if old is not None:
                query=pkg.source_time_s+t
                prev_theta=float(np.interp(query,old['absolute_times_s'],np.unwrap(old['theta'])))
                prev_theta=math.atan2(math.sin(prev_theta),math.cos(prev_theta))
                if line_gap(ego,other,prev_theta)>=max(0.,gap-1e-3):
                    theta=prev_theta;warm_count+=1
                    normal=np.array([math.cos(theta),math.sin(theta)])
                    b=float((np.max(ego@normal)+np.min(other@normal))/2.)
            normal=np.array([math.cos(theta),math.sin(theta)])
            lines.extend([theta,b-float(normal@origin)])
        self.total_graph_s+=graph_s
        self.last_initial_guess=dict(separator_count=len(self.layout),elapsed_time_line_warm_starts=warm_count,
            other_seeds='BEST_SIGNED_SAT_FACE_NORMAL_GAP_BOTH_ORIENTATIONS',
            b_seed='MIDPOINT_OF_CURRENT_SEEDED_SUPPORT_PROJECTIONS',
            graph_built=built,graph_build_s=graph_s,refinement_round=self.round)
        return np.r_[parameters,[s.length,s.width],corners],np.r_[u0,lines]

    def finish(self,raw,gval,diagnostics):
        o=self.owner;count=len(self.layout);records=[]
        branch_count=getattr(o,'branch_count',2)
        maxima=[0.]*branch_count if gval is not None and np.isfinite(gval).all() else [None]*branch_count
        if maxima[0] is not None:
            residuals=np.maximum(np.asarray(gval[len(self.base_lbg):]).reshape((count,8)),0.).max(axis=1) if count else []
            for (branch,rank,node),residual in zip(self.layout,residuals,strict=True):
                ai=self.actor_indices[rank];maxima[branch]=max(maxima[branch],float(residual))
                records.append(dict(branch=('exploration','backup')[branch],original_id=self.package.actors[ai].original_id,
                    actor_index=ai,relative_time_s=node*o.h,source_time_s=self.package.source_time_s+node*o.h,
                    maximum_raw_residual_m=float(residual)))
        tol=self.options['residual_tolerance_m']
        passed=[x is not None and x<=tol for x in maxima]
        self.total_engine_s+=diagnostics['engine_solve_s']
        attempt=dict(refinement_round=self.round,solver_success=diagnostics['solver_success'],
            solver_status=diagnostics['solver_status'],solver_iterations=diagnostics['solver_iterations'],
            engine_solve_s=diagnostics['engine_solve_s'],initial_guess=self.last_initial_guess,
            raw_solution=None if raw is None else raw.tolist(),
            raw_constraint_max_violation=diagnostics['raw_constraint_max_violation'],
            raw_constraint_violation_by_group=diagnostics['raw_constraint_violation_by_group'],
            branch_maximum_raw_obb_residual_m=maxima,branch_obb_residual_accepted=passed,
            per_object_time_raw_residuals=records)
        self.attempts.append(attempt)
        self.report=dict(mode=MODE,safety_margin_m=self.options['safety_margin_m'],
            residual_tolerance_m=tol,branch_maximum_raw_obb_residual_m=maxima,branch_obb_residual_accepted=passed,
            initial_predicted_overlaps=list(self.initial_overlaps),
            constrained_actor_ids=[self.package.actors[i].original_id for i in self.actor_indices],
            constrained_actor_indices=list(self.actor_indices),
            slots=[dict(slot=s.slot_index,actor_index=s.actor_index,original_id=s.original_id,mask=s.mask) for s in self.package.slots],
            empty_slots_have_constraints=False,centre_reference='GEOMETRY_CENTER',ego_corner_heading='BODY_YAW_WITHOUT_SLIP',
            background_geometry='STORED_LAWFUL_CV_CORNERS_LINEAR_INTERPOLATION_CONSTANT_HEADING',
            refinement_rounds=self.round,maximum_refinement_rounds=self.options['maximum_refinement_rounds'],
            solve_attempts=list(self.attempts),total_engine_solve_s=self.total_engine_s,total_graph_build_s=self.total_graph_s,
            constraint_grid_s=o.config.dt,independent_check_grid_s=o.request['candidate_validation']['sampling_step_s'],
            finite_horizon_only=True,continuous_collision_guarantee=False)
        diagnostics['obb_constraints']=self.report
        if raw is not None and np.isfinite(raw).all() and diagnostics['solver_success']:
            previous={}
            for p,(branch,rank,node) in enumerate(self.layout):
                a=self.package.actors[self.actor_indices[rank]];key=(branch,a.namespace,a.original_id)
                entry=previous.setdefault(key,dict(absolute_times_s=[],theta=[],b_world=[]))
                start=len(self.base_lbx)+2*p
                theta,b=raw[start:start+2]
                entry['absolute_times_s'].append(self.package.source_time_s+node*o.h);entry['theta'].append(float(theta))
                entry['b_world'].append(float(b+math.cos(theta)*o.actual.x+math.sin(theta)*o.actual.y))
            self.previous_lines=previous

    def add_refinements(self,checks):
        if self.round>=self.options['maximum_refinement_rounds']:return False
        lookup={(self.package.actors[ai].namespace,self.package.actors[ai].original_id):r for r,ai in enumerate(self.actor_indices)}
        new=set()
        for branch,check in enumerate(checks):
            for event in check['overlap_records']:
                t=event['relative_time_s'];node=int(round(t/self.owner.h))
                if abs(node*self.owner.h-t)>1e-8:raise ValueError('Refinement time is off the executable grid')
                if node%self.owner.sub==0:continue
                rank=lookup[(event['namespace'],event['original_id'])]
                new.add((branch,rank,node))
        new-=self.refined
        if not new:return False
        self.refined.update(new);self.round+=1;return True
