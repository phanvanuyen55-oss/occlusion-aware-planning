"""Independent bridge to the reproduced dual-trajectory NLP and JH bicycle.

The planner API receives ControllerInput and static geometry only. This module
has no dataset reader, complete scenario, hidden-state or future-record API.
CasADi imports are lazy, so the existing 3.12 data/IO environment stays usable.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import math
from pathlib import Path
import sys
import time

import numpy as np
from shapely.geometry import Polygon, Point
from planning_control.controlled_ego_336 import (
    ControllerInput, Control, Detection, EgoState, TrackEstimate, SpatialRoute, wrap,
)
from planning_control.creep_policy import (
    CreepModeHysteresisConfig, HiddenSpeedCapConfig, compute_hidden_only_creep_command,
    compute_hidden_belief_speed_cap, rate_limit_acceleration,
)
from planning_control.explicit_vru_risk import ExplicitVRURiskConfig, assess_explicit_vru_risk
from planning_control.prediction_occupancy import (
    PredictionOccupancyPackage,build_prediction_occupancy,legacy_cv_grid,
)


def packet_from_dict(value):
    expected = set(ControllerInput.__dataclass_fields__)
    if set(value) not in (expected,expected-{'free_space'}):
        raise ValueError('Only the ControllerInput whitelist is accepted')
    ego = EgoState(**value['ego'])
    measurements = tuple(Detection(**d) for d in value['current_measurements'])
    tracks = tuple(TrackEstimate(**dict(t, last_measurement=Detection(**t['last_measurement'])))
                   for t in value['tracks'])
    from planning_control.free_space_observation import parse_free_space
    evidence=parse_free_space(value.get('free_space'),scene_uid=value['scene_uid'],time_s=value['source_time_s'],
        frame=value['source_left_frame'],ego=ego)
    packet = ControllerInput(**dict(value, ego=ego, current_measurements=measurements, tracks=tracks,free_space=evidence))
    for d in [*measurements, *(t.last_measurement for t in tracks)]:
        if d.measurement_time_s > packet.source_time_s + 1e-7:
            raise ValueError('Future measurement rejected')
    return packet


def legal_predictions(packet):
    """CV from last lawful measurement, never a lifetime/existence oracle."""
    result = []
    for t in packet.tracks:
        if t.last_measurement.measurement_time_s > packet.source_time_s + 1e-7:
            raise ValueError('Future measurement rejected')
        if t.predicted_x is None or t.predicted_y is None:
            continue
        d = t.last_measurement
        age = max(0., packet.source_time_s - d.measurement_time_s)
        # Recompute rather than trusting arbitrary predicted coordinates.
        x, y = d.x + d.vx * age, d.y + d.vy * age
        if max(abs(x-t.predicted_x), abs(y-t.predicted_y)) > 1e-6:
            raise ValueError('Prediction is not the causal last-measured CV')
        result.append(dict(original_id=d.original_id, namespace=d.namespace,
            agent_type=d.agent_type, x=x, y=y, vx=d.vx, vy=d.vy,
            body_yaw=d.body_yaw, length=d.length, width=d.width, age_s=age,
            last_measurement_time_s=d.measurement_time_s, history_count=t.history_count,
            estimate_status=t.status, prediction_model='LAST_LAWFUL_MEASUREMENT_CV'))
    return result


def explicit_assessments(packet, predictions, config):
    ego = replace(packet.ego, phi=packet.ego.phi+packet.ego.slip_angle)
    result = []
    for p in predictions:
        if p['agent_type'] not in ('bicycle','motorcycle','tricycle','pedestrian'):
            continue
        obs = dict(is_visible=True, x=p['x'], y=p['y'], vx=p['vx'], vy=p['vy'],
                   distance_to_ego=math.hypot(p['x']-ego.x, p['y']-ego.y))
        result.append(dict(original_id=p['original_id'], estimate_status=p['estimate_status'],
                           **asdict(assess_explicit_vru_risk(ego, obs, config))))
    return result


def rollout_original(initial, a, omega, dt, speed_limit):
    """Recurrent clipped integration used by the ORIGINAL symbolic objective.

    The old sequence extractor clips a cumulative speed sum instead. Preserve
    that diagnostic separately; track the actual graph's recurrent dynamics.
    """
    state = np.array([initial.x, initial.y, initial.v, initial.phi], dtype=float)
    result = [state.copy()]
    for av, w in zip(a, omega):
        state[2] = np.clip(state[2]+float(av)*dt, 0., speed_limit)
        state[3] += float(w)*dt
        state[:2] += state[2]*np.array([math.cos(state[3]), math.sin(state[3])])*dt
        result.append(state.copy())
    return np.asarray(result)


def rectangle(x, y, yaw, length, width):
    local = np.array([[-length/2,-width/2],[length/2,-width/2],
                      [length/2,width/2],[-length/2,width/2]])
    c,s=math.cos(yaw),math.sin(yaw)
    return Polygon(local @ np.array([[c,s],[-s,c]]) + [x,y])


class CVGraphAdapter:
    """Extend the actual original NLP graph, not an alternative planner.

    Original f/g are obtained from the instantiated CasADi graph. Only its
    static explicit potential is replaced with masked time-indexed CV points.
    The original solve() still builds bounds/warm start/extracts the solution.
    """
    def __init__(self, original, maximum_actors, *, base_solver=None, bind=True):
        import casadi as ca
        self.original = original
        self.cfg = original.config
        self.maximum_actors = int(maximum_actors)
        self.base_solver = original.solver if base_solver is None else base_solver
        self.base_objective = self.base_solver.get_function('nlp_f')
        n,dt = self.cfg.N,self.cfg.dt
        nu = int(original.U.numel()); np0 = int(original.P.numel())
        u = ca.MX.sym('jh_legacy_u',nu)
        p0 = ca.MX.sym('jh_legacy_base_p',np0)
        extra = ca.MX.sym('lawful_cv',1+self.maximum_actors*(1+2*n))
        enabled=extra[0]; masks=extra[1:1+self.maximum_actors]
        xx=ca.reshape(extra[1+self.maximum_actors:1+self.maximum_actors+self.maximum_actors*n],
                      self.maximum_actors,n)
        yy=ca.reshape(extra[1+self.maximum_actors+self.maximum_actors*n:],self.maximum_actors,n)
        objective = self.base_objective(u,p0)
        target_offset=4+1+4*n
        for branch in (0,2*n):
            x,y,v,heading=p0[0],p0[1],p0[2],p0[3]
            for k in range(n):
                v=ca.fmin(ca.fmax(v+u[branch+k]*dt,0.),self.cfg.v_limit)
                heading=heading+u[branch+n+k]*dt
                x=x+v*ca.cos(heading)*dt; y=y+v*ca.sin(heading)*dt
                old_static=self.cfg.w_exp*10.*ca.exp(-.5*ca.sqrt(
                    (x-p0[target_offset])**2+(y-p0[target_offset+1])**2+1e-3))
                dynamic=self.cfg.w_exp*10.*ca.sum1(masks*ca.exp(-.5*ca.sqrt(
                    (x-xx[:,k])**2+(y-yy[:,k])**2+1e-3)))
                objective += enabled*(dynamic-old_static)
        g_func=ca.Function('original_prefix_constraints',[original.U],[original.g])
        parameters=ca.vertcat(p0,extra)
        self.extended_objective=ca.Function('jh_cv_objective',[u,parameters],[objective])
        self.engine=ca.nlpsol('jh_legacy_cv','ipopt',dict(x=u,p=parameters,f=objective,g=g_func(u)),{
            'ipopt.print_level':0,'ipopt.max_iter':30,'ipopt.acceptable_tol':1e-2,
            'print_time':0,'ipopt.sb':'yes'})
        self.extra=np.zeros(int(extra.numel()));self.extra[0]=1.
        self.last_stats={};self.last_call_parameters=None;self.calls=0
        if bind:original.solver=self

    def set_predictions(self, predictions, enabled=True):
        if isinstance(predictions,PredictionOccupancyPackage):
            if predictions.nlp_capacity!=self.maximum_actors or predictions.step_count!=self.cfg.N or predictions.grid_dt_s!=self.cfg.dt:
                raise ValueError('Shared prediction grid/capacity differs from existing NLP')
            if predictions.cv_enabled!=bool(enabled):raise ValueError('Shared CV enable mask differs')
            begin=time.perf_counter()
            exploration=predictions.for_branch('exploration');backup=predictions.for_branch('backup')
            # The original joint graph already reads the SAME xx/yy parameter
            # matrices in both branches. Bind its one parameter vector directly.
            self.extra=exploration.nlp_parameters
            self.prediction_package=predictions
            self.prediction_package_usage=dict(package_uid=predictions.uid,
                exploration_and_backup_same_package=exploration is backup,
                both_nlp_branches_same_parameter_buffer=self.extra is backup.nlp_parameters,
                read_s=time.perf_counter()-begin)
            return
        if len(predictions)>self.maximum_actors:
            raise ValueError('Lawful actor capacity exceeded; refuse to silently drop objects')
        n,m=self.cfg.N,self.maximum_actors
        _,mask,x,y=legacy_cv_grid(predictions,n,self.cfg.dt,m)
        self.extra=np.r_[float(enabled),mask,x.ravel(order='F'),y.ravel(order='F')]
        self.prediction_package=None;self.prediction_package_usage=None

    def prediction_payload(self):
        n,m=self.cfg.N,self.maximum_actors
        return dict(enabled=bool(self.extra[0]),mask=self.extra[1:1+m].tolist(),
            x_m=self.extra[1+m:1+m+m*n].reshape((m,n),order='F').tolist(),
            y_m=self.extra[1+m+m*n:].reshape((m,n),order='F').tolist(),
            grid_dt_s=self.cfg.dt,first_prediction_offset_s=self.cfg.dt)

    def __call__(self, **kwargs):
        self.last_call_parameters=np.asarray(kwargs['p']).copy().tolist()
        kwargs['p']=np.r_[kwargs['p'],self.extra]
        self.calls+=1
        try:
            answer=self.engine(**kwargs);self.last_stats=self.engine.stats()
            return answer
        except Exception as exc:
            self.last_stats=dict(success=False,return_status='EXCEPTION',error=str(exc))
            raise

    def stats(self):
        return self.last_stats


class CapacityCachedCVAdapter:
    """Capacity-specific graphs share ONE original solver/warm-start state.

    Only parameter padding changes. No observed actor is dropped or reordered,
    and neither last_U_opt nor the speed-profile EMA is reset on a switch.
    """
    def __init__(self, original, maximum_actors, capacity_bins, prebuild=True,
                 prebuild_capacities=None):
        bins=tuple(int(n) for n in capacity_bins)
        if not bins or bins!=tuple(sorted(set(bins))) or bins[0]<1 or bins[-1]!=int(maximum_actors):
            raise ValueError('Capacity bins must increase and end at maximum_actors')
        startup=bins if prebuild_capacities is None else tuple(int(n) for n in prebuild_capacities)
        if startup!=tuple(sorted(set(startup))) or any(n not in bins for n in startup):
            raise ValueError('Prebuilt capacities must be an increasing subset of capacity bins')
        self.original=original;self.cfg=original.config;self.maximum_actors=int(maximum_actors)
        self.capacity_bins=bins;self.base_solver=original.solver
        self.prebuilt_capacities=startup if prebuild else ()
        self.cache={};self.build_times={};self.active=None;self.switches=0
        self.last_stats={};self.last_call_parameters=None;self.calls=0
        self.last_cache_miss=False;self.last_online_build_s=0.
        if prebuild:
            for n in self.prebuilt_capacities:self._build(n)
        original.solver=self

    def _build(self,capacity):
        begin=time.perf_counter()
        self.cache[capacity]=CVGraphAdapter(self.original,capacity,base_solver=self.base_solver,bind=False)
        self.build_times[capacity]=time.perf_counter()-begin

    def set_predictions(self,predictions,enabled=True):
        count=predictions.nlp_actor_count if isinstance(predictions,PredictionOccupancyPackage) else len(predictions)
        if count>self.maximum_actors:raise ValueError('Lawful actor capacity exceeded; refuse to drop actors')
        capacity=next(n for n in self.capacity_bins if n>=count)
        self.last_cache_miss=capacity not in self.cache;self.last_online_build_s=0.
        if self.last_cache_miss:
            self._build(capacity);self.last_online_build_s=self.build_times[capacity]
        engine=self.cache[capacity]
        if self.active is not None and self.active is not engine:self.switches+=1
        self.active=engine;engine.set_predictions(predictions,enabled)

    def prediction_capacity(self,count):
        if count>self.maximum_actors:raise ValueError('Lawful actor capacity exceeded; refuse to drop actors')
        return next(n for n in self.capacity_bins if n>=count)

    def __call__(self,**kwargs):
        if self.active is None:raise RuntimeError('Set lawful predictions before solving')
        self.calls+=1
        try:return self.active(**kwargs)
        finally:
            self.last_stats=self.active.last_stats
            self.last_call_parameters=self.active.last_call_parameters

    def stats(self):return self.last_stats

    def cache_info(self):
        return dict(capacity_bins=list(self.capacity_bins),built_capacities=sorted(self.cache),
            prebuilt_capacities=list(self.prebuilt_capacities),
            build_seconds_by_capacity={str(n):t for n,t in self.build_times.items()},
            total_build_s=sum(self.build_times.values()),
            active_capacity=None if self.active is None else self.active.maximum_actors,
            switches=self.switches,cache_miss_this_plan=self.last_cache_miss,
            online_build_s=self.last_online_build_s,
            shared_original_warm_start=True,shared_speed_profile=True)


class LegacyPlannerAdapter:
    # Legacy replay fixtures may bind a frozen solver without running __init__.
    reactive_only=False

    def __init__(self, route, corridor, vehicle, planner_parameters, explicit_parameters, config):
        from planning_control.wait_boundary_schedule import effective_request
        config=effective_request(config)
        chapter=Path(__file__).resolve().parents[1]/'four'
        if str(chapter) not in sys.path:sys.path.insert(0,str(chapter))
        from game_theoretic_planner_v8 import GameTheoreticPlanner, PlannerConfig
        self.route,self.corridor,self.vehicle=route,corridor,dict(vehicle)
        self.cfg=config;self.index=0
        self.reactive_only=bool(config.get('reactive_only',False))
        if self.reactive_only and config.get('enable_hocbf'):
            raise ValueError('Pure Reactive-only cannot enable an additional HOCBF filter; label a separate variant')
        if self.reactive_only and not config.get('kinematic_consistency',{}).get('enabled'):
            raise ValueError('Reactive normal-only requires the common consistent bicycle solver')
        from planning_control.oncoming_yield import resolve as resolve_oncoming_yield,OncomingYield
        yield_options=resolve_oncoming_yield(config.get('oncoming_yield'))
        if yield_options is not None and not config.get('kinematic_consistency',{}).get('enabled'):
            raise ValueError('Autonomous oncoming yielding requires the bicycle NLP')
        if yield_options is not None and config.get('obb_nlp_constraints') is None:
            raise ValueError('Autonomous oncoming yielding requires the existing hard OBB mode')
        self.wait_boundary_schedule=config.get('wait_boundary_schedule')
        if self.wait_boundary_schedule is not None:
            from planning_control.wait_boundary_schedule import ScheduledOncomingYield
            self.oncoming_yield=ScheduledOncomingYield(route,yield_options,self.wait_boundary_schedule)
        else:self.oncoming_yield=None if yield_options is None else OncomingYield(route,yield_options)
        self.explicit=ExplicitVRURiskConfig(**explicit_parameters)
        speed_policy=config.get('speed_constraint_policy')
        if speed_policy and speed_policy.get('enabled'):
            if not config.get('kinematic_consistency',{}).get('enabled'):
                raise ValueError('Independent speed constraints require consistent bicycle generation')
            # Legacy v_limit now supplies REFERENCE generation only in this
            # opt-in branch; the NLP's policy/physical caps are separate inputs.
            planner_parameters=dict(planner_parameters,v_limit=speed_policy['reference_speed_mps'])
        self.planner=GameTheoreticPlanner(route.reference,PlannerConfig(**planner_parameters))
        perf=config.get('performance',{})
        self.consistent_model=config.get('kinematic_consistency',{}).get('enabled',False)
        if config.get('obb_nlp_constraints') is not None and not self.consistent_model:
            raise ValueError('OBB_CONSTRAINED_NLP_V1 requires JHBicycleSolver')
        if self.consistent_model:
            from planning_control.jh_bicycle_planner import JHBicycleSolver
            self.cv=JHBicycleSolver(self.planner.solver,vehicle,config)
            self.planner.solver=self.cv
            if self.cv.route_speed_options is not None:
                from planning_control.route_speed_reference import RouteSpeedReference,RiskSpeedWithoutFixedCurveCap,reference_budget
                from planning_control.longitudinal_jerk import jerk_bounds
                reference_jerk=jerk_bounds(self.cv.jerk,self.cv.jerk_policy)
                self.cv.route_speed_reference=RouteSpeedReference(route,vehicle,self.planner.config,
                    self.cv.route_speed_options,min(-reference_jerk[0],reference_jerk[1]),self.cv.h,
                    time_budget_s=reference_budget(config),numerical_options=config.get('reference_numerics'))
                self.planner.speed_profile=RiskSpeedWithoutFixedCurveCap(self.planner.speed_profile)
        elif perf.get('nlp_capacity_bins'):
            self.cv=CapacityCachedCVAdapter(self.planner.solver,config['cv_adapter']['maximum_actors'],
                perf['nlp_capacity_bins'],perf.get('prebuild_nlp_cache',True),
                perf.get('nlp_prebuild_capacities'))
        else:self.cv=CVGraphAdapter(self.planner.solver,config['cv_adapter']['maximum_actors'])
        self.defer_geometry=perf.get('candidate_geometry_mode','online')=='offline'
        self.actor_selector=None
        selection=config.get('nlp_actor_selection')
        if selection:
            from planning_control.jh_nearest_objects import NearestLegalObjects
            if selection['mode']!='NEAREST_LEGAL_EUCLIDEAN_CENTRES' or selection['count']!=8:
                raise ValueError('Unsupported actor selection rule')
            if config['cv_adapter']['maximum_actors']!=8 or perf.get('nlp_capacity_bins')!=[8]:
                raise ValueError('Nearest-eight NLP must have fixed eight-slot capacity')
            self.actor_selector=NearestLegalObjects(8,selection['ego_original_id'],selection.get('ego_namespace'))

    def _sequence_candidates(self,sequence,ego,state,prediction_package,predictions):
        pc=self.planner.config;n,dt=pc.N,pc.dt
        candidates=[]
        branches=[
            ('exploration',sequence.a_seq,sequence.omega_seq,sequence.pred_x_exp,sequence.pred_y_exp),
            ('backup',sequence.a_fb_seq,sequence.omega_fb_seq,sequence.pred_x_fb,sequence.pred_y_fb)]
        for branch,a,w,oldx,oldy in branches[:1] if self.reactive_only else branches:
            branch_package=prediction_package.for_branch(branch)
            physical_trajectory=(sequence.bicycle_trajectories[len(candidates)]
                if hasattr(sequence,'bicycle_trajectories') else None)
            if physical_trajectory is None:states=rollout_original(ego,a,w,dt,pc.v_limit)
            else:
                fine=np.asarray(physical_trajectory['states']);stride=int(round(dt/physical_trajectory['integration_step_s']))
                q=fine[::stride];states=np.column_stack((q[:,:3],q[:,3]+q[:,5]))
            outside=[];overlaps=[];minimum=None
            for k,q in enumerate([] if self.defer_geometry else states):
                # Legacy lacks measured body yaw; this is a motion-direction
                # footprint proxy, distinct from actual bicycle OBB evaluation.
                body=rectangle(q[0],q[1],q[3],state.length,state.width)
                outside.append(body.difference(self.corridor).area)
                for p,poly in zip(predictions,branch_package.shapes_by_step[k],strict=True):
                    if poly is None:raise ValueError('Invalid lawful prediction OBB metadata')
                    gap=body.distance(poly)
                    minimum=gap if minimum is None else min(minimum,gap)
                    area=body.intersection(poly).area if gap<=1e-10 else 0.
                    if area>1e-6:overlaps.append(dict(grid_index=k,relative_time_s=k*dt,original_id=p['original_id'],overlap_area_m2=area))
            candidates.append(dict(candidate_id=len(candidates),branch=branch,
                prediction_package_uid=branch_package.uid,
                controls=np.column_stack((a,w)).tolist(),states=states.tolist(),
                corridor_max_outside_area_m2=None if self.defer_geometry else float(max(outside)),
                predicted_obb_overlaps=None if self.defer_geometry else overlaps,
                feasible_diagnostic=None if self.defer_geometry else max(outside)<=1e-6 and not overlaps,
                minimum_predicted_obb_gap_m=minimum,
                geometry_diagnostic_status='DEFERRED_OFFLINE' if self.defer_geometry else 'COMPUTED_ONLINE',
                legacy_extractor_max_position_difference_m=float(np.max(np.hypot(states[1:,0]-oldx,states[1:,1]-oldy)))))
            if physical_trajectory is not None:candidates[-1]['bicycle_trajectory']=physical_trajectory
        return candidates

    def plan(self, packet, risk_context=None):
        from common_types_v1 import GlobalVehicleState, SimulationFrameData, BlindZoneTopology
        if self.reactive_only:
            from planning_control.jh_four_method_risk import control_context
            risk_context=control_context('reactive_only',dict(source_time_s=packet.source_time_s,
                update_id=0 if risk_context is None else risk_context['update_id']),())
        begin=time.perf_counter();predictions=legal_predictions(packet)
        if getattr(self.cv,'route_speed_options',None) is not None:
            # All reference builds/refinement calls in this planning cycle use
            # the same parent deadline, not a fresh budget on each solve.
            from planning_control.route_speed_reference import reference_budget
            self.cv.reference_deadline_s=begin+reference_budget(self.cfg)
            self.cv.reference_cycle_start_s=begin
        legal_cv_s=time.perf_counter()-begin
        selected,selection=(self.actor_selector.select(predictions,packet.ego)
                            if self.actor_selector else (predictions,None))
        pc=self.planner.config
        capacity=self.cv.prediction_capacity(len(selected)) if isinstance(self.cv,CapacityCachedCVAdapter) else self.cv.maximum_actors
        prediction_package=build_prediction_occupancy(packet,predictions,selected,cycle_id=self.index,
            step_count=pc.N,dt=pc.dt,capacity=capacity,enabled=self.cfg['cv_adapter']['enabled'],
            provenance=self.cfg.get('prediction_occupancy_metadata'))
        self.last_prediction_package=prediction_package
        self.cv.set_predictions(prediction_package,self.cfg['cv_adapter']['enabled'])
        # Position is geometry centre; legacy phi denotes MOTION direction.
        state=packet.ego
        yield_context=None
        if getattr(self,'oncoming_yield',None) is not None:
            yield_context=(self.oncoming_yield.update_at(state,predictions,packet.source_time_s)
                if self.wait_boundary_schedule is not None else self.oncoming_yield.update(state,predictions))
            self.cv.oncoming_yield_context=yield_context
        ego=GlobalVehicleState(x=state.x,y=state.y,v=state.v,phi=state.phi+state.slip_angle,
            a=state.a,omega=state.omega,p_e=float(self.route.line.project(Point(state.x,state.y))),
            length=state.length,width=state.width)
        role=self.cfg['strategy'].get('legacy_explicit_target_original_id')
        target=(next((p for p in selected if p['original_id']==role),None) if role is not None else
                min(selected,key=lambda p:math.hypot(p['x']-state.x,p['y']-state.y)) if selected else None)
        explicit=None if target is None else GlobalVehicleState(x=target['x'],y=target['y'],
            v=math.hypot(target['vx'],target['vy']),phi=math.atan2(target['vy'],target['vx']),
            length=target['length'],width=target['width'])
        if self.reactive_only:
            # A neutral RSS sight distance cannot cap the normal free reference.
            # No hidden point, path or sight-distance hypothesis enters the NLP.
            neutral_dlos=pc.rss_buffer+pc.v_limit**2/(2*abs(pc.a_min))
            topology=BlindZoneTopology(p_occ_worst=(0.,0.),has_potential_conflict=False,d_los=neutral_dlos)
            prior=dict(basis='REACTIVE_NEUTRAL_NO_HIDDEN_GEOMETRY')
        else:
            prior=self.cfg['topology_prior'];support=self.route.point(min(self.route.length,ego.p_e+prior['guide_lookahead_m']))
            topology=BlindZoneTopology(p_occ_worst=support,has_potential_conflict=prior['has_potential_conflict_assumption'],d_los=prior['d_los_m'])
        risk_value=float(self.cfg['fixed_hidden_risk'])
        abnormal=0.
        if risk_context is not None:
            from planning_control.paper_risk_inference import validate_planner_risk
            validate_planner_risk(risk_context,packet.source_time_s,max_age_s=self.cfg.get('risk_context_max_age_s',.061))
            risk_value=risk_context['final_belief'];abnormal=risk_context['evidence_max']
        frame=SimulationFrameData(ego,explicit,p_hidden=risk_value,hidden_abnormal_evidence=abnormal,
            explicit_obs=[(p['x'],p['y']) for p in selected])
        if getattr(self.cv,'backup_speed_options',None) is not None:
            from planning_control.backup_speed_policy import evaluate as evaluate_backup_speed
            self.cv.backup_speed_context=evaluate_backup_speed(packet,risk_context,predictions,
                explicit_assessments(packet,predictions,self.explicit),self.cv.backup_speed_options,
                asdict(pc),self.explicit,topology,max_risk_age_s=self.cfg.get('risk_context_max_age_s',.061))
        if getattr(self,'consistent_model',False):self.cv.set_actual_state(state,packet.source_time_s)
        sequence=self.planner.plan(frame,topology)
        pc=self.planner.config;n,dt=pc.N,pc.dt
        candidates=self._sequence_candidates(sequence,ego,state,prediction_package,predictions)
        obb=getattr(self.cv,'obb',None);refinement_checks=None;refinement_context=None
        if obb is not None:
            from planning_control.candidate_validity import CandidateCheckContext,check_candidate
            validation=self.cfg['candidate_validation']
            refinement_context=CandidateCheckContext(prediction_package,predictions,validation['sampling_step_s'])
            while True:
                refinement_checks=[check_candidate(c,state,refinement_context,self.corridor,self.vehicle,asdict(pc),validation,physical_command,
                    numerical_residuals=True,speed_constraints=self.cv.current_speed_constraints) for c in candidates]
                accepted=obb.report['branch_obb_residual_accepted']
                for branch,check in enumerate(refinement_checks):
                    check['raw_nlp_obb_residual_accepted']=accepted[branch]
                    check['raw_nlp_obb_maximum_residual_m']=obb.report['branch_maximum_raw_obb_residual_m'][branch]
                    if not accepted[branch]:
                        # This checks the RAW optimization inequalities before
                        # numerical endpoint normalization; solver status alone
                        # cannot promote a tolerance-violating iterate.
                        check['reasons'].append('RAW_NLP_OBB_RESIDUAL_EXCEEDS_TOLERANCE')
                        if check['check_complete']:check['validity']='INVALID'
                obb.attempts[-1]['independent_candidate_checks']=[dict(branch=c['branch'],validity=c['validity'],
                    reasons=c['reasons'],minimum_predicted_outline_gap_m=c['minimum_predicted_outline_gap_m'],
                    overlap_records=c['overlap_records'],raw_nlp_obb_residual_accepted=c['raw_nlp_obb_residual_accepted']) for c in refinement_checks]
                refined_sequence=self.cv.refine_obb_and_resolve(refinement_checks)
                if refined_sequence is None:break
                sequence=refined_sequence
                candidates=self._sequence_candidates(sequence,ego,state,prediction_package,predictions)
        success=bool(self.cv.last_stats.get('success',False))
        result=dict(plan_index=self.index,source_time_s=packet.source_time_s,initial_state=asdict(state),
            original_optimizer_initial_state=asdict(ego),risk_input=dict(p_hidden=frame.p_hidden,
                type='PAPER_CH3_ONLINE_PLUS_LAWFUL_CV' if risk_context is not None else 'FIXED_0.25_PLUS_LAWFUL_CV',
                is_inferred_probability=False,abnormal_evidence=abnormal,risk_update_id=None if risk_context is None else risk_context['update_id'],
                inference_source_time_s=None if risk_context is None else risk_context['source_time_s']),
            topology_input=dict(**asdict(topology),basis=prior['basis']),
            allowed_predictions=predictions,original_single_target_metadata=None if target is None else target['original_id'],
            explicit_assessments=explicit_assessments(packet,predictions,self.explicit),
            candidate_count=len(candidates),candidates=candidates,selected_candidate_id=0,
            selection_reason='ORIGINAL_EXPLORATION_SHARED_PREFIX' if success else 'ORIGINAL_NLP_FAILURE_EMERGENCY_SEQUENCE',
            selected_branch='exploration' if success else 'original_solver_emergency',
            solver_success=success,solver_status=self.cv.last_stats.get('return_status','UNKNOWN'),
            solver_iterations=int(self.cv.last_stats.get('iter_count',0)),
            original_solve_time_ms=sequence.solve_time_ms,
            solve_s=time.perf_counter()-begin,grid_dt_s=dt,
            state_columns=['center_x_m','center_y_m','speed_mps','motion_heading_rad'],
            control_columns=['longitudinal_acceleration_mps2','motion_heading_rate_radps'],
            no_hocbf=True,no_hocbf_recovery=True,no_risk_inference=risk_context is None,
            maximum_common_prefix_control_error=(None if self.reactive_only else float(np.max(np.abs(np.asarray(candidates[0]['controls'])[:pc.N_s]-np.asarray(candidates[1]['controls'])[:pc.N_s])))))
        if self.reactive_only:
            result['reactive_contract']=dict(version='REACTIVE_NORMAL_ONLY_V2',optimized_branches=1,
                hidden_inference_enabled=False,hidden_backup_enabled=False,implicit_hidden_cost_enabled=False,
                extra_visible_policy_enabled=False,legal_CV_and_OBB_constraints=True,
                historical_tracking_rule='UNCHANGED_OBSERVATION_MEMORY_LAST_LAWFUL_CV',
                failure_recovery='UNCHANGED_COMMON_PHYSICAL_RECOVERY')
            result['risk_input']['type']='REACTIVE_NEUTRAL_NO_HIDDEN_INFERENCE'
            result['topology_input']['basis']='REACTIVE_NEUTRAL_NO_HIDDEN_GEOMETRY'
        result['deadline_exceeded']=result['solve_s']>self.cfg['planning_wall_time_budget_s']
        result['candidate_geometry_mode']='offline' if self.defer_geometry else 'online'
        result['nlp_capacity']=self.cv.active.maximum_actors if isinstance(self.cv,CapacityCachedCVAdapter) else self.cv.maximum_actors
        result['nlp_actor_count']=len(selected)
        result['nlp_legal_actor_count']=len(predictions)
        if selection is not None:
            engine=self.cv.active if isinstance(self.cv,CapacityCachedCVAdapter) else self.cv
            result.update(nlp_selection=selection,nlp_selected_predictions=selected,
                nlp_prediction_payload=engine.prediction_payload())
        result['nlp_cache']=self.cv.cache_info() if isinstance(self.cv,CapacityCachedCVAdapter) else None
        if getattr(self,'consistent_model',False):
            result['nlp_cache']=self.cv.cache_info()
            result['kinematic_solver']=self.cv.diagnostics
            result['control_columns']=['derived_mean_acceleration_mps2','derived_mean_motion_heading_rate_radps']
            result['model_note']='Opt-in physical a/delta endpoints; objectives/prefix/policy unchanged. Full .01s executable controls in bicycle_trajectory; original failure reference remains legacy.'
        if obb is not None:
            result['obb_constrained_nlp']=obb.report
            result['original_solve_time_ms']=obb.total_engine_s*1000.
        params=self.cv.last_call_parameters
        implicit_start=5+4*n+2
        result['actual_nlp_risk_parameters']=dict(
            p_hidden=float(params[implicit_start+2]),abnormal_evidence=float(params[implicit_start+5]),
            v_des_mps=float(params[4]),risk_parameter_index=implicit_start+2,
            implicit_point=[float(params[implicit_start]),float(params[implicit_start+1])],
            geometry_field_directly_consumed=False,
            mapping='max(path belief) -> original speed-profile EMA / scalar point cost / backup gate; Gaussian grid diagnostic only')
        if getattr(self.cv,'route_speed_options',None) is not None:
            result['route_speed_reference']=self.cv.route_speed_diagnostics
            result['actual_nlp_risk_parameters'].update(
                v_des_semantics='risk/RSS/EMA free reference; stage targets from route_speed_reference.nlp_target_speeds_mps',
                stage_target_parameter_offset=self.cv.route_reference_parameter_offset,
                fixed_curve_cap_applied=False)
        if getattr(self.cv,'backup_speed_options',None) is not None:
            result['backup_speed_policy']=self.cv.diagnostics['backup_speed_policy']
            result['model_note']+='; opt-in valid-conflict backup objective; hard constraints unchanged'
        if abs(result['actual_nlp_risk_parameters']['p_hidden']-risk_value)>1e-12:
            raise ValueError('Risk parameter overwritten before NLP call')
        engine=self.cv.active if isinstance(self.cv,CapacityCachedCVAdapter) else self.cv
        log_begin=time.perf_counter()
        result['prediction_occupancy_package']=prediction_package.to_record()
        result['prediction_package_record_materialization_s']=time.perf_counter()-log_begin
        result['shared_prediction_usage']=dict(**engine.prediction_package_usage,
            package_builds_this_cycle=1,legacy_legal_cv_s=legal_cv_s,
            candidate_readers_share_package=all(c['prediction_package_uid']==prediction_package.uid for c in candidates),
            cross_cycle_approximate_cache=False,online_obb_collision_constraints=False,online_candidate_rejection=False)
        # Opt-in POST-solve checking only. The optimizer, CV parameters, risk,
        # warm start, strategy and safety filter above/below are unchanged.
        validation=self.cfg.get('candidate_validation')
        if validation and validation['enabled']:
            from planning_control.candidate_validity import CandidateCheckContext,check_candidate,select_checked_candidates
            context=refinement_context or CandidateCheckContext(prediction_package,predictions,validation['sampling_step_s'])
            speed_constraints=getattr(self.cv,'current_speed_constraints',None)
            checks=(refinement_checks if refinement_checks is not None else
                [check_candidate(c,state,context,self.corridor,self.vehicle,asdict(pc),validation,physical_command,
                numerical_residuals=getattr(self,'consistent_model',False),speed_constraints=speed_constraints) for c in candidates])
            if yield_context is not None:
                from planning_control.oncoming_yield import check_candidate as check_yield_candidate
                for candidate,check in zip(candidates,checks):
                    check_yield_candidate(candidate,check,state,yield_context,
                        self.cv.diagnostics.get('raw_constraint_violation_by_group'),validation['control_tolerance'])
            decision=select_checked_candidates(candidates,checks,solver_success=success,common_prefix_steps=pc.N_s,policy=validation,
                normal_only=self.reactive_only)
            for c,check in zip(candidates,checks,strict=True):c['online_validity']=check
            result['candidate_validation']=dict(enabled=True,checks=checks,decision=decision,
                coverage=context.coverage,refined_occupancy_build_s=context.build_s,
                road_s=sum(c['timing_s']['road'] for c in checks),dynamic_s=sum(c['timing_s']['dynamic'] for c in checks),
                motion_s=sum(c['timing_s']['motion'] for c in checks),selection_s=decision['selection_s'])
            chosen=decision['selected_candidate_id']
            if chosen is None and success:
                # Reuse the ORIGINAL solver failure sequence, without solving
                # another optimizer or introducing a recovery controller. It
                # is NOT promoted to a validated/safe backup trajectory.
                emergency=self.planner.solver._make_emergency_brake_sequence(
                    ego,ref_info=self.planner._prefetch_reference_line(ego))
                fallback=dict(candidate_id=len(candidates),branch='original_validation_failure_emergency',
                    prediction_package_uid=prediction_package.uid,
                    controls=np.column_stack((emergency.a_seq,emergency.omega_seq)).tolist(),
                    states=rollout_original(ego,emergency.a_seq,emergency.omega_seq,dt,pc.v_limit).tolist(),
                    feasible_diagnostic=None,geometry_diagnostic_status='ORIGINAL_FAILURE_SEQUENCE_NOT_A_VALIDATED_CANDIDATE')
                chosen=len(candidates);candidates.append(fallback)
            elif chosen is None:
                chosen=0  # Original NLP already returned its original emergency.
            result.update(candidate_count=len(candidates),selected_candidate_id=chosen,
                selected_branch=candidates[chosen]['branch'] if success else 'original_solver_emergency',
                selection_reason=decision['reason'],candidate_validation_failure=decision['planning_failure'],
                failure_handling='ORIGINAL_CASADI_EMERGENCY_SEQUENCE_NO_SAFETY_CLAIM' if decision['planning_failure'] else None,
                solve_s=time.perf_counter()-begin)
            result['deadline_exceeded']=result['solve_s']>self.cfg['planning_wall_time_budget_s']
            result['shared_prediction_usage']['online_candidate_rejection']=True
            result['prediction_occupancy_package'].update(online_candidate_rejection=True,
                consumer_usage='POST_SOLVE_CHECK_ONLY_NOT_A_NEW_NLP_COLLISION_CONSTRAINT')
        if obb is not None:
            result['shared_prediction_usage']['online_obb_collision_constraints']=True
            result['prediction_occupancy_package'].update(online_obb_collision_constraint=True,
                consumer_usage='DUAL_NLP_OBB_HARD_CONSTRAINTS_PLUS_INDEPENDENT_POST_SOLVE_CHECK')
        if yield_context is not None:result['autonomous_yield']=yield_context
        self.index+=1
        return result


def trajectory_reference(plan, elapsed, execution_dt=None):
    chosen=plan['candidates'][plan['selected_candidate_id']]
    if 'bicycle_trajectory' in chosen:
        tr=chosen['bicycle_trajectory'];times=np.asarray(tr['relative_times_s']);physical=np.asarray(tr['states'])
        t=float(np.clip(elapsed,0.,times[-1]));h=tr['integration_step_s'] if execution_dt is None else execution_dt
        end=min(times[-1],t+h)
        q=np.array([np.interp(t,times,physical[:,j]) for j in [0,1,2]])
        heading=physical[:,3]+physical[:,5]
        psi=float(np.interp(t,times,heading));psi_end=float(np.interp(end,times,heading))
        return np.r_[q,psi],np.array([np.interp(end,times,physical[:,6]),(psi_end-psi)/h]),min(int((t+1e-8)/plan['grid_dt_s']),len(chosen['controls'])-1)
    states=np.asarray(chosen['states']);controls=np.asarray(chosen['controls']);dt=plan['grid_dt_s']
    t=float(np.clip(elapsed,0.,(len(states)-1)*dt))
    times=np.arange(len(states))*dt
    q=np.array([np.interp(t,times,states[:,j]) for j in range(4)])
    k=min(int((t+1e-8)/dt),len(controls)-1)
    return q,controls[k].copy(),k


def physical_command(state, acceleration, motion_rate, dt, vehicle, target_speed):
    """Invert psi_dot=body_yaw_rate+beta_dot, without dividing by speed.

    beta_next-beta_now+dt*v_next/lr*sin(beta_next)=dt*psi_dot.
    Bisection is monotone even at zero speed; slew/angle/yaw/lateral bounds
    define the admissible interval. These are physical actuator bounds only.
    """
    v=vehicle;lo=max(v['minimum_acceleration_mps2'],-state.v/dt)
    hi=min(v['maximum_acceleration_mps2'],(v['maximum_speed_mps']-state.v)/dt)
    a=float(np.clip(acceleration,lo,hi));nv=state.v+a*dt
    ratio=v['rear_axle_to_center_fraction'];lr=v['wheelbase_m']*ratio
    dlo=max(-v['maximum_steering_rad'],state.steering-v['maximum_steering_rate_rad_s']*dt)
    dhi=min(v['maximum_steering_rad'],state.steering+v['maximum_steering_rate_rad_s']*dt)
    # A large old steer cannot be removed instantaneously. Cap feasible speed
    # first, never silently increase steering-rate or acceleration limits.
    closest=float(np.clip(0.,dlo,dhi));smin=abs(math.sin(math.atan(ratio*math.tan(closest))))
    cap=min(v['maximum_speed_mps'],v['maximum_yaw_rate_rad_s']*lr/max(smin,1e-12),
            math.sqrt(v['maximum_lateral_acceleration_mps2']*lr/max(smin,1e-12)))
    hi=min(hi,(cap-state.v)/dt)
    if hi<lo-1e-8:raise ValueError('Physical execution interval infeasible; no safety recovery permitted')
    a=float(np.clip(a,lo,hi));nv=state.v+a*dt
    sb=min(1.,v['maximum_yaw_rate_rad_s']*lr/max(nv,1e-12),
           v['maximum_lateral_acceleration_mps2']*lr/max(nv*nv,1e-12))
    bound=min(v['maximum_steering_rad'],math.atan(math.tan(math.asin(sb))/ratio))
    dlo=max(dlo,-bound);dhi=min(dhi,bound)
    blo=math.atan(ratio*math.tan(dlo));bhi=math.atan(ratio*math.tan(dhi))
    requested=float(np.clip(motion_rate,-v['maximum_yaw_rate_rad_s'],v['maximum_yaw_rate_rad_s']))
    target=state.slip_angle+requested*dt
    def f(beta):return beta+dt*nv/lr*math.sin(beta)-target
    if f(blo)>=0:beta=blo
    elif f(bhi)<=0:beta=bhi
    else:
        for _ in range(45):
            mid=(blo+bhi)/2
            if f(mid)>0:bhi=mid
            else:blo=mid
        beta=(blo+bhi)/2
    delta=math.atan(math.tan(beta)/ratio)
    actual_motion=nv/lr*math.sin(beta)+(beta-state.slip_angle)/dt
    command=Control(a,delta,float(target_speed),float(target_speed),False,False,0.,0.)
    return command,dict(physical_acceleration_lower_mps2=lo,physical_acceleration_upper_mps2=hi,
        acceleration_limited=abs(a-acceleration)>1e-8,motion_rate_requested_radps=motion_rate,
        motion_rate_after_request_clip_radps=requested,motion_rate_realizable_radps=actual_motion,
        motion_rate_mapping_error_radps=actual_motion-requested,
        steering_angle_rad=delta,steering_rate_radps=(delta-state.steering)/dt,
        motion_rate_limited=abs(actual_motion-motion_rate)>1e-7,
        low_speed_no_division_used=nv<.1,physical_speed_cap_mps=cap)


class LegacyStrategyTracker:
    """Selected-trajectory 2D adaptation of the old longitudinal policy.

    Nominal mode uses optimized acceleration feedforward plus the old speed
    policy with optimized speed as its reference. Explicit CV overrides retain
    their old meanings and are logged. No fixed-route steering executor exists.
    """
    def __init__(self, vehicle, config, legacy_config):
        self.vehicle=dict(vehicle);self.cfg=config;self.legacy=legacy_config
        self.reactive_only=bool(config.get('reactive_only',False))
        from planning_control.longitudinal_jerk import resolve_jerk_policy
        self.jerk_policy=resolve_jerk_policy(config.get('longitudinal_jerk'),config)
        names=ExplicitVRURiskConfig.__dataclass_fields__
        ep={n:legacy_config['explicit_'+n] for n in names if 'explicit_'+n in legacy_config}
        ep['hard_stop_distance']=legacy_config['explicit_hard_stop_distance']
        ep['caution_distance']=legacy_config['explicit_caution_distance']
        self.explicit=ExplicitVRURiskConfig(**ep)
        from planning_control.explicit_clearance_release import resolve as resolve_clearance
        self.clearance_options=resolve_clearance(config.get('explicit_clearance_release'),config)
        if self.reactive_only:self.clearance_options=None
        if self.clearance_options is not None:
            if (self.clearance_options['minimum_current_distance_m']<self.explicit.clear_distance or
                    self.clearance_options['minimum_predicted_center_distance_m']<self.explicit.clear_predicted_distance):
                raise ValueError('New release cannot reduce the inherited clear-distance requirements')
        self.mode='nominal';self.clear_duration=0.;self.clear_hold=0.
        self.clear_started_s=None;self.clear_last_evaluation_s=None

    def command(self, packet, plan, elapsed, dt, risk_context=None, *, raw_only=False,
                global_failure_priority=False, forecast_anchor_s=None):
        if self.reactive_only:
            from planning_control.jh_four_method_risk import control_context
            risk_context=control_context('reactive_only',dict(
                source_time_s=packet.source_time_s if forecast_anchor_s is None else forecast_anchor_s,
                update_id=0 if risk_context is None else risk_context['update_id']),())
        state=packet.ego;cfg=self.cfg['strategy'];vehicle=self.vehicle
        q,ff,index=trajectory_reference(plan,elapsed,dt)
        motion=state.phi+state.slip_angle;dx,dy=q[0]-state.x,q[1]-state.y
        longitudinal=math.cos(motion)*dx+math.sin(motion)*dy
        lateral=-math.sin(motion)*dx+math.cos(motion)*dy
        # Original speed policy cannot accept a v_des below its creep speed.
        # At standstill use a zero-speed tracking residual directly and report.
        vref=max(0.,float(q[2]));floor=max(.6,min(1.,max(vref,.6)))
        hc=CreepModeHysteresisConfig(enter_creep_belief=self.legacy['high_belief_threshold'],
            exit_creep_belief=self.legacy['exit_creep_belief'],max_accel_rate=cfg['maximum_acceleration_rate_mps3'],
            min_creep_speed=min(.6,max(vref,.001)),v_creep=min(floor,max(vref,.001)),
            v_des=max(vref,.001),speed_tracking_gain=cfg['speed_tracking_gain_per_s'],
            a_min=vehicle['minimum_acceleration_mps2'],a_max=vehicle['maximum_acceleration_mps2'])
        risk_value=float(self.cfg['fixed_hidden_risk'])
        if risk_context is not None:
            from planning_control.paper_risk_inference import validate_planner_risk
            risk_clock=packet.source_time_s
            if forecast_anchor_s is not None:
                if not raw_only or not self.cfg.get('execution_validation',{}).get('enabled'):
                    raise ValueError('Held risk is permitted only in labelled final-action forecasts')
                if not -1e-8<=packet.source_time_s-forecast_anchor_s<=self.cfg['execution_validation']['horizon_s']+1e-7:
                    raise ValueError('Execution forecast exceeds its declared information horizon')
                risk_clock=forecast_anchor_s
            validate_planner_risk(risk_context,risk_clock,max_age_s=self.cfg.get('risk_context_max_age_s',.061))
            risk_value=risk_context['final_belief']
        creep_enabled=not self.reactive_only and self.cfg.get('hidden_creep_takeover_enabled',True)
        # Opt-in execution ablation only: nominal selected-reference feedback.
        # risk_value remains intact for NLP provenance and the separate cap.
        # Reset mode here as well as belief, so an inherited forecast/hysteresis
        # state cannot keep the disabled takeover active.
        if self.reactive_only:
            a_ref=float(np.clip(hc.speed_tracking_gain*(hc.v_des-state.v),hc.a_min,hc.a_max))
            hidden=dict(mode='nominal',v_ref=hc.v_des,a_cmd=a_ref,a_ref=a_ref,hard_safety_active=False,
                reason='REACTIVE_HIDDEN_POLICY_NOT_CALLED')
            self.clear_duration=0.;self.clear_hold=0.;self.clear_started_s=None;self.clear_last_evaluation_s=None
        else:
            hidden=compute_hidden_only_creep_command(state.v,risk_value if creep_enabled else 0.,
                self.mode if creep_enabled else 'nominal',hc)
        self.mode=hidden['mode']
        feedback=hidden['a_ref'] if vref>=.001 else -cfg['speed_tracking_gain_per_s']*state.v
        a_track=float(ff[0]+feedback+cfg['longitudinal_position_gain_per_s2']*longitudinal)
        a_hidden=a_track if hidden['mode']=='nominal' else min(a_track,hidden['a_ref'])
        predictions=legal_predictions(packet)
        role=self.cfg['strategy'].get('legacy_explicit_target_original_id')
        # Forecast-only non-target diagnostics do not affect this original
        # single-target policy. Geometry checking still covers ALL legal actors.
        assessed=predictions if forecast_anchor_s is None or role is None else [p for p in predictions if p['original_id']==role]
        all_risk=explicit_assessments(packet,assessed,self.explicit)
        # Preserve the ORIGINAL single-designated-VRU contract. Aggregating
        # caution from arbitrary distant VRUs changes that contract.
        risk=all_risk if role is None else [r for r in all_risk if r['original_id']==role]
        if self.reactive_only:risk=[]  # lawful targets are handled by the normal CV/OBB planner
        visible_vru=bool(risk)
        cap=(dict(active=False,target_speed=vref,a_ref=0.,reason='REACTIVE_HIDDEN_POLICY_NOT_CALLED')
            if self.reactive_only else compute_hidden_belief_speed_cap(state.v,risk_value,
            visible_vru_exists=visible_vru,has_potential_conflict=True,
            config=HiddenSpeedCapConfig(v_free=self.legacy['v_free'],v_des=self.legacy['v_des'],
                v_hidden_caution=min(2.8,self.legacy['v_des']),
                v_hidden_min=min(2.2,self.legacy['v_free']))))
        cap_enabled=not self.reactive_only and self.cfg.get('hidden_speed_cap_override_enabled',True)
        if not cap_enabled:
            # Opt-in execution ablation. Keep the unchanged cap calculation as
            # a diagnostic; only its acceleration override and mode are disabled.
            # Risk input to the NLP, explicit policies and physical/comfort
            # preparation below are unchanged, including forecast copies.
            cap=dict(cap,would_be_active=cap['active'],would_be_reason=cap['reason'],
                active=False,reason='DISABLED_BY_HIDDEN_SPEED_CAP_ABLATION')
        if cap['active']:a_hidden=min(a_hidden,cap['a_ref'])
        hard=any(r['hard_stop_required'] for r in risk)
        conflict=any(r['predicted_conflict'] for r in risk)
        clear=bool(risk) and all(r['clear_to_pass'] for r in risk)
        release=None
        if self.clearance_options is not None:
            from planning_control.explicit_clearance_release import evaluate as evaluate_clearance
            release=evaluate_clearance(packet,plan,elapsed,predictions,risk,self.clearance_options,
                information_anchor_s=packet.source_time_s if forecast_anchor_s is None else forecast_anchor_s)
            release['original_CV_clear_to_pass']=clear
            clear=release['eligible']
        if release is not None:
            now=float(packet.source_time_s)
            continuous=(self.clear_last_evaluation_s is not None and
                -1e-7<=now-self.clear_last_evaluation_s<=dt+1e-7)
            if hard or conflict or not clear:
                self.clear_duration=0.;self.clear_hold=0.;self.clear_started_s=None
            else:
                if self.clear_started_s is None or not continuous:
                    self.clear_started_s=now;self.clear_hold=0.
                self.clear_duration=max(0.,now-self.clear_started_s)
                if self.clear_duration>=cfg['clear_confirmation_s']-1e-9:self.clear_hold=cfg['clear_hold_s']
            self.clear_last_evaluation_s=now
        elif hard or conflict:self.clear_duration=0.;self.clear_hold=0.
        elif clear:
            self.clear_duration+=dt
            if self.clear_duration>=cfg['clear_confirmation_s']-1e-9:self.clear_hold=cfg['clear_hold_s']
        else:self.clear_duration=max(0.,self.clear_duration-dt)
        treat_clear=self.clear_hold>0 and not(hard or conflict)
        self.clear_hold=max(0.,self.clear_hold-dt)
        if release is not None:
            release.update(continuous_clear_duration_s=self.clear_duration,confirmation_required_s=cfg['clear_confirmation_s'],
                continuous_clear_started_s=self.clear_started_s,last_evaluated_s=self.clear_last_evaluation_s,
                confirmation_clock='ABSOLUTE_ELAPSED_TIME; no dt-ahead credit; gaps restart confirmation',
                release_active=bool(treat_clear),remaining_hold_s=self.clear_hold,
                authority='RELEASE_TO_SELECTED_TRAJECTORY_ONLY; original hard-stop/HOCBF/physical/execution checks retained')
        if hard:a_policy=min(a_hidden,vehicle['minimum_acceleration_mps2']);mode='explicit_hard_stop'
        elif conflict:a_policy=min(a_hidden,0.);mode='explicit_conflict'
        elif risk and not treat_clear:
            a_policy=.2 if state.v<self.legacy['v_creep'] else min(a_hidden,0.);mode='explicit_caution'
        elif treat_clear:
            # Clear no longer reverts to a separate fixed-speed executor.
            # Release the original CV caution gate back to the selected plan.
            a_policy=a_hidden;mode='explicit_clear_selected_trajectory'
        else:a_policy=a_hidden;mode=hidden['mode']
        if raw_only:
            failed=(not plan['solver_success']) or plan.get('candidate_validation_failure',False)
            suppressed_mode=None;before_priority=float(a_policy)
            if global_failure_priority and failed:
                suppressed_mode=mode
                # The SAME selected original failure reference and existing
                # tracking gains, without the designated266/creep overwrite.
                # This is an unverified proposal, never a safe-stop claim.
                a_policy=float(ff[0]+cfg['speed_tracking_gain_per_s']*(vref-state.v)+cfg['longitudinal_position_gain_per_s2']*longitudinal)
                mode='planning_failure'
            execution_mode=('PLANNING_FAILURE' if mode=='planning_failure' else
                'EXPLICIT_HARD_STOP' if mode=='explicit_hard_stop' else
                'EXPLICIT_CONFLICT' if mode=='explicit_conflict' else
                'EXPLICIT_CAUTION' if mode=='explicit_caution' else
                'HIDDEN_RISK_CREEP' if hidden['mode']=='creep' else
                'HIDDEN_RISK_SPEED_CAP' if cap['active'] else 'NORMAL_TRACKING')
            heading_error=wrap(q[3]-motion)
            requested_motion=float(ff[1]+cfg['motion_heading_gain_per_s']*heading_error+cfg['lateral_position_gain_per_m_s']*lateral)
            trace=dict(plan_index=plan['plan_index'],selected_candidate_id=plan['selected_candidate_id'],
                selected_control_grid_index=index,elapsed_since_plan_s=elapsed,
                reference_center_x_m=float(q[0]),reference_center_y_m=float(q[1]),reference_speed_mps=vref,
                reference_motion_heading_rad=float(q[3]),selected_acceleration_mps2=float(ff[0]),selected_motion_rate_radps=float(ff[1]),
                longitudinal_tracking_error_m=longitudinal,lateral_tracking_error_m=lateral,motion_heading_error_rad=heading_error,
                speed_feedback_acceleration_mps2=feedback,tracker_acceleration_mps2=a_track,
                policy_before_priority_acceleration_mps2=before_priority,policy_acceleration_mps2=float(a_policy),
                strategy_mode=mode,execution_mode=execution_mode,suppressed_strategy_mode=suppressed_mode,
                global_failure_priority_applied=bool(global_failure_priority and failed),
                raw_motion_rate_radps=requested_motion,hidden_policy=hidden,hidden_speed_cap=cap,explicit_assessments=risk,
                hidden_creep_takeover_enabled=creep_enabled,
                hidden_speed_cap_override_enabled=cap_enabled,
                all_lawful_vru_assessments_diagnostic=all_risk,legacy_explicit_target_original_id=role,
                policy_overrode_tracker=abs(a_policy-a_track)>1e-8,fixed_hidden_risk=self.cfg['fixed_hidden_risk'] if risk_context is None else None,
                risk_used=risk_value,risk_update_id=None if risk_context is None else risk_context['update_id'],
                forecast_information_anchor_s=forecast_anchor_s,risk_held_only_in_forecast=forecast_anchor_s is not None,
                hocbf_called=False,hocbf_recovery_called=False)
            if release is not None:trace['explicit_clearance_release']=release
            if self.reactive_only:trace['reactive_contract']=dict(hidden_policy_called=False,
                extra_visible_policy_enabled=False,visible_avoidance='NORMAL_LEGAL_CV_OBB_NLP_AND_COMMON_EXECUTION_CHECKS')
            return dict(acceleration=float(a_policy),motion_rate=requested_motion,target_speed=vref),trace
        a_policy=float(np.clip(a_policy,vehicle['minimum_acceleration_mps2'],vehicle['maximum_acceleration_mps2']))
        if self.jerk_policy is None:
            a_rate=rate_limit_acceleration(a_policy,state.a,dt,cfg['maximum_acceleration_rate_mps3'])
        else:
            from planning_control.longitudinal_jerk import acceleration_interval
            a_rate=float(np.clip(a_policy,*acceleration_interval(state.a,dt,cfg['maximum_acceleration_rate_mps3'],self.jerk_policy)))
        heading_error=wrap(q[3]-motion)
        requested_motion=float(ff[1]+cfg['motion_heading_gain_per_s']*heading_error+
                               cfg['lateral_position_gain_per_m_s']*lateral)
        control,physical=physical_command(state,a_rate,requested_motion,dt,vehicle,vref)
        trace=dict(plan_index=plan['plan_index'],selected_candidate_id=plan['selected_candidate_id'],
            selected_control_grid_index=index,elapsed_since_plan_s=elapsed,
            reference_center_x_m=float(q[0]),reference_center_y_m=float(q[1]),
            reference_speed_mps=vref,reference_motion_heading_rad=float(q[3]),
            selected_acceleration_mps2=float(ff[0]),selected_motion_rate_radps=float(ff[1]),
            longitudinal_tracking_error_m=longitudinal,lateral_tracking_error_m=lateral,
            motion_heading_error_rad=heading_error,speed_feedback_acceleration_mps2=feedback,
            tracker_acceleration_mps2=a_track,policy_acceleration_mps2=a_policy,
            rate_limited_acceleration_mps2=a_rate,
            acceleration_rate_limited=abs(a_rate-a_policy)>1e-8,
            strategy_mode=mode,hidden_policy=hidden,hidden_speed_cap=cap,
            hidden_creep_takeover_enabled=creep_enabled,
            hidden_speed_cap_override_enabled=cap_enabled,
            explicit_assessments=risk,all_lawful_vru_assessments_diagnostic=all_risk,
            legacy_explicit_target_original_id=role,policy_overrode_tracker=abs(a_policy-a_track)>1e-8,
            fixed_hidden_risk=self.cfg['fixed_hidden_risk'] if risk_context is None else None,
            risk_used=risk_value,risk_update_id=None if risk_context is None else risk_context['update_id'],
            hocbf_called=False,hocbf_recovery_called=False,
            actual_acceleration_mps2=control.acceleration,actual_steering_rad=control.steering,**physical)
        if release is not None:trace['explicit_clearance_release']=release
        if self.reactive_only:trace['reactive_contract']=dict(hidden_policy_called=False,
            extra_visible_policy_enabled=False,visible_avoidance='NORMAL_LEGAL_CV_OBB_NLP_AND_COMMON_EXECUTION_CHECKS')
        selected=plan['candidates'][plan['selected_candidate_id']]
        if 'bicycle_trajectory' in selected:
            tr=selected['bicycle_trajectory'];values=np.asarray(tr['states']);times=np.asarray(tr['relative_times_s'])
            trace.update(planned_execution_acceleration_mps2=float(ff[0]),
                planned_execution_steering_rad=float(np.interp(min(times[-1],elapsed+dt),times,values[:,4])),
                trajectory_model=tr['model'],physical_feedforward_source='selected bicycle .01s rollout at actual execution endpoint')
        return control,trace


class ForbiddenCallGuard:
    """Fail immediately if the disabled inference/filter/recovery is called."""
    def __init__(self):
        self.calls=[];self.previous=None

    def profile(self,frame,event,arg):
        if event!='call' or frame.f_code.co_name=='<module>':return
        filename=frame.f_code.co_filename.replace('\\','/').lower()
        name=frame.f_code.co_name
        forbidden=(filename.endswith(('/dynamic_hocbf.py','/hocbf_constraint_core.py','/safety_shield_v4_osqp.py'))
            or filename.endswith('/jh_online_planner.py') and name in ('hard_filter','bounded_minimax','hard_feasibility')
            or '/belief/' in filename and name in ('step','infer','update'))
        if forbidden:
            self.calls.append(dict(file=filename,function=name))
            raise RuntimeError('Disabled inference/HOCBF/recovery reached: '+filename+':'+name)

    def __enter__(self):
        self.previous=sys.getprofile();sys.setprofile(self.profile);return self

    def __exit__(self,*exc):
        sys.setprofile(self.previous)
