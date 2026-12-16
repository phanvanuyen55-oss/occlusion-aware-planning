"""Opt-in static-route speed references with bounded acceleration and jerk.

Inputs are a permitted spatial route, frozen limits, current ego state and the
existing causal risk/RSS free-speed reference. There is no scene/actor reader.
The 1-D witness is a reference, never a collision-free 2-D motion certificate.
"""
from __future__ import annotations

from dataclasses import asdict
from copy import deepcopy
import json
import hashlib
import math
import time
import numpy as np

MODE = 'CURVATURE_DISTANCE_JERK_QP_V1'
IMPLEMENTATION = 'ENVELOPE_SLOPE_AND_JERK_VIABILITY_PREVIEW_V7'
# Numerical ADMM settings only; the original QP and physical residual checks
# remain in their original units. Freeze these for every method and cycle.
OSQP_RHO = .3
OSQP_ADAPTIVE_RHO = False
OPTIMIZED_IMPLEMENTATION = 'EXPLICIT_PREVIEW_PERSISTENT_QP_VERIFIED_INCUMBENT_V8'


def reference_budget(config):
    """Legacy timing by default; explicit bounded offline timing is opt-in."""
    mode = config.get('computation_mode')
    if mode is None:
        return min(config['planning_period_s'], config['planning_wall_time_budget_s'])
    if set(mode) != {'mode', 'reference_budget_s', 'request_budget_s'} or mode['mode'] != 'OFFLINE_PAUSED_SIMULATION_V1':
        raise ValueError('Unsupported computation_mode')
    stage, total = mode['reference_budget_s'], mode['request_budget_s']
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in (stage, total)) or stage > total:
        raise ValueError('Finite positive reference/request budgets required')
    return float(stage)


def resolve_numerics(value):
    if value is None:
        return None
    if (not {'mode','verification_reserve_s'}<=set(value) or set(value)-{'mode','verification_reserve_s','reference_is_soft'}
            or value['mode'] != OPTIMIZED_IMPLEMENTATION):
        raise ValueError('Unsupported reference_numerics')
    reserve = value['verification_reserve_s']
    if isinstance(reserve, bool) or not isinstance(reserve, (int, float)) or not math.isfinite(reserve) or reserve <= 0:
        raise ValueError('Positive finite verification reserve required')
    if 'reference_is_soft' in value and type(value['reference_is_soft']) is not bool:
        raise ValueError('reference_is_soft must be boolean')
    return dict(value)
USER_FIELDS = {'enabled', 'mode', 'horizon_s', 'comfortable_deceleration_mps2',
               'speed_weight', 'acceleration_weight', 'jerk_weight',
               'terminal_acceleration_weight', 'maximum_geometry_iterations',
               'geometry_speed_tolerance_mps', 'spatial_guard_m'}


class RouteSpeedReferenceError(ValueError):
    """Keep a reconstructible failure at the existing worker exception boundary."""
    def __init__(self,message,diagnostics):
        self.diagnostics=diagnostics;self.message=message
        super().__init__(message)

    def __str__(self):
        return self.message+'; diagnostics='+json.dumps(self.diagnostics,ensure_ascii=False,allow_nan=False,separators=(',',':'))

    def __repr__(self):
        return type(self).__name__+'('+repr(str(self))+')'


def resolve(value, vehicle, planner, request):
    if value is None or value.get('enabled') is False:
        return None
    required = USER_FIELDS | {'goal_station_m', 'goal_speed_mps'}
    if not required <= set(value) or set(value)-required-{'goal_terminal_mode'}:
        raise ValueError('route_speed_profile: missing/unknown fields')
    if value.get('goal_terminal_mode','ARRIVAL_SPEED_CAP_V1') not in ('ARRIVAL_SPEED_CAP_V1','PASS_THROUGH_V1'):
        raise ValueError('Unsupported goal terminal mode')
    if value['enabled'] is not True or value['mode'] != MODE:
        raise ValueError('Unsupported route-speed reference mode')
    if not request.get('kinematic_consistency', {}).get('enabled'):
        raise ValueError('Route-speed references require the consistent bicycle NLP')
    if not request.get('speed_constraint_policy', {}).get('enabled'):
        raise ValueError('Keep independent policy/physical speed constraints enabled')
    for key in USER_FIELDS - {'enabled', 'mode', 'maximum_geometry_iterations'}:
        v = value[key]
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0:
            raise ValueError('route_speed_profile.'+key+': positive finite number required')
    if type(value['maximum_geometry_iterations']) is not int or not 2 <= value['maximum_geometry_iterations'] <= 30:
        raise ValueError('Use 2..30 geometry iterations')
    if value['horizon_s'] < planner.N*planner.dt or abs(value['horizon_s']/planner.dt-round(value['horizon_s']/planner.dt)) > 1e-8:
        raise ValueError('Reference horizon must cover the NLP and align with its grid')
    if value['comfortable_deceleration_mps2'] > min(-planner.a_min, -vehicle['minimum_acceleration_mps2']):
        raise ValueError('Comfort reference deceleration exceeds physical bounds')
    if not 0 < value['goal_speed_mps'] <= planner.v_limit or value['goal_station_m'] <= 0:
        raise ValueError('Invalid static goal speed/station')
    return dict(value)


class RiskSpeedWithoutFixedCurveCap:
    """Retain the original risk/RSS/EMA calculation; route limits move to QP."""
    def __init__(self, original):
        self.original = original

    def calculate_v_des(self, p_k, d_los, current_v, curve_speed_limit=None):
        return self.original.calculate_v_des(p_k, d_los, current_v, curve_speed_limit=None)


class RouteSpeedReference:
    def __init__(self, route, vehicle, planner, options, jerk, h,*,time_budget_s=None,snapshot_sink=None,numerical_options=None):
        import osqp
        from scipy import sparse
        self.route, self.vehicle, self.planner = route, dict(vehicle), planner
        self.options, self.jerk, self.h = dict(options), float(jerk), float(h)
        self.numerics = resolve_numerics(numerical_options)
        self.implementation = OPTIMIZED_IMPLEMENTATION if self.numerics else IMPLEMENTATION
        self.verification_reserve = self.numerics['verification_reserve_s'] if self.numerics else 0.
        self.dt = planner.dt
        if time_budget_s is not None and (not math.isfinite(time_budget_s) or time_budget_s<=0):
            raise ValueError('Reference time budget must be finite and positive')
        self.time_budget_s=time_budget_s;self.snapshot_sink=snapshot_sink
        self.osqp_version=osqp.__version__
        self.status_values={s.name:int(s.value) for s in osqp.SolverStatus}
        self.n = round(options['horizon_s']/self.dt)
        self.sub = round(self.dt/self.h)
        if abs(self.sub*self.h-self.dt) > 1e-10:
            raise ValueError('Reference and bicycle fine grids disagree')
        self.arc = np.asarray(route.arc)
        k = np.abs(route.reference.kappa_ref)
        steering_limit = math.tan(planner.delta_max)/planner.wheelbase
        if np.max(k) > steering_limit+planner.epsilon:
            raise ValueError('Static route exceeds steering curvature; repair geometry first')
        self.straight_cap=(vehicle['maximum_speed_mps'] if self.numerics and self.numerics.get('reference_is_soft',False) else planner.v_limit)
        self.curve_caps = np.minimum.reduce([np.full_like(k, self.straight_cap),
            np.sqrt(min(planner.lateral_accel_max,vehicle['maximum_lateral_acceleration_mps2'])/np.maximum(k,1e-12)),
            min(planner.omega_max,vehicle['maximum_yaw_rate_rad_s'])/np.maximum(k,1e-12)])
        if options.get('goal_terminal_mode','ARRIVAL_SPEED_CAP_V1') != 'PASS_THROUGH_V1':
            self.curve_caps[self.arc >= options['goal_station_m']] = np.minimum(
                self.curve_caps[self.arc >= options['goal_station_m']], options['goal_speed_mps'])
        self.curve_caps[-1] = 0.
        self.envelope = self.curve_caps.copy()
        b = options['comfortable_deceleration_mps2']
        for i in range(len(self.arc)-2,-1,-1):
            self.envelope[i] = min(self.envelope[i], math.sqrt(self.envelope[i+1]**2+2*b*(self.arc[i+1]-self.arc[i])))
        # Decision is [station(0..n), speed(0..n), acceleration(0..n)].
        qn = self.n+1; self.qn = qn
        weights = np.r_[np.zeros(qn), np.full(qn,options['speed_weight']), np.full(qn,options['acceleration_weight'])]
        weights[-1] += options['terminal_acceleration_weight']
        difference = sparse.diags([-np.ones(self.n),np.ones(self.n)],[0,1],shape=(self.n,qn))/self.dt
        acc_hessian = options['jerk_weight']*(difference.T@difference)
        self.P = sparse.diags(2*weights,format='csc') + sparse.block_diag(
            (sparse.csc_matrix((2*qn,2*qn)),2*acc_hessian),format='csc')
        self.P = sparse.triu(self.P,format='csc')
        rows=[]; cols=[]; data=[]; lo=[]; hi=[]
        def add(terms,l,u):
            idx=len(lo)
            for col,coefficient in terms:
                rows.append(idx);cols.append(col);data.append(coefficient)
            lo.append(l);hi.append(u)
            return idx
        self.initial_rows=[add([(j*qn,1.)],0.,0.) for j in range(3)]
        m=self.sub;h=self.h;dt=self.dt
        c0=h*h*(m*m-1)/3; c1=h*h*(m+1)*(m+2)/6
        for i in range(1,qn):
            add([(i,1.),(i-1,-1.),(qn+i-1,-dt),(2*qn+i-1,-c0),(2*qn+i,-c1)],0.,0.)
            add([(qn+i,1.),(qn+i-1,-1.),(2*qn+i-1,-dt*(m-1)/(2*m)),(2*qn+i,-dt*(m+1)/(2*m))],0.,0.)
            add([(2*qn+i,1./dt),(2*qn+i-1,-1./dt)],-self.jerk,self.jerk)
        self.bound_rows=[]
        for i in range(qn):
            self.bound_rows.append(add([(i,1.)],0.,route.length))
            add([(qn+i,1.)],0.,vehicle['maximum_speed_mps'])
            add([(2*qn+i,1.)],max(planner.a_min,vehicle['minimum_acceleration_mps2']),min(planner.a_max,vehicle['maximum_acceleration_mps2']))
        self.fine_bound_rows=[]
        for i in range(self.n):
            for j in range(1,m+1):
                # Exact same right-endpoint Euler acceleration interpolation as
                # rollout_bicycle(), rather than a continuous-time surrogate.
                a1=h*j*(j+1)/(2*m); a0=h*j-a1
                self.fine_bound_rows.append(add([(qn+i,1.),(2*qn+i,a0),(2*qn+i+1,a1)],0.,self.straight_cap))
        self.A=sparse.csc_matrix((data,(rows,cols)),shape=(len(lo),3*qn))
        self.lower=np.asarray(lo);self.upper=np.asarray(hi)
        self.engine=None
        self.last_diagnostics=None
        self.last_snapshot=None
        self.previous_reference=None
        self.previous_linearization=None
        self.previous_osqp_warm=None
        self._cycle=None
        self._engine_structure=None
        self.last_verified_reference=None
        self._stage_cache=None
        self._stage_cache_reuses=0

    def _structure_signature(self):
        """Only the identical fixed matrices may retain the solver workspace."""
        digest=hashlib.sha256()
        for matrix in (self.P,self.A):
            digest.update(str(matrix.shape).encode())
            for array in (matrix.data,matrix.indices,matrix.indptr):digest.update(array.tobytes())
        return digest.hexdigest()

    def cap_at(self, stations):
        # Minimum adjacent sampled caps conservatively covers piecewise route
        # curvature within the spatial cell (no averaging away a tight point).
        x=np.asarray(stations)
        idx=np.clip(np.searchsorted(self.arc,x,side='right')-1,0,len(self.arc)-2)
        return np.minimum(self.curve_caps[idx],self.curve_caps[idx+1])

    def guarded_cap_at(self, stations):
        guard=self.options['spatial_guard_m']
        # The final short arc cell can be tiny: use the regular spatial cell
        # width to cover the guard, retaining the exact terminal cell in cap_at.
        spacing=float(np.median(np.diff(self.arc)))
        offsets=np.linspace(-guard,guard,max(3,int(math.ceil(2*guard/spacing))+1))
        return np.minimum.reduce([self.cap_at(np.asarray(stations)+d) for d in offsets])

    def _rollout(self, state, station, endpoints):
        s,v,a=float(station),float(state.v),float(state.a)
        stations=[s];speeds=[v];accelerations=[a]
        for end in endpoints:
            begin=a
            for j in range(1,self.sub+1):
                a=begin+(float(end)-begin)*j/self.sub
                v+=a*self.h;s+=v*self.h
                stations.append(s);speeds.append(v);accelerations.append(a)
        return np.asarray(stations),np.asarray(speeds),np.asarray(accelerations)

    def _release_speed_loss(self, acceleration):
        """Least speed lost while releasing negative a at +J on the fine grid.

        This is a necessary viability condition, not a collision certificate.
        The QP and executor both use right-endpoint Euler acceleration.
        """
        negative=max(0.,-float(acceleration))
        count=max(0,int(math.ceil(negative/(self.jerk*self.h)))-1)
        return max(0.,self.h*(count*negative-self.jerk*self.h*count*(count+1)/2))

    def _viable_preview_endpoint(self, speed, acceleration, proposed, upper):
        """Release braking early enough to keep the preview in v>=0's domain.

        Never clip a state or speed. If even maximum allowed release is
        infeasible, return that release and let the explicit checks reject it.
        """
        fractions=np.arange(1,self.sub+1)/self.sub
        def feasible(endpoint):
            ramp=acceleration+(endpoint-acceleration)*fractions
            speeds=speed+self.h*np.cumsum(ramp)
            return (speeds.min()>=-1e-10 and
                speeds[-1]>=self._release_speed_loss(endpoint)-1e-10)
        if feasible(proposed):return proposed,False
        if not feasible(upper):return upper,True
        lo,hi=proposed,upper
        for _ in range(36):
            mid=(lo+hi)/2
            if feasible(mid):hi=mid
            else:lo=mid
        return hi,True

    def _preview_seed(self,state,station,free_speed_mps,source_time_s=None):
        """Upstream station linearization seed, using the QP's exact fine grid.

        Endpoint accelerations follow the existing spatial braking envelope.
        Unlike an OSQP x/y warm start this seed changes speed-target/cap sampling.
        It is a linearization guess, not a certified collision-free trajectory.
        """
        s,v,a=float(station),float(state.v),float(state.a);endpoints=[];release_guards=0
        low=max(self.planner.a_min,self.vehicle['minimum_acceleration_mps2'])
        high=min(self.planner.a_max,self.vehicle['maximum_acceleration_mps2'])
        # A solved sub-QP can provide a causal *linearization guess* even when
        # the enclosing reference build runs out of time before its geometric
        # fixed point is verified. Do not discard this numerical progress and
        # restart the same cold fixed-point iteration every control period.
        # Such a guess is never released as an executable/feasible reference.
        choices=[(self.previous_reference,'VERIFIED_COMPLETE_REFERENCE'),
                 (self.previous_linearization,'SOLVED_QP_UNVERIFIED_GEOMETRY')]
        choices=[item for item in choices if item[0] is not None]
        previous,previous_kind=(max(choices,key=lambda item:item[0]['source_time_s'])
            if choices else (None,None))
        elapsed=None if previous is None or source_time_s is None else float(source_time_s)-previous['source_time_s']
        shift=(elapsed is not None and 0.<=elapsed<previous['relative_times_s'][-1])
        source=(('SPATIAL_PREVIOUS_SUCCESS_REANCHORED' if previous_kind=='VERIFIED_COMPLETE_REFERENCE'
                 else 'SPATIAL_SOLVED_QP_LINEARIZATION_REANCHORED') if shift
                else 'BRAKING_ENVELOPE_EXACT_FINE_GRID_PREVIEW')
        for k in range(self.n):
            if shift:
                # Actual NLP execution or recovery can leave the ego behind the
                # old temporal witness. Reattach its speed profile to *actual
                # progress*, with the envelope's existing .5s feedback response.
                # Absolute source time controls causality/age, never grid indices.
                desired=float(np.interp(s,previous['station_m'],previous['speed_mps']))
                # Controls are acceleration ENDPOINTS for the NEXT coarse
                # interval. Sampling a(s_current) repeats the current endpoint;
                # at rest it remains exactly zero and loses all warm progress.
                # Invert station to the old witness's relative seconds, then
                # sample its next endpoint. Reroll from actual s/v/a as before.
                phase=float(np.interp(s,previous['station_m'],previous['relative_times_s']))
                feedforward=float(np.interp(phase+self.dt,previous['relative_times_s'],previous['acceleration_mps2']))
                wanted=feedforward+(desired-v)/.5
            else:
                desired=min(free_speed_mps,float(np.interp(s,self.arc,self.envelope)))
                # Follow the spatial envelope's slope as well as its speed.
                # Pure feedback lags a falling envelope, puts the station seed
                # beyond a tight curve, and samples the rising exit cap early.
                # This changes q/u when the preview changes; it is not merely
                # an OSQP x/y warm-start adjustment.
                spatial_step=max(.01,v*self.h)
                next_desired=min(free_speed_mps,float(np.interp(s+spatial_step,self.arc,self.envelope)))
                feedforward=(next_desired-desired)/spatial_step*v
                wanted=min(high,max(low,feedforward+(desired-v)/.5))
            end=min(high,max(low,min(a+self.jerk*self.dt,max(a-self.jerk*self.dt,wanted))))
            end,released=self._viable_preview_endpoint(v,a,end,min(high,a+self.jerk*self.dt))
            release_guards+=int(released)
            begin=a
            for j in range(1,self.sub+1):
                a=begin+(end-begin)*j/self.sub
                v+=a*self.h;s+=v*self.h
            endpoints.append(end)
        s,v,a=self._rollout(state,station,endpoints)
        times=np.arange(len(s))*self.h
        checks=dict(finite=bool(np.isfinite(s).all() and np.isfinite(v).all() and np.isfinite(a).all()),
            anchored=bool(s[0]==station and v[0]==state.v and a[0]==state.a),
            position_dynamics_error=float(np.max(abs(np.diff(s)-v[1:]*self.h))),
            velocity_dynamics_error=float(np.max(abs(np.diff(v)-a[1:]*self.h))),
            maximum_jerk=float(np.max(abs(np.diff(a)/self.h))),
            acceleration_bounds_excess=float(max(0.,low-a.min(),a.max()-high)),
            minimum_speed=float(v.min()),station_bounds_excess=float(max(0.,-s.min(),s.max()-self.route.length)),
            fine_time_step_s=self.h,coarse_time_step_s=self.dt,
            horizon_time_error=float(abs(times[-1]-self.options['horizon_s'])))
        # Route clipping is only a sampling-domain projection and is disclosed.
        # It never clips the actual state or claims the projected preview is a
        # dynamically feasible witness. x0 for retries uses raw s/v/a instead.
        sampling=np.clip(s,0.,self.route.length)
        checks['sampling_projection_max_m']=float(np.max(abs(sampling-s)))
        checks['jerk_viability_release_guard_count']=release_guards
        valid=(checks['finite'] and checks['anchored'] and checks['minimum_speed']>=-1e-8
            and checks['acceleration_bounds_excess']<=1e-8 and checks['maximum_jerk']<=self.jerk+1e-8
            and checks['position_dynamics_error']<=1e-9 and checks['velocity_dynamics_error']<=1e-9
            and checks['horizon_time_error']<=1e-9)
        return dict(raw_station_m=s,speed_mps=v,acceleration_mps2=a,sampling_station_m=sampling,
            relative_times_s=times,valid=bool(valid),checks=checks,source=source,
            previous_source_time_s=None if not shift else previous['source_time_s'],
            previous_source_kind=None if not shift else previous_kind,
            elapsed_s=None if not shift else elapsed,
            construction_rule=self.implementation,
            history_rule='Absolute source-time age gate; invert actual station to prior relative seconds and sample NEXT dt acceleration endpoint, .5s station-speed feedback, bounded slew, reroll actual s/v/a; no old position splice or video/planner index mixing')

    def _station_seed(self,state,station,free_speed_mps):
        return self._preview_seed(state,station,free_speed_mps)['sampling_station_m']

    @staticmethod
    def _hash_array(value):
        z=np.ascontiguousarray(value)
        return hashlib.sha256(str((z.shape,str(z.dtype))).encode()+z.tobytes()).hexdigest()

    @classmethod
    def _hash_sparse(cls,matrix):
        m=matrix.tocsc()
        return hashlib.sha256((str(m.shape)+cls._hash_array(m.data)+cls._hash_array(m.indices)+cls._hash_array(m.indptr)).encode()).hexdigest()

    def _qp(self,state,station,free_speed_mps,nominal_s):
        target=np.minimum(free_speed_mps,np.interp(nominal_s[::self.sub],self.arc,self.envelope))
        lower=self.lower.copy();upper=self.upper.copy()
        for row,value in zip(self.initial_rows,(station,state.v,state.a)):lower[row]=upper[row]=value
        upper[self.fine_bound_rows]=self.guarded_cap_at(nominal_s[1:])
        q=np.r_[np.zeros(self.qn),-2*self.options['speed_weight']*target,np.zeros(self.qn)]
        return dict(P=self.P,A=self.A,q=q,l=lower,u=upper,target_mps=target,
            preview_station_m=np.asarray(nominal_s),terminal_zero_mask=upper[self.fine_bound_rows]==0.)

    def _signatures(self,qp):
        return dict(P=self._hash_sparse(qp['P']),A=self._hash_sparse(qp['A']),
            **{k:self._hash_array(qp[k]) for k in ('q','l','u')})

    @staticmethod
    def _snapshot_record(snapshot):
        record={}
        for key,value in snapshot.items():
            if key in ('P','A'):
                record[key]=dict(format='csc',shape=list(value.shape),data=value.data.tolist(),
                    indices=value.indices.tolist(),indptr=value.indptr.tolist())
            elif isinstance(value,np.ndarray):
                record[key]=(np.where(np.isfinite(value),value,None).tolist()
                    if value.dtype.kind in 'fc' and not np.isfinite(value).all() else value.tolist())
            else:record[key]=value
        return record

    def _ledger(self):
        d=self.last_diagnostics;calls=d['QP_attempts'];now=time.perf_counter()
        self._cycle['attempts'].extend(dict(c) for c in calls[self._accounted_calls:])
        self._accounted_calls=len(calls)
        all_calls=self._cycle['attempts']
        d.update(total_elapsed_s=now-self._build_begin,
            remaining_time_s=max(0.,self._deadline-now),deadline_exceeded=now>self._deadline,
            cumulative_iterations=sum(c['iterations'] for c in calls),
            first_solve_iterations=calls[0]['iterations'] if calls else 0,
            retry_iterations=sum(c['iterations'] for c in calls if c['attempt_kind']=='RETRY'),
            total_solver_wall_s=sum(c['solver_wall_s'] for c in calls),
            first_solver_wall_s=calls[0]['solver_wall_s'] if calls else 0.,
            retry_solver_wall_s=sum(c['solver_wall_s'] for c in calls if c['attempt_kind']=='RETRY'),
            total_solve_calls=len(calls),retry_count=len(d['numerical_restarts']))
        d.update(cycle_reference_builds=self._cycle['reference_builds'],cycle_retry_count=self._cycle['retry_count'],
            cycle_cumulative_iterations=sum(c['iterations'] for c in all_calls),
            cycle_first_solve_iterations=all_calls[0]['iterations'] if all_calls else 0,
            cycle_retry_iterations=sum(c['iterations'] for c in all_calls if c['attempt_kind']=='RETRY'),
            cycle_total_solver_wall_s=sum(c['solver_wall_s'] for c in all_calls),
            cycle_elapsed_since_parent_start_s=(None if self._cycle['parent_start_s'] is None else now-self._cycle['parent_start_s']),
            cycle_attempts=list(all_calls))

    def _fail(self,kind,message):
        self._ledger();self.last_diagnostics.update(failure_kind=kind,passed=False)
        if self.last_snapshot is not None:
            self.last_diagnostics['failure_snapshot']=self._snapshot_record(self.last_snapshot)
        self._ledger()
        self.engine=None
        raise RouteSpeedReferenceError(message,self.last_diagnostics)

    def _remaining(self):
        remaining=self._deadline-time.perf_counter()
        if remaining<=0.:
            self._fail('TOTAL_TIME_BUDGET_EXHAUSTED','Route-speed total time budget exhausted')
        return remaining

    def _classify_status(self,status_value):
        names={value:name for name,value in self.status_values.items()}
        name=names.get(int(status_value),'UNKNOWN_STATUS')
        if name in ('OSQP_SOLVED','OSQP_SOLVED_INACCURATE'):return 'SOLVED',name
        if name=='OSQP_MAX_ITER_REACHED':return 'ITERATION_LIMIT',name
        if name=='OSQP_TIME_LIMIT_REACHED':return 'TIME_LIMIT',name
        if name in ('OSQP_PRIMAL_INFEASIBLE','OSQP_PRIMAL_INFEASIBLE_INACCURATE'):return 'QP_PRIMAL_INFEASIBLE',name
        if name in ('OSQP_DUAL_INFEASIBLE','OSQP_DUAL_INFEASIBLE_INACCURATE'):return 'QP_DUAL_INFEASIBLE',name
        return 'QP_UNSOLVED',name

    def build(self,state,station,free_speed_mps,source_time_s,*,deadline_s=None,cycle_start_s=None):
        import osqp
        self._build_begin=time.perf_counter();self.last_snapshot=None
        if deadline_s is None and self.time_budget_s is None:
            raise ValueError('An explicit finite reference budget or parent planning deadline is required')
        own_deadline=(self._build_begin+self.time_budget_s) if self.time_budget_s is not None else float(deadline_s)
        self._deadline=min(own_deadline,float(deadline_s)) if deadline_s is not None else own_deadline
        if not math.isfinite(self._deadline):raise ValueError('Nonfinite reference deadline')
        # OBB refinement changes obstacle constraints, not this static-route
        # reference problem. Reuse only the exact same actual state, input
        # reference and parent cycle. A later NLP solve does not invalidate an
        # already verified reference or create a new reference-phase deadline.
        cache_key=(float(self._deadline),float(source_time_s),float(station),float(free_speed_mps),
            tuple(sorted(asdict(state).items())),self._structure_signature()) if self.numerics else None
        if self.numerics and self._stage_cache is not None and self._stage_cache[0]==cache_key:
            _,targets,info,saved=self._stage_cache
            record=deepcopy(saved);self._stage_cache_reuses+=1
            record['reference_reuse']=dict(mode='EXACT_INPUT_SAME_PARENT_CYCLE',
                count=self._stage_cache_reuses,source_time_s=float(source_time_s),
                originally_verified_before_deadline=True,reference_phase_restarted=False,
                cache_lookup_wall_s=time.perf_counter()-self._build_begin,
                reused_after_reference_phase_deadline=time.perf_counter()>self._deadline,
                scope='Original 1D reference only; changed NLP/OBB problem must still be solved and checked')
            self.last_diagnostics=record['solver_diagnostics'];self.last_verified_reference=record
            return targets.copy(),{k:v.copy() for k,v in info.items()},record
        if self.numerics:self._stage_cache_reuses=0
        if (self._cycle is None or self._cycle['deadline_s']!=self._deadline
                or self._cycle['source_time_s']!=source_time_s):
            parent_start=cycle_start_s if cycle_start_s is not None else self._build_begin if deadline_s is None else None
            if parent_start is not None and (not math.isfinite(parent_start) or parent_start>self._build_begin):
                raise ValueError('Invalid parent planning start time')
            self._cycle=dict(deadline_s=self._deadline,source_time_s=source_time_s,parent_start_s=parent_start,
                reference_builds=0,retry_count=0,attempts=[])
        self._cycle['reference_builds']+=1;self._accounted_calls=0
        history=[];numerical_restarts=[];times=np.arange(self.n*self.sub+1)*self.h
        seed='BRAKING_ENVELOPE_EXACT_FINE_GRID_PREVIEW'
        self.last_diagnostics=dict(implementation=self.implementation,source_time_s=float(source_time_s),
            initial_state=asdict(state),initial_route_s_m=float(station),free_speed_mps=float(free_speed_mps),
            osqp_version=self.osqp_version,status_values=self.status_values,
            configured_budget_s=self.time_budget_s,available_budget_at_entry_s=max(0.,self._deadline-self._build_begin),
            budget_scope='One parent planning-period deadline shared by all reference geometry updates and retries',
            parent_deadline_supplied=deadline_s is not None,
            solver_settings=dict(eps_abs=1e-6,eps_rel=1e-6,max_iter=15000,polishing=True,
                rho=OSQP_RHO,adaptive_rho=OSQP_ADAPTIVE_RHO),
            per_solve_iteration_limit=15000,max_retries=1,retry_scope='Entire shared parent planning deadline',
            maximum_solve_calls=self.options['maximum_geometry_iterations']+1,
            theoretical_iteration_ceiling=15000*(self.options['maximum_geometry_iterations']+1),
            theoretical_iteration_ceiling_scope='Per reference build, not an aggregate planning-cycle iteration limit',
            additional_iteration_ceiling_from_retry=15000,
            timing_scope='perf_counter: reference preparation/setup/solve/verification; worker transport and failure JSON serialization reported separately',
            QP_attempts=[],numerical_restarts=numerical_restarts,geometry_iterations=history)
        self.last_diagnostics['numerical_options']=self.numerics
        self._remaining()
        required_release_speed=self._release_speed_loss(state.a)
        self.last_diagnostics['normal_jerk_stop_viability']=dict(
            current_speed_mps=float(state.v),current_acceleration_mps2=float(state.a),
            least_release_speed_loss_mps=required_release_speed,
            speed_reserve_mps=float(state.v-required_release_speed),
            fine_step_s=self.h,positive_jerk_bound_mps3=self.jerk,
            actual_state_changed=False,recovery_rule='Unchanged physical braking until a viable actual state; never reset acceleration to fabricate handback')
        if state.v<required_release_speed-1e-8:
            self._fail('INITIAL_JERK_STOP_INFEASIBLE',
                'Actual initial speed/negative acceleration cannot preserve nonnegative speed under normal jerk bounds')
        initial_preview=self._preview_seed(state,station,free_speed_mps,source_time_s)
        # A shifted history is only a candidate seed. If its reanchored dynamics
        # are invalid, fall back to the common envelope without changing state.
        if not initial_preview['valid'] and initial_preview['previous_source_time_s'] is not None:
            self.last_diagnostics['rejected_shifted_preview_checks']=initial_preview['checks']
            initial_preview=self._preview_seed(state,station,free_speed_mps)
        seed=initial_preview['source']
        self.last_diagnostics.update(preview_checks=initial_preview['checks'],preview_valid=initial_preview['valid'],
            preview_source=seed,previous_source_time_s=initial_preview['previous_source_time_s'],
            previous_source_kind=initial_preview.get('previous_source_kind'),
            previous_reference_elapsed_s=initial_preview['elapsed_s'],preview_history_rule=initial_preview['history_rule'])
        if not initial_preview['valid']:self._fail('INVALID_PREVIEW_SEED','Invalid current-state preview seed; actual state was not clipped')
        nominal_s=initial_preview['sampling_station_m']
        self.last_diagnostics.update(initial_seed_end_station_m=float(nominal_s[-1]),
            initial_seed_zero_cap_count=int(np.sum(self.guarded_cap_at(nominal_s[1:])==0.)))
        # No implicit OSQP cache: explicitly reanchor cross-cycle primal seeds
        # and name the saved dual's source time. Within a build, explicitly
        # reuse the preceding QP iterate. Record every exact x0 and y0.
        structure=self._structure_signature() if self.numerics else None
        if not self.numerics or structure!=self._engine_structure:self.engine=None
        warm=None;retry_pending=False;iteration=0;accepted=False;previous_signatures=None
        incumbent=None
        next_iteration_estimate_s=0.
        reference_exit_reason='MAXIMUM_GEOMETRY_ITERATIONS'
        while iteration<self.options['maximum_geometry_iterations']:
            if incumbent is not None and self._deadline-time.perf_counter()<=self.verification_reserve+next_iteration_estimate_s:
                stations,speeds,accelerations,target_actual=incumbent
                accepted=True;reference_exit_reason='RETURN_ON_TIME_VERIFIED_INCUMBENT'
                break
            attempt_begin=time.perf_counter();self._remaining()
            qp=self._qp(state,station,free_speed_mps,nominal_s);signatures=self._signatures(qp)
            cold=self.engine is None
            if retry_pending:
                x0=np.r_[initial_preview['raw_station_m'][::self.sub],initial_preview['speed_mps'][::self.sub],
                    initial_preview['acceleration_mps2'][::self.sub]]
                y0=np.zeros(self.A.shape[0]);initialization='CURRENT_ANCHOR_DYNAMIC_PREVIEW_PRIMAL_DUAL_ZERO'
            elif warm is not None:
                x0,y0=warm;initialization='EXPLICIT_PREVIOUS_QP_ITERATE_SAME_ANCHOR'
            elif (self.previous_osqp_warm is not None
                    and 0.<=source_time_s-self.previous_osqp_warm['source_time_s']<times[-1]
                    and self.previous_osqp_warm['y'].shape==(self.A.shape[0],)
                    and np.isfinite(self.previous_osqp_warm['y']).all()):
                # Reintegrate the primal from the current actual anchor;
                # reuse only the finite dual of an earlier residual-accepted
                # solved QP with this unchanged constraint row ordering.
                x0=np.r_[initial_preview['raw_station_m'][::self.sub],initial_preview['speed_mps'][::self.sub],
                    initial_preview['acceleration_mps2'][::self.sub]]
                y0=self.previous_osqp_warm['y'].copy()
                initialization='EXPLICIT_REANCHORED_PREVIEW_PRIMAL_PREVIOUS_SOLVED_DUAL'
            else:
                if self.numerics:
                    x0=np.r_[initial_preview['raw_station_m'][::self.sub],initial_preview['speed_mps'][::self.sub],
                        initial_preview['acceleration_mps2'][::self.sub]]
                    initialization='CURRENT_ANCHOR_DYNAMIC_PREVIEW_PRIMAL_DUAL_ZERO'
                else:
                    x0=np.zeros(3*self.qn);initialization='EXPLICIT_ZERO_PRIMAL_AND_DUAL'
                y0=np.zeros(self.A.shape[0])
            snapshot={k:(v.copy() if hasattr(v,'copy') else v) for k,v in qp.items()}
            snapshot.update(x0=x0.copy(),y0=y0.copy(),source_time_s=float(source_time_s),geometry_iteration=iteration,
                initialization=initialization,formulation_signatures=signatures,
                dual_history_source_time_s=(self.previous_osqp_warm['source_time_s'] if
                    initialization=='EXPLICIT_REANCHORED_PREVIEW_PRIMAL_PREVIOUS_SOLVED_DUAL' else None))
            self.last_snapshot=snapshot
            if self.snapshot_sink is not None:self.snapshot_sink(snapshot)
            remaining=self._remaining();setup_begin=time.perf_counter()
            if cold:
                self.engine=osqp.OSQP()
                self.engine.setup(P=self.P,q=qp['q'],A=self.A,l=qp['l'],u=qp['u'],verbose=False,
                    eps_abs=1e-6,eps_rel=1e-6,max_iter=15000,polishing=True,time_limit=remaining,
                    rho=OSQP_RHO,adaptive_rho=OSQP_ADAPTIVE_RHO)
                self._engine_structure=structure
            else:self.engine.update(q=qp['q'],l=qp['l'],u=qp['u'])
            self.engine.warm_start(x=x0,y=y0)
            remaining=self._remaining()-self.verification_reserve
            if remaining<=0:
                if incumbent is not None:
                    stations,speeds,accelerations,target_actual=incumbent
                    accepted=True;reference_exit_reason='RETURN_ON_TIME_VERIFIED_INCUMBENT'
                    break
                self._fail('TOTAL_TIME_BUDGET_EXHAUSTED','Insufficient time for solve and unchanged physical verification')
            self.engine.update_settings(time_limit=remaining)
            setup_s=time.perf_counter()-setup_begin;solve_begin=time.perf_counter()
            answer=self.engine.solve(raise_error=False);solve_s=time.perf_counter()-solve_begin
            kind,status_name=self._classify_status(answer.info.status_val)
            detail=dict(geometry_iteration=iteration,attempt_kind='RETRY' if retry_pending else 'INITIAL' if not self.last_diagnostics['QP_attempts'] else 'GEOMETRY_UPDATE',
                status=answer.info.status,status_name=status_name,status_val=int(answer.info.status_val),status_class=kind,
                iterations=int(answer.info.iter),solver_wall_s=solve_s,setup_update_wall_s=setup_s,
                attempt_wall_s=time.perf_counter()-attempt_begin,time_limit_at_solve_s=remaining,cold_solver=cold,
                initialization=initialization,x0_sha256=self._hash_array(x0),y0_sha256=self._hash_array(y0),
                dual_history_source_time_s=snapshot['dual_history_source_time_s'],
                formulation_signatures=signatures,
                changed_QP_components_from_previous=[] if previous_signatures is None else [k for k in signatures if signatures[k]!=previous_signatures[k]],
                terminal_zero_count=int(np.sum(qp['terminal_zero_mask'])),eps_abs=1e-6,eps_rel=1e-6,max_iter=15000,
                rho=OSQP_RHO,adaptive_rho=OSQP_ADAPTIVE_RHO)
            for name in ('prim_res','dual_res','obj_val','duality_gap','solve_time','setup_time','run_time'):
                value=float(getattr(answer.info,name,float('nan')));detail[name]=value if math.isfinite(value) else None
            self.last_diagnostics['QP_attempts'].append(detail);previous_signatures=signatures;retry_pending=False
            if answer.x is not None:snapshot['result_x']=np.array(answer.x,copy=True)
            if getattr(answer,'y',None) is not None:snapshot['result_y']=np.array(answer.y,copy=True)
            if kind=='TIME_LIMIT':
                self.engine=None
                if incumbent is not None and self._deadline-time.perf_counter()>0:
                    stations,speeds,accelerations,target_actual=incumbent
                    accepted=True;reference_exit_reason='RETURN_ON_TIME_VERIFIED_INCUMBENT_AFTER_REFINEMENT_TIMEOUT'
                    self.last_diagnostics['discarded_unverified_refinement']=True
                    break
                self._fail(kind,'Route-speed OSQP time limit reached; no retry')
            self._remaining()
            finite_solution=answer.x is not None and np.isfinite(answer.x).all()
            if incumbent is not None and (kind!='SOLVED' or not finite_solution):
                # Optional spatial refinement may fail even though a preceding
                # QP witness passed the original nonlinear geometry checks.
                # Return that witness, never the failed/new unverified iterate.
                self.engine=None
                stations,speeds,accelerations,target_actual=incumbent
                accepted=True;reference_exit_reason='RETURN_VERIFIED_INCUMBENT_AFTER_REFINEMENT_'+kind
                self.last_diagnostics['discarded_unverified_refinement']=True
                break
            residual=None
            if kind=='SOLVED' and finite_solution:
                values=self.A@answer.x
                residual=float(np.maximum(np.maximum(qp['l']-values,values-qp['u']),0.).max())
                detail['unscaled_constraint_residual']=residual
            retry_reason=('ITERATION_LIMIT' if kind=='ITERATION_LIMIT' else
                'ABSOLUTE_RESIDUAL_REJECTED_WITH_ORIGINAL_TOLERANCES' if residual is not None and residual>1e-4 else None)
            if retry_reason is not None and not numerical_restarts and self._cycle['retry_count']==0 and initial_preview['valid']:
                self._remaining()
                numerical_restarts.append(dict(reason=retry_reason,geometry_iteration=iteration,
                    failed_attempt=len(self.last_diagnostics['QP_attempts'])-1,
                    repair_class='OSQP_PRIMAL_DUAL_INITIALIZATION_ONLY_FIXED_QP',
                    preserves_formulation_signatures=signatures,remaining_shared_time_s=self._deadline-time.perf_counter(),
                    additional_per_solve_iteration_limit=15000,total_time_budget_reset=False))
                self._cycle['retry_count']+=1
                self.engine=None;warm=None;retry_pending=True
                continue
            if kind!='SOLVED':self._fail(kind,'Route-speed QP '+status_name+': '+answer.info.status)
            if not finite_solution:self._fail('NONFINITE_SOLUTION','Route-speed QP returned no finite primal solution')
            if (residual<=1e-4 and getattr(answer,'y',None) is not None and np.isfinite(answer.y).all()):
                self.previous_osqp_warm=dict(source_time_s=float(source_time_s),y=np.array(answer.y,copy=True))
            endpoints=answer.x[2*self.qn+1:]
            stations,speeds,accelerations=self._rollout(state,station,endpoints)
            if (residual<=1e-4 and np.isfinite(accelerations).all()
                    and speeds.min()>=-1e-4
                    and max(abs(np.diff(accelerations)/self.h))<=self.jerk+1e-4):
                self.previous_linearization=dict(source_time_s=float(source_time_s),
                    relative_times_s=times.copy(),acceleration_mps2=accelerations.copy(),
                    station_m=stations.copy(),speed_mps=speeds.copy())
                self.last_diagnostics['retained_solved_QP_linearization']=dict(
                    source_time_s=float(source_time_s),geometry_iteration=iteration,
                    constraint_residual=residual,executable_reference=False,
                    use='Next causal station preview only; reanchor and reverify from actual state')
            cap_violation=float(np.maximum(speeds[1:]-self.cap_at(stations[1:]),0.).max())
            target_actual=np.minimum(free_speed_mps,np.interp(stations[::self.sub],self.arc,self.envelope))
            target_change=float(np.max(abs(target_actual-qp['target_mps'])))
            history.append(dict(iteration=iteration,QP_status=answer.info.status,QP_iterations=int(answer.info.iter),
                constraint_residual=residual,actual_station_curve_cap_excess_mps=cap_violation,
                target_fixed_point_change_mps=target_change))
            accepted=residual<=1e-4 and cap_violation<=self.options['geometry_speed_tolerance_mps']
            self._remaining()
            if accepted and self.numerics:
                incumbent=tuple(v.copy() for v in (stations,speeds,accelerations,target_actual))
                self.last_diagnostics['verified_incumbent']=dict(geometry_iteration=iteration,
                    verified_before_deadline=True,verified_remaining_s=self._deadline-time.perf_counter(),
                    constraint_residual=residual,actual_station_curve_cap_excess_mps=cap_violation,
                    target_fixed_point_change_mps=target_change,certificate_scope='1D_REFERENCE_ONLY')
            if accepted and target_change<=.05:
                reference_exit_reason='GEOMETRY_TARGET_FIXED_POINT_CONVERGED'
                break
            if accepted:
                # The original finite-iteration routine already permits an
                # accepted, physically verified witness at the geometry cap
                # without target fixed-point convergence. Apply the same
                # acceptance rule at the shared wall-clock budget boundary:
                # do not destroy a valid incumbent by starting a refinement
                # that is unlikely to finish. No unsolved/late QP is accepted.
                elapsed=time.perf_counter()-attempt_begin
                remaining=self._deadline-time.perf_counter()
                reserve=1.25*elapsed+self.verification_reserve
                if remaining<=reserve:
                    reference_exit_reason='BUDGET_GUARD_VERIFIED_REFERENCE_TARGET_NOT_CONVERGED'
                    self.last_diagnostics['geometry_budget_guard']=dict(
                        remaining_shared_s=remaining,next_iteration_estimate_with_margin_s=reserve,
                        estimate_basis='1.25 times just-completed preparation/solve/verification wall time',
                        actual_constraint_residual=residual,actual_curve_cap_excess_mps=cap_violation,
                        target_fixed_point_change_mps=target_change,
                        physical_acceptance_rule_unchanged=True,unconverged_target_disclosed=True)
                    break
            if getattr(answer,'y',None) is not None and np.isfinite(answer.y).all():
                warm=(np.array(answer.x,copy=True),np.array(answer.y,copy=True))
            else:warm=None
            next_iteration_estimate_s=1.25*(time.perf_counter()-attempt_begin)
            nominal_s=.5*nominal_s+.5*np.clip(stations,0.,self.route.length);iteration+=1
        if not accepted and incumbent is not None:
            stations,speeds,accelerations,target_actual=incumbent
            accepted=True;reference_exit_reason='RETURN_VERIFIED_INCUMBENT_AT_GEOMETRY_LIMIT'
            self.last_diagnostics['discarded_unverified_refinement']=True
        if not accepted:self._fail('GEOMETRY_VERIFICATION','Route-speed QP geometry verification failed')
        if speeds.min() < -1e-4 or max(abs(np.diff(accelerations)/self.h))>self.jerk+1e-4:
            self._fail('WITNESS_BOUNDS','Route-speed witness violates speed/jerk bounds')
        self._remaining();self._ledger()

        coarse=stations[::self.sub]
        ref=self.route.reference.sample_at_s(coarse[1:self.planner.N+1])
        ref_info={key:ref[name] for key,name in [('ref_x','x_ref'),('ref_y','y_ref'),('ref_theta','theta_ref'),('ref_kappa','kappa_ref'),('ref_s','s_dist')]}
        record=dict(mode=MODE,source_time_s=float(source_time_s),initial_state=asdict(state),
            implementation=self.implementation,solver_diagnostics=self.last_diagnostics,
            nominal_station_seed=seed,
            numerical_restarts=numerical_restarts,
            initial_route_s_m=float(station),risk_RSS_EMA_free_speed_mps=float(free_speed_mps),
            fixed_6mps_cap_applied=False,reference_horizon_s=self.options['horizon_s'],
            relative_times_s=times.tolist(),absolute_times_s=(times+source_time_s).tolist(),
            station_m=stations.tolist(),speed_mps=speeds.tolist(),acceleration_mps2=accelerations.tolist(),
            curve_cap_mps=self.cap_at(stations).tolist(),
            nlp_target_speeds_mps=target_actual[1:self.planner.N+1].tolist(),
            nlp_feasible_reference_speeds_mps=speeds[::self.sub][1:self.planner.N+1].tolist(),
            nlp_target_stations_m=coarse[1:self.planner.N+1].tolist(),
            geometry_iterations=history,maximum_absolute_jerk_mps3=float(max(abs(np.diff(accelerations)/self.h))),
            feasible_longitudinal_reference=True,collision_free_2D_certificate=False,
            target_semantics='Distance-envelope desired speeds; a separate jerk-feasible witness supplies station/time references. Targets are not instantaneous executable commands.',
            curvature_sampling_guard_m=self.options['spatial_guard_m'],
            reference_geometry='STATIC_PERMITTED_ROUTE; no reconstructed ego future or actor truth',
            inherited_risk_RSS_EMA_retained=True)
        self._remaining();self._ledger()
        self.last_diagnostics.update(passed=True,reference_exit_reason=reference_exit_reason,
            target_fixed_point_converged=(self.last_diagnostics['verified_incumbent']['target_fixed_point_change_mps']<=.05
                if self.numerics else history[-1]['target_fixed_point_change_mps']<=.05))
        if self.numerics:
            self.last_diagnostics['accepted_geometry_iteration']=self.last_diagnostics['verified_incumbent']['geometry_iteration']
            self.last_diagnostics['returned_reference_curve_cap_excess_mps']=float(np.maximum(speeds[1:]-self.cap_at(stations[1:]),0.).max())
        self.previous_reference=dict(source_time_s=float(source_time_s),relative_times_s=times.copy(),
            acceleration_mps2=accelerations.copy(),station_m=stations.copy(),speed_mps=speeds.copy())
        if self.numerics:
            self._remaining()
            candidate_cache=(cache_key,np.asarray(record['nlp_target_speeds_mps']).copy(),
                {k:v.copy() for k,v in ref_info.items()},deepcopy(record))
            # Copying the audit record is part of this reference generation.
            self._remaining()
            self._stage_cache=candidate_cache
            self.last_verified_reference=record
        return np.asarray(record['nlp_target_speeds_mps']),ref_info,record
