"""Explicit dynamic-clearance adaptation of the existing static-wall cascade.

No scenario or hidden truth is accepted. OSQP is imported only by the worker.
The scalar QP variable is centre-speed acceleration [m/s²]; steering rate is
provided by the tracker and is included in the derivative, not a lateral-a alias.
"""
from __future__ import annotations

import math
import time
import numpy as np


def clearance_constraint(ego, target, steering_rate, vehicle, margin, p1, p2,
                         radius_rate=0., radius_acceleration=0.):
    """Return A*a <= b (or A*a-slack<=b), retaining all moving-radius terms."""
    phi=float(ego.phi); delta=float(ego.steering); v=float(ego.v)
    ratio=vehicle['rear_axle_to_center_fraction']; lr=vehicle['wheelbase_m']*ratio
    beta=math.atan(ratio*math.tan(delta))
    beta_prime=ratio/(math.cos(delta)**2*(1+(ratio*math.tan(delta))**2))
    chi=phi+beta; e=np.array([math.cos(chi),math.sin(chi)]); normal=np.array([-e[1],e[0]])
    xy=np.array([ego.x,ego.y]); other=np.array([target['x'],target['y']])
    r=xy-other; distance=float(np.linalg.norm(r))
    if distance<=1e-8:raise ValueError('Coincident centres: clearance derivative is singular')
    n=r/distance; w=v*e-np.array([target['vx'],target['vy']])
    radius=.5*math.hypot(ego.length,ego.width)+.5*math.hypot(target['length'],target['width'])+margin
    target_a=np.array([target.get('ax',0.),target.get('ay',0.)])
    rate=v/lr*math.sin(beta)+beta_prime*steering_rate
    normal_acceleration=v*rate*normal
    radial_speed=float(n@w); h=distance-radius
    hdot=radial_speed-radius_rate
    known=float((w@w-radial_speed**2)/distance+n@(normal_acceleration-target_a)-radius_acceleration)
    coefficient=float(n@e)
    rhs=known+(p1+p2)*hdot+p1*p2*h
    return dict(A=-coefficient,b=float(rhs),h_m=h,hdot_mps=hdot,psi1_mps=hdot+p1*h,
        distance_m=distance,radius_m=radius,radius_rate_mps=radius_rate,
        radius_acceleration_mps2=radius_acceleration,known_hddot_mps2=known,
        acceleration_coefficient=coefficient,ego_motion_heading_rad=chi,
        ego_motion_heading_rate_rad_s=rate,target_ax_assumed_mps2=float(target_a[0]),
        target_ay_assumed_mps2=float(target_a[1]))


def constraint_residual(row,acceleration,slack=0.):
    """Nonnegative means satisfied; raw and slack-adjusted values are distinct."""
    return float(row['b']-row['A']*acceleration+slack)


def failure_result(status,lower,reason):
    return dict(acceleration=float(lower),slack=None,status=str(status),success=False,
        fallback=True,failure_reason=str(reason),solve_wall_s=0.,iterations=None,
        solver_run_time_s=None,deadline_exceeded=False)


def make_optimizer(config):
    """Reuse existing CBFConfig/CBFQPOptimizer P, q and physical limits.

    Its old static-wall solver fixes A=1. We explicitly replace the constraint
    matrix with dynamic coefficients instead of passing a coefficient it ignores.
    """
    import osqp
    from scipy import sparse
    from four.safety_shield_v4_osqp import CBFConfig,CBFQPOptimizer

    class DynamicQPOptimizer(CBFQPOptimizer):
        def __init__(self,cfg):
            self.settings=dict(cfg); self.capacity=int(cfg['max_constraints'])
            self.config=CBFConfig(a_min=cfg['a_min'],a_max=cfg['a_max'],w_slack=cfg['w_slack'])
            # Divide the ENTIRE objective by w_slack. This leaves its minimizer
            # and relative weights exactly unchanged, while avoiding a 1e5
            # objective magnitude in conflicting soft rows. Variables stay
            # physical [acceleration, slack], with no hidden unit conversion.
            self.objective_scale=1./self.config.w_slack
            self.P=sparse.diags([self.objective_scale,1.],format='csc')
            m=self.capacity
            indices=np.r_[0,np.arange(2,m+2),1,np.arange(2,m+2)]
            data=np.r_[1.,np.zeros(m),1.,-np.ones(m)]
            self.A=sparse.csc_matrix((data,indices,np.array([0,m+1,2*m+2])),shape=(m+2,2))
            self.q=np.zeros(2); self.l=np.r_[cfg['a_min'],0.,np.full(m,-np.inf)]
            self.u=np.r_[cfg['a_max'],np.inf,np.full(m,1e9)]
            self.solver=osqp.OSQP()
            self.solver.setup(P=self.P,q=self.q,A=self.A,l=self.l,u=self.u,
                warm_starting=True,verbose=False,adaptive_rho=True,
                eps_abs=cfg['eps_abs'],eps_rel=cfg['eps_rel'],max_iter=cfg['max_iter'],
                time_limit=cfg['solver_time_limit_s'])

        def solve_rows(self,nominal,rows,lower,upper):
            if len(rows)>self.capacity:raise ValueError('Dynamic QP capacity exceeded, no constraint silently dropped')
            if lower>upper: return failure_result('INVALID_EXECUTION_BOUNDS',lower,'lower exceeds upper')
            begin=time.perf_counter();m=self.capacity
            co=np.zeros(m); bounds=np.full(m,1e9)
            for i,row in enumerate(rows):co[i]=row['A'];bounds[i]=row['b']
            try:
                self.solver.update(q=np.array([-float(np.clip(nominal,lower,upper))*self.objective_scale,0.]),
                    Ax=np.r_[1.,co,1.,-np.ones(m)],
                    l=np.r_[lower,0.,np.full(m,-np.inf)],u=np.r_[upper,np.inf,bounds])
                result=self.solver.solve(); elapsed=time.perf_counter()-begin
                status=str(result.info.status).lower();x=np.asarray(result.x,dtype=float)
                deadline=(elapsed>self.settings['solver_time_limit_s'] or
                          status in ('run time limit reached','time limit reached'))
                if status not in ('solved','solved inaccurate') or x.size!=2 or not np.isfinite(x).all() or deadline:
                    out=failure_result(status,lower,'deadline' if deadline else 'non-solved or invalid QP solution')
                    out.update(solve_wall_s=elapsed,deadline_exceeded=deadline,iterations=int(result.info.iter))
                    return out
                return dict(acceleration=float(x[0]),slack=float(x[1]),status=status,success=True,
                    fallback=False,failure_reason='',solve_wall_s=elapsed,iterations=int(result.info.iter),
                    solver_run_time_s=float(result.info.run_time),deadline_exceeded=False)
            except Exception as exc:
                out=failure_result('QP_EXCEPTION',lower,type(exc).__name__+': '+str(exc))
                out['solve_wall_s']=time.perf_counter()-begin;return out

    return DynamicQPOptimizer(config)
