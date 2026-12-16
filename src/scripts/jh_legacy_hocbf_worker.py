"""Original planner plus original398 OSQP in the existing Anaconda runtime."""
from __future__ import annotations
import hashlib
import inspect
import json
from pathlib import Path
import platform
import sys
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shapely import wkt
from planning_control.controlled_ego_336 import SpatialRoute
from planning_control.jh_legacy_planner import LegacyPlannerAdapter,packet_from_dict,ForbiddenCallGuard
from planning_control.jh_original_hocbf import OriginalHOCBFBackend
from planning_control.route_speed_reference import RouteSpeedReferenceError


def main():
    planner=None;shield=None;forecast_shield=None;guard=ForbiddenCallGuard()
    for line in sys.stdin:
        try:
            m=json.loads(line);op=m['op']
            if op=='initialize':
                if planner is not None:raise ValueError('Already initialized')
                d=m['data']
                if set(d)!={'route_points','corridor_wkt','vehicle','planner_parameters','explicit_parameters','config'}:raise ValueError('Unexpected initialization fields')
                planner=LegacyPlannerAdapter(SpatialRoute(d['route_points']),wkt.loads(d['corridor_wkt']),d['vehicle'],d['planner_parameters'],d['explicit_parameters'],d['config'])
                import casadi,numpy,numba,shapely,osqp,scipy
                result=dict(python=platform.python_version(),executable=sys.executable,nlp_cache=planner.cv.cache_info(),
                    versions={p.__name__:p.__version__ for p in (casadi,numpy,numba,shapely,osqp,scipy)},
                    actual_classes=dict(planner=type(planner.planner).__name__,optimizer=type(planner.planner.solver).__name__,extension=type(planner.cv).__name__),
                    source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('four/game_theoretic_planner_v8.py','four/casadi_game_solver.py','four/common_types_v1.py','planning_control/creep_policy.py','planning_control/jh_legacy_planner.py','planning_control/prediction_occupancy.py','planning_control/jh_legacy_geometry.py','planning_control/candidate_validity.py')})
                if d['config'].get('kinematic_consistency',{}).get('enabled'):
                    result['source_sha256']['planning_control/jh_bicycle_planner.py']=hashlib.sha256((ROOT/'planning_control/jh_bicycle_planner.py').read_bytes()).hexdigest()
                if d['config'].get('route_speed_profile',{}).get('enabled'):
                    result['source_sha256']['planning_control/route_speed_reference.py']=hashlib.sha256((ROOT/'planning_control/route_speed_reference.py').read_bytes()).hexdigest()
                if d['config'].get('explicit_clearance_release',{}).get('enabled'):
                    result['source_sha256']['planning_control/explicit_clearance_release.py']=hashlib.sha256((ROOT/'planning_control/explicit_clearance_release.py').read_bytes()).hexdigest()
            elif op in ('initialize_hocbf','initialize_hocbf_forecast'):
                if (shield if op=='initialize_hocbf' else forecast_shield) is not None:raise ValueError('Already initialized original filter')
                backend=OriginalHOCBFBackend(m['parameters'])
                if op=='initialize_hocbf':shield=backend
                else:forecast_shield=backend
                result=dict(actual_class=type(backend.shield).__module__+'.'+type(backend.shield).__name__,
                    source_path=inspect.getfile(type(backend.shield)),parameters=vars(backend.shield.config),
                    purpose='ACTUAL_CONTROL_PROPOSALS' if op=='initialize_hocbf' else 'FORECAST_ONLY_INDEPENDENT_WARM_START',
                    source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('four/safety_shield_v4_osqp.py','four/hocbf_constraint_core.py')})
            elif op=='plan':
                if set(m)-{'op','packet','risk_context','field_support'}:raise ValueError('Unexpected plan fields')
                field_record=None
                if planner.cfg.get('conflict_field'):
                    from conflict_field import build
                    planner.cv.field_values,field_record=build(planner.cfg['conflict_field'],m['risk_context'],m['field_support'],m['packet']['source_time_s'])
                with guard:result=planner.plan(packet_from_dict(m['packet']),m.get('risk_context'))
                if field_record is not None:
                    result['conflict_field']=field_record
                    result['actual_nlp_risk_parameters'].update(
                        implicit_cost_type='ADVECTED_HIDDEN_OCCUPANCY_V1',
                        geometry_field_directly_consumed=True,
                        gaussian_grid_directly_consumed=False,
                        mapping='path beliefs -> time-varying conflict field; inherited risk/RSS/EMA and backup weights')
                result['forbidden_call_count']=len(guard.calls)
            elif op=='prime_speed_reference':
                # Update only the causal EMA memory during a shared approach.
                # No hypothetical plan is executed and no future state is read.
                if not planner.cfg.get('computation_mode'):
                    raise ValueError('Priming is limited to explicit offline comparison')
                from planning_control.paper_risk_inference import validate_planner_risk
                packet=packet_from_dict(m['packet']);context=m['risk_context']
                validate_planner_risk(context,packet.source_time_s,max_age_s=planner.cfg.get('risk_context_max_age_s',.061))
                previous=getattr(planner,'_last_speed_prime',None)
                if previous is not None and packet.source_time_s<=previous:raise ValueError('Non-increasing speed priming clock')
                speed=planner.planner.speed_profile.calculate_v_des(context['final_belief'],
                    planner.cfg['topology_prior']['d_los_m'],packet.ego.v)
                planner._last_speed_prime=packet.source_time_s
                result=dict(source_time_s=packet.source_time_s,free_speed_reference_mps=speed,
                    executed=False,information='Current actual state and current causal risk only')
            elif op=='legacy_filter':
                if shield is None:raise ValueError('Original filter is not initialized')
                result=shield.filter(m['data'])
            elif op=='legacy_filter_forecast':
                if forecast_shield is None:raise ValueError('Forecast filter is not initialized')
                result=forecast_shield.filter(m['data'])
            elif op=='hocbf_statistics':
                result=dict(actual_proposal_calls=0 if shield is None else shield.calls,
                    forecast_only_calls=0 if forecast_shield is None else forecast_shield.calls,
                    forecast_backend_separate_from_actual=True)
            elif op=='close':
                print(json.dumps(dict(ok=True,result=dict(forbidden_calls=guard.calls,original_hocbf_calls=0 if shield is None else shield.calls,
                    forecast_hocbf_calls=0 if forecast_shield is None else forecast_shield.calls))),flush=True);break
            else:raise ValueError('Unsupported operation')
            print(json.dumps(dict(ok=True,result=result),ensure_ascii=False,allow_nan=False,separators=(',',':')),flush=True)
        except Exception as exc:
            if isinstance(exc,RouteSpeedReferenceError):
                # Transmit one structured snapshot. Do not duplicate a large
                # matrix dump into stderr, the error string and every control.
                traceback.print_tb(exc.__traceback__,file=sys.stderr)
                print(type(exc).__name__+': '+exc.message,file=sys.stderr)
                payload=dict(ok=False,error=type(exc).__name__+'('+repr(exc.message)+')',
                    failure_kind=exc.diagnostics['failure_kind'],reference_diagnostics=exc.diagnostics)
            else:
                traceback.print_exc(file=sys.stderr);payload=dict(ok=False,error=repr(exc))
            print(json.dumps(payload,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=='__main__':main()
