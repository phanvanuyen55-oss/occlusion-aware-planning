"""Strict case configuration and JH-package adapter. No planning algorithm here."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import yaml
from planning_control.evidence_sampling_time import TIMING_SCHEMA,resolve_evidence_timing
from planning_control.perception_coverage import COVERAGE_SCHEMA,resolve_coverage
from planning_control.candidate_validity import validation_schema,resolve_validation

ROOT=Path(__file__).resolve().parents[1]


class CaseError(ValueError):pass


def project_path(value):
    p=Path(value)
    return (p if p.is_absolute() else ROOT/p).resolve()


def read_json(path):return json.loads(project_path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REF={'path':str,'sha256':str,'field':str}
SCHEMA={
 'schema_version':int,
 'case':{'id':str,'adapter':str,'group_id':str,'recording':str,'dataset_version':str},
 'data':{'source_csv':str,'source_sha256':str,'scene_package':str,'unit_evidence_config':REF,
         'window_s':[float,float],'units':{'position':str,'velocity':str,'acceleration':str,'angle':str,'time':str},
         'coordinates':{'position_scale':float,'velocity_scale':float,'rotation_rad':float,'translation_xy':[float,float],'reference_point':str}},
 'roles':{'ego_id':str,'occluder_id':str,'target_id':str,'namespace':str},
 'initialization':{'source':str,'expected_state':(dict,type(None))},
 'history':{'start_time_s':(float,type(None)),'memory_ttl_s':float,'policy':str},
 'time':{'takeover_s':float,'source_dt_s':float,'source_gap_tolerance_s':float,'planning_period_s':float,'control_max_step_s':float,
         'maximum_duration_s':float,'deadline_s':float,'confirmation_frames':int,'simulate_delay':bool},
 'geometry':{'templates':REF,'orientation':REF,'policy':{'size_multiplier':float,'orientation_mode':str,'observer_yaw_offset_rad':float,'observer_centre_bias':float},
             'path':{'duplicate_distance_m':float,'arc_resample_spacing_m':float}},
 'task':{'goal':REF,'corridor':REF,'interaction_region':REF,'body_clearance_m':float,'corridor_tolerance_m2':float},
 'background':{'excluded_ids':[str],'exclusion_reason':(str,type(None)),'synthetic_ablation':bool,'expected_count':(int,type(None))},
 'sensor':REF,
 'parameters':{k:REF for k in ('vehicle','planner','strategy','legacy_policy','performance','cv_adapter','topology_prior','risk','hypothetical_paths')},
 'prediction':{'model':str,'nearest_objects':int,'selection_mode':str,'grid_dt_s':float,'horizon_s':float},
 'methods':{'definition':REF,'reference_framework':REF},
 'hocbf':{'target_id':str,'hidden_paths':[str],'gate':str,'parameters':REF,'hard_stop_distance_m':float,'diagnostic_change_tolerance_mps2':float},
 'evaluation':{'collision_area_tolerance_m2':float,'diagnostic_ids':[str],'stop_at_first_overlap':bool,'reference_passage_time_s':(float,type(None))},
 'runtime':{'worker_python':str,'worker_script':str,'transport_timeout_s':float,'planning_budget_s':float},
 'output':{'directory':str},
 'equivalence':{'baseline_output':(str,type(None)),'tolerances':{'control':float,'position':float,'heading':float,'speed':float,'risk':float,'geometry':float,'time':float},'timing_excluded':bool},
}


def case_schema(config):
    """Same optional-field specification for loader and template validators."""
    schema=dict(SCHEMA)
    if 'evidence_timing' in config:schema['evidence_timing']=TIMING_SCHEMA
    if 'perception_coverage' in config:schema['perception_coverage']=COVERAGE_SCHEMA
    if 'candidate_validation' in config:schema['candidate_validation']=validation_schema(config['candidate_validation'])
    if 'kinematic_consistency' in config:
        from planning_control.jh_bicycle_planner import SCHEMA as KINEMATIC_SCHEMA
        schema['kinematic_consistency']=KINEMATIC_SCHEMA
    if 'execution_validation' in config:
        from planning_control.jh_execution_validation import SCHEMA as EXECUTION_SCHEMA
        schema['execution_validation']=EXECUTION_SCHEMA
    if 'failure_recovery' in config:
        from planning_control.jh_failure_recovery import SCHEMA as RECOVERY_SCHEMA
        schema['failure_recovery']=RECOVERY_SCHEMA
    if 'speed_constraint_policy' in config:
        from planning_control.speed_constraint_policy import SCHEMA as SPEED_SCHEMA
        schema['speed_constraint_policy']=SPEED_SCHEMA
    if 'background_continuation' in config:
        from datasets.jh_background_continuation import continuation_schema
        schema['background_continuation']=continuation_schema(config['background_continuation'])
    if 'background_heading' in config:
        from datasets.jh_background_heading import SCHEMA as HEADING_SCHEMA
        schema['background_heading']=HEADING_SCHEMA
    if 'hidden_creep_takeover_enabled' in config:
        schema['hidden_creep_takeover_enabled']=bool
    if 'hidden_speed_cap_override_enabled' in config:
        schema['hidden_speed_cap_override_enabled']=bool
    if 'longitudinal_jerk' in config:
        from planning_control.longitudinal_jerk import SCHEMA as JERK_SCHEMA
        schema['longitudinal_jerk']=JERK_SCHEMA
    if 'obb_nlp_constraints' in config:
        from planning_control.obb_nlp_constraints import SCHEMA as OBB_SCHEMA
        schema['obb_nlp_constraints']=OBB_SCHEMA
    if 'nlp_solver_options' in config:
        from planning_control.jh_bicycle_planner import SOLVER_OPTIONS_SCHEMA
        schema['nlp_solver_options']=SOLVER_OPTIONS_SCHEMA
    return schema


class UniqueLoader(yaml.SafeLoader):pass
def _mapping(loader,node,deep=False):
    result={}
    for k,v in node.value:
        key=loader.construct_object(k,deep=deep)
        if key in result:raise CaseError('Duplicate YAML key: '+str(key))
        result[key]=loader.construct_object(v,deep=deep)
    return result
UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,_mapping)


def validate_shape(value,schema,where='case'):
    if isinstance(schema,dict):
        if not isinstance(value,dict):raise CaseError(where+': expected mapping')
        missing=set(schema)-set(value);extra=set(value)-set(schema)
        if missing or extra:raise CaseError(f'{where}: missing={sorted(missing)}, unsupported/misspelled={sorted(extra)}')
        for k,s in schema.items():validate_shape(value[k],s,where+'.'+k)
    elif isinstance(schema,list):
        if not isinstance(value,list):raise CaseError(where+': expected list')
        if len(schema)>1:
            if len(value)!=len(schema):raise CaseError(where+': wrong list length')
            for i,(v,s) in enumerate(zip(value,schema)):validate_shape(v,s,f'{where}[{i}]')
        else:
            for i,v in enumerate(value):validate_shape(v,schema[0],f'{where}[{i}]')
    else:
        allowed=schema if isinstance(schema,tuple) else (schema,)
        numeric=(float in allowed and isinstance(value,(int,float)) and not isinstance(value,bool))
        if not numeric and not any(type(value) is t for t in allowed):raise CaseError(f'{where}: wrong type {type(value).__name__}, expected {allowed}')
        if numeric and not math.isfinite(value):raise CaseError(where+': nonfinite value')


def resolve_ref(ref,field,bindings):
    p=project_path(ref['path'])
    if not p.is_file():raise CaseError(field+': missing resource '+str(p))
    if sha(p)!=ref['sha256']:raise CaseError(field+': source SHA256 mismatch: '+str(p))
    obj=read_json(p)
    if ref['field']:
        try:
            for k in ref['field'].split('.'):obj=obj[int(k)] if isinstance(obj,list) else obj[k]
        except (KeyError,ValueError,IndexError,TypeError) as exc:raise CaseError(field+': missing JSON field '+ref['field']) from exc
    bindings.append(dict(config_field=field,usage='RESOLVED_PARAMETER_RESOURCE',actual_use='resolved.'+field,
        final_value=obj,source=str(p),source_field=ref['field'],source_sha256=ref['sha256']))
    return deepcopy(obj)


def load_case(path):
    p=project_path(path)
    try:cfg=yaml.load(p.read_text(encoding='utf-8-sig'),Loader=UniqueLoader)
    except yaml.YAMLError as exc:raise CaseError('Invalid YAML: '+str(exc)) from exc
    # Optional in schema1 so all frozen YAMLs retain their absolute gate and
    # resolved values. Only explicitly enabled cases derive a source-clock gate.
    validate_shape(cfg,case_schema(cfg))
    if cfg['schema_version']!=1:raise CaseError('Unsupported schema_version')
    adapter=cfg['case']['adapter']
    if adapter not in ('jh_package_v1','sind_package_v1'):raise CaseError('Unsupported adapter: '+adapter)
    if 'hidden_creep_takeover_enabled' in cfg and adapter!='jh_package_v1':
        raise CaseError('Hidden-creep takeover ablation is implemented for JH only')
    expected_namespace='OnSiteVRU_JH_vehicle' if adapter=='jh_package_v1' else 'vehicle'
    if cfg['roles']['namespace']!=expected_namespace:raise CaseError(adapter+' requires namespace '+expected_namespace)
    if len({cfg['roles'][k] for k in ('ego_id','occluder_id','target_id')})!=3:raise CaseError('Role IDs must be distinct')
    if cfg['data']['units']!=dict(position='m',velocity='m/s',acceleration='m/s^2',angle='rad',time='s'):raise CaseError('JH adapter requires publisher-verified SI/radians/seconds')
    c=cfg['data']['coordinates']
    point='PROJECTED_BOUNDING_BOX_CENTER_AS_MODEL_GEOMETRY_CENTER' if adapter=='jh_package_v1' else 'SIND_MEASURED_GEOMETRY_CENTER'
    if (c['position_scale'],c['velocity_scale'],c['rotation_rad'],c['translation_xy'],c['reference_point'])!=(1.,1.,0.,[0.,0.],point):
        raise CaseError('JH adapter supports verified native identity coordinates only; nonidentity transform not implemented')
    if cfg['initialization']['source']!='EXACT_RAW_EGO_SAMPLE':raise CaseError('Unsupported initialization source')
    if adapter=='sind_package_v1' and cfg['geometry']['policy']!=dict(size_multiplier=1.,orientation_mode='legacy',observer_yaw_offset_rad=0.,observer_centre_bias=0.):
        raise CaseError('sind_package_v1 preserves accepted measured geometry; geometry stress variants not implemented')
    if cfg['history']['policy']!='ALL_AVAILABLE_LEGAL_OBSERVATIONS_IN_WINDOW':raise CaseError('Unsupported history policy')
    if cfg['time']['simulate_delay']:raise CaseError('Computation-delay simulation is not supported by current executor')
    if cfg['prediction']['model']!='LAST_LAWFUL_MEASUREMENT_CV' or cfg['prediction']['nearest_objects']!=8 or cfg['prediction']['selection_mode']!='NEAREST_LEGAL_EUCLIDEAN_CENTRES':raise CaseError('Only frozen CV / nearest-eight protocol is supported')
    if cfg['hocbf']['hidden_paths']:raise CaseError('Original398 filter has no hidden-path constraint interface')
    if cfg['hocbf']['gate']!='EXACT_398_HARD_STOP_OR_PREDICTED_CONFLICT':raise CaseError('Unsupported HOCBF gate')
    if not cfg['evaluation']['stop_at_first_overlap']:raise CaseError('Formal evaluation must stop at first overlap')
    if cfg['evaluation']['reference_passage_time_s'] is not None:raise CaseError('Efficiency reference support needs an explicit provenance adapter; not implemented')
    if not cfg['equivalence']['timing_excluded']:raise CaseError('Wall-clock timing is not a deterministic equivalence field')
    if cfg['roles']['ego_id'] in cfg['background']['excluded_ids']:raise CaseError('Ego replacement is separate from background exclusion')
    if len(set(cfg['background']['excluded_ids']))!=len(cfg['background']['excluded_ids']):raise CaseError('Duplicate background exclusion')
    if cfg['background']['excluded_ids'] and (not cfg['background']['synthetic_ablation'] or not cfg['background']['exclusion_reason']):raise CaseError('Background exclusion requires synthetic label and reason')
    lo,hi=cfg['data']['window_s'];t=cfg['time']
    from datasets.jh_background_continuation import resolve_continuation
    try:continuation=resolve_continuation(cfg.get('background_continuation'),cfg)
    except ValueError as exc:raise CaseError(str(exc)) from exc
    if not lo<=t['takeover_s']<t['deadline_s'] or t['takeover_s']>hi or (continuation is None and t['deadline_s']>hi):
        raise CaseError('Invalid source/takeover/deadline window')
    hs=cfg['history']['start_time_s']
    if hs is not None and not lo<=hs<t['takeover_s']:raise CaseError('History start must be inside source window and before takeover')
    for k in ('source_dt_s','planning_period_s','control_max_step_s','maximum_duration_s'):
        if t[k]<=0:raise CaseError('time.'+k+' must be positive')
    bindings=[];resolved={}
    for field,ref in [('unit_evidence',cfg['data']['unit_evidence_config']),('templates',cfg['geometry']['templates']),('orientation',cfg['geometry']['orientation']),
        ('goal',cfg['task']['goal']),('corridor',cfg['task']['corridor']),('interaction_region',cfg['task']['interaction_region']),('sensor',cfg['sensor']),
        ('method_definitions',cfg['methods']['definition']),('framework',cfg['methods']['reference_framework']),('hocbf_parameters',cfg['hocbf']['parameters'])]:
        resolved[field]=resolve_ref(ref,field,bindings)
    for k,v in cfg['parameters'].items():resolved[k]=resolve_ref(v,k,bindings)
    if 'background_heading' in cfg:
        from datasets.jh_background_heading import resolve_heading
        try:resolved['background_heading']=resolve_heading(cfg['background_heading'],cfg,resolved['orientation'])
        except ValueError as exc:raise CaseError(str(exc)) from exc
        bindings.append(dict(config_field='background_heading',usage='OPT_IN_BACKGROUND_GEOMETRY',
            actual_use='construct_case -> apply_heading before environment/history; shared frame and track yaw, no planner parameter change',
            final_value=resolved['background_heading'],source=str(p)))
    # Native unit provenance helper currently reads these cached paths. Resolve
    # them once against project root so caller cwd cannot alter meaning.
    if adapter=='jh_package_v1':
        for key in ('publisher_readme','downloaded_readme','download_manifest','publisher_view'):
            resolved['unit_evidence'][key]=str(project_path(resolved['unit_evidence'][key]))
    cfg['data']['source_csv']=str(project_path(cfg['data']['source_csv']));cfg['data']['scene_package']=str(project_path(cfg['data']['scene_package']))
    cfg['runtime']['worker_python']=str(project_path(cfg['runtime']['worker_python']));cfg['runtime']['worker_script']=str(project_path(cfg['runtime']['worker_script']))
    cfg['output']['directory']=str(project_path(cfg['output']['directory']))
    if cfg['equivalence']['baseline_output'] is not None:cfg['equivalence']['baseline_output']=str(project_path(cfg['equivalence']['baseline_output']))
    for name in (cfg['data']['source_csv'],cfg['runtime']['worker_python'],cfg['runtime']['worker_script']):
        if not Path(name).is_file():raise CaseError('Missing file: '+name)
    if sha(Path(cfg['data']['source_csv']))!=cfg['data']['source_sha256']:raise CaseError('Raw CSV SHA256 mismatch')
    frame=resolved['framework']
    if not isinstance(frame,dict) or 'request' not in frame:raise CaseError('Reference framework must resolve to the frozen common object')
    # Referenced immutable numeric maps use the accepted map schema. Reject a
    # misspelling even when hidden inside a newly authored parameter resource.
    for name,reference in [('vehicle',frame['vehicle']),('planner',frame['planner']),('strategy',frame['request']['strategy']),
        ('legacy_policy',frame['legacy_policy']),('performance',frame['request']['performance']),('cv_adapter',frame['request']['cv_adapter']),
        ('topology_prior',frame['request']['topology_prior']),('risk',frame['risk_inference_config']),('sensor',frame['visibility_config'])]:
        def shape(v):
            if isinstance(v,dict):return {k:shape(x) for k,x in v.items()}
            if isinstance(v,list):return list
            if v is None:return (type(None),str,float,int)
            return type(v)
        validate_shape(resolved[name],shape(reference),'parameters.'+name)
    if resolved['performance']['nlp_capacity_bins']!=[8] or resolved['cv_adapter']['maximum_actors']!=8:raise CaseError('Frozen eight-slot capacity required')
    if (resolved['planner']['dt'],resolved['planner']['N']*resolved['planner']['dt'])!=(cfg['prediction']['grid_dt_s'],cfg['prediction']['horizon_s']):raise CaseError('CV grid/horizon and original NLP grid disagree')
    if cfg['hocbf']['target_id'] not in (cfg['roles']['target_id'],):raise CaseError('Current single-target strategy/HOCBF contract must share the configured target; use another case to select a different target')
    if set(resolved['method_definitions'])!={'reactive_only','worst_case_hidden','no_hocbf','full'}:raise CaseError('Frozen four-method definition must contain exactly the four supported methods')
    if cfg['hocbf']['hard_stop_distance_m']!=resolved['legacy_policy']['explicit_hard_stop_distance']:raise CaseError('HOCBF clearance mapping and explicit policy hard-stop distance must agree')
    if project_path(cfg['runtime']['worker_script'])!=ROOT/'scripts/jh_legacy_hocbf_worker.py':raise CaseError('Unsupported planner/filter worker for current migrated algorithm version')
    resolved['risk'],timing=resolve_evidence_timing(resolved['risk'],cfg['time']['source_dt_s'],cfg.get('evidence_timing'))
    try:resolved['sensor']=resolve_coverage(resolved['sensor'],cfg.get('perception_coverage'))
    except ValueError as exc:raise CaseError(str(exc)) from exc
    try:validation=resolve_validation(cfg.get('candidate_validation'),cfg)
    except ValueError as exc:raise CaseError(str(exc)) from exc
    if 'kinematic_consistency' in cfg:
        from planning_control.jh_bicycle_planner import resolve_consistency
        try:resolved['kinematic_consistency']=resolve_consistency(cfg['kinematic_consistency'],cfg)
        except ValueError as exc:raise CaseError(str(exc)) from exc
    if 'nlp_solver_options' in cfg:
        from planning_control.jh_bicycle_planner import resolve_solver_options
        try:resolved['nlp_solver_options']=resolve_solver_options(cfg['nlp_solver_options'],cfg)
        except ValueError as exc:raise CaseError(str(exc)) from exc
    if 'execution_validation' in cfg:
        from planning_control.jh_execution_validation import resolve_execution
        try:resolved['execution_validation']=resolve_execution(cfg['execution_validation'],cfg)
        except ValueError as exc:raise CaseError(str(exc)) from exc
    if 'failure_recovery' in cfg:
        from planning_control.jh_failure_recovery import resolve_recovery
        try:resolved['failure_recovery']=resolve_recovery(cfg['failure_recovery'],cfg)
        except ValueError as exc:raise CaseError(str(exc)) from exc
    if 'speed_constraint_policy' in cfg:
        from planning_control.speed_constraint_policy import resolve_speed_policy
        try:
            resolved['speed_constraint_policy']=resolve_speed_policy(cfg['speed_constraint_policy'],resolved['vehicle'],resolved['planner'],
                cfg.get('kinematic_consistency'),cfg.get('candidate_validation'))
        except ValueError as exc:raise CaseError(str(exc)) from exc
        bindings.append(dict(config_field='speed_constraint_policy',usage='OPT_IN_SPEED_CONSTRAINTS' if resolved['speed_constraint_policy'] else 'DISABLED_LEGACY_BEHAVIOR',
            actual_use='separate reference / finite experimental policy cap / unchanged physical cap; shared NLP-checker fine-node descriptor',
            final_value=resolved['speed_constraint_policy'],source=str(p)))
    if validation is not None:
        bindings.append(dict(config_field='candidate_validation',usage='FINAL_RUNTIME_ARGUMENT',
            actual_use='LegacyPlannerAdapter.plan -> all-lawful CandidateCheckContext -> identical two-branch checks -> explicit backup selection -> original emergency on failure',
            final_value=validation,source=str(p)))
    if 'perception_coverage' in cfg:
        bindings.append(dict(config_field='perception_coverage',usage='FINAL_RUNTIME_ARGUMENT',
            actual_use='VisibilityConfig coverage -> sensed_detections/warmup and PaperRiskInference coverage/visibility/blind geometry',
            final_value=resolved['sensor'],source=str(p)))
    bindings.append(dict(config_field='effective.evidence_timing',usage='FINAL_RUNTIME_ARGUMENT',
        actual_use='PaperRiskInference._kinematics maximum_derivative_gap_s; source measurement timestamps only',
        final_value=timing,source=str(p)))
    return dict(config=cfg,resolved=resolved,bindings=bindings,evidence_timing=timing,source_config_path=str(p),source_config_sha256=sha(p))


def configure_package(baseline,options):
    from datasets.visibility_2d import VisibilityConfig
    from datasets.jh_geometry_contract import GeometryPolicy
    group=deepcopy(baseline.group);config=deepcopy(baseline.config)
    if config['video_id']!=options['recording']:raise CaseError('Recording does not match supplied package')
    lo,hi=options['window_s']
    if lo<group['start_time_s']-1e-7 or hi>group['end_time_s']+1e-7:raise CaseError('Requested window exceeds this adapter package; raw extraction adapter required')
    group.update(group_id=options['group_id'],observer=options['roles']['ego_id'],designated_occluder=options['roles']['occluder_id'],targets=[options['roles']['target_id']],
                 start_time_s=lo,end_time_s=hi,rows=[r for r in group['rows'] if lo-1e-8<=float(r['frame_time'])<=hi+1e-8],
                 times=[t for t in group['times'] if lo-1e-8<=t<=hi+1e-8])
    present={r['vehicle_id'].strip() for r in group['rows']}
    for oid in options['roles'].values():
        if oid not in present:raise CaseError('Configured participant missing from source window: '+oid)
    config['time']['nominal_dt_s']=options['source_dt_s'];config['dimensions']['templates']=options['templates'];config['orientation']=options['orientation']
    return group,config,VisibilityConfig.from_dict(options['sensor']),GeometryPolicy(**options['geometry_policy'])


def construct_case(loaded):
    from scripts.run_jh01_closed_loop_comparison import make_scene,initialize
    from datasets.jh_background_ablation import FixedIdAblationEnvironment
    c=loaded['config'];r=loaded['resolved'];base=deepcopy(r['framework']);roles=c['roles'];t=c['time']
    options=dict(source_csv=c['data']['source_csv'],source_sha256=c['data']['source_sha256'],unit_evidence=r['unit_evidence'],
        roles={k:roles[k] for k in ('ego_id','occluder_id','target_id')},group_id=c['case']['group_id'],recording=c['case']['recording'],window_s=c['data']['window_s'],
        source_dt_s=t['source_dt_s'],templates=r['templates'],orientation=r['orientation'],sensor=r['sensor'],geometry_policy=c['geometry']['policy'],
        vehicle_and_path=dict(vehicle=r['vehicle'],path=c['geometry']['path']))
    baseline=deepcopy(base['baseline']);baseline.update(source_package=c['data']['scene_package'],ego_original_id=roles['ego_id'],
        target_original_id=roles['target_id'],designated_occluder_original_id=roles['occluder_id'])
    baseline['takeover'].update(source_time_s=t['takeover_s'],memory_horizon_s=c['history']['memory_ttl_s'])
    if c['case']['adapter']=='sind_package_v1':
        from datasets.sind_four_method_scene import construct_scene
        scene,route,evidence=construct_scene(c,r)
    else:scene,route,_,evidence,_=make_scene(baseline,case_options=options)
    if str(evidence['source_version'])!=c['case']['dataset_version']:raise CaseError('Configured dataset version differs from verified publisher evidence')
    missing=set(c['background']['excluded_ids'])-set(scene.tracks)
    if missing:raise CaseError('Excluded IDs absent from package/window: '+str(sorted(missing)))
    if r.get('background_heading') is not None:
        from datasets.jh_background_heading import apply_heading
        apply_heading(scene,r['background_heading'])
    from datasets.jh_background_continuation import extend_scene,make_environment
    if c.get('background_continuation',{}).get('enabled'):
        scene=extend_scene(scene,roles['ego_id'],c['background_continuation'],t['deadline_s'])
    env=make_environment(scene,roles['ego_id'],c['background']['excluded_ids'])
    count=len(scene.tracks)-1-len(c['background']['excluded_ids'])
    if c['background']['expected_count'] is not None and count!=c['background']['expected_count']:raise CaseError(f'Background count {count} != configured expectation {c["background"]["expected_count"]}')
    start,initial=initialize(scene,route,r['vehicle'],baseline,ego_id=roles['ego_id'])
    expected=c['initialization']['expected_state']
    if expected is not None and expected!=asdict(initial):raise CaseError('Configured expected initial state differs from selected raw ego sample')
    task=dict(goal=r['goal'],assumed_corridor=r['corridor'],offline_interaction_region_wkt=r['interaction_region'],scene_uid=scene.uid,
        initial_state=asdict(initial),start_time_s=t['takeover_s'],task_deadline_original_time_s=t['deadline_s'],
        region_use='Goal passage evaluation and figures only, never risk/obstacle prediction',no_road_map_or_right_of_way_asserted=True)
    # Preserve exact existing numerical guide construction and interpolation.
    from planning_control.controlled_ego_336 import SpatialRoute
    from shapely.geometry import Point
    s_goal=float(route.line.project(Point(task['goal']['center_x_m'],task['goal']['center_y_m'])))
    guide_points=[p for p,s in zip(route.points,route.arc) if s<s_goal-1e-9]+[route.point(s_goal)]
    guide=SpatialRoute(guide_points)
    cfg=deepcopy(base['request']);cfg.update(worker_python=c['runtime']['worker_python'],worker_script=c['runtime']['worker_script'],
        worker_transport_timeout_s=c['runtime']['transport_timeout_s'],planning_period_s=t['planning_period_s'],planning_wall_time_budget_s=c['runtime']['planning_budget_s'],
        cv_adapter=r['cv_adapter'],topology_prior=r['topology_prior'],strategy=deepcopy(r['strategy']),performance=r['performance'],
        nlp_actor_selection=dict(mode=c['prediction']['selection_mode'],count=c['prediction']['nearest_objects'],ego_original_id=roles['ego_id'],ego_namespace=roles['namespace']))
    cfg['strategy']['legacy_explicit_target_original_id']=c['hocbf']['target_id']
    if 'hidden_creep_takeover_enabled' in c:
        cfg['hidden_creep_takeover_enabled']=c['hidden_creep_takeover_enabled']
    if 'hidden_speed_cap_override_enabled' in c:
        cfg['hidden_speed_cap_override_enabled']=c['hidden_speed_cap_override_enabled']
    from planning_control.prediction_occupancy import provenance_from_case
    cfg['prediction_occupancy_metadata']=provenance_from_case(c,r)
    if 'candidate_validation' in c:cfg['candidate_validation']=resolve_validation(c['candidate_validation'],c)
    if 'kinematic_consistency' in c:cfg['kinematic_consistency']=deepcopy(r['kinematic_consistency'])
    if 'nlp_solver_options' in c:cfg['nlp_solver_options']=deepcopy(r['nlp_solver_options'])
    if 'obb_nlp_constraints' in c:
        from planning_control.obb_nlp_constraints import resolve_obb_constraints
        cfg['obb_nlp_constraints']=resolve_obb_constraints(c['obb_nlp_constraints'],cfg)
    if 'execution_validation' in c:cfg['execution_validation']=deepcopy(r['execution_validation'])
    if 'longitudinal_jerk' in c:
        from planning_control.longitudinal_jerk import resolve_jerk_policy
        cfg['longitudinal_jerk']=resolve_jerk_policy(c['longitudinal_jerk'],cfg)
    if 'failure_recovery' in c:cfg['failure_recovery']=deepcopy(r['failure_recovery'])
    if r.get('speed_constraint_policy') is not None:cfg['speed_constraint_policy']=deepcopy(r['speed_constraint_policy'])
    if c['case']['adapter']=='sind_package_v1':
        # Freshness is a sensor-clock interface bound, not a Bayes/evidence
        # parameter. Keep the frozen0.06s derivative gate unchanged.
        cfg['risk_context_max_age_s']=scene.dt+t['source_gap_tolerance_s']
    cfg['background_ablation']=dict(label=c['background']['exclusion_reason'],excluded_original_ids=c['background']['excluded_ids'],source_scene_uid=scene.uid,selection_rule='FIXED_ORIGINAL_ID_FOR_ENTIRE_REPLAY')
    jh=deepcopy(base['jh_config']);jh['task'].update(maximum_duration_s=t['maximum_duration_s'],control_step_s=t['control_max_step_s'],
        collision_area_tolerance_m2=c['evaluation']['collision_area_tolerance_m2'],visible_confirmation_frames=t['confirmation_frames'])
    jh['goal']['minimum_obb_clearance_from_intersection_m']=c['task']['body_clearance_m'];jh['corridor']['containment_tolerance_m2']=c['task']['corridor_tolerance_m2']
    base.update(request=cfg,baseline=baseline,jh_config=jh,vehicle=r['vehicle'],planner=r['planner'],legacy_policy=r['legacy_policy'],
        risk_inference_config=r['risk'],visibility_config=r['sensor'],raw_source_path=c['data']['source_csv'],raw_source_sha256=c['data']['source_sha256'],
        unit_evidence=evidence,scene_uid=scene.uid)
    base['worker_initialization']=dict(route_points=guide.points,corridor_wkt=task['assumed_corridor']['wkt'],vehicle=r['vehicle'],planner_parameters=r['planner'],
        explicit_parameters=deepcopy(r['framework']['worker_initialization']['explicit_parameters']),config=deepcopy(r['framework']['worker_initialization']['config']))
    # All explicit assessment values come from the configured legacy policy.
    from planning_control.explicit_vru_risk import ExplicitVRURiskConfig
    base['worker_initialization']['explicit_parameters']={n:r['legacy_policy']['explicit_'+n] for n in ExplicitVRURiskConfig.__dataclass_fields__ if 'explicit_'+n in r['legacy_policy']}
    return dict(scene=scene,route=route,env=env,base=base,task=task,start_step=start,initial=initial,case_options=options)
