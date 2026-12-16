"""Project-relative configuration and input paths."""
from __future__ import annotations
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT/'src'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def data_root(value=None):
    return Path(value or os.environ.get('PEERJ_DATA_ROOT',PROJECT/'data')).resolve()


def initialization(scene, profile, worker_python=None):
    result=read(PROJECT/'configs'/scene/'initialization.json')
    cfg=result['config']
    cfg['worker_python']=str(Path(worker_python or sys.executable).resolve())
    cfg['worker_script']='scripts/jh_legacy_hocbf_worker.py'
    cfg['planning_period_s']=profile['planning_period_s']
    cfg['obb_nlp_constraints']['safety_margin_m']=profile.get('obb_margin_m',1.0)
    cfg.pop('conflict_field',None)
    return result


def scene1_configuration(inputs, profile):
    cfg=read(PROJECT/'configs/scene1/scene.json')
    base=data_root(inputs)/'scene1'
    for key,name in [('xml','CHN_SixianFullMap-1_scene.xml'),('csv','inferred_states.csv'),
                     ('ancillary','ancillary_geometry_full.geojson'),('map_provenance','assumptions.json')]:
        cfg[key]=str(base/'scene'/name)
    cfg['scene_root']=str(base/'scene')
    cfg['template']='resources/templates/base/full/closed_loop/full'
    cfg['method']='full';cfg['reference_speed_mps']=profile['reference_speed_mps']
    cfg['planning_period_s']=profile['planning_period_s']
    cfg['deadline_s']=20.0
    cfg['background_continuation']['end_time_s']=20.0
    return cfg


def em_binary(value=None):
    suffix='.exe' if os.name=='nt' else ''
    candidates=[Path(value)] if value else [PROJECT/'native/bin'/('online_em_worker_configurable'+suffix),
                                          PROJECT/'build/em'/('online_em_worker_configurable'+suffix)]
    return next((p.resolve() for p in candidates if p.is_file()),candidates[0].resolve())


def check_inputs(scene, root):
    base=data_root(root)/scene
    names=(['scene/inferred_states.csv','scene/CHN_SixianFullMap-1_scene.xml',
            'history/handover.json','history/prepared_prefix.json.gz','history/common/inputs.jsonl.gz']
           if scene=='scene1' else ['manifest.json','background_states.json','frozen_task.json',
                                   'worker_initialization.json','risk_config.json','hypothetical_paths.json'])
    missing=[str(base/n) for n in names if not (base/n).is_file()]
    if missing: raise FileNotFoundError('Prepare inputs with scripts/prepare_inputs.py. Missing: '+', '.join(missing))
    return base
