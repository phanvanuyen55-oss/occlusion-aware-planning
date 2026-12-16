"""Run one scene and one planner."""
from __future__ import annotations
import argparse
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src/scene_geometry')]
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['PYTHONUTF8']='1'
os.environ['PYTHONPATH']=str(ROOT/'src')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',choices=['scene1','scene2'],required=True)
    p.add_argument('--method',choices=['proposed','em','frs'],default='proposed')
    p.add_argument('--config',type=Path)
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--worker-python',type=Path)
    p.add_argument('--em-binary',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--duration',type=float)
    p.add_argument('--check',action='store_true',help='Check configuration, input files and method imports')
    a=p.parse_args()
    from peerj_planning.paths import check_inputs,read,save,em_binary
    cfg=read(a.config or ROOT/'configs'/a.scene/(a.method+'.json'))
    if cfg['scene']!=a.scene or cfg['method']!=a.method:p.error('Configuration scene/method does not match the command')
    if a.method=='proposed' and (cfg.get('implicit_cost')!='conflict_field' or cfg.get('obb_margin_m')!=1.0):
        p.error('Proposed uses conflict_field with a 1 m OBB margin')
    if a.duration is not None:
        if not 0<a.duration<=20:p.error('--duration must be in (0,20]')
        if a.scene=='scene1' and a.duration<=4.88:p.error('Scene 1 independent execution starts at4.88s')
        cfg['duration_s']=a.duration
    base=check_inputs(a.scene,a.data_root)
    importlib.import_module('planning_control.jh_legacy_planner')
    importlib.import_module('experiments.frs_sixian_occlusion.controller')
    importlib.import_module('experiments.sues251552.run_em')
    if a.method=='em' and not em_binary(a.em_binary).is_file():p.error('Build the EM worker or pass --em-binary')
    if a.check:
        print(json.dumps(dict(scene=a.scene,method=a.method,config=cfg,inputs=str(base),status='READY'),ensure_ascii=False,indent=2));return
    output=(a.output or ROOT/'results'/f'{a.scene}_{a.method}_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    if output.exists():p.error('Output directory already exists: '+str(output))
    os.environ['PEERJ_RUN_OUTPUT']=str(output)
    module=importlib.import_module('peerj_planning.scenes.'+('sixian' if a.scene=='scene1' else 'sues'))
    result=module.run(cfg,a.data_root,output,a.worker_python,a.em_binary)
    save(output/'run_profile.json',cfg)
    print(json.dumps(dict(output=str(output),result=result),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
