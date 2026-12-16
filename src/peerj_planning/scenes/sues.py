"""Scene 2 entry points using one prepared intersection package."""
from __future__ import annotations
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile

from peerj_planning.paths import PROJECT,SOURCE,check_inputs,read,save,initialization,em_binary


def run(profile,inputs,output,worker_python=None,binary=None):
    from experiments.sues251552 import run_full,run_em,run_frs
    source=check_inputs('scene2',inputs)
    output=Path(output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    prepared=Path(tempfile.mkdtemp(prefix='scene2_inputs_',dir=output.parent))
    for p in source.iterdir():
        if p.is_file():shutil.copy2(p,prepared/p.name)
    wi=initialization('scene2',profile,worker_python)
    if profile['method']=='proposed':
        from conflict_field import enable
        enable(wi['config'],read(prepared/'hypothetical_paths.json'),read(prepared/'risk_config.json'))
    save(prepared/'worker_initialization.json',wi)
    manifest=read(prepared/'manifest.json')
    manifest['duration_s']=profile['duration_s'];manifest['reference_speed_mps']=profile['reference_speed_mps']
    manifest['source_fingerprints']={};save(prepared/'manifest.json',manifest)
    task=read(prepared/'frozen_task.json')
    save(prepared/'status.json',dict(status='COMPLETE',content='PREPARED_SCENE_PACKAGE'))
    save(prepared/'protected_inputs.json',{})
    run_full.PACKAGE=prepared
    run_em.PACKAGE=prepared;run_em.BINARY=em_binary(binary)
    run_frs.FULL=prepared;run_frs.EM=prepared
    # The scene-2 FRS runner has the same .01 s execution clock.
    run_frs.RUN_DURATION_S=profile['duration_s']
    module={'proposed':run_full,'em':run_em,'frs':run_frs}[profile['method']]
    module.main(Namespace(output=output))
    save(output/'run_configuration.json',dict(profile=profile,input_directory=str(source)))
    return read(output/'summary.json')
