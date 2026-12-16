"""Copy the experiment inputs from an existing workspace."""
import argparse
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'data')
    a=p.parse_args();source=a.workspace.resolve();target=a.output.resolve()
    for sub in ['scene','history']:
        old=source/'场景1改/data'/sub
        dest=target/'scene1'/sub
        if dest.exists():raise FileExistsError(dest)
        shutil.copytree(old,dest)
    package=source/'outputs/sues251552_full_margin1_brake9p32_20261208_01/package'
    out=target/'scene2';out.mkdir(parents=True,exist_ok=False)
    for file in package.iterdir():
        if file.is_file() and file.suffix in ('.json','.geojson'):shutil.copy2(file,out/file.name)
    # Each runner works from this common prepared scene package.
    (out/'protected_inputs.json').write_text('{}\n',encoding='utf-8')
    (out/'status.json').write_text(json.dumps(dict(status='COMPLETE',content='PREPARED_SCENE_PACKAGE'))+'\n',encoding='utf-8')
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8-sig'))
    manifest['source_fingerprints']={}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(str(target))


if __name__=='__main__':main()
