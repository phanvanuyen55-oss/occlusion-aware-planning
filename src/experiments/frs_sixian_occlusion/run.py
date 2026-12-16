"""Independent FRS preflight, static export or evaluator-owned closed-loop run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Check sources, imports and static initialization")
    mode.add_argument("--static-scene", action="store_true", help="Export the static-only map/R0 context")
    mode.add_argument("--closed-loop", action="store_true",help="Run independent FRS integration; evaluator owns CSV")
    parser.add_argument("--duration",type=float,default=2.,help="Independent validation duration, at most20s")
    parser.add_argument("--search-horizon",type=float,default=3.,help="A* search horizon, independent of0.2s replanning")
    parser.add_argument("--output", type=Path, help="JSON output path (required for static export)")
    args = parser.parse_args(argv)
    if args.closed_loop:
        if args.output is None:parser.error('--closed-loop requires a new --output directory')
        from .evaluation import run_closed_loop
        from dataclasses import replace
        from .config import FRSConfig
        run_closed_loop(args.output,duration_s=args.duration,
            planner_config=replace(FRSConfig(),search_horizon_s=args.search_horizon))
        return 0
    if args.static_scene:
        if args.output is None:parser.error('--static-scene requires --output')
        from .scene_adapter import build_scene_context
        scene=build_scene_context()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(scene.as_static_dict(),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print('Static scene exported to '+str(args.output.resolve()))
        return 0
    if not args.preflight:
        parser.error("Choose --preflight, --static-scene or --closed-loop")
    from .audit import main as audit_main
    return audit_main(["--output", str(args.output)] if args.output else [])


if __name__ == "__main__":
    raise SystemExit(main())
