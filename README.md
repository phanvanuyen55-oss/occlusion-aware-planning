# Intersection planning experiments

Code for two intersection scenes and three planners: **Proposed**, **EM**, and **FRS**.

Proposed uses the time-varying conflict risk field and a 1 m OBB separation margin in both scenes.

## Project layout

```text
PeerJ_Code/
├── src/
│   ├── peerj_planning/       Public interfaces and scene runners
│   │   ├── scenes/          Scene 1 and Scene 2 integration
│   │   ├── perception/      Observation and visibility interfaces
│   │   ├── risk/            Evidence and belief inference
│   │   ├── planners/        Proposed, EM and FRS interfaces
│   │   ├── control/         State, vehicle model and control interfaces
│   │   └── evaluation/      Metrics
│   ├── planning_control/    Proposed NLP, tracking and execution modules
│   ├── experiments/         EM/FRS adapters and scene implementations
│   ├── datasets/            Geometry and simulation sensing
│   ├── three/               Belief and risk-model components
│   ├── four/                NLP and HOCBF components
│   ├── scene_geometry/      Map and reference-route adapters
│   └── resources/           Shared initialization templates
├── configs/                 Scene and method settings
├── native/                  EM C++ code and Windows worker
├── scripts/                 Run, input preparation, metrics and plotting
├── environments/            Python environments
├── data/                    Prepared inputs
└── results/                 Run outputs
```

The internal implementation modules retain their import names. Use the scripts below as the project entry points.

## Installation

The controller uses Python 3.12. The Proposed worker uses a separate Python environment with CasADi and OSQP.

```powershell
py -3.12 -m venv .venv-controller
.\.venv-controller\Scripts\python.exe -m pip install -r requirements-controller.txt

py -3.13 -m venv .venv-worker
.\.venv-worker\Scripts\python.exe -m pip install -r requirements-worker.txt
```

Run commands from the project directory with the controller environment active, or replace `python` with `.\.venv-controller\Scripts\python.exe`. `--worker-python` selects the Proposed worker interpreter.

## Scene inputs

Both scene input packages are included in `data/scene1` and `data/scene2`. A new installation uses these files directly and does not need the original workspace. See `data/README.md` for the input inventory and units.

Run commands with the controller interpreter, for example:

```powershell
.\.venv-controller\Scripts\python.exe scripts/run_experiment.py --scene scene1 --method proposed --check
```

Use `--data-root` to select another prepared input directory. `scripts/prepare_inputs.py` is retained for copying inputs from the original workspace to a new, empty directory; it is not required for the included inputs.

## Run experiments

```powershell
python scripts/run_experiment.py --scene scene1 --method proposed --worker-python .venv-worker/Scripts/python.exe --output results/scene1_proposed
python scripts/run_experiment.py --scene scene1 --method em --output results/scene1_em
python scripts/run_experiment.py --scene scene1 --method frs --output results/scene1_frs

python scripts/run_experiment.py --scene scene2 --method proposed --worker-python .venv-worker/Scripts/python.exe --output results/scene2_proposed
python scripts/run_experiment.py --scene scene2 --method em --output results/scene2_em
python scripts/run_experiment.py --scene scene2 --method frs --output results/scene2_frs
```

Check an entry point with `--check`. Use `--duration` for a shorter run, for example `--duration 4.90` for Scene 1 or `--duration 0.02` for Scene 2. Scene 1 loads its saved common approach and starts independent control at 4.88 s. The default duration is 20 s.

Each output directory contains `states.csv`, `summary.json`, planning records and control records. Proposed also writes risk and execution records.

## Configurations

| Configuration | Reference speed | Implicit cost | OBB margin |
| --- | ---: | --- | ---: |
| `configs/scene1/proposed.json` | 12.5 m/s | Conflict field | 1 m |
| `configs/scene2/proposed.json` | 10 m/s | Conflict field | 1 m |

Select a configuration with `--config`:

```powershell
python scripts/run_experiment.py --scene scene1 --method proposed --config configs/scene1/proposed.json --worker-python .venv-worker/Scripts/python.exe --output results/scene1_proposed
```

Full planner settings are in `configs/scene1/initialization.json` and `configs/scene2/initialization.json`. The scene geometry configuration is `configs/scene1/scene.json`. The EM and FRS profiles are in the corresponding scene directories.

## Metrics and figures

```powershell
python scripts/calculate_metrics.py results/scene1_proposed results/scene1_em results/scene1_frs --output results/scene1_metrics.csv
python scripts/plot_results.py --runs Proposed=results/scene1_proposed EM=results/scene1_em FRS=results/scene1_frs --output results/scene1_comparison.png
```

The plot contains speed, VRU body clearance and longitudinal acceleration. Each curve uses its own recorded time range.

## EM worker

On Windows, the entry point uses `native/bin/online_em_worker_configurable.exe`. Select another worker with `--em-binary`.

To build from source, install CMake, a C++17 compiler and OSQP 0.4.1, then run:

```powershell
powershell -File scripts/build_em.ps1 -OsqpRoot "PATH_TO_OSQP_0_4_1"
```

The executable is generated in `build/em`. The launcher also searches this directory.
