# Included scene inputs

The input files for both scenes are included. Extract the complete project and use the default `data` directory; no access to the original workspace is required.

```text
scene1/
├── scene/
│   ├── inferred_states.csv
│   ├── CHN_SixianFullMap-1_scene.xml
│   ├── ancillary_geometry_full.geojson
│   └── assumptions.json
└── history/
    ├── frozen_task.json
    ├── full_initialization.json
    ├── handover.json
    ├── hypothetical_paths.json
    ├── prepared_prefix.json.gz
    ├── protocol.json
    ├── risk_config.json
    └── common/
        ├── inputs.jsonl.gz
        └── static_reference.json

scene2/
├── manifest.json
├── background_states.json
├── reference_path.json
├── frozen_task.json
├── corridor.geojson
├── corridor_provenance.json
├── hypothetical_paths.json
├── risk_config.json
├── hocbf_request.json
├── worker_initialization.json
├── original_ego_reference_for_evaluation_only.json
├── protected_inputs.json
└── status.json
```

Scene 1 contains the Sixian–Xilin reconstructed trajectories and the complete 60-lanelet map. Its saved common approach, handover state and observation history initialize independent control at 4.88 s. The reconstructed background covers 0–9.12 s; subsequent background motion follows the configured constant-velocity continuation through 20 s. R0 route geometry is included under `src/scene_geometry/soft_route_r0_v1`.

Scene 2 contains the prepared SUES251552 background, reference path, road corridor, task and initialization inputs. `original_ego_reference_for_evaluation_only.json` is an evaluation reference.

Positions and dimensions use metres. Time uses seconds. Speed uses metres per second. The selected runtime profiles and initialization settings are in `configs/`. Both Proposed profiles use the conflict risk field and a 1 m OBB separation margin.

`input_manifest.json` records the size and SHA-256 digest of each scene input. To create a separate input directory from the original workspace, run `scripts/prepare_inputs.py --workspace PATH_TO_EXISTING_WORKSPACE --output NEW_INPUT_DIRECTORY`.
