"""Zhang--Fisac 2021 FRS conservative planner: staged Sixian adaptation.

Corrected reachability math, search records and prediction primitives are
available, with fixed-cutoff FRS collision checks and independent open-loop
lattice decisions, physical tracking and replanning. The executable integration
uses V2 bounded-turn observed-bicycle tubes, V3 fixed-heading lost-vehicle
dynamics and V4 persistent vehicle-set conditioning from shared current-frame
depth-free evidence. V5 binds occlusion and collision projections to the same
immutable vehicle state and preserves disconnected shadow branches.
V6 adds a verified outward segment-cover fallback for invalid numeric unions.
V7 also encloses numeric affine failures and withholds invalid empty evidence.
Anonymous-model alignment and
recovery-policy improvements remain separate work; the new model needs a fresh
fair closed-loop comparison before effectiveness claims.
"""

ADAPTATION_NAME = "基于 Zhang–Fisac 2021 代码的 FRS 保守规划适配版"
STAGE = "VERIFIED_AFFINE_VEHICLE_PROJECTION_INTEGRATION"
READY_FOR_CLOSED_LOOP = True

