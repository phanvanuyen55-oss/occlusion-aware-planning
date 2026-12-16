"""Demo for the full Chapter 3 hidden-VRU inference chain.

Run from the repository root:

    python demos/demo_inference_engine.py

The script is self-contained and does not depend on CARLA, ROS, SUMO, or any
external simulator. Grid masks, distances, arrival-time differences, and
participant evidence contexts are deterministic toy inputs for paper-style
experiments and ablation checks.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from belief.inference_engine import (  # noqa: E402
    InferenceEngine,
    InferenceGridData,
    ParticipantEvidenceContext,
)

from utils.config_loader import load_chapter3_config  # noqa: E402


class GridBundle(NamedTuple):
    """Grid data plus axes used to sample trajectory risk."""

    grid_data: InferenceGridData
    x_vec: np.ndarray
    y_vec: np.ndarray


TABLE_HEADER = (
    "case                  rho_occ  P_geo evidence Lambda    B_k "
    "max(U_imp)  J_risk"
)
CANDIDATE_TRAJECTORY = [
    (-2.0, 0.0),
    (-1.0, 0.0),
    (0.0, 0.0),
    (1.0, 0.0),
    (2.0, 0.0),
]


def build_grid(
    occlusion_half_width: float,
    evidence_context: ParticipantEvidenceContext | None,
) -> GridBundle:
    """Build deterministic Chapter 3 grid inputs for a toy left-turn scene."""
    x_vec = np.linspace(-5.0, 5.0, 50)
    y_vec = np.linspace(-5.0, 5.0, 50)
    X, Y = np.meshgrid(x_vec, y_vec)

    reachable_conflict_mask = (np.abs(X) <= 4.0) & (np.abs(Y) <= 3.0)
    risk_blind_zone_mask = reachable_conflict_mask & (np.abs(X) <= occlusion_half_width)

    dx = float(x_vec[1] - x_vec[0])
    dy = float(y_vec[1] - y_vec[0])
    cell_area = dx * dy

    contexts = None
    if evidence_context is not None:
        contexts = [evidence_context]

    return GridBundle(
        grid_data=InferenceGridData(
            X=X,
            Y=Y,
            risk_blind_zone_mask=risk_blind_zone_mask,
            distance_to_vru_path=np.abs(Y),
            distance_to_collision_corridor=np.abs(X),
            delta_t_arrival=0.25 * X,
            reachable_conflict_mask=reachable_conflict_mask,
            cell_area=cell_area,
            participant_evidence_contexts=contexts,
        ),
        x_vec=x_vec,
        y_vec=y_vec,
    )


def make_engine() -> InferenceEngine:
    """Create the Chapter 3 engine from the reproducible default config."""
    return InferenceEngine(load_chapter3_config())


def run_step(
    engine: InferenceEngine,
    *,
    label: str,
    occlusion_half_width: float,
    participant: SimpleNamespace | None,
    previous_participant: SimpleNamespace | None,
    evidence_context: ParticipantEvidenceContext | None,
    has_effective_conflict: bool,
) -> SimpleNamespace:
    """Run one demo step and print the paper-facing Chapter 3 outputs."""
    grid = build_grid(occlusion_half_width, evidence_context)
    observed_participants = [] if participant is None else [participant]
    previous_participants = [] if previous_participant is None else [previous_participant]

    result = engine.step(
        ego_state=None,
        observed_participants=observed_participants,
        previous_observed_participants=previous_participants,
        topology={"has_effective_conflict": has_effective_conflict},
        grid_data=grid.grid_data,
        dt=0.2,
        candidate_trajectory=CANDIDATE_TRAJECTORY,
        x_vec=grid.x_vec,
        y_vec=grid.y_vec,
    )

    j_risk = 0.0 if result.J_risk is None else result.J_risk
    print(
        f"{label:<21}"
        f"{result.geometric_occlusion_ratio:>7.3f} "
        f"{result.geometric_prior:>6.3f} "
        f"{result.evidence_strength:>8.3f} "
        f"{result.likelihood_ratio:>6.3f} "
        f"{result.temporal_belief:>6.3f} "
        f"{float(np.max(result.U_implicit)):>10.3f} "
        f"{j_risk:>7.3f}"
    )
    return participant or SimpleNamespace(a_long=0.0, a_lat=0.0)


def print_positive_chain() -> None:
    """Show occlusion and spatially consistent abnormal braking increasing risk."""
    engine = make_engine()
    previous = SimpleNamespace(a_long=0.0, a_lat=0.0)
    near_context = ParticipantEvidenceContext(
        distance_to_collision_corridor=0.2,
        distance_to_blind_zone_boundary=0.2,
        direction_consistency=1.0,
    )

    print("\nPositive chain: occlusion grows and abnormal braking is spatially consistent")
    print(TABLE_HEADER)
    for index, (half_width, braking) in enumerate(
        [(0.6, -1.0), (1.2, -2.5), (2.0, -4.0), (2.8, -6.0)],
        start=1,
    ):
        participant = SimpleNamespace(a_long=braking, a_lat=0.0)
        previous = run_step(
            engine,
            label=f"POS-{index}",
            occlusion_half_width=half_width,
            participant=participant,
            previous_participant=previous,
            evidence_context=near_context,
            has_effective_conflict=True,
        )


def print_negative_controls() -> None:
    """Show controls where abnormal evidence does not support hidden-VRU risk."""
    strong_brake = SimpleNamespace(a_long=-6.0, a_lat=0.0)
    previous = SimpleNamespace(a_long=0.0, a_lat=0.0)
    far_context = ParticipantEvidenceContext(
        distance_to_collision_corridor=25.0,
        distance_to_blind_zone_boundary=25.0,
        direction_consistency=1.0,
    )
    wrong_direction_context = ParticipantEvidenceContext(
        distance_to_collision_corridor=0.2,
        distance_to_blind_zone_boundary=0.2,
        direction_consistency=0.0,
    )

    cases = [
        (
            "NEG-A far corridor",
            strong_brake,
            previous,
            far_context,
            True,
        ),
        (
            "NEG-B dir=0",
            strong_brake,
            previous,
            wrong_direction_context,
            True,
        ),
        (
            "NEG-C no conflict",
            strong_brake,
            previous,
            far_context,
            False,
        ),
        (
            "NEG-D no observed",
            None,
            None,
            None,
            True,
        ),
    ]

    print("\nNegative controls: evidence is neutral or conflict support is absent")
    print(TABLE_HEADER)
    for label, participant, prev, context, has_conflict in cases:
        run_step(
            make_engine(),
            label=label,
            occlusion_half_width=1.2,
            participant=participant,
            previous_participant=prev,
            evidence_context=context,
            has_effective_conflict=has_conflict,
        )


def main() -> None:
    print_positive_chain()
    print_negative_controls()


if __name__ == "__main__":
    main()
