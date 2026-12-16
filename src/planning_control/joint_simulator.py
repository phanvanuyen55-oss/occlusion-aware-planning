"""Minimal closed-loop integration of the Chapter 2, 3, and 4 modules."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import json
from math import isfinite
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle, Polygon as PolygonPatch
import numpy as np
from shapely.geometry import Point


REPO_ROOT = Path(__file__).resolve().parents[1]
for chapter_dir in ("two", "three", "four"):
    chapter_root = str(REPO_ROOT / chapter_dir)
    if chapter_root not in sys.path:
        sys.path.insert(0, chapter_root)

from adapters.path2d_reference_adapter import Path2DReferenceAdapter
from adapters.scenario_to_topology import build_topology_and_frame_data
from adapters.state_adapter import (
    state2d_to_global_vehicle_state,
    update_global_state_path_coordinate,
)
from belief.abnormal_evidence import AbnormalEvidenceConfig
from belief.belief_updater import TemporalBeliefConfig
from belief.inference_engine import InferenceEngineConfig
from belief.pathwise_inference_adapter import PathwiseInferenceAdapter
from game_theoretic_planner_v8 import GameTheoreticPlanner, PlannerConfig
from planning_control.creep_policy import (
    CreepModeHysteresisConfig,
    CreepPolicyConfig,
    HiddenSpeedCapConfig,
    compute_creep_reference,
    compute_hidden_belief_speed_cap,
    compute_hidden_only_creep_command,
    rate_limit_acceleration,
)
from planning_control.collision_semantics import evaluate_ego_vru_collision
from datasets.coordinate_alignment import SINDCoordinateTransform
from planning_control.dynamic_occluder_actor import (
    DynamicOccluderActor,
    DynamicOccluderConfig,
    DynamicOccluderState,
)
from planning_control.explicit_observation_adapter import (
    ExplicitVRUObservation,
    explicit_observation_to_participant_context,
    vru_state_to_explicit_observation,
)
from planning_control.geometry_adapter import (
    compute_conflict_s_ranges,
    compute_remaining_distance_to_conflict,
    interpolate_path_at_s,
    project_xy_to_path_s_l,
)
from planning_control.explicit_vru_risk import (
    ExplicitVRURiskAssessment,
    ExplicitVRURiskConfig,
    assess_explicit_vru_risk,
)
from planning_control.occluder_abnormal_evidence import (
    DecayedAbnormalEvidenceFilter,
    OccluderAbnormalEvidenceConfig,
    compute_occluder_abnormal_braking_evidence,
    compute_occluder_brake_evidence,
    dynamic_occluder_state_to_participant_context,
)
from planning_control.recoverability import build_pathwise_recoverability_constraints
from planning_control.vehicle_model import step_global_vehicle_state
from planning_control.vru_actor import (
    DynamicVRUActor,
    SINDTrackVRUActor,
    VRUActorConfig,
    VRUState,
)
from safety_shield_v4_osqp import HOCBFSafetyFilter
from scenario_builder import (
    SCENE_TRUCK_CENTER,
    SCENE_TRUCK_HEADING,
    SCENE_TRUCK_LENGTH,
    SCENE_TRUCK_WIDTH,
    State2D,
    VRUPathSourceConfig,
    _compute_emergence_boundary,
    build_scenario_snapshot,
    compute_risk_support_domains,
    compute_visible_and_blind_region,
)


_SECONDARY_OCCLUDER_BACK_OFFSET = 10.0
_CLEARANCE_VALIDATION_HORIZON_SECONDS = 15.0


@dataclass(frozen=True)
class JointSimulationConfig:
    """Configuration for the dynamic-visibility closed-loop simulation."""

    dt: float = 0.1
    steps: int = 150
    initial_speed: float = 4.0
    grid_resolution: float = 0.5
    enable_hocbf: bool = True
    output_dir: str = "outputs"
    enable_creep: bool = True
    v_des: float = 4.0
    v_creep: float = 1.0
    high_belief_threshold: float = 0.6
    exit_creep_belief: float = 0.3
    h_brake_hard_threshold: float = 0.0
    speed_tracking_gain: float = 1.5
    max_accel_rate: float = 3.0
    min_creep_speed: float = 0.6
    enable_dynamic_vru: bool = True
    vru_source: str = "synthetic_candidates"
    dynamic_vru_path_id: int = 0
    dynamic_vru_speed: float = 1.5
    dynamic_vru_start_s: float = 0.0
    dynamic_vru_start_time: float = 0.0
    sind_track_csv_path: str = "data/sind/Veh_smoothed_tracks.csv"
    sind_track_id: int | str | None = None
    sind_track_agent_type: str = "ebike"
    sind_track_select_rule: str = "manual_track_id"
    sind_track_align_to_map: bool = False
    sind_track_use_real_speed: bool = True
    sind_track_hide_until_visible: bool = True
    sind_time_offset: float = 0.0
    sind_track_start_time: float = 0.0
    sind_candidate_rank: int = 0
    sind_transform_scale: float = 1.0
    sind_transform_rotation: float = 0.0
    sind_transform_translation_x: float = 0.0
    sind_transform_translation_y: float = 0.0
    sind_transform_flip_x: bool = False
    sind_transform_flip_y: bool = False
    enable_dynamic_occluder: bool = True
    dynamic_occluder_initial_x: float = SCENE_TRUCK_CENTER[0]
    dynamic_occluder_initial_y: float = SCENE_TRUCK_CENTER[1]
    dynamic_occluder_heading: float = SCENE_TRUCK_HEADING
    dynamic_occluder_length: float = SCENE_TRUCK_LENGTH
    dynamic_occluder_width: float = SCENE_TRUCK_WIDTH
    dynamic_occluder_initial_speed: float = 3.0
    dynamic_occluder_normal_acceleration: float = 0.0
    dynamic_occluder_brake_start_time: float = 3.0
    dynamic_occluder_brake_duration: float = 1.2
    dynamic_occluder_brake_deceleration: float = -4.0
    dynamic_occluder_post_brake_speed: float = 0.0
    dynamic_occluder_allow_reverse: bool = False
    dynamic_occluder_back_offset: float = 8.0
    minimum_vru_occluder_clearance: float = 1.5
    enable_occluder_vru_clearance_check: bool = True
    enable_occluder_abnormal_evidence: bool = True
    occluder_evidence_gain: float = 0.6
    occluder_spatial_evidence_max: float = 0.55
    occluder_evidence_decay_tau: float = 2.0
    occluder_brake_accel_threshold: float = -2.5
    enable_prior_desaturation: bool = True
    belief_prior_scale: float = 0.45
    belief_prior_bias: float = 0.0
    belief_temperature: float = 1.0
    belief_soft_cap: float = 0.85
    likelihood_ratio_max: float = 3.0
    enable_explicit_vru_observation: bool = True
    explicit_vru_participant_id: str = "synthetic_vru"
    explicit_prediction_horizon: float = 4.0
    explicit_prediction_dt: float = 0.1
    explicit_conflict_distance: float = 3.0
    explicit_hard_stop_distance: float = 1.8
    explicit_caution_distance: float = 8.0
    explicit_clear_distance: float = 6.0
    explicit_clear_predicted_distance: float = 6.0
    explicit_closing_speed_threshold: float = 0.2
    explicit_require_clearance_for_pass: bool = True
    explicit_clear_confirmation_steps: int = 2
    explicit_clear_hold_time: float = 1.8
    explicit_clear_recovery_accel: float = 0.8
    explicit_clear_target_speed: float = 3.0
    hidden_only_no_stop: bool = True
    reactive_only: bool = False
    worst_case_hidden_risk: bool = False
    B_hidden_caution: float = 0.50
    B_hidden_creep: float = 0.60
    v_hidden_caution: float = 2.8
    v_hidden_creep: float = 1.5
    v_free: float = 4.0
    lambda_hidden_speed: float = 2.8
    v_hidden_min: float = 2.2
    hidden_caution_decel: float = -1.2
    enable_conservative_creep: bool = False
    conservative_creep_speed: float = 2.2
    vru_path_source: str = "synthetic"
    sind_csv_path: str | None = None
    max_sind_paths: int = 5
    draw_vru_candidate_paths: bool = True
    w_route_lat: float = 2.0
    w_route_heading: float = 1.0
    w_route_progress: float = 1.0
    w_route_omega_ref: float = 0.2
    v_min_progress: float = 1.0
    delta_max: float = 0.5
    omega_max: float = 0.6
    wheelbase: float = 2.8
    lateral_accel_max: float = 4.5
    route_curve_speed_cap: float = 6.0
    route_curve_preview_margin: float = 5.0
    # Backward-compatible aliases for the initial explicit-distance prototype.
    explicit_vru_hard_distance: float | None = None
    explicit_vru_caution_distance: float | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be a finite positive number.")
        if self.steps < 0:
            raise ValueError("steps must be non-negative.")
        if not isfinite(self.initial_speed) or self.initial_speed < 0.0:
            raise ValueError("initial_speed must be a finite non-negative number.")
        if not isfinite(self.grid_resolution) or self.grid_resolution <= 0.0:
            raise ValueError("grid_resolution must be a finite positive number.")
        if self.vru_source not in {"synthetic_candidates", "sind_track"}:
            raise ValueError('vru_source must be "synthetic_candidates" or "sind_track".')
        if (
            self.vru_source == "sind_track"
            and (not isinstance(self.sind_track_csv_path, str) or not self.sind_track_csv_path)
        ):
            raise ValueError("sind_track_csv_path must be provided for vru_source='sind_track'.")
        if not isinstance(self.sind_track_agent_type, str) or not self.sind_track_agent_type:
            raise ValueError("sind_track_agent_type must be a non-empty string.")
        if not isinstance(self.sind_track_select_rule, str) or not self.sind_track_select_rule:
            raise ValueError("sind_track_select_rule must be a non-empty string.")
        if not isinstance(self.sind_track_align_to_map, bool):
            raise ValueError("sind_track_align_to_map must be a bool.")
        if not isinstance(self.sind_track_use_real_speed, bool):
            raise ValueError("sind_track_use_real_speed must be a bool.")
        if not isinstance(self.sind_track_hide_until_visible, bool):
            raise ValueError("sind_track_hide_until_visible must be a bool.")
        if not isfinite(float(self.sind_track_start_time)):
            raise ValueError("sind_track_start_time must be finite.")
        if not isfinite(float(self.sind_time_offset)):
            raise ValueError("sind_time_offset must be finite.")
        if (
            isinstance(self.sind_candidate_rank, bool)
            or not isinstance(self.sind_candidate_rank, (int, np.integer))
            or int(self.sind_candidate_rank) < 0
        ):
            raise ValueError("sind_candidate_rank must be a non-negative integer.")
        SINDCoordinateTransform(
            scale=self.sind_transform_scale,
            rotation=self.sind_transform_rotation,
            translation_x=self.sind_transform_translation_x,
            translation_y=self.sind_transform_translation_y,
            flip_x=self.sind_transform_flip_x,
            flip_y=self.sind_transform_flip_y,
        )
        if not isinstance(self.draw_vru_candidate_paths, bool):
            raise ValueError("draw_vru_candidate_paths must be a bool.")
        for route_field in (
            "w_route_lat",
            "w_route_heading",
            "w_route_progress",
            "w_route_omega_ref",
            "v_min_progress",
        ):
            route_value = float(getattr(self, route_field))
            if not isfinite(route_value) or route_value < 0.0:
                raise ValueError(f"{route_field} must be finite and non-negative.")
        for vehicle_limit_field in (
            "delta_max",
            "omega_max",
            "wheelbase",
            "lateral_accel_max",
            "route_curve_speed_cap",
            "route_curve_preview_margin",
        ):
            vehicle_limit_value = float(getattr(self, vehicle_limit_field))
            if not isfinite(vehicle_limit_value) or vehicle_limit_value <= 0.0:
                raise ValueError(
                    f"{vehicle_limit_field} must be finite and positive."
                )
        if (
            not isinstance(self.explicit_vru_participant_id, str)
            or not self.explicit_vru_participant_id
        ):
            raise ValueError("explicit_vru_participant_id must be a non-empty string.")
        ExplicitVRURiskConfig(
            prediction_horizon=self.explicit_prediction_horizon,
            prediction_dt=self.explicit_prediction_dt,
            conflict_distance=self.explicit_conflict_distance,
            hard_stop_distance=self.resolved_explicit_hard_stop_distance,
            caution_distance=self.resolved_explicit_caution_distance,
            clear_distance=self.explicit_clear_distance,
            clear_predicted_distance=self.explicit_clear_predicted_distance,
            closing_speed_threshold=self.explicit_closing_speed_threshold,
            require_clearance_for_pass=self.explicit_require_clearance_for_pass,
            clear_confirmation_steps=self.explicit_clear_confirmation_steps,
            clear_hold_time=self.explicit_clear_hold_time,
            clear_accel_min=self.explicit_clear_recovery_accel,
            clear_target_speed=self.explicit_clear_target_speed,
        )
        CreepModeHysteresisConfig(
            enter_creep_belief=self.high_belief_threshold,
            exit_creep_belief=self.exit_creep_belief,
            max_accel_rate=self.max_accel_rate,
            min_creep_speed=self.min_creep_speed,
            v_creep=self.v_creep,
            v_des=self.v_des,
            speed_tracking_gain=self.speed_tracking_gain,
        )
        if not isfinite(self.explicit_clear_hold_time) or self.explicit_clear_hold_time < 0.0:
            raise ValueError("explicit_clear_hold_time must be finite and non-negative.")
        if (
            not isfinite(self.explicit_clear_recovery_accel)
            or self.explicit_clear_recovery_accel < 0.0
        ):
            raise ValueError(
                "explicit_clear_recovery_accel must be finite and non-negative."
            )
        if (
            isinstance(self.explicit_clear_confirmation_steps, bool)
            or not isinstance(self.explicit_clear_confirmation_steps, int)
            or self.explicit_clear_confirmation_steps <= 0
        ):
            raise ValueError(
                "explicit_clear_confirmation_steps must be a positive integer."
            )
        if (
            not isfinite(self.explicit_clear_target_speed)
            or self.explicit_clear_target_speed <= 0.0
        ):
            raise ValueError("explicit_clear_target_speed must be finite and positive.")
        if not isinstance(self.reactive_only, bool):
            raise ValueError("reactive_only must be a bool.")
        if not isinstance(self.worst_case_hidden_risk, bool):
            raise ValueError("worst_case_hidden_risk must be a bool.")
        HiddenSpeedCapConfig(
            B_hidden_caution=self.B_hidden_caution,
            B_hidden_creep=self.B_hidden_creep,
            v_hidden_caution=self.v_hidden_caution,
            v_hidden_creep=self.v_hidden_creep,
            v_free=self.v_free,
            lambda_hidden_speed=self.lambda_hidden_speed,
            v_hidden_min=self.v_hidden_min,
            hidden_caution_decel=self.hidden_caution_decel,
            speed_tracking_gain=self.speed_tracking_gain,
            v_des=self.v_des,
        )
        if not isinstance(self.enable_conservative_creep, bool):
            raise ValueError("enable_conservative_creep must be a bool.")
        if (
            not isfinite(self.conservative_creep_speed)
            or self.conservative_creep_speed <= 0.0
        ):
            raise ValueError("conservative_creep_speed must be finite and positive.")
        VRUPathSourceConfig(
            source=self.vru_path_source,
            sind_csv_path=self.sind_csv_path,
            max_sind_paths=self.max_sind_paths,
        )
        DynamicOccluderConfig(
            initial_x=self.dynamic_occluder_initial_x,
            initial_y=self.dynamic_occluder_initial_y,
            heading=self.dynamic_occluder_heading,
            length=self.dynamic_occluder_length,
            width=self.dynamic_occluder_width,
            initial_speed=self.dynamic_occluder_initial_speed,
            normal_acceleration=self.dynamic_occluder_normal_acceleration,
            brake_start_time=self.dynamic_occluder_brake_start_time,
            brake_duration=self.dynamic_occluder_brake_duration,
            brake_deceleration=self.dynamic_occluder_brake_deceleration,
            post_brake_speed=self.dynamic_occluder_post_brake_speed,
            allow_reverse=self.dynamic_occluder_allow_reverse,
        )
        if (
            not isfinite(self.dynamic_occluder_back_offset)
            or self.dynamic_occluder_back_offset < 0.0
        ):
            raise ValueError(
                "dynamic_occluder_back_offset must be finite and non-negative."
            )
        if (
            not isfinite(self.minimum_vru_occluder_clearance)
            or self.minimum_vru_occluder_clearance < 0.0
        ):
            raise ValueError(
                "minimum_vru_occluder_clearance must be finite and non-negative."
            )
        if not isinstance(self.enable_occluder_vru_clearance_check, bool):
            raise ValueError("enable_occluder_vru_clearance_check must be a bool.")
        OccluderAbnormalEvidenceConfig(
            brake_accel_threshold=self.occluder_brake_accel_threshold,
            evidence_gain=self.occluder_evidence_gain,
            spatial_evidence_max=self.occluder_spatial_evidence_max,
            decay_tau=self.occluder_evidence_decay_tau,
        )
        if not isinstance(self.enable_prior_desaturation, bool):
            raise ValueError("enable_prior_desaturation must be a bool.")
        if not isfinite(self.belief_prior_scale) or self.belief_prior_scale < 0.0:
            raise ValueError("belief_prior_scale must be a finite non-negative number.")
        if not isfinite(self.belief_prior_bias):
            raise ValueError("belief_prior_bias must be finite.")
        if not isfinite(self.belief_temperature) or self.belief_temperature <= 0.0:
            raise ValueError("belief_temperature must be a finite positive number.")
        TemporalBeliefConfig(belief_soft_cap=self.belief_soft_cap)
        AbnormalEvidenceConfig(likelihood_ratio_max=self.likelihood_ratio_max)

    @property
    def resolved_explicit_hard_stop_distance(self) -> float:
        return (
            self.explicit_hard_stop_distance
            if self.explicit_vru_hard_distance is None
            else self.explicit_vru_hard_distance
        )

    @property
    def resolved_explicit_caution_distance(self) -> float:
        return (
            self.explicit_caution_distance
            if self.explicit_vru_caution_distance is None
            else self.explicit_vru_caution_distance
        )

    @property
    def resolved_sind_time_offset(self) -> float:
        if float(self.sind_time_offset) != 0.0:
            return float(self.sind_time_offset)
        return float(self.sind_track_start_time)


@dataclass(frozen=True)
class SINDVRUSimulationState:
    """Attribute-compatible wrapper for one SINDTrackVRUActor state."""

    source: str
    track_id: str
    path_id: int
    time: float
    x: float
    y: float
    vx: float
    vy: float
    speed: float
    heading: float
    agent_type: str
    is_active: bool
    s: float = float("nan")
    visible: bool = False
    used_by_hidden_inference: bool = False
    used_by_explicit_risk: bool = False
    sind_relative_time: float = 0.0
    vru_track_time: float = 0.0


class JointSimulator:
    """Run the Chapter 2-3-4 closed loop with dynamic visibility geometry."""

    def __init__(self, config: JointSimulationConfig | None = None) -> None:
        self.config = config or JointSimulationConfig()
        self.snapshot = build_scenario_snapshot(
            path_source_config=VRUPathSourceConfig(
                source=self.config.vru_path_source,
                sind_csv_path=self.config.sind_csv_path,
                max_sind_paths=self.config.max_sind_paths,
            )
        )
        self.dynamic_vru_actor = None
        self.sind_vru_actor = None
        self.sind_vru_metadata: dict[str, Any] | None = None
        if (
            self.config.enable_dynamic_vru
            and self.config.vru_source == "sind_track"
        ):
            coordinate_transform = (
                SINDCoordinateTransform(
                    scale=self.config.sind_transform_scale,
                    rotation=self.config.sind_transform_rotation,
                    translation_x=self.config.sind_transform_translation_x,
                    translation_y=self.config.sind_transform_translation_y,
                    flip_x=self.config.sind_transform_flip_x,
                    flip_y=self.config.sind_transform_flip_y,
                )
                if self.config.sind_track_align_to_map
                else None
            )
            self.sind_vru_actor = SINDTrackVRUActor(
                csv_path=self.config.sind_track_csv_path,
                track_id=self.config.sind_track_id,
                agent_type=self.config.sind_track_agent_type,
                select_rule=self.config.sind_track_select_rule,
                simulation_dt=self.config.dt,
                align_to_map=self.config.sind_track_align_to_map,
                coordinate_transform=coordinate_transform,
                start_time=self.config.resolved_sind_time_offset,
            )
            self.sind_vru_metadata = self.sind_vru_actor.get_track_metadata()
        elif self.config.enable_dynamic_vru:
            if isinstance(self.config.dynamic_vru_path_id, bool) or not isinstance(
                self.config.dynamic_vru_path_id, (int, np.integer)
            ):
                raise ValueError("dynamic_vru_path_id must be an integer.")
            if (
                self.config.dynamic_vru_path_id < 0
                or self.config.dynamic_vru_path_id >= len(self.snapshot.vru_path_set)
            ):
                raise ValueError(
                    "dynamic_vru_path_id must index an existing VRU candidate path."
                )
            self.dynamic_vru_actor = DynamicVRUActor(
                self.snapshot.vru_path_set[self.config.dynamic_vru_path_id],
                VRUActorConfig(
                    path_id=self.config.dynamic_vru_path_id,
                    speed=self.config.dynamic_vru_speed,
                    start_s=self.config.dynamic_vru_start_s,
                    start_time=self.config.dynamic_vru_start_time,
                ),
            )
        self.occluder_evidence_config = OccluderAbnormalEvidenceConfig(
            brake_accel_threshold=self.config.occluder_brake_accel_threshold,
            evidence_gain=self.config.occluder_evidence_gain,
            spatial_evidence_max=self.config.occluder_spatial_evidence_max,
            decay_tau=self.config.occluder_evidence_decay_tau,
        )
        self.occluder_evidence_filter = DecayedAbnormalEvidenceFilter(
            self.occluder_evidence_config
        )
        if self.config.enable_dynamic_occluder:
            (
                dynamic_occluder_config,
                dynamic_occluder_back_offset_effective,
            ) = _resolve_clearance_safe_dynamic_occluder_config(
                self.snapshot,
                self.config,
                self.dynamic_vru_actor,
            )
            self.dynamic_occluder_actor = DynamicOccluderActor(dynamic_occluder_config)
            self.dynamic_occluder_back_offset_effective = (
                dynamic_occluder_back_offset_effective
            )
        else:
            self.dynamic_occluder_actor = None
            self.dynamic_occluder_back_offset_effective = (
                self.config.dynamic_occluder_back_offset
            )
        self.ref_line = Path2DReferenceAdapter(self.snapshot.ego_left_turn_path)
        self.planner_horizon_seconds = 3.0
        planner_dt = self.config.dt
        planner_n = max(1, int(round(self.planner_horizon_seconds / planner_dt)))
        planner_config = PlannerConfig(
            N=planner_n,
            dt=planner_dt,
            w_route_lat=self.config.w_route_lat,
            w_route_heading=self.config.w_route_heading,
            w_route_progress=self.config.w_route_progress,
            w_route_omega_ref=self.config.w_route_omega_ref,
            v_min_progress=self.config.v_min_progress,
            delta_max=self.config.delta_max,
            omega_max=self.config.omega_max,
            wheelbase=self.config.wheelbase,
            lateral_accel_max=self.config.lateral_accel_max,
            route_curve_speed_cap=self.config.route_curve_speed_cap,
            route_curve_preview_margin=self.config.route_curve_preview_margin,
        )
        self.planner = GameTheoreticPlanner(self.ref_line, planner_config)
        self.shield = HOCBFSafetyFilter()
        self.creep_policy_config = CreepPolicyConfig(
            v_des=self.config.v_des,
            v_creep=self.config.v_creep,
            high_belief_threshold=self.config.high_belief_threshold,
            h_brake_hard_threshold=self.config.h_brake_hard_threshold,
            speed_tracking_gain=self.config.speed_tracking_gain,
            a_min=self.shield.config.a_min,
            a_max=self.shield.config.a_max,
        )
        self.explicit_vru_risk_config = ExplicitVRURiskConfig(
            prediction_horizon=self.config.explicit_prediction_horizon,
            prediction_dt=self.config.explicit_prediction_dt,
            conflict_distance=self.config.explicit_conflict_distance,
            hard_stop_distance=self.config.resolved_explicit_hard_stop_distance,
            caution_distance=self.config.resolved_explicit_caution_distance,
            clear_distance=self.config.explicit_clear_distance,
            clear_predicted_distance=self.config.explicit_clear_predicted_distance,
            closing_speed_threshold=self.config.explicit_closing_speed_threshold,
            require_clearance_for_pass=self.config.explicit_require_clearance_for_pass,
            clear_confirmation_steps=self.config.explicit_clear_confirmation_steps,
            clear_hold_time=self.config.explicit_clear_hold_time,
            clear_accel_min=self.config.explicit_clear_recovery_accel,
            clear_target_speed=self.config.explicit_clear_target_speed,
        )
        self.creep_hysteresis_config = CreepModeHysteresisConfig(
            enter_creep_belief=self.config.high_belief_threshold,
            exit_creep_belief=self.config.exit_creep_belief,
            max_accel_rate=self.config.max_accel_rate,
            min_creep_speed=self.config.min_creep_speed,
            v_creep=self.config.v_creep,
            v_des=self.config.v_des,
            speed_tracking_gain=self.config.speed_tracking_gain,
            a_min=self.shield.config.a_min,
            a_max=self.shield.config.a_max,
        )
        self.hidden_speed_cap_config = HiddenSpeedCapConfig(
            B_hidden_caution=self.config.B_hidden_caution,
            B_hidden_creep=self.config.B_hidden_creep,
            v_hidden_caution=self.config.v_hidden_caution,
            v_hidden_creep=self.config.v_hidden_creep,
            v_free=self.config.v_free,
            lambda_hidden_speed=self.config.lambda_hidden_speed,
            v_hidden_min=self.config.v_hidden_min,
            hidden_caution_decel=self.config.hidden_caution_decel,
            speed_tracking_gain=self.config.speed_tracking_gain,
            v_des=self.config.v_des,
            a_min=self.shield.config.a_min,
            a_max=self.shield.config.a_max,
        )
        self.pathwise_inference = PathwiseInferenceAdapter(
            config=InferenceEngineConfig(
                abnormal_evidence=AbnormalEvidenceConfig(
                    likelihood_ratio_max=self.config.likelihood_ratio_max,
                ),
                temporal_belief=TemporalBeliefConfig(
                    belief_soft_cap=self.config.belief_soft_cap,
                ),
            ),
            grid_resolution=self.config.grid_resolution,
            enable_prior_desaturation=bool(
                self.config.enable_dynamic_occluder
                and self.config.enable_prior_desaturation
            ),
            belief_prior_scale=self.config.belief_prior_scale,
            belief_prior_bias=self.config.belief_prior_bias,
            belief_temperature=self.config.belief_temperature,
        )
        self.conflict_s_ranges = compute_conflict_s_ranges(
            self.snapshot.ego_left_turn_path,
            self.snapshot.collision_corridors,
        )
        initial_state = replace(
            self.snapshot.ego_initial_state,
            speed=self.config.initial_speed,
        )
        self._initial_ego_state = state2d_to_global_vehicle_state(
            initial_state,
            self.snapshot.ego_left_turn_path,
        )
        self.ego_state = self._initial_ego_state
        self.log: list[dict[str, Any]] = []
        self.decision_mode = "nominal"
        self.previous_a_safe = 0.0
        self.explicit_clear_duration = 0.0
        self.explicit_clear_counter = 0
        self.explicit_clear_hold_steps_remaining = 0
        self.first_hidden_brake_time: float | None = None
        self.vru_first_visible_time: float | None = None
        self.v_before_vru_visible: float | None = None
        self.v_at_vru_visible: float | None = None
        self.hidden_caution_duration = 0.0
        self._previous_pre_control_speed: float | None = None

    def _recompute_dynamic_visibility(
        self,
        ego_state: Any,
        occluder: Any | None = None,
    ) -> tuple[Any, Any]:
        """Rebuild sensor visibility from the current ego pose."""
        return compute_visible_and_blind_region(
            self._to_scene_state(ego_state),
            self.snapshot.road_map,
            self.snapshot.occluder if occluder is None else occluder,
            self.snapshot.config,
        )

    def _recompute_dynamic_risk_support_domains(
        self,
        ego_state: Any,
        visible_region: Any,
        blind_region: Any,
    ) -> tuple[Any, ...]:
        """Rebuild hidden-risk domains while preserving the snapshot interface."""
        del ego_state, visible_region
        domains, _total_domain, _active_indices = compute_risk_support_domains(
            self.snapshot.vru_path_set,
            self.snapshot.vru_corridors,
            self.snapshot.collision_corridors,
            blind_region,
            self.snapshot.config,
        )
        return domains

    def _build_dynamic_snapshot(
        self,
        ego_state: Any,
        occluder: Any | None = None,
    ) -> Any:
        resolved_occluder = self.snapshot.occluder if occluder is None else occluder
        visible_region, blind_region = self._recompute_dynamic_visibility(
            ego_state,
            resolved_occluder,
        )
        risk_support_domains, total_domain, active_indices = (
            compute_risk_support_domains(
                self.snapshot.vru_path_set,
                self.snapshot.vru_corridors,
                self.snapshot.collision_corridors,
                blind_region,
                self.snapshot.config,
            )
        )
        emergence_boundary = _compute_emergence_boundary(
            blind_region,
            self.snapshot.vru_corridors,
            total_domain,
        )
        return replace(
            self.snapshot,
            occluder=resolved_occluder,
            visible_region=visible_region,
            blind_region=blind_region,
            risk_support_domains=risk_support_domains,
            total_risk_support_domain=total_domain,
            active_path_indices=active_indices,
            emergence_boundary=emergence_boundary,
        )

    @staticmethod
    def _to_scene_state(ego_state: Any) -> State2D:
        heading = (
            getattr(ego_state, "heading")
            if hasattr(ego_state, "heading")
            else getattr(ego_state, "phi")
        )
        speed = (
            getattr(ego_state, "speed")
            if hasattr(ego_state, "speed")
            else getattr(ego_state, "v", 0.0)
        )
        return State2D(
            x=float(ego_state.x),
            y=float(ego_state.y),
            heading=float(heading),
            speed=float(speed),
        )

    def _snapshot_for_render_step(self, step_index: int | None) -> Any:
        if not self.log:
            return self._build_dynamic_snapshot(
                self._initial_ego_state,
                self._dynamic_occluder_state_at(0.0).polygon
                if self.dynamic_occluder_actor is not None
                else None,
            )
        row = self.log[-1] if step_index is None else self.log[step_index]
        occluder_state = self._dynamic_occluder_state_at(float(row["time"]))
        return self._build_dynamic_snapshot(
            State2D(
                x=float(row["x"]),
                y=float(row["y"]),
                heading=float(row["phi"]),
                speed=float(row["v"]),
            ),
            occluder_state.polygon if occluder_state is not None else None,
        )

    def _dynamic_occluder_state_at(
        self,
        time: float,
    ) -> DynamicOccluderState | None:
        if self.dynamic_occluder_actor is None:
            return None
        return self.dynamic_occluder_actor.state_at(time)

    def _vru_state_at(self, time: float) -> VRUState | SINDVRUSimulationState | None:
        if self.sind_vru_actor is not None:
            return _sind_actor_state_to_simulation_state(
                self.sind_vru_actor.step(time)
            )
        if self.dynamic_vru_actor is not None:
            return self.dynamic_vru_actor.state_at(time)
        return None

    def run(self) -> list[dict[str, Any]]:
        """Run the closed loop and return per-step diagnostics."""
        self.log = []
        self.ego_state = self._initial_ego_state
        self.pathwise_inference.reset()
        self.decision_mode = "nominal"
        self.previous_a_safe = 0.0
        self.explicit_clear_duration = 0.0
        self.explicit_clear_counter = 0
        self.explicit_clear_hold_steps_remaining = 0
        self.first_hidden_brake_time = None
        self.vru_first_visible_time = None
        self.v_before_vru_visible = None
        self.v_at_vru_visible = None
        self.hidden_caution_duration = 0.0
        self._previous_pre_control_speed = None
        self.occluder_evidence_filter.reset()
        if self.sind_vru_actor is not None:
            self.sind_vru_actor.reset()
        previous_inference_participants = None

        for step_index in range(self.config.steps):
            time = step_index * self.config.dt
            pre_control_speed = float(self.ego_state.v)
            vru_state = self._vru_state_at(time)
            occluder_state = self._dynamic_occluder_state_at(time)
            current_occluder_polygon = (
                occluder_state.polygon
                if self.config.enable_dynamic_occluder and occluder_state is not None
                else self.snapshot.occluder
            )
            vru_occluder_clearance = _compute_vru_occluder_clearance(
                vru_state,
                occluder_state,
            )
            if (
                self.config.enable_occluder_vru_clearance_check
                and vru_occluder_clearance is not None
                and vru_occluder_clearance
                < self.config.minimum_vru_occluder_clearance
            ):
                raise ValueError(
                    "Dynamic occluder and ground-truth VRU clearance "
                    f"{vru_occluder_clearance:.3f} m is below configured minimum "
                    f"{self.config.minimum_vru_occluder_clearance:.3f} m."
                )
            self.ego_state = update_global_state_path_coordinate(
                self.ego_state,
                self.snapshot.ego_left_turn_path,
            )
            dynamic_snapshot = self._build_dynamic_snapshot(
                self.ego_state,
                current_occluder_polygon,
            )
            (
                vru_in_visible_region,
                vru_in_occluder,
                vru_is_explicit_candidate,
            ) = _resolve_vru_visibility_diagnostics(
                vru_state,
                dynamic_snapshot,
                self.config.enable_explicit_vru_observation,
            )
            explicit_vru_obs = None
            if self.config.enable_explicit_vru_observation and vru_state is not None:
                explicit_vru_obs = vru_state_to_explicit_observation(
                    vru_state=vru_state,
                    ego_state=self.ego_state,
                    visible_region=getattr(dynamic_snapshot, "visible_region", None),
                    occluder=getattr(dynamic_snapshot, "occluder", None),
                    participant_id=self.config.explicit_vru_participant_id,
                )
            visible_vru_exists = explicit_vru_obs is not None
            if visible_vru_exists and self.vru_first_visible_time is None:
                self.vru_first_visible_time = float(time)
                self.v_at_vru_visible = pre_control_speed
                self.v_before_vru_visible = (
                    self._previous_pre_control_speed
                    if self._previous_pre_control_speed is not None
                    else pre_control_speed
                )
            explicit_participants = (
                [explicit_observation_to_participant_context(explicit_vru_obs)]
                if explicit_vru_obs is not None
                else None
            )
            occluder_context_for_evidence = (
                dynamic_occluder_state_to_participant_context(
                    occluder_state,
                    collision_corridors=getattr(
                        dynamic_snapshot,
                        "collision_corridors",
                        (),
                    ),
                    blind_region=getattr(dynamic_snapshot, "blind_region", None),
                )
                if (
                    self.config.enable_dynamic_occluder
                    and occluder_state is not None
                )
                else None
            )
            has_hidden_conflict = bool(
                getattr(dynamic_snapshot, "active_path_indices", ())
            )
            occluder_actual_decelerating = (
                bool(getattr(occluder_state, "actual_decelerating", False))
                if occluder_state is not None
                else False
            )
            raw_occluder_abnormal_evidence = (
                compute_occluder_abnormal_braking_evidence(
                    occluder_acceleration=occluder_state.acceleration,
                    occluder_is_braking=occluder_actual_decelerating,
                    visible_vru_exists=visible_vru_exists,
                    has_potential_conflict=has_hidden_conflict,
                    occluder_distance_to_collision_corridor=(
                        occluder_context_for_evidence.get(
                            "distance_to_collision_corridor",
                            float("inf"),
                        )
                        if occluder_context_for_evidence is not None
                        else float("inf")
                    ),
                    occluder_distance_to_blind_zone_boundary=(
                        occluder_context_for_evidence.get(
                            "distance_to_blind_zone_boundary",
                            float("inf"),
                        )
                        if occluder_context_for_evidence is not None
                        else float("inf")
                    ),
                    config=self.occluder_evidence_config,
                )
                if (
                    self.config.enable_dynamic_occluder
                    and occluder_state is not None
                )
                else 0.0
            )
            occluder_abnormal_evidence = (
                self.occluder_evidence_filter.update(
                    raw_occluder_abnormal_evidence,
                    self.config.dt,
                )
                if self.config.enable_occluder_abnormal_evidence
                else 0.0
            )
            occluder_participant = (
                {
                    **occluder_context_for_evidence,
                    "raw_occluder_abnormal_evidence": float(
                        raw_occluder_abnormal_evidence
                    ),
                    "occluder_abnormal_evidence": float(
                        occluder_abnormal_evidence
                    ),
                }
                if (
                    self.config.enable_occluder_abnormal_evidence
                    and occluder_context_for_evidence is not None
                )
                else None
            )
            inference_participants = [
                participant
                for participant in (
                    *(explicit_participants or ()),
                    occluder_participant,
                )
                if participant is not None
            ]
            observed_participants = inference_participants or None

            pathwise_output = self.pathwise_inference.step(
                snapshot=dynamic_snapshot,
                ego_state=self.ego_state,
                observed_participants=observed_participants,
                previous_observed_participants=previous_inference_participants,
                external_abnormal_evidence=occluder_abnormal_evidence,
                dt=self.config.dt,
                time=time,
            )
            remaining_distances = {
                path_id: compute_remaining_distance_to_conflict(
                    self.ego_state.p_e,
                    self.conflict_s_ranges[path_id],
                )
                if path_id in self.conflict_s_ranges
                else float("inf")
                for path_id in pathwise_output.active_path_indices
            }
            constraints = build_pathwise_recoverability_constraints(
                self.ego_state,
                pathwise_output.path_beliefs,
                remaining_distances,
            )
            control_pathwise_output = pathwise_output
            control_constraints = constraints
            hidden_decision_belief = pathwise_output.max_belief
            worst_case_hidden_risk_active = False
            if self.config.reactive_only:
                control_pathwise_output = _without_hidden_control_risk(pathwise_output)
                control_constraints = build_pathwise_recoverability_constraints(
                    self.ego_state,
                    control_pathwise_output.path_beliefs,
                    remaining_distances,
                )
                hidden_decision_belief = 0.0
            elif self.config.worst_case_hidden_risk:
                control_pathwise_output = _with_worst_case_hidden_control_risk(
                    pathwise_output
                )
                control_constraints = build_pathwise_recoverability_constraints(
                    self.ego_state,
                    control_pathwise_output.path_beliefs,
                    remaining_distances,
                )
                hidden_decision_belief = control_pathwise_output.max_belief
                worst_case_hidden_risk_active = hidden_decision_belief > 0.0
            topology, frame_data = build_topology_and_frame_data(
                dynamic_snapshot,
                self.ego_state,
                control_pathwise_output,
                control_constraints,
            )
            if explicit_participants:
                frame_data = replace(
                    frame_data,
                    explicit_obs=explicit_participants,
                    # The current Chapter 4 planner reads the existing
                    # target_vehicle_state x/y channel for explicit risk.
                    target_vehicle_state=explicit_vru_obs,
                )
            control_sequence = self.planner.plan(frame_data, topology)
            a_nom = float(control_sequence.a_seq[0])
            omega_nom = float(control_sequence.omega_seq[0])
            hidden_decision = compute_hidden_only_creep_command(
                ego_speed=self.ego_state.v,
                max_belief=hidden_decision_belief,
                previous_mode=self.decision_mode,
                config=self.creep_hysteresis_config,
            )
            route_curve_speed_limit = float(
                getattr(control_sequence, "route_curve_speed_limit", float("inf"))
            )
            control_route_curve_speed_limit = route_curve_speed_limit
            if self.config.reactive_only and not bool(visible_vru_exists):
                control_route_curve_speed_limit = float("inf")
            hidden_decision = _apply_route_curve_speed_cap_to_decision(
                hidden_decision,
                ego_speed=self.ego_state.v,
                speed_limit=control_route_curve_speed_limit,
                speed_tracking_gain=self.config.speed_tracking_gain,
                a_min=self.shield.config.a_min,
                a_max=self.shield.config.a_max,
            )
            hidden_speed_cap = compute_hidden_belief_speed_cap(
                ego_speed=self.ego_state.v,
                max_belief=hidden_decision_belief,
                visible_vru_exists=visible_vru_exists,
                has_potential_conflict=bool(topology.has_potential_conflict),
                enabled=self.config.enable_dynamic_vru,
                reactive_only=self.config.reactive_only,
                config=self.hidden_speed_cap_config,
            )
            if self.config.enable_conservative_creep:
                conservative_speed_cap = _compute_conservative_creep_speed_cap(
                    ego_speed=self.ego_state.v,
                    target_speed=self.config.conservative_creep_speed,
                    visible_vru_exists=visible_vru_exists,
                    has_potential_conflict=bool(
                        topology.has_potential_conflict or has_hidden_conflict
                    ),
                    enabled=self.config.enable_dynamic_vru,
                    speed_tracking_gain=self.config.speed_tracking_gain,
                )
                if bool(conservative_speed_cap["active"]):
                    hidden_speed_cap = conservative_speed_cap
            hidden_speed_cap = _apply_route_curve_speed_cap_to_speed_cap(
                hidden_speed_cap,
                ego_speed=self.ego_state.v,
                speed_limit=control_route_curve_speed_limit,
                speed_tracking_gain=self.config.speed_tracking_gain,
                a_min=self.shield.config.a_min,
                a_max=self.shield.config.a_max,
            )
            self.decision_mode = str(hidden_decision["mode"])
            explicit_risk = assess_explicit_vru_risk(
                ego_state=self.ego_state,
                explicit_obs=explicit_vru_obs,
                config=self.explicit_vru_risk_config,
            )
            if explicit_risk.hard_stop_required or explicit_risk.predicted_conflict:
                self.explicit_clear_counter = 0
                self.explicit_clear_hold_steps_remaining = 0
            elif explicit_risk.clear_to_pass:
                self.explicit_clear_counter += 1
            else:
                self.explicit_clear_counter = max(0, self.explicit_clear_counter - 1)

            explicit_clear_confirmed = bool(
                explicit_risk.clear_to_pass
                and self.explicit_clear_counter
                >= self.explicit_vru_risk_config.clear_confirmation_steps
            )
            if explicit_clear_confirmed:
                self.explicit_clear_hold_steps_remaining = max(
                    self.explicit_clear_hold_steps_remaining,
                    int(
                        round(
                            self.explicit_vru_risk_config.clear_hold_time
                            / self.config.dt
                        )
                    ),
                )
            explicit_treat_as_clear = bool(
                self.explicit_clear_hold_steps_remaining > 0
                and not explicit_risk.hard_stop_required
                and not explicit_risk.predicted_conflict
            )
            if explicit_treat_as_clear:
                self.explicit_clear_hold_steps_remaining = max(
                    0,
                    self.explicit_clear_hold_steps_remaining - 1,
                )
                self.explicit_clear_duration += self.config.dt
            else:
                self.explicit_clear_duration = 0.0
            hidden_a_ref = (
                float(hidden_decision["a_ref"])
                if self.config.enable_creep
                else a_nom
            )
            if self.config.enable_creep and bool(hidden_speed_cap["active"]):
                hidden_a_ref = min(float(a_nom), float(hidden_speed_cap["a_ref"]))
                self.hidden_caution_duration += self.config.dt
                if (
                    self.first_hidden_brake_time is None
                    and hidden_a_ref < -1.0e-6
                ):
                    self.first_hidden_brake_time = float(time)
            if explicit_risk.hard_stop_required:
                final_decision_mode = "explicit_hard_stop"
                hard_safety_active = True
                a_policy = min(hidden_a_ref, self.shield.config.a_min)
            elif explicit_risk.predicted_conflict:
                final_decision_mode = "explicit_conflict"
                hard_safety_active = True
                a_policy = min(hidden_a_ref, 0.0)
            elif explicit_risk.caution_required and not explicit_treat_as_clear:
                final_decision_mode = "explicit_caution"
                hard_safety_active = False
                if self.ego_state.v < self.creep_policy_config.v_creep:
                    a_policy = 0.2
                else:
                    a_policy = min(hidden_a_ref, 0.0)
            elif explicit_risk.clear_to_pass and not explicit_treat_as_clear:
                final_decision_mode = "explicit_caution"
                hard_safety_active = False
                if self.ego_state.v < self.creep_policy_config.v_creep:
                    a_policy = 0.2
                else:
                    a_policy = min(hidden_a_ref, 0.0)
            elif explicit_treat_as_clear:
                final_decision_mode = "explicit_clear"
                hard_safety_active = False
                target_speed = min(
                    self.config.v_des,
                    self.explicit_vru_risk_config.clear_target_speed,
                    _finite_positive_or_default(
                        route_curve_speed_limit,
                        self.config.v_des,
                    ),
                )
                a_policy = self.config.speed_tracking_gain * (
                    target_speed - self.ego_state.v
                )
                a_policy = max(
                    a_policy,
                    self.explicit_vru_risk_config.clear_accel_min,
                )
            else:
                final_decision_mode = str(hidden_decision["mode"])
                hard_safety_active = False
                a_policy = hidden_a_ref
            a_policy = float(
                np.clip(a_policy, self.shield.config.a_min, self.shield.config.a_max)
            )

            if self.config.enable_hocbf and hard_safety_active:
                d_min = (
                    explicit_risk.current_distance
                    - self.explicit_vru_risk_config.hard_stop_distance
                    if explicit_vru_obs is not None
                    else float("inf")
                )
                a_safe_raw = self.shield.filter(
                    u_nom=a_policy,
                    x_e=self.ego_state,
                    d_min=d_min,
                    is_active=True,
                )
            else:
                a_safe_raw = a_policy
            logged_hidden_decision = dict(hidden_decision)
            logged_hidden_decision["a_ref"] = float(hidden_a_ref)
            if bool(hidden_speed_cap["active"]):
                logged_hidden_decision["v_ref"] = float(
                    hidden_speed_cap["target_speed"]
                )
            previous_a_safe = float(self.previous_a_safe)
            a_safe = rate_limit_acceleration(
                a_cmd=a_safe_raw,
                a_prev=previous_a_safe,
                dt=self.config.dt,
                max_accel_rate=self.config.max_accel_rate,
            )
            self.previous_a_safe = float(a_safe)

            self.ego_state = step_global_vehicle_state(
                self.ego_state,
                a_safe,
                omega_nom,
                self.config.dt,
                self.planner.config.v_limit,
            )
            self.ego_state = update_global_state_path_coordinate(
                self.ego_state,
                self.snapshot.ego_left_turn_path,
            )
            log_row = _build_log_row(
                time=time,
                ego_state=self.ego_state,
                pathwise_output=(
                    control_pathwise_output
                    if self.config.worst_case_hidden_risk
                    else pathwise_output
                ),
                constraints=(
                    control_constraints
                    if self.config.worst_case_hidden_risk
                    else constraints
                ),
                a_nom=a_nom,
                a_policy=a_policy,
                a_safe=float(a_safe),
                omega=omega_nom,
                control_sequence=control_sequence,
                topology=topology,
                hidden_decision=logged_hidden_decision,
                vru_state=vru_state,
                occluder_state=occluder_state,
                explicit_vru_obs=explicit_vru_obs,
                explicit_risk=explicit_risk,
                explicit_participants=explicit_participants,
                inference_participants=observed_participants,
                occluder_participant=occluder_participant,
                raw_occluder_abnormal_evidence=raw_occluder_abnormal_evidence,
                occluder_abnormal_evidence=occluder_abnormal_evidence,
                final_decision_mode=final_decision_mode,
                hard_safety_active=hard_safety_active,
                a_safe_raw=float(a_safe_raw),
                previous_a_safe=previous_a_safe,
                frame_data=frame_data,
                planner_config=self.planner.config,
                explicit_clear_duration=self.explicit_clear_duration,
                explicit_clear_counter=self.explicit_clear_counter,
                explicit_clear_hold_steps_remaining=(
                    self.explicit_clear_hold_steps_remaining
                ),
                explicit_clear_confirmed=explicit_clear_confirmed,
                explicit_treat_as_clear=explicit_treat_as_clear,
                explicit_clear_hold_time=self.config.explicit_clear_hold_time,
                explicit_clear_recovery_accel=self.config.explicit_clear_recovery_accel,
                clear_target_speed=self.explicit_vru_risk_config.clear_target_speed,
                vru_in_visible_region=vru_in_visible_region,
                vru_in_occluder=vru_in_occluder,
                vru_is_explicit_candidate=vru_is_explicit_candidate,
                dynamic_snapshot=dynamic_snapshot,
                simulation_dt=self.config.dt,
                planner_dt=self.planner.config.dt,
                planner_horizon_seconds=self.planner_horizon_seconds,
                vru_occluder_clearance=vru_occluder_clearance,
                minimum_vru_occluder_clearance=(
                    self.config.minimum_vru_occluder_clearance
                ),
                dynamic_occluder_back_offset=(
                    self.dynamic_occluder_back_offset_effective
                ),
                vru_source=self.config.vru_source,
                sind_time_offset=self.config.resolved_sind_time_offset,
                vru_path_source=self.config.vru_path_source,
                sind_csv_path=self.config.sind_csv_path,
                hidden_speed_cap=hidden_speed_cap,
                hidden_speed_cap_threshold=(
                    self.hidden_speed_cap_config.B_hidden_caution
                ),
                first_hidden_brake_time=self.first_hidden_brake_time,
                vru_first_visible_time=self.vru_first_visible_time,
                v_before_vru_visible=self.v_before_vru_visible,
                v_at_vru_visible=self.v_at_vru_visible,
                hidden_caution_duration=self.hidden_caution_duration,
                worst_case_hidden_risk_active=worst_case_hidden_risk_active,
            )
            self.log.append(log_row)
            if _log_row_has_collision(
                log_row,
                collision_threshold=self.config.resolved_explicit_hard_stop_distance,
            ):
                break
            previous_inference_participants = observed_participants
            self._previous_pre_control_speed = pre_control_speed

        return self.log

    def export_csv(self, output_path: str | Path) -> None:
        """Write the current simulation log to CSV."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(self.log[0]) if self.log else _LOG_FIELDNAMES
        with destination.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.log:
                writer.writerow(
                    {
                        key: json.dumps(value, ensure_ascii=True, sort_keys=True)
                        if key in _JSON_CSV_FIELDNAMES
                        else value
                        for key, value in row.items()
                    }
                )

    def export_json(self, output_path: str | Path) -> None:
        """Write the current simulation log as JSON."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                _make_json_safe(self.log),
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def compute_summary_metrics(self) -> dict[str, Any]:
        """Compute scalar closed-loop KPIs from the recorded simulation log."""
        return _compute_summary_metrics(
            self.log,
            dt_default=self.config.dt,
            path_total_length=float(self.snapshot.ego_left_turn_path.total_length),
            collision_threshold=self.config.resolved_explicit_hard_stop_distance,
        )

    def export_summary_metrics_json(self, output_path: str | Path) -> None:
        """Write scalar closed-loop KPIs as JSON."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                _make_json_safe(self.compute_summary_metrics()),
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def plot_summary(self, output_path: str | Path) -> None:
        """Save closed-loop belief, explicit-risk, and control diagnostics."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        times = [row["time"] for row in self.log]
        dt = _infer_log_dt(self.log, self.config.dt)
        first_visible_time = _first_time(self.log, "visible_vru_exists")
        first_clear_time = _first_mode_time(self.log, {"explicit_clear"})
        hard_safety_intervals = _active_intervals(
            self.log,
            "hard_safety_active",
            dt,
        )
        hidden_speed_cap_intervals = _active_intervals(
            self.log,
            "hidden_speed_cap_active",
            dt,
        )

        figure, axes = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
        axes[0].plot(times, [row["v"] for row in self.log])
        axes[0].set_ylabel("speed")

        axes[1].plot(
            times,
            [row["geometric_prior_max"] for row in self.log],
            label="geometric_prior_max",
        )
        axes[1].plot(
            times,
            [row["combined_evidence"] for row in self.log],
            label="combined_evidence",
        )
        axes[1].plot(
            times,
            [row["occluder_abnormal_evidence"] for row in self.log],
            label="occluder_abnormal_evidence",
        )
        axes[1].plot(times, [row["max_belief"] for row in self.log], label="max_belief")
        axes[1].set_ylabel("belief/evidence")
        axes[1].set_ylim(0.0, 1.0)
        ratio_axis = axes[1].twinx()
        ratio_axis.plot(
            times,
            [row["abnormal_likelihood_ratio_max"] for row in self.log],
            color="tab:red",
            linestyle=":",
            label="likelihood_ratio_max",
        )
        ratio_axis.set_ylabel("likelihood ratio")
        max_ratio = max(
            (float(row["abnormal_likelihood_ratio_max"]) for row in self.log),
            default=1.0,
        )
        ratio_axis.set_ylim(1.0, max(3.0, max_ratio) + 0.1)
        handles, labels = axes[1].get_legend_handles_labels()
        ratio_handles, ratio_labels = ratio_axis.get_legend_handles_labels()
        axes[1].legend(
            handles + ratio_handles,
            labels + ratio_labels,
            loc="upper right",
        )

        axes[2].step(
            times,
            [1.0 if row["visible_vru_exists"] else 0.0 for row in self.log],
            where="post",
            label="visible_vru_exists",
        )
        axes[2].step(
            times,
            [_explicit_risk_indicator(row) for row in self.log],
            where="post",
            label="explicit_risk_indicator",
        )
        axes[2].set_ylabel("explicit risk")
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].legend()

        axes[3].plot(times, [row["a_nom"] for row in self.log], label="a_nom")
        axes[3].plot(times, [row["a_safe"] for row in self.log], label="a_safe")
        axes[3].plot(
            times,
            _finite_or_nan([row["predicted_braking_margin"] for row in self.log]),
            label="predicted_braking_margin",
        )
        axes[3].set_ylabel("accel / margin")
        axes[3].set_xlabel("time")
        axes[3].legend()

        for axis in axes:
            _annotate_timing_markers(
                axis,
                first_visible_time=first_visible_time,
                first_clear_time=first_clear_time,
                hard_safety_intervals=hard_safety_intervals,
                hidden_speed_cap_intervals=hidden_speed_cap_intervals,
            )
            axis.grid(alpha=0.3)
        figure.tight_layout()
        figure.savefig(destination)
        plt.close(figure)

    def plot_control_and_risk_summary(self, output_path: str | Path) -> None:
        """Save the basic control-and-risk summary."""
        return self.plot_summary(output_path)

    def plot_dual_track_summary(
        self,
        output_path: str | Path = "outputs/joint_dual_track_summary.png",
    ) -> None:
        """Save Chapter 4 dual-track planning diagnostics over time."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        times = [row["time"] for row in self.log]

        figure, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
        axes[0].plot(
            times,
            [row["trajectory_divergence"] for row in self.log],
            color="tab:purple",
            label="trajectory_divergence",
        )
        axes[0].plot(
            times,
            [row["terminal_track_gap"] for row in self.log],
            color="tab:red",
            linestyle="--",
            label="terminal_track_gap",
        )
        axes[0].set_ylabel("traj divergence")
        axes[0].legend()

        axes[1].plot(
            times,
            [row["exp_min_speed"] for row in self.log],
            label="exp_min_speed",
            color="tab:green",
        )
        axes[1].plot(
            times,
            [row["fb_min_speed"] for row in self.log],
            label="fb_min_speed",
            color="orange",
            linestyle="--",
        )
        axes[1].set_ylabel("min speed")
        axes[1].legend()

        axes[2].plot(
            times,
            [row["exp_first_a"] for row in self.log],
            label="exp_first_a",
            color="tab:green",
        )
        axes[2].plot(
            times,
            [row["fb_first_a"] for row in self.log],
            label="fb_first_a",
            color="orange",
            linestyle="--",
        )
        axes[2].plot(
            times,
            [row["a_safe"] for row in self.log],
            label="a_safe",
            color="black",
            linewidth=1.8,
        )
        axes[2].set_ylabel("acceleration")
        axes[2].legend()

        encoded_modes, mode_labels = _encode_dual_track_modes(self.log)
        axes[3].step(
            times,
            encoded_modes,
            where="post",
            color="tab:blue",
        )
        axes[3].set_ylabel("mode/risk")
        axes[3].set_yticks(range(len(mode_labels)))
        axes[3].set_yticklabels(mode_labels)
        axes[3].set_xlabel("time")

        for axis in axes:
            axis.grid(alpha=0.3)
        figure.tight_layout()
        figure.savefig(destination)
        plt.close(figure)

    def plot_occluder_abnormal_summary(
        self,
        output_path: str | Path = "outputs/joint_occluder_abnormal_summary.png",
    ) -> None:
        """Save dynamic occluder abnormal-evidence diagnostics over time."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        times = [row["time"] for row in self.log]

        figure, axes = plt.subplots(6, 1, figsize=(9, 12), sharex=True)
        axes[0].plot(
            times,
            _finite_or_nan([row.get("occluder_speed", np.nan) for row in self.log]),
            color="tab:brown",
        )
        axes[0].set_ylabel("occ speed")

        axes[1].plot(
            times,
            _finite_or_nan(
                [row.get("occluder_acceleration", np.nan) for row in self.log]
            ),
            color="tab:red",
        )
        axes[1].set_ylabel("occ accel")

        axes[2].plot(
            times,
            [row["occluder_abnormal_evidence"] for row in self.log],
            color="tab:orange",
            label="filtered",
        )
        axes[2].plot(
            times,
            [row["raw_occluder_abnormal_evidence"] for row in self.log],
            color="tab:gray",
            linestyle="--",
            label="raw",
        )
        axes[2].set_ylabel("occ evidence")
        axes[2].legend()

        axes[3].plot(
            times,
            [row["max_belief"] for row in self.log],
            color="tab:purple",
        )
        axes[3].set_ylabel("max belief")
        axes[3].set_ylim(0.0, 1.0)

        axes[4].plot(times, [row["v"] for row in self.log], color="tab:blue")
        axes[4].set_ylabel("ego speed")

        axes[5].plot(
            times,
            [row["trajectory_divergence"] for row in self.log],
            color="tab:green",
            label="trajectory_divergence",
        )
        axes[5].plot(
            times,
            [row["terminal_track_gap"] for row in self.log],
            color="tab:red",
            linestyle="--",
            label="terminal_track_gap",
        )
        axes[5].set_ylabel("track gap")
        axes[5].set_xlabel("time")
        axes[5].legend()

        for axis in axes:
            axis.grid(alpha=0.3)
        figure.tight_layout()
        figure.savefig(destination)
        plt.close(figure)

    def plot_scene_rollout(self, output_path: str | Path) -> None:
        """Save a low-complexity scene view with path and ego rollout."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(7, 7))
        self._draw_scene_at_step(axis, len(self.log) - 1 if self.log else None)
        figure.tight_layout()
        figure.savefig(destination, bbox_inches="tight")
        plt.close(figure)

    def render_scene_frame(
        self,
        step_index: int,
        output_path: str | Path | None = None,
    ) -> tuple[Any, Any]:
        """Render one recorded closed-loop frame without advancing simulation."""
        if not self.log:
            raise ValueError("Cannot render a scene frame before running the simulation.")
        if step_index < 0 or step_index >= len(self.log):
            raise IndexError(f"step_index {step_index} is outside [0, {len(self.log)}).")

        figure, axis = plt.subplots(figsize=(7, 7))
        self._draw_scene_at_step(axis, step_index)
        figure.tight_layout()
        if output_path is not None:
            destination = Path(output_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(destination, bbox_inches="tight")
        return figure, axis

    def select_key_scene_indices(self) -> dict[str, int]:
        """Select representative scene frames from the recorded log."""
        if not self.log:
            raise ValueError("Cannot select key scene frames before running the simulation.")

        return {
            "hidden_risk": _select_hidden_risk_index(self.log),
            "explicit_emergence": _select_explicit_emergence_index(self.log),
            "min_margin": _select_min_margin_index(self.log),
            "recovery": _select_recovery_index(self.log),
        }

    def export_key_scene_frames(self, output_dir: str | Path) -> dict[str, Path]:
        """Save paper-oriented snapshots at hidden risk, emergence, margin, and recovery."""
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        filenames = {
            "hidden_risk": "scenario_t_hidden_risk.png",
            "explicit_emergence": "scenario_t_explicit_emergence.png",
            "min_margin": "scenario_t_min_margin.png",
            "recovery": "scenario_t_recovery.png",
        }
        exported: dict[str, Path] = {}
        for label, step_index in self.select_key_scene_indices().items():
            output_path = destination / filenames[label]
            figure, _axis = self.render_scene_frame(step_index, output_path)
            plt.close(figure)
            exported[label] = output_path
        return exported

    def export_frame_sequence(
        self,
        output_dir: str | Path,
        every: int = 1,
    ) -> list[Path]:
        """Export sampled recorded frames as sequential PNG files."""
        if not self.log:
            raise ValueError("Cannot export frames before running the simulation.")
        frame_every = _validate_positive_integer(every, "every")
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        exported_paths = []
        for frame_number, step_index in enumerate(range(0, len(self.log), frame_every)):
            frame_path = destination / f"frame_{frame_number:03d}.png"
            figure, _axis = self.render_scene_frame(step_index, frame_path)
            plt.close(figure)
            exported_paths.append(frame_path)
        return exported_paths

    def animate_scene_rollout(
        self,
        output_path: str | Path,
        fps: int = 5,
        every: int = 1,
    ) -> None:
        """Export sampled recorded frames as a GIF or MP4 animation."""
        if not self.log:
            raise ValueError("Cannot animate a scene rollout before running the simulation.")
        frame_rate = _validate_positive_integer(fps, "fps")
        frame_every = _validate_positive_integer(every, "every")
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        step_indices = list(range(0, len(self.log), frame_every))
        suffix = destination.suffix.lower()
        if suffix == ".gif":
            try:
                import PIL  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "Pillow is required for GIF export. Install it with `pip install Pillow`."
                ) from exc
            writer = animation.PillowWriter(fps=frame_rate)
        elif suffix == ".mp4":
            if not animation.writers.is_available("ffmpeg"):
                raise RuntimeError(
                    "ffmpeg is required for MP4 export. Install ffmpeg and make it available on PATH."
                )
            writer = animation.FFMpegWriter(fps=frame_rate)
        else:
            raise ValueError("Animation output_path must end with .gif or .mp4.")

        figure, axis = plt.subplots(figsize=(7, 7))

        def draw_frame(step_index: int) -> None:
            axis.clear()
            self._draw_scene_at_step(axis, step_index)

        rollout_animation = animation.FuncAnimation(
            figure,
            draw_frame,
            frames=step_indices,
            repeat=False,
        )
        try:
            rollout_animation.save(destination, writer=writer)
        finally:
            plt.close(figure)

    def _draw_scene_at_step(self, axis: Any, step_index: int | None) -> None:
        """Draw dynamic scenario geometry and recorded ego history through one step."""

        scene_snapshot = self._snapshot_for_render_step(step_index)
        road_map = getattr(scene_snapshot, "road_map", None)
        _plot_geometry_boundary(
            axis,
            getattr(road_map, "omega", None),
            color="black",
            alpha=0.5,
            label="road map",
            zorder=0.5,
        )
        map_bounds = _coerce_plot_bounds(getattr(road_map, "map_bounds", None))
        if map_bounds is not None:
            minx, miny, maxx, maxy = map_bounds
            axis.set_xlim(minx, maxx)
            axis.set_ylim(miny, maxy)

        _plot_geometry_fill(
            axis,
            getattr(scene_snapshot, "visible_region", None),
            facecolor="tab:blue",
            edgecolor="tab:blue",
            alpha=0.08,
            label="visible region",
            zorder=1.0,
        )
        _plot_geometry_fill(
            axis,
            getattr(scene_snapshot, "blind_region", None),
            facecolor="tab:purple",
            edgecolor="tab:purple",
            alpha=0.22,
            label="blind region",
            zorder=2.0,
        )
        current_row_for_geometry = (
            self.log[step_index] if step_index is not None and self.log else None
        )
        occluder_actual_decelerating = bool(
            current_row_for_geometry
            and current_row_for_geometry.get("occluder_actual_decelerating", False)
        )
        _plot_geometry_fill(
            axis,
            getattr(scene_snapshot, "occluder", None),
            facecolor="tab:brown",
            edgecolor="tab:red" if occluder_actual_decelerating else "black",
            alpha=0.9,
            label="occluder",
            zorder=5.0,
            linewidth=2.5 if occluder_actual_decelerating else 1.0,
        )
        for index, domain in enumerate(
            getattr(scene_snapshot, "risk_support_domains", ())
        ):
            _plot_geometry_fill(
                axis,
                domain,
                facecolor="tab:red",
                edgecolor="tab:red",
                alpha=0.2,
                label="hidden risk support" if index == 0 else None,
                zorder=3.0,
            )
        for index, corridor in enumerate(
            getattr(scene_snapshot, "collision_corridors", ())
        ):
            _plot_geometry_boundary(
                axis,
                corridor,
                color="tab:orange",
                alpha=0.7,
                label="collision corridor" if index == 0 else None,
                zorder=4.0,
            )
        if self.config.draw_vru_candidate_paths:
            for index, path in enumerate(getattr(scene_snapshot, "vru_path_set", ())):
                points = np.asarray(getattr(path, "points", ()), dtype=float)
                if points.ndim == 2 and points.shape[0] >= 2 and points.shape[1] == 2:
                    axis.plot(
                        points[:, 0],
                        points[:, 1],
                        linestyle="--",
                        color="tab:green",
                        alpha=0.8,
                        label="VRU candidate path" if index == 0 else None,
                        zorder=6.0,
                    )

        ego_path_object = getattr(scene_snapshot, "ego_left_turn_path", None)
        ego_path = np.asarray(getattr(ego_path_object, "points", ()), dtype=float)
        if ego_path.ndim == 2 and ego_path.shape[0] >= 2 and ego_path.shape[1] == 2:
            axis.plot(
                ego_path[:, 0],
                ego_path[:, 1],
                color="tab:blue",
                label="reference route Gamma_e",
                zorder=7.0,
            )
            arrow_index = max(0, min(len(ego_path) - 2, len(ego_path) // 2))
            arrow_delta = ego_path[arrow_index + 1] - ego_path[arrow_index]
            if np.all(np.isfinite(arrow_delta)) and np.linalg.norm(arrow_delta) > 0.0:
                axis.annotate(
                    "",
                    xy=ego_path[arrow_index + 1],
                    xytext=ego_path[arrow_index],
                    arrowprops={"arrowstyle": "->", "color": "tab:blue", "lw": 1.8},
                    zorder=7.2,
                )

        rollout_x = [float(self._initial_ego_state.x)]
        rollout_y = [float(self._initial_ego_state.y)]
        history = self.log if step_index is None else self.log[: step_index + 1]
        rollout_x.extend(float(row["x"]) for row in history)
        rollout_y.extend(float(row["y"]) for row in history)
        axis.plot(
            rollout_x,
            rollout_y,
            color="black",
            linewidth=2.0,
            label="executed rollout",
            zorder=8.0,
        )
        occluder_history = [
            row
            for row in history
            if row.get("occluder_x") is not None and row.get("occluder_y") is not None
        ]
        if occluder_history:
            axis.plot(
                [float(row["occluder_x"]) for row in occluder_history],
                [float(row["occluder_y"]) for row in occluder_history],
                color="tab:brown",
                linestyle="-.",
                linewidth=1.6,
                label="occluder rollout",
                zorder=8.2,
            )
        vru_history = [
            row
            for row in history
            if row.get("vru_x") is not None and row.get("vru_y") is not None
        ]
        if vru_history:
            vru_rollout_label = (
                "SIND VRU trajectory"
                if any(row.get("vru_source") == "sind_track" for row in vru_history)
                else "VRU rollout"
            )
            axis.plot(
                [float(row["vru_x"]) for row in vru_history],
                [float(row["vru_y"]) for row in vru_history],
                color="tab:green",
                linewidth=2.0,
                label=vru_rollout_label,
                zorder=8.5,
            )
        if ego_path.ndim == 2 and ego_path.shape[0] >= 2 and ego_path.shape[1] == 2:
            axis.scatter(
                ego_path[0, 0],
                ego_path[0, 1],
                color="tab:green",
                marker="o",
                label="path start",
                zorder=9.0,
            )
            axis.scatter(
                ego_path[-1, 0],
                ego_path[-1, 1],
                color="tab:red",
                marker="x",
                label="path end",
                zorder=9.0,
            )
        if step_index is not None:
            current_row = self.log[step_index]
            _plot_dual_track_prediction(axis, current_row)
            if current_row.get("occluder_x") is not None:
                axis.scatter(
                    float(current_row["occluder_x"]),
                    float(current_row["occluder_y"]),
                    color="tab:brown",
                    edgecolor="black",
                    marker="s",
                    s=65,
                    label="moving occluder",
                    zorder=10.1,
                )
            if bool(current_row.get("vru_active", False)):
                is_explicit = bool(current_row.get("explicit_vru_visible", False))
                is_sind_track_vru = current_row.get("vru_source") == "sind_track"
                axis.scatter(
                    float(current_row["vru_x"]),
                    float(current_row["vru_y"]),
                    color="tab:green",
                    edgecolor="black",
                    marker="^",
                    s=70,
                    alpha=1.0 if is_explicit else 0.35,
                    label=(
                        "visible SIND VRU"
                        if is_sind_track_vru and is_explicit
                        else "hidden ground-truth VRU"
                        if is_sind_track_vru
                        else "moving VRU"
                        if is_explicit
                        else "hidden ground-truth VRU"
                    ),
                    zorder=10.0,
                )
            if bool(current_row.get("explicit_vru_visible", False)):
                axis.scatter(
                    float(current_row["vru_x"]),
                    float(current_row["vru_y"]),
                    facecolors="none",
                    edgecolors="tab:red",
                    marker="o",
                    s=150,
                    linewidths=2.0,
                    label="explicit visible VRU",
                    zorder=10.5,
                )
                explicit_risk_level = current_row.get("explicit_risk_level")
                if explicit_risk_level in {"hard_stop", "conflict"}:
                    axis.add_patch(
                        Circle(
                            (
                                float(current_row["vru_x"]),
                                float(current_row["vru_y"]),
                            ),
                            radius=self.explicit_vru_risk_config.conflict_distance,
                            facecolor="none",
                            edgecolor="tab:red",
                            linestyle=":",
                            linewidth=2.0,
                            alpha=0.8,
                            label="explicit conflict radius",
                            zorder=9.5,
                        )
                    )
                elif explicit_risk_level == "caution":
                    axis.add_patch(
                        Circle(
                            (
                                float(current_row["vru_x"]),
                                float(current_row["vru_y"]),
                            ),
                            radius=self.explicit_vru_risk_config.caution_distance,
                            facecolor="none",
                            edgecolor="tab:orange",
                            linestyle=":",
                            linewidth=1.5,
                            alpha=0.7,
                            label="explicit caution radius",
                            zorder=9.5,
                        )
                    )
            axis.scatter(
                float(current_row["x"]),
                float(current_row["y"]),
                color="black",
                marker="o",
                s=45,
                label="current ego",
                zorder=10.0,
            )
            if ego_path_object is not None:
                try:
                    ref_x, ref_y, _ = interpolate_path_at_s(
                        ego_path_object,
                        float(current_row.get("path_progress_s", current_row["p_e"])),
                    )
                    axis.plot(
                        [float(current_row["x"]), ref_x],
                        [float(current_row["y"]), ref_y],
                        color="gray",
                        linestyle=":",
                        linewidth=1.3,
                        alpha=0.85,
                        label="route tracking error",
                        zorder=9.4,
                    )
                except (TypeError, ValueError):
                    pass
            axis.text(
                0.02,
                0.98,
                _format_frame_metrics(current_row),
                transform=axis.transAxes,
                verticalalignment="top",
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "gray"},
                zorder=11.0,
            )
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.3)
        _deduplicate_legend(axis)


_LOG_FIELDNAMES = [
    "time",
    "x",
    "y",
    "v",
    "phi",
    "p_e",
    "path_progress_s",
    "route_s_target",
    "route_s_terminal",
    "route_lateral_error",
    "route_heading_error",
    "route_progress_error",
    "route_cost",
    "route_curve_speed_limit",
    "route_kappa_max",
    "route_omega_speed_limit",
    "route_lateral_accel_speed_limit",
    "route_configured_speed_limit",
    "route_steering_kappa_limit",
    "route_steering_feasible",
    "vru_source",
    "vru_path_source",
    "sind_csv_path",
    "sind_track_id",
    "sind_time_offset",
    "sind_relative_time",
    "vru_track_time",
    "number_of_vru_paths",
    "active_path_indices",
    "visible_region_area",
    "blind_region_area",
    "hidden_risk_area_sum",
    "dynamic_occluder_enabled",
    "occluder_x",
    "occluder_y",
    "occluder_heading",
    "occluder_speed",
    "occluder_accel",
    "occluder_acceleration",
    "occluder_s",
    "occluder_braking",
    "occluder_is_braking",
    "occluder_brake_window_active",
    "occluder_actual_decelerating",
    "occluder_polygon_area",
    "raw_occluder_abnormal_evidence",
    "occluder_abnormal_evidence",
    "external_abnormal_evidence",
    "occluder_abnormal_evidence_active",
    "occluder_distance_to_collision_corridor",
    "occluder_distance_to_blind_zone_boundary",
    "occluder_vru_clearance",
    "occluder_vru_overlap",
    "vru_occluder_clearance",
    "minimum_vru_occluder_clearance",
    "vru_occluder_clearance_ok",
    "dynamic_occluder_back_offset",
    "hidden_evidence_participant_count",
    "vru_active",
    "vru_path_id",
    "vru_x",
    "vru_y",
    "vru_heading",
    "vru_speed",
    "vru_s",
    "vru_ground_truth_x",
    "vru_ground_truth_y",
    "vru_ground_truth_vx",
    "vru_ground_truth_vy",
    "vru_ground_truth_speed",
    "vru_ground_truth_heading",
    "vru_visible",
    "vru_used_by_hidden_inference",
    "vru_used_by_explicit_risk",
    "vru_in_visible_region",
    "vru_in_occluder",
    "vru_is_explicit_candidate",
    "visible_vru_exists",
    "explicit_vru_visible",
    "explicit_vru_distance",
    "explicit_vru_hard_active",
    "explicit_vru_caution_active",
    "explicit_obs_count",
    "explicit_risk_level",
    "explicit_predicted_conflict",
    "explicit_hard_stop_required",
    "explicit_caution_required",
    "explicit_clear_to_pass",
    "explicit_clear_duration",
    "explicit_clear_counter",
    "explicit_clear_hold_steps_remaining",
    "explicit_clear_confirmed",
    "explicit_treat_as_clear",
    "explicit_clear_hold_time",
    "explicit_clear_recovery_accel",
    "clear_target_speed",
    "explicit_relative_closing_speed",
    "explicit_min_predicted_distance",
    "explicit_time_to_min_distance",
    "explicit_current_distance",
    "geometric_prior_raw_max",
    "geometric_prior_max",
    "abnormal_evidence",
    "combined_evidence",
    "worst_case_hidden_risk_active",
    "belief",
    "max_belief",
    "belief_from_occluder_braking",
    "solver_p_hidden",
    "solver_d_los",
    "solver_abnormal_evidence",
    "fallback_stop_gate_estimate",
    "abnormal_evidence_strength_max",
    "abnormal_likelihood_ratio_max",
    "path_beliefs",
    "pathwise_constraints",
    "min_remaining_distance",
    "min_h_brake",
    "predicted_braking_margin",
    "min_v_safe",
    "creep_mode",
    "hidden_creep_mode",
    "hidden_a_ref",
    "hidden_speed_cap_threshold",
    "hidden_speed_cap_active",
    "v_hidden_cap",
    "hidden_target_speed",
    "hidden_speed_cap_reason",
    "first_hidden_brake_time",
    "v_before_vru_visible",
    "v_at_vru_visible",
    "vru_first_visible_time",
    "hidden_caution_duration",
    "decision_mode",
    "final_decision_mode",
    "v_ref",
    "hard_safety_active",
    "a_nom",
    "a_policy",
    "a_safe_raw",
    "a_safe_rate_limited",
    "previous_a_safe",
    "a_safe",
    "omega",
    "planner_solve_time_ms",
    "trajectory_divergence",
    "planner_dt",
    "simulation_dt",
    "planner_horizon_seconds",
    "dual_track_active",
    "first_step_track_gap",
    "terminal_track_gap",
    "dual_track_degenerated",
    "exp_traj_x",
    "exp_traj_y",
    "fb_traj_x",
    "fb_traj_y",
    "exp_v_seq",
    "fb_v_seq",
    "exp_first_a",
    "fb_first_a",
    "exp_first_omega",
    "fb_first_omega",
    "exp_final_speed",
    "fb_final_speed",
    "exp_min_speed",
    "fb_min_speed",
    "speed_gap_max",
    "divergence_step_index",
    "divergence_time",
    "fb_is_more_conservative",
    "has_potential_conflict",
    "d_los",
]

_JSON_CSV_FIELDNAMES = {
    "active_path_indices",
    "path_beliefs",
    "pathwise_constraints",
    "exp_traj_x",
    "exp_traj_y",
    "fb_traj_x",
    "fb_traj_y",
    "exp_v_seq",
    "fb_v_seq",
}


def _build_log_row(
    *,
    time: float,
    ego_state: Any,
    pathwise_output: Any,
    constraints: dict[int, dict],
    a_nom: float,
    a_policy: float,
    a_safe: float,
    omega: float,
    control_sequence: Any,
    topology: Any,
    hidden_decision: dict[str, Any],
    vru_state: Any | None,
    occluder_state: DynamicOccluderState | None,
    explicit_vru_obs: ExplicitVRUObservation | None,
    explicit_risk: ExplicitVRURiskAssessment,
    explicit_participants: list[dict[str, Any]] | None,
    inference_participants: list[dict[str, Any]] | None,
    occluder_participant: dict[str, Any] | None,
    raw_occluder_abnormal_evidence: float,
    occluder_abnormal_evidence: float,
    final_decision_mode: str,
    hard_safety_active: bool,
    a_safe_raw: float,
    previous_a_safe: float,
    frame_data: Any,
    planner_config: Any,
    explicit_clear_duration: float,
    explicit_clear_counter: int,
    explicit_clear_hold_steps_remaining: int,
    explicit_clear_confirmed: bool,
    explicit_treat_as_clear: bool,
    explicit_clear_hold_time: float,
    explicit_clear_recovery_accel: float,
    clear_target_speed: float,
    vru_in_visible_region: bool,
    vru_in_occluder: bool,
    vru_is_explicit_candidate: bool,
    dynamic_snapshot: Any,
    simulation_dt: float,
    planner_dt: float,
    planner_horizon_seconds: float,
    vru_occluder_clearance: float | None,
    minimum_vru_occluder_clearance: float,
    dynamic_occluder_back_offset: float,
    vru_source: str,
    sind_time_offset: float,
    vru_path_source: str,
    sind_csv_path: str | None,
    hidden_speed_cap: dict[str, Any],
    hidden_speed_cap_threshold: float,
    first_hidden_brake_time: float | None,
    vru_first_visible_time: float | None,
    v_before_vru_visible: float | None,
    v_at_vru_visible: float | None,
    hidden_caution_duration: float,
    worst_case_hidden_risk_active: bool = False,
) -> dict[str, Any]:
    active_constraints = [
        values for values in constraints.values() if bool(values["is_active"])
    ]
    exp_traj_x = _array_to_float_list(getattr(control_sequence, "pred_x_exp", ()))
    exp_traj_y = _array_to_float_list(getattr(control_sequence, "pred_y_exp", ()))
    fb_traj_x = _array_to_float_list(getattr(control_sequence, "pred_x_fb", ()))
    fb_traj_y = _array_to_float_list(getattr(control_sequence, "pred_y_fb", ()))
    exp_v_seq = _array_to_float_list(getattr(control_sequence, "predicted_v_exp", ()))
    fb_v_seq = _array_to_float_list(getattr(control_sequence, "predicted_v_fb", ()))
    dual_track_active = bool(exp_traj_x and exp_traj_y and fb_traj_x and fb_traj_y)
    first_step_track_gap = _track_gap_at_index(
        exp_traj_x,
        exp_traj_y,
        fb_traj_x,
        fb_traj_y,
        0,
    )
    terminal_track_gap = _track_gap_at_index(
        exp_traj_x,
        exp_traj_y,
        fb_traj_x,
        fb_traj_y,
        -1,
    )
    route_diagnostics = _compute_route_following_diagnostics(
        ego_state=ego_state,
        control_sequence=control_sequence,
        ego_path=dynamic_snapshot.ego_left_turn_path,
        planner_config=planner_config,
        v_ref=hidden_decision.get("v_ref", getattr(ego_state, "v", 0.0)),
        planner_horizon_seconds=planner_horizon_seconds,
    )
    trajectory_divergence = float(control_sequence.trajectory_divergence)
    # Scene diagnostics only: this is not used to create explicit VRU risk,
    # hidden evidence, or hard safety activation.
    occluder_vru_overlap = bool(
        vru_occluder_clearance is not None
        and vru_occluder_clearance < minimum_vru_occluder_clearance
    )
    vru_source_value = (
        str(getattr(vru_state, "source", vru_source))
        if vru_state is not None
        else "none"
    )
    vru_active = bool(getattr(vru_state, "is_active", False))
    is_sind_track_vru = vru_source_value == "sind_track"
    explicit_vru_visible = explicit_vru_obs is not None
    vru_x = _optional_state_float(vru_state, "x")
    vru_y = _optional_state_float(vru_state, "y")
    vru_vx = _optional_state_float(vru_state, "vx")
    vru_vy = _optional_state_float(vru_state, "vy")
    vru_speed = _optional_state_float(vru_state, "speed")
    vru_heading = _optional_state_float(vru_state, "heading")
    vru_s = _optional_state_float(vru_state, "s")
    sind_relative_time = _optional_state_float(vru_state, "sind_relative_time")
    vru_track_time = _optional_state_float(vru_state, "vru_track_time")
    vru_path_id = _optional_state_int(vru_state, "path_id")
    sind_track_id = (
        str(getattr(vru_state, "track_id"))
        if is_sind_track_vru and vru_state is not None
        else None
    )
    return {
        "time": float(time),
        "x": float(ego_state.x),
        "y": float(ego_state.y),
        "v": float(ego_state.v),
        "phi": float(ego_state.phi),
        "p_e": float(ego_state.p_e),
        "path_progress_s": route_diagnostics["path_progress_s"],
        "route_s_target": route_diagnostics["route_s_target"],
        "route_s_terminal": route_diagnostics["route_s_terminal"],
        "route_lateral_error": route_diagnostics["route_lateral_error"],
        "route_heading_error": route_diagnostics["route_heading_error"],
        "route_progress_error": route_diagnostics["route_progress_error"],
        "route_cost": route_diagnostics["route_cost"],
        "route_curve_speed_limit": route_diagnostics["route_curve_speed_limit"],
        "route_kappa_max": route_diagnostics["route_kappa_max"],
        "route_omega_speed_limit": route_diagnostics["route_omega_speed_limit"],
        "route_lateral_accel_speed_limit": route_diagnostics[
            "route_lateral_accel_speed_limit"
        ],
        "route_configured_speed_limit": route_diagnostics[
            "route_configured_speed_limit"
        ],
        "route_steering_kappa_limit": route_diagnostics[
            "route_steering_kappa_limit"
        ],
        "route_steering_feasible": route_diagnostics["route_steering_feasible"],
        "vru_source": vru_source_value,
        "vru_path_source": str(vru_path_source),
        "sind_csv_path": sind_csv_path,
        "sind_track_id": sind_track_id,
        "sind_time_offset": float(sind_time_offset),
        "sind_relative_time": sind_relative_time,
        "vru_track_time": vru_track_time,
        "number_of_vru_paths": int(len(getattr(dynamic_snapshot, "vru_path_set", ()))),
        "active_path_indices": tuple(
            int(index) for index in getattr(dynamic_snapshot, "active_path_indices", ())
        ),
        "visible_region_area": _geometry_area(dynamic_snapshot.visible_region),
        "blind_region_area": _geometry_area(dynamic_snapshot.blind_region),
        "hidden_risk_area_sum": float(
            sum(
                _geometry_area(domain)
                for domain in dynamic_snapshot.risk_support_domains
            )
        ),
        "dynamic_occluder_enabled": occluder_state is not None,
        "occluder_x": float(occluder_state.x) if occluder_state is not None else None,
        "occluder_y": float(occluder_state.y) if occluder_state is not None else None,
        "occluder_heading": (
            float(occluder_state.heading) if occluder_state is not None else None
        ),
        "occluder_speed": (
            float(occluder_state.speed) if occluder_state is not None else None
        ),
        "occluder_accel": (
            float(occluder_state.acceleration)
            if occluder_state is not None
            else None
        ),
        "occluder_acceleration": (
            float(occluder_state.acceleration)
            if occluder_state is not None
            else None
        ),
        "occluder_s": float(occluder_state.s) if occluder_state is not None else None,
        "occluder_braking": (
            bool(occluder_state.is_braking) if occluder_state is not None else False
        ),
        "occluder_is_braking": (
            bool(occluder_state.is_braking) if occluder_state is not None else False
        ),
        "occluder_brake_window_active": (
            bool(getattr(occluder_state, "brake_window_active", False))
            if occluder_state is not None
            else False
        ),
        "occluder_actual_decelerating": (
            bool(getattr(occluder_state, "actual_decelerating", False))
            if occluder_state is not None
            else False
        ),
        "occluder_polygon_area": _geometry_area(dynamic_snapshot.occluder),
        "raw_occluder_abnormal_evidence": float(raw_occluder_abnormal_evidence),
        "occluder_abnormal_evidence": float(occluder_abnormal_evidence),
        "external_abnormal_evidence": float(
            pathwise_output.external_abnormal_evidence
        ),
        "occluder_abnormal_evidence_active": bool(occluder_abnormal_evidence > 0.0),
        "occluder_distance_to_collision_corridor": (
            _json_safe_float(
                occluder_participant.get(
                    "distance_to_collision_corridor",
                    float("inf"),
                )
            )
            if occluder_participant is not None
            else "inf"
        ),
        "occluder_distance_to_blind_zone_boundary": (
            _json_safe_float(
                occluder_participant.get(
                    "distance_to_blind_zone_boundary",
                    float("inf"),
                )
            )
            if occluder_participant is not None
            else "inf"
        ),
        "occluder_vru_clearance": (
            float(vru_occluder_clearance)
            if vru_occluder_clearance is not None
            else None
        ),
        "occluder_vru_overlap": occluder_vru_overlap,
        "vru_occluder_clearance": (
            float(vru_occluder_clearance)
            if vru_occluder_clearance is not None
            else None
        ),
        "minimum_vru_occluder_clearance": float(minimum_vru_occluder_clearance),
        "vru_occluder_clearance_ok": bool(
            not occluder_vru_overlap
        ),
        "dynamic_occluder_back_offset": float(dynamic_occluder_back_offset),
        "hidden_evidence_participant_count": len(inference_participants or []),
        "vru_active": vru_active,
        "vru_path_id": vru_path_id,
        "vru_x": vru_x,
        "vru_y": vru_y,
        "vru_heading": vru_heading,
        "vru_speed": vru_speed,
        "vru_s": vru_s,
        "vru_ground_truth_x": vru_x if is_sind_track_vru else None,
        "vru_ground_truth_y": vru_y if is_sind_track_vru else None,
        "vru_ground_truth_vx": vru_vx if is_sind_track_vru else None,
        "vru_ground_truth_vy": vru_vy if is_sind_track_vru else None,
        "vru_ground_truth_speed": vru_speed if is_sind_track_vru else None,
        "vru_ground_truth_heading": vru_heading if is_sind_track_vru else None,
        "vru_visible": explicit_vru_visible,
        "vru_used_by_hidden_inference": False,
        "vru_used_by_explicit_risk": bool(explicit_vru_visible and vru_active),
        "vru_in_visible_region": bool(vru_in_visible_region),
        "vru_in_occluder": bool(vru_in_occluder),
        "vru_is_explicit_candidate": bool(vru_is_explicit_candidate),
        "visible_vru_exists": explicit_vru_visible,
        "explicit_vru_visible": explicit_vru_visible,
        "explicit_vru_distance": (
            float(explicit_risk.current_distance)
        ),
        "explicit_vru_hard_active": bool(explicit_risk.hard_stop_required),
        "explicit_vru_caution_active": bool(explicit_risk.caution_required),
        "explicit_obs_count": len(explicit_participants or []),
        "explicit_risk_level": str(explicit_risk.risk_level),
        "explicit_predicted_conflict": bool(explicit_risk.predicted_conflict),
        "explicit_hard_stop_required": bool(explicit_risk.hard_stop_required),
        "explicit_caution_required": bool(explicit_risk.caution_required),
        "explicit_clear_to_pass": bool(explicit_risk.clear_to_pass),
        "explicit_clear_duration": float(explicit_clear_duration),
        "explicit_clear_counter": int(explicit_clear_counter),
        "explicit_clear_hold_steps_remaining": int(
            explicit_clear_hold_steps_remaining
        ),
        "explicit_clear_confirmed": bool(explicit_clear_confirmed),
        "explicit_treat_as_clear": bool(explicit_treat_as_clear),
        "explicit_clear_hold_time": float(explicit_clear_hold_time),
        "explicit_clear_recovery_accel": float(explicit_clear_recovery_accel),
        "clear_target_speed": float(clear_target_speed),
        "explicit_relative_closing_speed": float(explicit_risk.relative_closing_speed),
        "explicit_min_predicted_distance": float(explicit_risk.min_predicted_distance),
        "explicit_time_to_min_distance": float(explicit_risk.time_to_min_distance),
        "explicit_current_distance": float(explicit_risk.current_distance),
        "geometric_prior_raw_max": float(pathwise_output.geometric_prior_raw_max),
        "geometric_prior_max": float(pathwise_output.geometric_prior_max),
        "abnormal_evidence": float(pathwise_output.abnormal_evidence),
        "combined_evidence": float(pathwise_output.combined_evidence),
        "worst_case_hidden_risk_active": bool(worst_case_hidden_risk_active),
        "belief": float(pathwise_output.max_belief),
        "max_belief": float(pathwise_output.max_belief),
        "belief_from_occluder_braking": _belief_from_occluder_braking(
            max_belief=pathwise_output.max_belief,
            geometric_prior=pathwise_output.geometric_prior_max,
            occluder_abnormal_evidence=occluder_abnormal_evidence,
        ),
        "solver_p_hidden": float(frame_data.p_hidden),
        "solver_d_los": float(topology.d_los),
        "solver_abnormal_evidence": _clip_unit_for_log(
            getattr(frame_data, "hidden_abnormal_evidence", 0.0)
        ),
        "fallback_stop_gate_estimate": _estimate_fallback_stop_gate(
            p_hidden=frame_data.p_hidden,
            has_conflict=topology.has_potential_conflict,
            d_los=topology.d_los,
            abnormal_evidence=getattr(frame_data, "hidden_abnormal_evidence", 0.0),
            config=planner_config,
        ),
        "abnormal_evidence_strength_max": _max_path_result_value(
            pathwise_output.path_results,
            "evidence_strength",
        ),
        "abnormal_likelihood_ratio_max": _max_path_result_value(
            pathwise_output.path_results,
            "likelihood_ratio",
        ),
        "path_beliefs": {
            str(path_id): float(belief)
            for path_id, belief in pathwise_output.path_beliefs.items()
        },
        "pathwise_constraints": {
            str(path_id): {
                "B_eff": float(values["B_eff"]),
                "d_safe": float(values["d_safe"]),
                "remaining_distance": _json_safe_float(values["remaining_distance"]),
                "h_brake": _json_safe_float(values["h_brake"]),
                "v_safe": _json_safe_float(values["v_safe"]),
                "is_active": bool(values["is_active"]),
            }
            for path_id, values in constraints.items()
        },
        "min_remaining_distance": _minimum_constraint_value(
            active_constraints,
            "remaining_distance",
        ),
        "min_h_brake": _minimum_constraint_value(active_constraints, "h_brake"),
        "predicted_braking_margin": _minimum_constraint_value(
            active_constraints,
            "h_brake",
        ),
        "min_v_safe": _minimum_constraint_value(active_constraints, "v_safe"),
        "creep_mode": str(hidden_decision["mode"]),
        "hidden_creep_mode": str(hidden_decision["mode"]),
        "hidden_a_ref": float(hidden_decision["a_ref"]),
        "hidden_speed_cap_threshold": float(hidden_speed_cap_threshold),
        "hidden_speed_cap_active": bool(hidden_speed_cap["active"]),
        "v_hidden_cap": float(hidden_speed_cap["target_speed"]),
        "hidden_target_speed": float(hidden_speed_cap["target_speed"]),
        "hidden_speed_cap_reason": str(hidden_speed_cap["reason"]),
        "first_hidden_brake_time": (
            float(first_hidden_brake_time)
            if first_hidden_brake_time is not None
            else "inf"
        ),
        "v_before_vru_visible": (
            float(v_before_vru_visible)
            if v_before_vru_visible is not None
            else "nan"
        ),
        "v_at_vru_visible": (
            float(v_at_vru_visible)
            if v_at_vru_visible is not None
            else "nan"
        ),
        "vru_first_visible_time": (
            float(vru_first_visible_time)
            if vru_first_visible_time is not None
            else "inf"
        ),
        "hidden_caution_duration": float(hidden_caution_duration),
        "decision_mode": str(final_decision_mode),
        "final_decision_mode": str(final_decision_mode),
        "v_ref": float(hidden_decision["v_ref"]),
        "hard_safety_active": bool(hard_safety_active),
        "a_nom": float(a_nom),
        "a_policy": float(a_policy),
        "a_safe_raw": float(a_safe_raw),
        "a_safe_rate_limited": float(a_safe),
        "previous_a_safe": float(previous_a_safe),
        "a_safe": float(a_safe),
        "omega": float(omega),
        "planner_solve_time_ms": float(control_sequence.solve_time_ms),
        "trajectory_divergence": trajectory_divergence,
        "planner_dt": float(planner_dt),
        "simulation_dt": float(simulation_dt),
        "planner_horizon_seconds": float(planner_horizon_seconds),
        "dual_track_active": dual_track_active,
        "first_step_track_gap": first_step_track_gap,
        "terminal_track_gap": terminal_track_gap,
        "dual_track_degenerated": bool(trajectory_divergence < 1e-3),
        "exp_traj_x": exp_traj_x,
        "exp_traj_y": exp_traj_y,
        "fb_traj_x": fb_traj_x,
        "fb_traj_y": fb_traj_y,
        "exp_v_seq": exp_v_seq,
        "fb_v_seq": fb_v_seq,
        "exp_first_a": _array_first_float(getattr(control_sequence, "a_seq", ())),
        "fb_first_a": _array_first_float(
            getattr(
                control_sequence,
                "a_fb_seq",
                getattr(control_sequence, "a_seq", ()),
            )
        ),
        "exp_first_omega": _array_first_float(
            getattr(control_sequence, "omega_seq", ())
        ),
        "fb_first_omega": _array_first_float(
            getattr(
                control_sequence,
                "omega_fb_seq",
                getattr(control_sequence, "omega_seq", ()),
            )
        ),
        "exp_final_speed": _finite_attr(control_sequence, "exp_final_speed", 0.0),
        "fb_final_speed": _finite_attr(control_sequence, "fb_final_speed", 0.0),
        "exp_min_speed": _finite_attr(control_sequence, "exp_min_speed", 0.0),
        "fb_min_speed": _finite_attr(control_sequence, "fb_min_speed", 0.0),
        "speed_gap_max": _finite_attr(control_sequence, "speed_gap_max", 0.0),
        "divergence_step_index": int(
            getattr(control_sequence, "divergence_step_index", 0)
        ),
        "divergence_time": _finite_attr(control_sequence, "divergence_time", 0.0),
        "fb_is_more_conservative": bool(
            getattr(control_sequence, "fb_is_more_conservative", False)
        ),
        "has_potential_conflict": bool(topology.has_potential_conflict),
        "d_los": float(topology.d_los),
    }


def _minimum_constraint_value(constraints: list[dict], field: str) -> float:
    return float(
        min(
            (float(values[field]) for values in constraints),
            default=float("inf"),
        )
    )


def _estimate_fallback_stop_gate(
    *,
    p_hidden: Any,
    has_conflict: Any,
    d_los: Any,
    abnormal_evidence: Any,
    config: Any,
) -> float:
    conflict_gate = 1.0 if bool(has_conflict) else 0.0
    p_hidden_value = _clip_unit_for_log(p_hidden)
    abnormal_value = _clip_unit_for_log(abnormal_evidence)
    d_los_value = _finite_nonnegative_for_log(d_los, default=50.0)

    belief_threshold = _finite_number_or_default(
        getattr(config, "fallback_stop_belief_threshold", 0.65),
        0.65,
    )
    abnormal_threshold = _finite_number_or_default(
        getattr(config, "fallback_stop_abnormal_threshold", 0.25),
        0.25,
    )
    dlos_start = _finite_number_or_default(
        getattr(config, "fallback_stop_dlos_start", 10.0),
        10.0,
    )
    dlos_full = _finite_number_or_default(
        getattr(config, "fallback_stop_dlos_full", 5.0),
        5.0,
    )
    gate_floor = _clip_unit_for_log(
        getattr(config, "fallback_stop_gate_floor", 0.0)
    )

    belief_gate = _clip_unit_for_log(
        (p_hidden_value - belief_threshold) / max(1.0 - belief_threshold, 1e-3)
    )
    abnormal_gate = _clip_unit_for_log(
        (abnormal_value - abnormal_threshold) / max(1.0 - abnormal_threshold, 1e-3)
    )
    dlos_gate = _clip_unit_for_log(
        (dlos_start - d_los_value) / max(dlos_start - dlos_full, 1e-3)
    )
    return float(
        conflict_gate
        * _clip_unit_for_log(
            max(belief_gate * dlos_gate + abnormal_gate * dlos_gate, gate_floor)
        )
    )


def _belief_from_occluder_braking(
    *,
    max_belief: Any,
    geometric_prior: Any,
    occluder_abnormal_evidence: Any,
) -> float:
    if _clip_unit_for_log(occluder_abnormal_evidence) <= 0.0:
        return 0.0
    return max(
        0.0,
        _clip_unit_for_log(max_belief) - _clip_unit_for_log(geometric_prior),
    )


def _clip_unit_for_log(value: Any) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not isfinite(numeric_value):
        return 0.0
    return float(np.clip(numeric_value, 0.0, 1.0))


def _finite_nonnegative_for_log(value: Any, *, default: float) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not isfinite(numeric_value):
        return float(default)
    return max(numeric_value, 0.0)


def _finite_number_or_default(value: Any, default: float) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not isfinite(numeric_value):
        return float(default)
    return numeric_value


def _resolve_dynamic_occluder_config_from_snapshot(
    snapshot: Any,
    config: JointSimulationConfig,
    back_offset: float | None = None,
) -> DynamicOccluderConfig:
    occluder = getattr(snapshot, "occluder", None)
    heading = _finite_or_default(
        getattr(snapshot, "occluder_heading", config.dynamic_occluder_heading),
        config.dynamic_occluder_heading,
    )
    center = _coerce_xy_pair(getattr(snapshot, "occluder_center", None))
    if center is None:
        center = _polygon_centroid_xy(occluder)
    if center is None:
        center = (
            float(config.dynamic_occluder_initial_x),
            float(config.dynamic_occluder_initial_y),
        )
    resolved_back_offset = (
        float(config.dynamic_occluder_back_offset)
        if back_offset is None
        else float(back_offset)
    )
    center = (
        float(center[0] - resolved_back_offset * np.cos(heading)),
        float(center[1] - resolved_back_offset * np.sin(heading)),
    )

    length = _optional_finite_positive(getattr(snapshot, "occluder_length", None))
    width = _optional_finite_positive(getattr(snapshot, "occluder_width", None))
    if length is None or width is None:
        inferred_length, inferred_width = _infer_oriented_polygon_dimensions(
            occluder,
            heading,
        )
        length = inferred_length if length is None else length
        width = inferred_width if width is None else width
    if length is None:
        length = float(config.dynamic_occluder_length)
    if width is None:
        width = float(config.dynamic_occluder_width)

    return DynamicOccluderConfig(
        initial_x=center[0],
        initial_y=center[1],
        heading=heading,
        length=length,
        width=width,
        initial_speed=config.dynamic_occluder_initial_speed,
        normal_acceleration=config.dynamic_occluder_normal_acceleration,
        brake_start_time=config.dynamic_occluder_brake_start_time,
        brake_duration=config.dynamic_occluder_brake_duration,
        brake_deceleration=config.dynamic_occluder_brake_deceleration,
        post_brake_speed=config.dynamic_occluder_post_brake_speed,
        allow_reverse=config.dynamic_occluder_allow_reverse,
    )


def _resolve_clearance_safe_dynamic_occluder_config(
    snapshot: Any,
    config: JointSimulationConfig,
    vru_actor: DynamicVRUActor | None,
) -> tuple[DynamicOccluderConfig, float]:
    requested_offset = float(config.dynamic_occluder_back_offset)
    candidate_config = _resolve_dynamic_occluder_config_from_snapshot(
        snapshot,
        config,
        back_offset=requested_offset,
    )
    if (
        not config.enable_occluder_vru_clearance_check
        or vru_actor is None
        or _dynamic_occluder_config_satisfies_vru_clearance(
            candidate_config,
            vru_actor,
            config,
        )
    ):
        return candidate_config, requested_offset

    if requested_offset < _SECONDARY_OCCLUDER_BACK_OFFSET:
        secondary_config = _resolve_dynamic_occluder_config_from_snapshot(
            snapshot,
            config,
            back_offset=_SECONDARY_OCCLUDER_BACK_OFFSET,
        )
        if _dynamic_occluder_config_satisfies_vru_clearance(
            secondary_config,
            vru_actor,
            config,
        ):
            return secondary_config, _SECONDARY_OCCLUDER_BACK_OFFSET

    raise ValueError(
        "Dynamic occluder and ground-truth VRU clearance remains below "
        f"{config.minimum_vru_occluder_clearance:.3f} m after deterministic "
        "truck back-offset adjustment. Increase dynamic_occluder_back_offset "
        "or then review a small deterministic VRU start offset; VRU trajectories "
        "are not randomly resampled."
    )


def _dynamic_occluder_config_satisfies_vru_clearance(
    occluder_config: DynamicOccluderConfig,
    vru_actor: DynamicVRUActor,
    config: JointSimulationConfig,
) -> bool:
    minimum_clearance = float(config.minimum_vru_occluder_clearance)
    duration = max(
        float(config.steps) * float(config.dt),
        _CLEARANCE_VALIDATION_HORIZON_SECONDS,
    )
    occluder_actor = DynamicOccluderActor(occluder_config)
    for time in np.arange(0.0, duration + 0.5 * config.dt, config.dt):
        vru_state = vru_actor.state_at(float(time))
        occluder_state = occluder_actor.state_at(float(time))
        clearance = _compute_vru_occluder_clearance(vru_state, occluder_state)
        if clearance is not None and clearance < minimum_clearance:
            return False
    return True


def _compute_vru_occluder_clearance(
    vru_state: Any | None,
    occluder_state: DynamicOccluderState | None,
) -> float | None:
    if vru_state is None or occluder_state is None:
        return None
    if not bool(getattr(vru_state, "is_active", False)):
        return None
    polygon = getattr(occluder_state, "polygon", None)
    if polygon is None or getattr(polygon, "is_empty", True):
        return None
    point = Point(float(vru_state.x), float(vru_state.y))
    return float(max(point.distance(polygon), 0.0))


def _coerce_xy_pair(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    try:
        x, y = value
        x_value = float(x)
        y_value = float(y)
    except (TypeError, ValueError):
        return None
    if not isfinite(x_value) or not isfinite(y_value):
        return None
    return x_value, y_value


def _polygon_centroid_xy(geometry: Any) -> tuple[float, float] | None:
    if geometry is None or getattr(geometry, "is_empty", True):
        return None
    centroid = geometry.centroid
    if centroid is None or getattr(centroid, "is_empty", True):
        return None
    x_value = float(centroid.x)
    y_value = float(centroid.y)
    if not isfinite(x_value) or not isfinite(y_value):
        return None
    return x_value, y_value


def _infer_oriented_polygon_dimensions(
    geometry: Any,
    heading: float,
) -> tuple[float | None, float | None]:
    if geometry is None or getattr(geometry, "is_empty", True):
        return None, None
    try:
        coordinates = np.asarray(geometry.exterior.coords, dtype=float)
    except (AttributeError, TypeError, ValueError):
        return None, None
    if coordinates.ndim != 2 or coordinates.shape[0] < 3 or coordinates.shape[1] != 2:
        return None, None
    forward = np.array([np.cos(heading), np.sin(heading)], dtype=float)
    left = np.array([-np.sin(heading), np.cos(heading)], dtype=float)
    along = coordinates @ forward
    lateral = coordinates @ left
    length = float(np.max(along) - np.min(along))
    width = float(np.max(lateral) - np.min(lateral))
    return _optional_finite_positive(length), _optional_finite_positive(width)


def _optional_finite_positive(value: Any) -> float | None:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(numeric_value) or numeric_value <= 0.0:
        return None
    return numeric_value


def _finite_or_default(value: Any, default: float) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not isfinite(numeric_value):
        return float(default)
    return numeric_value


def _max_path_result_value(path_results: dict[int, Any], field: str) -> float:
    values = []
    for result in path_results.values():
        try:
            numeric_value = float(getattr(result, field))
        except (TypeError, ValueError):
            continue
        if isfinite(numeric_value):
            values.append(numeric_value)
    return float(max(values, default=0.0))


def _without_hidden_control_risk(pathwise_output: Any) -> Any:
    zero_beliefs = {path_id: 0.0 for path_id in pathwise_output.path_beliefs}
    return replace(
        pathwise_output,
        path_beliefs=zero_beliefs,
        max_belief=0.0,
        geometric_prior_max=0.0,
        abnormal_evidence=0.0,
        external_abnormal_evidence=0.0,
        combined_evidence=0.0,
    )


def _with_worst_case_hidden_control_risk(pathwise_output: Any) -> Any:
    active_path_indices = tuple(getattr(pathwise_output, "active_path_indices", ()))
    if not active_path_indices:
        return replace(
            pathwise_output,
            path_beliefs={path_id: 0.0 for path_id in pathwise_output.path_beliefs},
            max_belief=0.0,
            abnormal_evidence=0.0,
            external_abnormal_evidence=0.0,
            combined_evidence=0.0,
        )
    worst_case_beliefs = dict(pathwise_output.path_beliefs)
    for path_id in active_path_indices:
        worst_case_beliefs[int(path_id)] = 1.0
    return replace(
        pathwise_output,
        path_beliefs=worst_case_beliefs,
        max_belief=1.0,
        abnormal_evidence=0.0,
        external_abnormal_evidence=0.0,
        combined_evidence=0.0,
    )


def _sind_actor_state_to_simulation_state(state: dict[str, Any]) -> SINDVRUSimulationState:
    track_id = str(state.get("track_id", ""))
    return SINDVRUSimulationState(
        source="sind_track",
        track_id=track_id,
        path_id=_nonnegative_int_or_zero(track_id),
        time=_finite_or_default(state.get("time"), 0.0),
        x=_finite_or_default(state.get("x"), 0.0),
        y=_finite_or_default(state.get("y"), 0.0),
        vx=_finite_or_default(state.get("vx"), 0.0),
        vy=_finite_or_default(state.get("vy"), 0.0),
        speed=max(0.0, _finite_or_default(state.get("speed"), 0.0)),
        heading=_finite_or_default(state.get("heading"), 0.0),
        agent_type=str(state.get("agent_type", "")),
        is_active=bool(state.get("active", False)),
        visible=bool(state.get("visible", False)),
        used_by_hidden_inference=bool(
            state.get("used_by_hidden_inference", False)
        ),
        used_by_explicit_risk=bool(
            state.get("used_by_explicit_risk", False)
        ),
        sind_relative_time=_finite_or_default(
            state.get("sind_relative_time"),
            _finite_or_default(state.get("time"), 0.0),
        ),
        vru_track_time=_finite_or_default(
            state.get("vru_track_time"),
            _finite_or_default(state.get("sind_relative_time"), 0.0),
        ),
    )


def _nonnegative_int_or_zero(value: Any) -> int:
    try:
        numeric_value = int(value)
    except (TypeError, ValueError):
        return 0
    if numeric_value < 0:
        return 0
    return numeric_value


def _compute_conservative_creep_speed_cap(
    *,
    ego_speed: float,
    target_speed: float,
    visible_vru_exists: bool,
    has_potential_conflict: bool,
    enabled: bool,
    speed_tracking_gain: float,
) -> dict[str, Any]:
    """Fixed-speed occlusion baseline; independent of hidden belief evidence."""
    if not enabled:
        return {
            "active": False,
            "target_speed": float(target_speed),
            "a_ref": 0.0,
            "reason": "disabled",
        }
    if visible_vru_exists:
        return {
            "active": False,
            "target_speed": float(target_speed),
            "a_ref": 0.0,
            "reason": "visible_vru",
        }
    if not has_potential_conflict:
        return {
            "active": False,
            "target_speed": float(target_speed),
            "a_ref": 0.0,
            "reason": "no_conflict",
        }
    speed = _finite_or_default(ego_speed, 0.0)
    capped_speed = max(0.0, _finite_or_default(target_speed, 2.2))
    return {
        "active": True,
        "target_speed": capped_speed,
        "a_ref": float(speed_tracking_gain) * (capped_speed - speed),
        "reason": "conservative_creep",
    }


def _apply_route_curve_speed_cap_to_decision(
    decision: dict[str, Any],
    *,
    ego_speed: float,
    speed_limit: float,
    speed_tracking_gain: float,
    a_min: float,
    a_max: float,
) -> dict[str, Any]:
    capped_speed = _finite_positive_or_default(speed_limit, float("inf"))
    if not isfinite(capped_speed):
        return decision
    current_v_ref = _finite_positive_or_default(decision.get("v_ref"), capped_speed)
    if current_v_ref <= capped_speed:
        return decision
    updated = dict(decision)
    updated["v_ref"] = float(capped_speed)
    a_ref = speed_tracking_gain * (capped_speed - _finite_or_default(ego_speed, 0.0))
    updated["a_cmd"] = float(np.clip(a_ref, a_min, a_max))
    updated["a_ref"] = float(np.clip(a_ref, a_min, a_max))
    updated["route_curve_speed_cap_active"] = True
    return updated


def _apply_route_curve_speed_cap_to_speed_cap(
    speed_cap: dict[str, Any],
    *,
    ego_speed: float,
    speed_limit: float,
    speed_tracking_gain: float,
    a_min: float,
    a_max: float,
) -> dict[str, Any]:
    capped_speed = _finite_positive_or_default(speed_limit, float("inf"))
    if not isfinite(capped_speed):
        return speed_cap
    current_target = _finite_positive_or_default(
        speed_cap.get("target_speed"),
        capped_speed,
    )
    if current_target <= capped_speed:
        return speed_cap
    updated = dict(speed_cap)
    updated["target_speed"] = float(capped_speed)
    a_ref = speed_tracking_gain * (capped_speed - _finite_or_default(ego_speed, 0.0))
    updated["a_ref"] = float(np.clip(a_ref, a_min, a_max))
    if bool(updated.get("active", False)):
        updated["reason"] = f"{updated.get('reason', 'speed_cap')}+route_curve"
    return updated


def _finite_positive_or_default(value: Any, default: float) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not isfinite(numeric_value) or numeric_value <= 0.0:
        return float(default)
    return numeric_value


def _explicit_risk_indicator(row: dict[str, Any]) -> float:
    if bool(row.get("explicit_hard_stop_required", False)):
        return 1.0
    if bool(row.get("explicit_predicted_conflict", False)):
        return 0.85
    if bool(row.get("explicit_caution_required", False)):
        return 0.6
    if bool(row.get("visible_vru_exists", False)):
        return 0.35
    return 0.0


def _first_time(log: list[dict[str, Any]], flag_name: str) -> float | None:
    for row in log:
        if bool(row.get(flag_name, False)):
            return float(row["time"])
    return None


def _first_mode_time(log: list[dict[str, Any]], modes: set[str]) -> float | None:
    for row in log:
        if row.get("final_decision_mode") in modes:
            return float(row["time"])
    return None


def _active_intervals(
    log: list[dict[str, Any]],
    flag_name: str,
    dt: float,
) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    start: float | None = None
    previous_end: float | None = None
    for row in log:
        row_start = float(row["time"])
        row_end = row_start + dt
        if bool(row.get(flag_name, False)):
            if start is None:
                start = row_start
            previous_end = row_end
        elif start is not None:
            intervals.append((start, previous_end if previous_end is not None else row_start))
            start = None
            previous_end = None
    if start is not None:
        intervals.append((start, previous_end if previous_end is not None else start + dt))
    return intervals


def _annotate_timing_markers(
    axis: Any,
    *,
    first_visible_time: float | None,
    first_clear_time: float | None,
    hard_safety_intervals: list[tuple[float, float]],
    hidden_speed_cap_intervals: list[tuple[float, float]],
) -> None:
    for index, (start, end) in enumerate(hidden_speed_cap_intervals):
        axis.axvspan(
            start,
            end,
            color="tab:blue",
            alpha=0.08,
            label="hidden_speed_cap_active" if index == 0 else None,
        )
    if first_visible_time is not None:
        axis.axvline(
            first_visible_time,
            color="tab:red",
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            label="VRU first visible",
        )
    for index, (start, end) in enumerate(hard_safety_intervals):
        axis.axvspan(
            start,
            end,
            color="tab:red",
            alpha=0.08,
            label="hard_safety_active" if index == 0 else None,
        )
    if first_clear_time is not None:
        axis.axvline(
            first_clear_time,
            color="tab:green",
            linestyle=":",
            linewidth=1.2,
            alpha=0.9,
            label="explicit_clear",
        )


def _select_hidden_risk_index(log: list[dict[str, Any]]) -> int:
    candidates = [
        (index, row)
        for index, row in enumerate(log)
        if not bool(row.get("visible_vru_exists", False))
    ]
    if not candidates:
        return 0
    return max(candidates, key=lambda item: float(item[1].get("max_belief", 0.0)))[0]


def _select_explicit_emergence_index(log: list[dict[str, Any]]) -> int:
    previous_visible = False
    for index, row in enumerate(log):
        visible = bool(row.get("visible_vru_exists", False))
        if visible and not previous_visible:
            return index
        previous_visible = visible
    return len(log) - 1


def _select_min_margin_index(log: list[dict[str, Any]]) -> int:
    finite_candidates: list[tuple[int, float]] = []
    for index, row in enumerate(log):
        try:
            margin = float(row.get("predicted_braking_margin", row.get("min_h_brake")))
        except (TypeError, ValueError):
            continue
        if isfinite(margin):
            finite_candidates.append((index, margin))
    if not finite_candidates:
        return len(log) - 1
    return min(finite_candidates, key=lambda item: item[1])[0]


def _select_recovery_index(log: list[dict[str, Any]]) -> int:
    emergence_index = _select_explicit_emergence_index(log)
    seen_intervention = False
    for index, row in enumerate(log):
        mode = str(row.get("final_decision_mode", ""))
        if (
            index >= emergence_index
            or bool(row.get("hard_safety_active", False))
            or mode.startswith("explicit_")
        ):
            seen_intervention = True
        if seen_intervention and mode in {"explicit_clear", "nominal"}:
            return index
    for index, row in enumerate(log):
        if row.get("final_decision_mode") in {"explicit_clear", "nominal"}:
            return index
    return len(log) - 1


def _compute_summary_metrics(
    log: list[dict[str, Any]],
    *,
    dt_default: float,
    path_total_length: float,
    collision_threshold: float,
) -> dict[str, Any]:
    dt = _infer_log_dt(log, dt_default)
    ego_vru_distances = [
        distance
        for distance in (_ego_vru_ground_truth_distance(row) for row in log)
        if distance is not None
    ]
    visible_times = [
        float(row["time"])
        for row in log
        if bool(row.get("vru_visible", row.get("explicit_vru_visible", False)))
    ]
    clear_times = [
        float(row["time"])
        for row in log
        if float(row.get("p_e", 0.0)) >= path_total_length
    ]
    speeds = [
        float(row["v"])
        for row in log
        if 0.0 <= float(row.get("p_e", 0.0)) <= path_total_length
    ]
    a_safe_values = np.asarray([float(row.get("a_safe", 0.0)) for row in log], dtype=float)
    solve_times = np.asarray(
        [float(row.get("planner_solve_time_ms", 0.0)) for row in log],
        dtype=float,
    )
    divergences = np.asarray(
        [float(row.get("trajectory_divergence", 0.0)) for row in log],
        dtype=float,
    )
    dual_track_rows = [row for row in log if bool(row.get("dual_track_active", False))]
    conservative_count = sum(
        bool(row.get("fb_is_more_conservative", False)) for row in dual_track_rows
    )
    min_ego_vru_distance = min(ego_vru_distances, default=float("inf"))
    sind_rows = [row for row in log if row.get("vru_source") == "sind_track"]
    active_sind_rows = [
        row for row in sind_rows if bool(row.get("vru_active", False))
    ]
    sind_speeds = [
        value
        for value in (
            _optional_row_float(row, "vru_ground_truth_speed")
            for row in active_sind_rows
        )
        if value is not None
    ]
    sind_times = [
        float(row["time"])
        for row in active_sind_rows
        if _optional_row_float(row, "time") is not None
    ]
    vru_source = _first_nonempty_log_value(log, "vru_source", "none")
    sind_track_id = _first_nonempty_log_value(sind_rows, "sind_track_id", None)
    sind_time_offset = _first_nonempty_log_value(log, "sind_time_offset", 0.0)
    first_visible_time = min(visible_times, default=float("inf"))
    visible_row = next(
        (
            row
            for row in log
            if bool(row.get("vru_visible", row.get("explicit_vru_visible", False)))
        ),
        None,
    )
    collision_row = next(
        (
            row
            for row in log
            if _log_row_has_collision(
                row,
                collision_threshold=collision_threshold,
            )
        ),
        None,
    )
    collision = bool(collision_row is not None)

    return {
        "vru_source": vru_source,
        "sind_track_id": sind_track_id,
        "sind_time_offset": float(sind_time_offset),
        "sind_vru_mean_speed": float(np.mean(sind_speeds)) if sind_speeds else 0.0,
        "sind_vru_max_speed": max(sind_speeds, default=0.0),
        "sind_vru_duration": (
            max(sind_times) - min(sind_times) if len(sind_times) >= 2 else 0.0
        ),
        "minimum_ego_vru_distance": min_ego_vru_distance,
        "min_ego_vru_distance": min_ego_vru_distance,
        "collision": collision,
        "t_collision": _row_float_or_nan(collision_row, "time") if collision else float("nan"),
        "v_e_at_collision": (
            _row_float_or_nan(collision_row, "v") if collision else float("nan")
        ),
        "time_to_visible_vru": first_visible_time,
        "vru_first_visible_time": first_visible_time,
        "v_at_vru_visible": _row_float_or_nan(visible_row, "v_at_vru_visible"),
        "time_in_creep": _time_in_mode(log, dt, {"creep"}),
        "time_in_explicit_caution": _time_in_mode(log, dt, {"explicit_caution"}),
        "time_in_explicit_clear": _time_in_mode(log, dt, {"explicit_clear"}),
        "time_in_hard_stop": float(
            dt
            * sum(
                bool(row.get("hard_safety_active", False))
                or row.get("final_decision_mode") == "explicit_hard_stop"
                for row in log
            )
        ),
        "average_speed_through_intersection": float(np.mean(speeds)) if speeds else 0.0,
        "time_to_clear_intersection": min(clear_times, default=float("inf")),
        "max_deceleration": float(max((max(0.0, -value) for value in a_safe_values), default=0.0)),
        "max_jerk": _max_abs_jerk(a_safe_values, dt),
        "mean_planner_solve_time": float(np.mean(solve_times)) if solve_times.size else 0.0,
        "p95_planner_solve_time": float(np.percentile(solve_times, 95)) if solve_times.size else 0.0,
        "trajectory_divergence_mean": float(np.mean(divergences)) if divergences.size else 0.0,
        "trajectory_divergence_max": float(np.max(divergences)) if divergences.size else 0.0,
        "fallback_conservative_ratio": (
            float(conservative_count / len(dual_track_rows)) if dual_track_rows else 0.0
        ),
        "hidden_speed_cap_active_ratio": (
            sum(bool(row.get("hidden_speed_cap_active", False)) for row in log) / len(log)
            if log
            else 0.0
        ),
        "hocbf_activation_ratio": (
            sum(bool(row.get("hard_safety_active", False)) for row in log) / len(log)
            if log
            else 0.0
        ),
    }


def _ego_vru_ground_truth_distance(row: dict[str, Any]) -> float | None:
    if "vru_active" in row and not bool(row.get("vru_active", False)):
        return None
    ego_x = _optional_row_float(row, "x")
    ego_y = _optional_row_float(row, "y")
    if ego_x is None or ego_y is None:
        return None
    if row.get("vru_source") == "sind_track":
        vru_x = _optional_row_float(row, "vru_ground_truth_x")
        vru_y = _optional_row_float(row, "vru_ground_truth_y")
    else:
        vru_x = _optional_row_float(row, "vru_x")
        vru_y = _optional_row_float(row, "vru_y")
    if vru_x is None or vru_y is None:
        return None
    return float(np.hypot(ego_x - vru_x, ego_y - vru_y))


def _log_row_has_collision(
    row: dict[str, Any],
    *,
    collision_threshold: float,
) -> bool:
    distance = _ego_vru_ground_truth_distance(row)
    return evaluate_ego_vru_collision(
        distance,
        collision_threshold_m=collision_threshold,
        actor_active=not (
            "vru_active" in row and not bool(row.get("vru_active", False))
        ),
    )


def _optional_row_float(row: dict[str, Any] | None, field: str) -> float | None:
    if row is None:
        return None
    try:
        numeric_value = float(row.get(field))
    except (TypeError, ValueError):
        return None
    return numeric_value if isfinite(numeric_value) else None


def _row_float_or_nan(row: dict[str, Any] | None, field: str) -> float:
    value = _optional_row_float(row, field)
    return value if value is not None else float("nan")


def _first_nonempty_log_value(
    log: list[dict[str, Any]],
    field: str,
    default: Any,
) -> Any:
    for row in log:
        value = row.get(field)
        if value not in (None, ""):
            return value
    return default


def _infer_log_dt(log: list[dict[str, Any]], dt_default: float) -> float:
    if len(log) >= 2:
        deltas = np.diff([float(row["time"]) for row in log])
        finite_positive = deltas[np.isfinite(deltas) & (deltas > 0.0)]
        if finite_positive.size:
            return float(np.median(finite_positive))
    return float(dt_default)


def _time_in_mode(log: list[dict[str, Any]], dt: float, modes: set[str]) -> float:
    return float(dt * sum(row.get("final_decision_mode") in modes for row in log))


def _max_abs_jerk(a_safe_values: np.ndarray, dt: float) -> float:
    if a_safe_values.size < 2 or dt <= 0.0:
        return 0.0
    return float(np.max(np.abs(np.diff(a_safe_values) / dt)))


def _compute_route_following_diagnostics(
    *,
    ego_state: Any,
    control_sequence: Any,
    ego_path: Any,
    planner_config: Any,
    v_ref: Any,
    planner_horizon_seconds: float,
) -> dict[str, float]:
    try:
        s_current, lateral_error = project_xy_to_path_s_l(
            float(ego_state.x),
            float(ego_state.y),
            ego_path,
        )
    except (TypeError, ValueError):
        s_current = float(getattr(ego_state, "p_e", 0.0))
        lateral_error = 0.0
    if not isfinite(s_current):
        s_current = 0.0
    if not isfinite(lateral_error):
        lateral_error = 0.0

    try:
        _, _, route_heading = interpolate_path_at_s(ego_path, s_current)
    except (TypeError, ValueError):
        route_heading = float(getattr(ego_state, "phi", 0.0))
    heading_error = _wrap_to_pi(float(getattr(ego_state, "phi", 0.0)) - route_heading)

    progress_speed = max(
        _finite_or_default(v_ref, 0.0),
        _finite_number_or_default(getattr(planner_config, "v_min_progress", 1.0), 1.0),
    )
    route_s_target = min(
        float(getattr(ego_path, "total_length", s_current)),
        s_current + progress_speed * float(planner_horizon_seconds),
    )

    exp_x = _array_to_float_list(getattr(control_sequence, "pred_x_exp", ()))
    exp_y = _array_to_float_list(getattr(control_sequence, "pred_y_exp", ()))
    route_s_terminal = s_current
    if exp_x and exp_y:
        try:
            route_s_terminal, _ = project_xy_to_path_s_l(
                float(exp_x[-1]),
                float(exp_y[-1]),
                ego_path,
            )
        except (TypeError, ValueError):
            route_s_terminal = s_current
    if not isfinite(route_s_terminal):
        route_s_terminal = s_current
    route_progress_error = max(0.0, route_s_target - route_s_terminal)

    route_cost = (
        _finite_number_or_default(getattr(planner_config, "w_route_lat", 0.0), 0.0)
        * lateral_error**2
        + _finite_number_or_default(
            getattr(planner_config, "w_route_heading", 0.0),
            0.0,
        )
        * heading_error**2
        + _finite_number_or_default(
            getattr(planner_config, "w_route_progress", 0.0),
            0.0,
        )
        * route_progress_error**2
    )
    return {
        "path_progress_s": float(s_current),
        "route_s_target": float(route_s_target),
        "route_s_terminal": float(route_s_terminal),
        "route_lateral_error": float(lateral_error),
        "route_heading_error": float(heading_error),
        "route_progress_error": float(route_progress_error),
        "route_cost": float(route_cost),
        "route_curve_speed_limit": _finite_number_or_default(
            getattr(control_sequence, "route_curve_speed_limit", float("inf")),
            float("inf"),
        ),
        "route_kappa_max": _finite_number_or_default(
            getattr(control_sequence, "route_kappa_max", 0.0),
            0.0,
        ),
        "route_omega_speed_limit": _finite_number_or_default(
            getattr(control_sequence, "route_omega_speed_limit", float("inf")),
            float("inf"),
        ),
        "route_lateral_accel_speed_limit": _finite_number_or_default(
            getattr(control_sequence, "route_lateral_accel_speed_limit", float("inf")),
            float("inf"),
        ),
        "route_configured_speed_limit": _finite_number_or_default(
            getattr(control_sequence, "route_configured_speed_limit", float("inf")),
            float("inf"),
        ),
        "route_steering_kappa_limit": _finite_number_or_default(
            getattr(control_sequence, "route_steering_kappa_limit", float("inf")),
            float("inf"),
        ),
        "route_steering_feasible": bool(
            getattr(control_sequence, "route_steering_feasible", True)
        ),
    }


def _wrap_to_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _array_to_float_list(values: Any) -> list[float]:
    if values is None:
        return []
    return [float(value) for value in np.asarray(values, dtype=float).reshape(-1)]


def _array_first_float(values: Any) -> float:
    if values is None:
        return float("nan")
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0:
        return float("nan")
    return float(array[0])


def _track_gap_at_index(
    exp_x: list[float],
    exp_y: list[float],
    fb_x: list[float],
    fb_y: list[float],
    index: int,
) -> float:
    count = min(len(exp_x), len(exp_y), len(fb_x), len(fb_y))
    if count <= 0:
        return 0.0
    resolved_index = count - 1 if index < 0 else index
    if resolved_index < 0 or resolved_index >= count:
        return 0.0
    return float(
        np.hypot(
            exp_x[resolved_index] - fb_x[resolved_index],
            exp_y[resolved_index] - fb_y[resolved_index],
        )
    )


def _finite_attr(source: Any, name: str, default: float) -> float:
    value = getattr(source, name, default)
    numeric_value = float(value)
    return numeric_value if isfinite(numeric_value) else float(default)


def _optional_state_float(source: Any | None, name: str) -> float | None:
    if source is None or not hasattr(source, name):
        return None
    try:
        numeric_value = float(getattr(source, name))
    except (TypeError, ValueError):
        return None
    return numeric_value if isfinite(numeric_value) else None


def _optional_state_int(source: Any | None, name: str) -> int | None:
    if source is None or not hasattr(source, name):
        return None
    value = getattr(source, name)
    if isinstance(value, bool):
        return None
    try:
        numeric_value = int(value)
    except (TypeError, ValueError):
        return None
    return numeric_value if numeric_value >= 0 else None


def _geometry_area(geometry: Any) -> float:
    if geometry is None or getattr(geometry, "is_empty", True):
        return 0.0
    return float(geometry.area)


def _resolve_vru_visibility_diagnostics(
    vru_state: Any | None,
    snapshot: Any,
    explicit_observation_enabled: bool,
) -> tuple[bool, bool, bool]:
    if vru_state is None:
        return False, False, False
    point = Point(float(vru_state.x), float(vru_state.y))
    visible_region = getattr(snapshot, "visible_region", None)
    occluder = getattr(snapshot, "occluder", None)
    in_visible_region = _geometry_covers_point(visible_region, point)
    in_occluder = _geometry_covers_point(occluder, point)
    is_explicit_candidate = bool(
        explicit_observation_enabled
        and vru_state.is_active
        and in_visible_region
        and not in_occluder
    )
    return in_visible_region, in_occluder, is_explicit_candidate


def _geometry_covers_point(geometry: Any, point: Point) -> bool:
    if geometry is None or getattr(geometry, "is_empty", True):
        return False
    return bool(geometry.covers(point))


def _participant_mapping(
    participants: list[dict[str, Any]] | None,
) -> dict[Any, dict[str, Any]] | None:
    if not participants:
        return None
    mapping: dict[Any, dict[str, Any]] = {}
    for index, participant in enumerate(participants):
        participant_id = participant.get("id")
        if participant_id is None:
            participant_id = participant.get("track_id")
        if participant_id is None:
            participant_id = participant.get("participant_id", index)
        mapping[participant_id] = participant
    return mapping


def _make_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_json_safe(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        if value > 0.0:
            return "inf"
        if value < 0.0:
            return "-inf"
        return "nan"
    return value


def _json_safe_float(value: Any) -> float | str:
    numeric_value = float(value)
    if isfinite(numeric_value):
        return numeric_value
    if numeric_value > 0.0:
        return "inf"
    if numeric_value < 0.0:
        return "-inf"
    return "nan"


def _finite_or_nan(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return np.where(np.isfinite(array), array, np.nan)


def _plot_geometry_boundary(axis: Any, geometry: Any, **plot_kwargs: Any) -> None:
    if geometry is None or geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        _plot_geometry_boundary(axis, geometry.exterior, **plot_kwargs)
        for interior in geometry.interiors:
            _plot_geometry_boundary(axis, interior, **plot_kwargs)
        return
    if geometry.geom_type in {"LineString", "LinearRing"}:
        coordinates = np.asarray(geometry.coords, dtype=float)
        axis.plot(coordinates[:, 0], coordinates[:, 1], **plot_kwargs)
        return
    if hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            _plot_geometry_boundary(axis, part, **plot_kwargs)
        return


def _plot_geometry_fill(
    axis: Any,
    geometry: Any,
    *,
    facecolor: str,
    edgecolor: str | None = None,
    alpha: float = 0.3,
    label: str | None = None,
    zorder: float = 1.0,
    linewidth: float = 1.0,
) -> bool:
    if geometry is None or geometry.is_empty:
        return False
    if geometry.geom_type == "Polygon":
        axis.add_patch(
            PolygonPatch(
                np.asarray(geometry.exterior.coords),
                facecolor=facecolor,
                edgecolor=edgecolor or facecolor,
                linewidth=linewidth,
                alpha=alpha,
                label=label,
                zorder=zorder,
            )
        )
        return True
    if hasattr(geometry, "geoms"):
        patch_added = False
        for part in geometry.geoms:
            part_added = _plot_geometry_fill(
                axis,
                part,
                facecolor=facecolor,
                edgecolor=edgecolor,
                alpha=alpha,
                label=None if patch_added else label,
                zorder=zorder,
                linewidth=linewidth,
            )
            patch_added = patch_added or part_added
        return patch_added
    return False


def _coerce_plot_bounds(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    raw_bounds = getattr(value, "bounds", value)
    try:
        bounds = tuple(float(item) for item in raw_bounds)
    except (TypeError, ValueError):
        return None
    if len(bounds) != 4 or not all(isfinite(item) for item in bounds):
        return None
    minx, miny, maxx, maxy = bounds
    if maxx <= minx or maxy <= miny:
        return None
    return minx, miny, maxx, maxy


def _plot_dual_track_prediction(axis: Any, row: dict[str, Any]) -> None:
    exp_x = np.asarray(row.get("exp_traj_x", ()), dtype=float)
    exp_y = np.asarray(row.get("exp_traj_y", ()), dtype=float)
    if exp_x.size >= 2 and exp_x.size == exp_y.size:
        axis.plot(
            exp_x,
            exp_y,
            color="tab:green",
            linestyle="-",
            linewidth=1.8,
            alpha=0.95,
            label="receding-horizon exploration prediction",
            zorder=9.1,
        )

    fb_x = np.asarray(row.get("fb_traj_x", ()), dtype=float)
    fb_y = np.asarray(row.get("fb_traj_y", ()), dtype=float)
    if fb_x.size >= 2 and fb_x.size == fb_y.size:
        axis.plot(
            fb_x,
            fb_y,
            color="orange",
            linestyle="--",
            linewidth=1.8,
            alpha=0.95,
            label="receding-horizon fallback prediction",
            zorder=9.0,
        )


def _encode_dual_track_modes(log: list[dict[str, Any]]) -> tuple[list[int], list[str]]:
    labels: list[str] = []
    encoded: list[int] = []
    for row in log:
        label = f"{row.get('decision_mode', '')}/{row.get('explicit_risk_level', '')}"
        if label not in labels:
            labels.append(label)
        encoded.append(labels.index(label))
    return encoded, labels


def _deduplicate_legend(axis: Any) -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique_entries = {
        label: handle
        for handle, label in zip(handles, labels)
        if label and not label.startswith("_")
    }
    if unique_entries:
        axis.legend(
            unique_entries.values(),
            unique_entries.keys(),
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            fontsize="small",
        )


def _validate_positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _format_frame_metrics(row: dict[str, Any]) -> str:
    return "\n".join(
        (
            f"time: {_format_metric(row['time'])}",
            f"mode: {row['final_decision_mode']}",
            f"ego_speed: {_format_metric(row['v'])}",
            f"hidden_belief: {_format_metric(row['max_belief'])}",
            f"route_lat_err: {_format_metric(row.get('route_lateral_error', 0.0))}",
            f"route_head_err: {_format_metric(row.get('route_heading_error', 0.0))}",
        )
    )


def _format_metric(value: Any) -> str:
    numeric_value = float(value)
    if isfinite(numeric_value):
        return f"{numeric_value:.3f}"
    return str(_json_safe_float(numeric_value))


def _format_optional_metric(value: Any) -> str:
    if value is None:
        return "None"
    return _format_metric(value)
