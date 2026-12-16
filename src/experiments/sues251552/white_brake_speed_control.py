"""Optional execution speed target from a lawfully observed occluder braking cue."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BrakeCuePolicy:
    occluder_id: str
    vru_id: str
    minimum_evidence: float
    minimum_deceleration_mps2: float
    confirmation_frames: int
    hold_s: float
    target_speed_mps: float
    maximum_requested_deceleration_mps2: float
    speed_gain_per_s: float

    def __post_init__(self):
        values = (self.minimum_evidence, self.minimum_deceleration_mps2, self.hold_s,
                  self.target_speed_mps, self.maximum_requested_deceleration_mps2, self.speed_gain_per_s)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("Brake cue parameters must be finite and positive")
        if self.minimum_evidence > 1 or type(self.confirmation_frames) is not int or self.confirmation_frames < 2:
            raise ValueError("Invalid evidence threshold or confirmation frame count")
        if not self.occluder_id or not self.vru_id or self.occluder_id == self.vru_id:
            raise ValueError("Occluder and VRU IDs must be distinct")


class WhiteBrakeSpeedControl:
    def __init__(self, original_filter, engine, policy, *, sensing_period_s, nominal_reference_mps):
        self.original = original_filter
        self.request = original_filter.request
        self.events = original_filter.events
        self.engine = engine
        self.policy = BrakeCuePolicy(**policy)
        self.sensing_period_s = sensing_period_s
        if self.policy.target_speed_mps >= nominal_reference_mps:
            raise ValueError("The brake cue target must be below the nominal reference")
        self.consumed = 0
        self.last_confirmed_s = None
        self.previous_qualified_s = None
        self.confirmation_count = 0
        self.first_vru_seen_s = None
        self.last_observation = None

    def _consume_observation(self, record):
        policy = self.policy
        now = record["source_time_s"]
        if self.first_vru_seen_s is None and any(
            actor["original_id"] == policy.vru_id for actor in record["current_measurements"]
        ):
            self.first_vru_seen_s = now
        occluder_visible = any(actor["original_id"] == policy.occluder_id for actor in record["dynamic_shadow_sources"])
        kinematic = next((actor for actor in record["kinematics"]
                          if actor["original_id"] == policy.occluder_id and actor["acceleration_valid"]), None)
        evidence, path_id = max(
            ((item["evidence"], path["path_id"]) for path in record["path_results"] if path["blind_valid"]
             for item in path["individual_evidence"] if item["original_id"] == policy.occluder_id),
            default=(0.0, None),
        )
        braking = kinematic is not None and kinematic["a_long"] <= -policy.minimum_deceleration_mps2
        qualifies = occluder_visible and self.first_vru_seen_s is None and braking and evidence >= policy.minimum_evidence
        if qualifies:
            contiguous = self.previous_qualified_s is not None and abs(now - self.previous_qualified_s - self.sensing_period_s) < 1e-7
            self.confirmation_count = self.confirmation_count + 1 if contiguous else 1
            self.previous_qualified_s = now
            if self.confirmation_count >= policy.confirmation_frames:
                self.last_confirmed_s = now
        else:
            self.confirmation_count = 0
            self.previous_qualified_s = None
        self.last_observation = {"observation_time_s": now, "white_evidence": evidence, "path_id": path_id,
                                 "observed_deceleration_mps2": None if kinematic is None else -kinematic["a_long"],
                                 "qualifies": qualifies, "confirmation_frames": self.confirmation_count}

    def filter_raw_proposal(self, packet, proposal, trace, dt, *, check_id, forecast_anchor_s=None):
        # Consume only actual observations. All projections in this execution
        # check use the same information cutoff and cannot extend the hold.
        cutoff = packet.source_time_s if forecast_anchor_s is None else forecast_anchor_s
        while self.consumed < len(self.engine.records):
            observation = self.engine.records[self.consumed]
            if observation["source_time_s"] > cutoff + 1e-8:
                break
            self._consume_observation(observation)
            self.consumed += 1
        active = (self.first_vru_seen_s is None and self.last_confirmed_s is not None
                  and packet.source_time_s < self.last_confirmed_s + self.policy.hold_s - 1e-8)
        nominal_acceleration = proposal["acceleration"]
        if active:
            feedback = self.policy.speed_gain_per_s * (self.policy.target_speed_mps - packet.ego.v)
            requested = max(-self.policy.maximum_requested_deceleration_mps2, feedback)
            proposal = dict(proposal, acceleration=min(nominal_acceleration, requested),
                            target_speed=min(proposal["target_speed"], self.policy.target_speed_mps))
        trace["white_brake_speed_control"] = {
            "active": active, "information_cutoff_s": cutoff, "last_confirmation_s": self.last_confirmed_s,
            "observation": self.last_observation, "first_vru_seen_s": self.first_vru_seen_s,
            "target_speed_mps": self.policy.target_speed_mps if active else None,
            "nominal_acceleration_mps2": nominal_acceleration,
            "requested_acceleration_mps2": proposal["acceleration"],
        }
        # HOCBF then the shared jerk/physics/body checks retain their normal
        # ordering. The applied control is the verified control from that stack.
        return self.original.filter_raw_proposal(packet, proposal, trace, dt, check_id=check_id,
                                                  forecast_anchor_s=forecast_anchor_s)
