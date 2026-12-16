"""Dual-track trajectory planning data structures for Chapter 4."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, isclose, isfinite, sin
from typing import Sequence

from .risk_adaptive_margin import SafetyMarginConfig
from .trajectory import Trajectory, TrajectoryPoint


@dataclass(frozen=True)
class TrajectoryValidationResult:
    """Experiment-recordable checks for Chapter 4 trajectory feasibility."""

    terminal_recoverable: bool
    backup_switchable: bool
    first_step_control_compatible: bool
    terminal_recoverability_margin: float
    minimum_switchability_margin: float
    first_step_control_delta: float

    @property
    def is_feasible(self) -> bool:
        """Return whether all trajectory-layer checks are satisfied."""
        return (
            self.terminal_recoverable
            and self.backup_switchable
            and self.first_step_control_compatible
        )


@dataclass(frozen=True)
class DualTrajectoryPlan:
    """Nominal/backup trajectory bundle for belief-driven emergency planning."""

    nominal_trajectory: Trajectory
    backup_trajectory: Trajectory
    chi_bak: float
    temporal_belief: float
    d_safe: float
    lambda_bak: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.nominal_trajectory, Trajectory):
            raise TypeError("nominal_trajectory must be a Trajectory.")
        if not isinstance(self.backup_trajectory, Trajectory):
            raise TypeError("backup_trajectory must be a Trajectory.")
        if self.chi_bak not in (0, 1, 0.0, 1.0, False, True):
            raise ValueError("chi_bak must be a hard activation value, 0 or 1.")
        if not 0.0 <= self.temporal_belief <= 1.0:
            raise ValueError("temporal_belief must be in [0, 1].")
        if not isfinite(self.d_safe) or self.d_safe < 0.0:
            raise ValueError("d_safe must be a finite non-negative distance.")
        if not 0.0 <= self.lambda_bak <= 1.0:
            raise ValueError("lambda_bak must be in [0, 1].")

    def active_trajectory(self) -> Trajectory:
        """Select backup trajectory when hard activation ``chi_bak`` is 1."""
        if int(self.chi_bak) == 1:
            return self.backup_trajectory
        return self.nominal_trajectory

    def blended_trajectory(self, name: str = "lambda_bak_blend") -> Trajectory:
        """Blend nominal and backup trajectories by soft weight ``lambda_bak``."""
        self._validate_aligned_trajectories()
        alpha = self.lambda_bak
        points = tuple(
            self._blend_points(nominal, backup, alpha)
            for nominal, backup in zip(
                self.nominal_trajectory.points,
                self.backup_trajectory.points,
            )
        )
        return Trajectory(points=points, name=name)

    def terminal_recoverability_margin(
        self,
        terminal_conflict_distance: float,
        safety_config: SafetyMarginConfig,
    ) -> float:
        """Check backup terminal recoverability margin."""
        terminal_point = self.backup_trajectory.points[-1]
        return safety_config.braking_recoverability_margin(
            terminal_conflict_distance,
            terminal_point.v,
            self.d_safe,
        )

    def short_window_switchability_margin(
        self,
        conflict_distances: Sequence[float],
        safety_config: SafetyMarginConfig,
    ) -> float:
        """Check backup switchability over the short exploration window."""
        if not conflict_distances:
            raise ValueError("conflict_distances must not be empty.")

        window = min(
            safety_config.switch_window_steps,
            len(self.nominal_trajectory),
            len(conflict_distances),
        )
        margins = [
            safety_config.braking_recoverability_margin(
                conflict_distances[index],
                self.nominal_trajectory.points[index].v,
                self.d_safe,
            )
            for index in range(window)
        ]
        return min(margins)

    def first_step_control_delta(self) -> float:
        """Return first-step acceleration mismatch between nominal and backup tracks."""
        return abs(self.nominal_trajectory.points[0].a - self.backup_trajectory.points[0].a)

    def first_step_control_compatible(self, safety_config: SafetyMarginConfig) -> bool:
        """Check first-step control compatibility between the two tracks."""
        return self.first_step_control_delta() <= safety_config.first_step_accel_tolerance

    def validate_chapter4_constraints(
        self,
        *,
        terminal_conflict_distance: float,
        switch_conflict_distances: Sequence[float],
        safety_config: SafetyMarginConfig,
    ) -> TrajectoryValidationResult:
        """Evaluate terminal recoverability, switchability, and first-step compatibility."""
        terminal_margin = self.terminal_recoverability_margin(
            terminal_conflict_distance,
            safety_config,
        )
        switch_margin = self.short_window_switchability_margin(
            switch_conflict_distances,
            safety_config,
        )
        control_delta = self.first_step_control_delta()
        return TrajectoryValidationResult(
            terminal_recoverable=terminal_margin >= 0.0,
            backup_switchable=switch_margin >= 0.0,
            first_step_control_compatible=control_delta
            <= safety_config.first_step_accel_tolerance,
            terminal_recoverability_margin=terminal_margin,
            minimum_switchability_margin=switch_margin,
            first_step_control_delta=control_delta,
        )

    def _validate_aligned_trajectories(self) -> None:
        if len(self.nominal_trajectory) != len(self.backup_trajectory):
            raise ValueError("nominal_trajectory and backup_trajectory lengths must match.")
        for nominal, backup in zip(
            self.nominal_trajectory.points,
            self.backup_trajectory.points,
        ):
            if not isclose(nominal.t, backup.t, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("nominal_trajectory and backup_trajectory times must match.")
            if (nominal.s is None) != (backup.s is None):
                raise ValueError(
                    "nominal_trajectory and backup_trajectory must use matching path coordinates."
                )

    @staticmethod
    def _blend_points(nominal: TrajectoryPoint, backup: TrajectoryPoint, alpha: float) -> TrajectoryPoint:
        blended_s = None
        if nominal.s is not None and backup.s is not None:
            blended_s = (1.0 - alpha) * nominal.s + alpha * backup.s

        return TrajectoryPoint(
            t=nominal.t,
            x=(1.0 - alpha) * nominal.x + alpha * backup.x,
            y=(1.0 - alpha) * nominal.y + alpha * backup.y,
            v=(1.0 - alpha) * nominal.v + alpha * backup.v,
            heading=DualTrajectoryPlan._interpolate_heading(
                nominal.heading,
                backup.heading,
                alpha,
            ),
            a=(1.0 - alpha) * nominal.a + alpha * backup.a,
            s=blended_s,
            p_e=(1.0 - alpha) * nominal.p_e + alpha * backup.p_e,
            allow_reverse=nominal.allow_reverse or backup.allow_reverse,
        )

    @staticmethod
    def _interpolate_heading(start: float, end: float, alpha: float) -> float:
        """Interpolate headings on the circle and normalize to ``[-pi, pi]``."""
        delta = atan2(sin(end - start), cos(end - start))
        interpolated = start + alpha * delta
        return atan2(sin(interpolated), cos(interpolated))
