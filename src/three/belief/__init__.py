"""Belief inference components for lightweight 2D VRU risk simulation."""

from .abnormal_evidence import AbnormalAvoidanceEvidenceModel, AbnormalEvidenceConfig
from .belief_updater import TemporalBeliefConfig, TemporalBeliefUpdater
from .geometric_prior import GeometricPriorConfig, GeometricPriorEstimator

_INFERENCE_EXPORTS = {
    "InferenceEngine",
    "InferenceEngineConfig",
    "InferenceGridData",
    "InferenceResult",
    "ParticipantEvidenceContext",
}


def __getattr__(name: str) -> object:
    """Lazily expose the unified engine without eagerly importing risk fields."""
    if name not in _INFERENCE_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from . import inference_engine

    return getattr(inference_engine, name)

__all__ = [
    "AbnormalAvoidanceEvidenceModel",
    "AbnormalEvidenceConfig",
    "GeometricPriorConfig",
    "GeometricPriorEstimator",
    "InferenceEngine",
    "InferenceEngineConfig",
    "InferenceGridData",
    "InferenceResult",
    "ParticipantEvidenceContext",
    "TemporalBeliefConfig",
    "TemporalBeliefUpdater",
]
