"""Strict YAML configuration loading for Chapter 3 inference experiments."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from math import isfinite
from numbers import Real
from pathlib import Path
import sys
from typing import Any, Mapping, TypeVar

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only without PyYAML installed.
    yaml = None


REPO_ROOT = Path(__file__).resolve().parents[1]
CHAPTER3_ROOT = REPO_ROOT / "three"
DEFAULT_CHAPTER3_CONFIG = CHAPTER3_ROOT / "configs" / "chapter3_default.yaml"
DEFAULT_CHAPTER4_CONFIG = CHAPTER3_ROOT / "configs" / "chapter4_default.yaml"

chapter3_root_text = str(CHAPTER3_ROOT)
if chapter3_root_text not in sys.path:
    sys.path.append(chapter3_root_text)

try:
    from belief.abnormal_evidence import AbnormalEvidenceConfig
    from belief.belief_updater import TemporalBeliefConfig
    from belief.geometric_prior import GeometricPriorConfig
    from belief.inference_engine import InferenceEngineConfig
    from planning.risk_adaptive_margin import SafetyMarginConfig
    from risk_field.implicit_vru_risk_field import ImplicitVRURiskFieldConfig
    from risk_field.occlusion_risk_field import OcclusionRiskFieldConfig
except ImportError:  # pragma: no cover - compatibility with a flat module layout.
    from abnormal_evidence import AbnormalEvidenceConfig
    from belief_updater import TemporalBeliefConfig
    from geometric_prior import GeometricPriorConfig
    from inference_engine import InferenceEngineConfig
    from risk_adaptive_margin import SafetyMarginConfig
    from implicit_vru_risk_field import ImplicitVRURiskFieldConfig
    from occlusion_risk_field import OcclusionRiskFieldConfig


T = TypeVar("T")

_CHAPTER3_FIELDS = {
    "geometric_prior",
    "occlusion_risk_field",
    "abnormal_evidence",
    "temporal_belief",
    "implicit_risk_field",
    "high_risk_threshold",
}


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML file and require a top-level mapping."""
    if yaml is None:
        raise RuntimeError(
            "PyYAML is required to load YAML config files. "
            "Install it with `pip install PyYAML`."
        )

    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise ValueError("Top-level YAML configuration must be a mapping.")
    return dict(values)


def build_dataclass_from_mapping(cls: type[T], values: Mapping[str, Any] | None) -> T:
    """Instantiate a dataclass while rejecting unknown input fields."""
    if not isinstance(cls, type) or not is_dataclass(cls):
        raise TypeError(f"{cls!r} must be a dataclass type.")
    if values is None:
        data: dict[str, Any] = {}
    elif isinstance(values, Mapping):
        data = dict(values)
    else:
        raise ValueError(f"{cls.__name__} configuration must be a mapping.")

    valid_fields = {field.name for field in fields(cls)}
    unknown_fields = set(data) - valid_fields
    if unknown_fields:
        names = ", ".join(sorted(unknown_fields))
        raise ValueError(f"Unknown {cls.__name__} field(s): {names}")
    return cls(**data)


def build_chapter3_config(
    config: Mapping[str, Any] | None = None,
) -> InferenceEngineConfig:
    """Build the Chapter 3 inference config from a partial mapping."""
    values = {} if config is None else dict(config)
    unknown_fields = set(values) - _CHAPTER3_FIELDS
    if unknown_fields:
        names = ", ".join(sorted(unknown_fields))
        raise ValueError(f"Unknown Chapter 3 config field(s): {names}")

    high_risk_threshold = _validate_high_risk_threshold(
        values.get("high_risk_threshold", 0.75)
    )
    return InferenceEngineConfig(
        geometric_prior=build_dataclass_from_mapping(
            GeometricPriorConfig,
            values.get("geometric_prior"),
        ),
        occlusion_risk_field=build_dataclass_from_mapping(
            OcclusionRiskFieldConfig,
            values.get("occlusion_risk_field"),
        ),
        abnormal_evidence=build_dataclass_from_mapping(
            AbnormalEvidenceConfig,
            values.get("abnormal_evidence"),
        ),
        temporal_belief=build_dataclass_from_mapping(
            TemporalBeliefConfig,
            values.get("temporal_belief"),
        ),
        implicit_risk_field=build_dataclass_from_mapping(
            ImplicitVRURiskFieldConfig,
            values.get("implicit_risk_field"),
        ),
        high_risk_threshold=high_risk_threshold,
    )


def load_chapter3_config(config_path: str | Path | None = None) -> InferenceEngineConfig:
    """Load the default or requested Chapter 3 YAML into an engine config."""
    if config_path is None:
        values = (
            load_yaml_config(DEFAULT_CHAPTER3_CONFIG)
            if DEFAULT_CHAPTER3_CONFIG.is_file()
            else {}
        )
    else:
        values = load_yaml_config(Path(config_path))
    return build_chapter3_config(values)


def build_chapter4_config(
    config: Mapping[str, Any] | None = None,
) -> SafetyMarginConfig:
    """Build the Chapter 4 safety-margin config from a partial mapping."""
    return build_dataclass_from_mapping(SafetyMarginConfig, config)


def load_chapter4_config(config_path: str | Path | None = None) -> SafetyMarginConfig:
    """Load the default or requested Chapter 4 YAML into a safety-margin config."""
    if config_path is None:
        values = (
            load_yaml_config(DEFAULT_CHAPTER4_CONFIG)
            if DEFAULT_CHAPTER4_CONFIG.is_file()
            else {}
        )
    else:
        values = load_yaml_config(Path(config_path))
    return build_chapter4_config(values)


def _validate_high_risk_threshold(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("high_risk_threshold must be a finite number in [0, 1].")
    threshold = float(value)
    if not isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("high_risk_threshold must be a finite number in [0, 1].")
    return threshold
