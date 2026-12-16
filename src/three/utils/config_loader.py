"""Lightweight configuration loading for reproducible Chapter 3/4 experiments."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, TypeVar
import json

from belief.abnormal_evidence import AbnormalEvidenceConfig
from belief.belief_updater import TemporalBeliefConfig
from belief.geometric_prior import GeometricPriorConfig
from belief.inference_engine import InferenceEngineConfig
from planning.risk_adaptive_margin import SafetyMarginConfig
from risk_field.implicit_vru_risk_field import ImplicitVRURiskFieldConfig
from risk_field.occlusion_risk_field import OcclusionRiskFieldConfig


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHAPTER3_CONFIG = REPO_ROOT / "configs" / "chapter3_default.yaml"
DEFAULT_CHAPTER4_CONFIG = REPO_ROOT / "configs" / "chapter4_default.yaml"

T = TypeVar("T")


def load_config_mapping(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration file into a plain dictionary."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    suffix = config_path.suffix.lower()
    text = config_path.read_text(encoding="utf-8")
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - PyYAML is present in CI.
            raise RuntimeError("PyYAML is required to read YAML configuration files.") from exc
        data = yaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported configuration format: {config_path.suffix}")

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Top-level configuration must be a mapping.")
    return dict(data)


def build_chapter3_config(config: Mapping[str, Any] | None = None) -> InferenceEngineConfig:
    """Build ``InferenceEngineConfig`` from a partial Chapter 3 mapping.

    Missing sections or fields use the dataclass defaults, so callers can pass
    ``None`` to obtain the code defaults without requiring a configuration file.
    """
    data = _as_mapping(config, "chapter3 config")
    valid_sections = {
        "geometric_prior",
        "occlusion_risk_field",
        "abnormal_evidence",
        "temporal_belief",
        "implicit_risk_field",
        "high_risk_threshold",
    }
    unknown_sections = set(data) - valid_sections
    if unknown_sections:
        names = ", ".join(sorted(unknown_sections))
        raise ValueError(f"Unknown Chapter 3 config section(s): {names}")
    return InferenceEngineConfig(
        geometric_prior=_make_dataclass(
            GeometricPriorConfig,
            data.get("geometric_prior"),
        ),
        occlusion_risk_field=_make_dataclass(
            OcclusionRiskFieldConfig,
            data.get("occlusion_risk_field"),
        ),
        abnormal_evidence=_make_dataclass(
            AbnormalEvidenceConfig,
            data.get("abnormal_evidence"),
        ),
        temporal_belief=_make_dataclass(
            TemporalBeliefConfig,
            data.get("temporal_belief"),
        ),
        implicit_risk_field=_make_dataclass(
            ImplicitVRURiskFieldConfig,
            data.get("implicit_risk_field"),
        ),
        high_risk_threshold=data.get("high_risk_threshold", 0.75),
    )


def load_chapter3_config(path: str | Path | None = None) -> InferenceEngineConfig:
    """Load Chapter 3 config from ``path`` or the repository default YAML."""
    config_path = DEFAULT_CHAPTER3_CONFIG if path is None else Path(path)
    if path is None and not config_path.exists():
        return build_chapter3_config()
    return build_chapter3_config(load_config_mapping(config_path))


def build_chapter4_config(config: Mapping[str, Any] | None = None) -> SafetyMarginConfig:
    """Build ``SafetyMarginConfig`` from a partial Chapter 4 mapping."""
    return _make_dataclass(SafetyMarginConfig, config)


def load_chapter4_config(path: str | Path | None = None) -> SafetyMarginConfig:
    """Load Chapter 4 config from ``path`` or the repository default YAML."""
    config_path = DEFAULT_CHAPTER4_CONFIG if path is None else Path(path)
    if path is None and not config_path.exists():
        return build_chapter4_config()
    return build_chapter4_config(load_config_mapping(config_path))


def _make_dataclass(config_type: type[T], values: Any) -> T:
    if not is_dataclass(config_type):
        raise TypeError(f"{config_type!r} must be a dataclass type.")
    data = _as_mapping(values, config_type.__name__)
    valid_fields = {field.name for field in fields(config_type)}
    unknown_fields = set(data) - valid_fields
    if unknown_fields:
        names = ", ".join(sorted(unknown_fields))
        raise ValueError(f"Unknown {config_type.__name__} field(s): {names}")
    return config_type(**data)


def _as_mapping(values: Any, name: str) -> dict[str, Any]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    return dict(values)
