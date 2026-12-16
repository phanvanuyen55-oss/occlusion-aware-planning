"""Opacity policy only; never a replay, detection-target or NLP-object filter."""
ORIGINAL_OPAQUE_CLASSES=('car','truck','bus','bicycle','motorcycle','tricycle','pedestrian')


def dynamic_occluder_allowed(agent_type,config):
    # Normal callers provide VisibilityConfig. The fallback preserves the
    # lightweight controller-only inference tests without importing dataset IO.
    return agent_type in getattr(config,'occluder_classes',ORIGINAL_OPAQUE_CLASSES)
