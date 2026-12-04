"""companion-core: Lightweight emotional companion agent core."""

from .config import DEFAULT_BASE_URL, DEFAULT_MODEL, RuntimeSettings
from .emotion import (
    ClassificationResult,
    ClusterSpec,
    ClusterTaxonomy,
    EmotionClassifier,
    LocalHeuristicProvider,
    MoodInertiaStabilizer,
    OpenAICompatibleProvider,
    RawJudgment,
    StabilizerConfig,
    StableMoodState,
)

__all__ = [
    "ClassificationResult",
    "ClusterSpec",
    "ClusterTaxonomy",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "EmotionClassifier",
    "LocalHeuristicProvider",
    "MoodInertiaStabilizer",
    "OpenAICompatibleProvider",
    "RawJudgment",
    "RuntimeSettings",
    "StabilizerConfig",
    "StableMoodState",
]
