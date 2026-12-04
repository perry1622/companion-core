"""Emotion clustering and mood inertia subpackage."""

from .classifier import DEFAULT_BENCHMARK_TRAJECTORY, EmotionClassifier
from .parser import parse_llm_output
from .prompt import build_mood_directive, build_system_prompt, build_user_prompt, prompt_fingerprint
from .providers import (
    EmotionProvider,
    LocalHeuristicProvider,
    OpenAICompatibleProvider,
    ProviderResponse,
    generate_local_companion_reply,
)
from .schema import (
    ClassificationResult,
    ClusterSpec,
    ClusterTaxonomy,
    RawJudgment,
    StabilizerConfig,
    StableMoodState,
    TimingStats,
    TokenUsage,
)
from .stabilizer import MoodInertiaStabilizer

__all__ = [
    "ClassificationResult",
    "ClusterSpec",
    "ClusterTaxonomy",
    "DEFAULT_BENCHMARK_TRAJECTORY",
    "EmotionClassifier",
    "EmotionProvider",
    "LocalHeuristicProvider",
    "MoodInertiaStabilizer",
    "OpenAICompatibleProvider",
    "ProviderResponse",
    "RawJudgment",
    "StabilizerConfig",
    "StableMoodState",
    "TimingStats",
    "TokenUsage",
    "build_mood_directive",
    "build_system_prompt",
    "build_user_prompt",
    "generate_local_companion_reply",
    "parse_llm_output",
    "prompt_fingerprint",
]
