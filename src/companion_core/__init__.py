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

from .hardware import (
    ARDUINO_DEFAULT_BAUDRATE,
    ARDUINO_EMOTION_COMMANDS,
    ARDUINO_STOP_CMD,
    ArduinoSerialBridge,
    resolve_arduino_command,
)

__all__ = [
    "ARDUINO_DEFAULT_BAUDRATE",
    "ARDUINO_EMOTION_COMMANDS",
    "ARDUINO_STOP_CMD",
    "ArduinoSerialBridge",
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
    "resolve_arduino_command",
]
