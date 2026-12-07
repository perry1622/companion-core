"""Core data structures for configurable emotion clustering and mood inertia."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


@dataclass(slots=True)
class ClusterSpec:
    """Definition of a single configurable emotion cluster."""

    id: str
    label: str
    description: str
    examples: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    valence: float = 0.0
    arousal: float = 0.3
    color: str = "#64748b"
    emoji: str = "😌"
    arduino_cmd: str = ""

    def __post_init__(self) -> None:
        self.id = self.id.strip().lower()
        if not self.id:
            raise ValueError("Cluster id must be non-empty.")
        self.label = self.label.strip() or self.id
        self.description = self.description.strip()
        self.valence = _clamp(self.valence, -1.0, 1.0)
        self.arousal = _clamp(self.arousal, 0.0, 1.0)
        self.arduino_cmd = str(self.arduino_cmd or "").strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ClusterTaxonomy:
    """Validated collection of emotion clusters with fast alias lookup."""

    clusters: list[ClusterSpec]
    default_cluster_id: str = "calm"
    version: str = "1.0"
    _by_id: dict[str, ClusterSpec] = field(init=False, repr=False)
    _alias_map: dict[str, str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.clusters:
            raise ValueError("ClusterTaxonomy requires at least one cluster.")
        self._by_id = {}
        self._alias_map = {}
        for idx, spec in enumerate(self.clusters):
            if spec.id in self._by_id:
                raise ValueError(f"Duplicate cluster id: {spec.id}")
            self._by_id[spec.id] = spec
            self._alias_map[spec.id.lower()] = spec.id
            self._alias_map[spec.label.lower()] = spec.id
            self._alias_map[str(idx)] = spec.id
            for alias in spec.aliases:
                cleaned = alias.strip().lower()
                if cleaned and cleaned not in self._alias_map:
                    self._alias_map[cleaned] = spec.id

        self.default_cluster_id = self.default_cluster_id.strip().lower()
        if self.default_cluster_id not in self._by_id:
            self.default_cluster_id = self.clusters[0].id

    @property
    def ids(self) -> list[str]:
        return [c.id for c in self.clusters]

    def get(self, cluster_id: str) -> ClusterSpec:
        return self._by_id[cluster_id]

    def resolve_id(self, raw_label: Any) -> tuple[str | None, str]:
        """Resolve a raw model cluster label into a canonical cluster_id.

        Returns:
            (canonical_id_or_None, match_type) where match_type is one of
            'exact', 'alias', 'substring', or 'miss'.
        """
        if raw_label is None:
            return None, "miss"
        token = str(raw_label).strip().lower()
        if not token:
            return None, "miss"
        if token in self._by_id:
            return token, "exact"
        if token in self._alias_map:
            return self._alias_map[token], "alias"
        # Substring rescue for minor formatting artifacts like "joy (愉悦)"
        for key, cid in self._alias_map.items():
            if len(key) >= 2 and key in token:
                return cid, "substring"
        return None, "miss"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "default_cluster_id": self.default_cluster_id,
            "clusters": [c.to_dict() for c in self.clusters],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClusterTaxonomy:
        raw_clusters = data.get("clusters")
        if not isinstance(raw_clusters, list) or not raw_clusters:
            raise ValueError("Taxonomy dict must contain a non-empty 'clusters' list.")
        specs = [
            ClusterSpec(
                id=str(item["id"]),
                label=str(item.get("label", item["id"])),
                description=str(item.get("description", "")),
                examples=list(item.get("examples", [])),
                aliases=list(item.get("aliases", [])),
                keywords=list(item.get("keywords", [])),
                valence=float(item.get("valence", 0.0)),
                arousal=float(item.get("arousal", 0.3)),
                color=str(item.get("color", "#64748b")),
                emoji=str(item.get("emoji", "😌")),
                arduino_cmd=str(item.get("arduino_cmd", "")),
            )
            for item in raw_clusters
        ]
        return cls(
            clusters=specs,
            default_cluster_id=str(data.get("default_cluster_id", specs[0].id)),
            version=str(data.get("version", "1.0")),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> ClusterTaxonomy:
        file_path = Path(path)
        data = json.loads(file_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass(slots=True)
class RawJudgment:
    """Single-turn instantaneous emotion judgment before mood inertia smoothing."""

    cluster_id: str
    confidence: float
    valence: float
    arousal: float
    parse_status: str = "exact"  # exact | alias | substring | fallback | heuristic | fastpath
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class StabilizerConfig:
    """Hyperparameters governing mood inertia and hysteresis switching."""

    inertia: float = 0.35
    switch_margin: float = 0.08
    strong_override_confidence: float = 0.70
    low_confidence_threshold: float = 0.38
    confirm_turns: int = 2
    half_life_seconds: float = 600.0

    def __post_init__(self) -> None:
        self.inertia = _clamp(self.inertia, 0.0, 0.95)
        self.switch_margin = _clamp(self.switch_margin, 0.0, 0.6)
        self.strong_override_confidence = _clamp(self.strong_override_confidence, 0.5, 1.0)
        self.low_confidence_threshold = _clamp(self.low_confidence_threshold, 0.0, 0.9)
        self.confirm_turns = max(1, int(self.confirm_turns))
        self.half_life_seconds = max(10.0, float(self.half_life_seconds))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class StableMoodState:
    """Stabilized mood state emitted after applying mood inertia and hysteresis."""

    cluster_id: str
    previous_cluster_id: str
    switched: bool
    switch_reason: str
    scores: dict[str, float]
    ema_valence: float
    ema_arousal: float
    pending_cluster_id: str | None
    pending_streak: int
    turn_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TokenUsage:
    """LLM token usage including prompt prefix cache hits when available."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TimingStats:
    """Millisecond latency breakdown for near-instant monitoring."""

    total_ms: float = 0.0
    llm_ms: float = 0.0
    parse_ms: float = 0.0
    stabilize_ms: float = 0.0
    cache_hit: bool = False
    fast_path: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ClassificationResult:
    """Complete result returned by EmotionClassifier.classify()."""

    text: str
    provider: str
    model: str
    raw: RawJudgment
    stable: StableMoodState
    timing: TimingStats
    usage: TokenUsage
    raw_cluster: dict[str, Any]
    stable_cluster: dict[str, Any]
    mood_directive: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "raw": self.raw.to_dict(),
            "stable": self.stable.to_dict(),
            "timing": self.timing.to_dict(),
            "usage": self.usage.to_dict(),
            "raw_cluster": self.raw_cluster,
            "stable_cluster": self.stable_cluster,
            "mood_directive": self.mood_directive,
            "error": self.error,
        }
