"""High-level EmotionClassifier orchestrating fast LLM inference and mood inertia."""

from __future__ import annotations

import re
import time
from collections import Counter, OrderedDict, deque
from typing import Any, Sequence

from ..config import RuntimeSettings
from .parser import parse_llm_output
from .prompt import build_mood_directive, build_system_prompt, build_user_prompt, prompt_fingerprint
from .providers import EmotionProvider, LocalHeuristicProvider, OpenAICompatibleProvider
from .schema import (
    ClassificationResult,
    ClusterTaxonomy,
    RawJudgment,
    StabilizerConfig,
    TimingStats,
    TokenUsage,
)
from .stabilizer import MoodInertiaStabilizer

_TRIVIAL_PUNCT_RE = re.compile(r"^[\s\W_]+$", re.UNICODE)
_SHORT_BACKCHANNELS = frozenset(
    {"嗯", "嗯嗯", "哦", "哦哦", "好", "好的", "行", "行吧", "ok", "okay", "收到", "知道了", "嗯哼", "噢"}
)

DEFAULT_BENCHMARK_TRAJECTORY: list[str] = [
    "听着好心疼好难过呀…累坏了吧先歇一会儿，别勉强自己",
    "嗯",
    "唔，好让人委屈遗憾呀，叹气…难过的时候有我在呢",
    "太好啦！！真替你开心呀，好耶超棒的，快好好奖励自己！",
    "听到你这么说心里暖暖的，抱抱你，我一直都在陪着你呀～",
    "哼，这也太过分了吧！真的太离谱了，气死我了！",
    "嗯嗯，我在听呢，那我们慢慢聊吧。",
]


class EmotionClassifier:
    """Near-instant, inertia-stabilized emotion cluster classifier."""

    def __init__(
        self,
        taxonomy: ClusterTaxonomy,
        provider: EmotionProvider,
        *,
        stabilizer_config: StabilizerConfig | None = None,
        ultra_fast: bool = True,
        enable_micro_cache: bool = True,
        enable_fast_path: bool = True,
        fallback_to_local: bool = True,
        context_window: int = 2,
        cache_size: int = 128,
    ) -> None:
        self.taxonomy = taxonomy
        self.provider = provider
        self.stabilizer = MoodInertiaStabilizer(taxonomy, stabilizer_config)
        self.ultra_fast = ultra_fast
        self.enable_micro_cache = enable_micro_cache
        self.enable_fast_path = enable_fast_path
        self.fallback_to_local = fallback_to_local
        self.context_window = max(0, int(context_window))
        self._cache_size = max(1, int(cache_size))

        self._local_fallback = LocalHeuristicProvider()
        self._recent_turns: deque[tuple[str, str]] = deque(maxlen=max(1, self.context_window))
        self._micro_cache: OrderedDict[tuple[str, str, str], tuple[RawJudgment, TokenUsage]] = OrderedDict()

        self._system_prompt = ""
        self._prompt_hash = ""
        self._rebuild_prompt()

    @classmethod
    def from_settings(
        cls,
        settings: RuntimeSettings | None = None,
        *,
        taxonomy: ClusterTaxonomy | None = None,
        stabilizer_config: StabilizerConfig | None = None,
    ) -> EmotionClassifier:
        cfg = settings or RuntimeSettings.from_env()
        tax = taxonomy or ClusterTaxonomy.from_json_file(cfg.clusters_path)
        provider: EmotionProvider
        if cfg.effective_provider == "api" and cfg.has_api_key:
            provider = OpenAICompatibleProvider(
                base_url=cfg.base_url,
                api_key=cfg.api_key,
                model=cfg.model,
                timeout=cfg.timeout,
                use_json_mode=cfg.use_json_mode,
                extra_body=cfg.extra_body,
            )
        else:
            provider = LocalHeuristicProvider()

        return cls(
            taxonomy=tax,
            provider=provider,
            stabilizer_config=stabilizer_config,
            ultra_fast=cfg.ultra_fast,
        )

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def prompt_hash(self) -> str:
        return self._prompt_hash

    def _rebuild_prompt(self) -> None:
        self._system_prompt = build_system_prompt(self.taxonomy, ultra_fast=self.ultra_fast)
        self._prompt_hash = prompt_fingerprint(self._system_prompt)
        self._micro_cache.clear()

    def set_provider(self, provider: EmotionProvider) -> None:
        old = self.provider
        self.provider = provider
        self._micro_cache.clear()
        if old is not provider:
            try:
                old.close()
            except Exception:
                pass

    def set_ultra_fast(self, enabled: bool) -> None:
        if self.ultra_fast != enabled:
            self.ultra_fast = enabled
            self._rebuild_prompt()

    def update_taxonomy(self, taxonomy: ClusterTaxonomy) -> None:
        self.taxonomy = taxonomy
        self.stabilizer.sync_taxonomy(taxonomy)
        self._rebuild_prompt()

    def update_stabilizer_config(self, config: StabilizerConfig) -> None:
        self.stabilizer.config = config

    def reset(self) -> None:
        self.stabilizer.reset()
        self._recent_turns.clear()

    def warmup(self) -> dict[str, Any]:
        return self.provider.warmup(system_prompt=self._system_prompt, taxonomy=self.taxonomy)

    def _is_fast_path_trivial(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return True
        if _TRIVIAL_PUNCT_RE.match(stripped):
            return True
        cleaned = stripped.lower().strip("。.!！?？~～,， ")
        return cleaned in _SHORT_BACKCHANNELS

    def classify(
        self,
        text: str,
        *,
        conversation_history: Sequence[dict[str, str]] | None = None,
        user_prev: str | None = None,
        assistant_prev: str | None = None,
        bypass_cache: bool = False,
        bypass_fast_path: bool = False,
        update_state: bool = True,
        now: float | None = None,
    ) -> ClassificationResult:
        """Classify the AI companion's latest reply using full append-only history as context."""
        t_start = time.perf_counter()
        cleaned = text.strip()
        usage = TokenUsage()
        llm_ms = 0.0
        parse_ms = 0.0
        cache_hit = False
        fast_path = False
        provider_label = self.provider.name
        model_label = self.provider.model
        error_msg: str | None = None
        has_history = bool(conversation_history)
        ctx_prev = user_prev if user_prev is not None else assistant_prev

        raw_judgment: RawJudgment | None = None

        # 1. Sub-millisecond fast path for pure backchannels/punctuation ("嗯", "好的", "...")
        if self.enable_fast_path and not bypass_fast_path and self._is_fast_path_trivial(cleaned):
            default_spec = self.taxonomy.get(self.taxonomy.default_cluster_id)
            raw_judgment = RawJudgment(
                cluster_id=default_spec.id,
                confidence=0.36,
                valence=default_spec.valence,
                arousal=default_spec.arousal,
                parse_status="fastpath",
                raw_text='{"fastpath":"trivial_backchannel"}',
            )
            fast_path = True

        # 2. Micro-cache lookup for repeated identical queries
        ctx_key = self.stabilizer.active_cluster_id if self.stabilizer.turn_count > 0 else "init"
        if has_history and conversation_history:
            last_hist = conversation_history[-1].get("content", "")[:24]
            prev_key = f"h{len(conversation_history)}:{last_hist}"
        else:
            prev_key = (ctx_prev or "").strip()[:24]
        cache_key = (self._prompt_hash, cleaned.lower(), f"{ctx_key}|{prev_key}")
        global_key = (self._prompt_hash, cleaned.lower(), "*")
        if raw_judgment is None and self.enable_micro_cache and not bypass_cache:
            hit_key = cache_key if cache_key in self._micro_cache else (global_key if global_key in self._micro_cache else None)
            if hit_key is not None:
                self._micro_cache.move_to_end(hit_key)
                raw_judgment, usage = self._micro_cache[hit_key]
                cache_hit = True

        # 3. Provider inference (API or LocalHeuristic)
        if raw_judgment is None:
            recent = list(self._recent_turns) if (self.context_window > 0 and not has_history) else None
            current_mood = self.stabilizer.active_cluster_id if self.stabilizer.turn_count > 0 else None
            user_prompt = build_user_prompt(
                cleaned,
                recent_turns=recent,
                current_mood_id=current_mood,
                user_prev=None if has_history else ctx_prev,
                has_full_history=has_history,
            )
            max_tokens = 96 if self.ultra_fast else 140

            try:
                resp = self.provider.complete(
                    system_prompt=self._system_prompt,
                    user_prompt=user_prompt,
                    text=cleaned,
                    taxonomy=self.taxonomy,
                    history=conversation_history,
                    max_tokens=max_tokens,
                )
                llm_ms = resp.latency_ms
                usage = resp.usage
                provider_label = resp.provider_name
                model_label = resp.model

                t_parse = time.perf_counter()
                if resp.direct_judgment is not None:
                    raw_judgment = resp.direct_judgment
                else:
                    raw_judgment = parse_llm_output(resp.content, self.taxonomy)
                    if raw_judgment.parse_status == "fallback" and self.fallback_to_local:
                        fb_resp = self._local_fallback.complete(
                            system_prompt=self._system_prompt,
                            user_prompt=user_prompt,
                            text=cleaned,
                            taxonomy=self.taxonomy,
                            history=conversation_history,
                            max_tokens=max_tokens,
                        )
                        if fb_resp.direct_judgment is not None:
                            rescued = fb_resp.direct_judgment
                            raw_judgment = RawJudgment(
                                cluster_id=rescued.cluster_id,
                                confidence=rescued.confidence,
                                valence=rescued.valence,
                                arousal=rescued.arousal,
                                parse_status="heuristic_fallback",
                                raw_text=resp.content.strip(),
                            )
                parse_ms = round((time.perf_counter() - t_parse) * 1000.0, 3)

            except Exception as exc:
                error_msg = str(exc)
                if not self.fallback_to_local:
                    raise
                fb_resp = self._local_fallback.complete(
                    system_prompt=self._system_prompt,
                    user_prompt=user_prompt,
                    text=cleaned,
                    taxonomy=self.taxonomy,
                    history=conversation_history,
                    max_tokens=max_tokens,
                )
                llm_ms = fb_resp.latency_ms
                provider_label = f"fallback({self._local_fallback.name})"
                model_label = self._local_fallback.model
                raw_judgment = fb_resp.direct_judgment or parse_llm_output(fb_resp.content, self.taxonomy)

            if self.enable_micro_cache and error_msg is None:
                self._micro_cache[cache_key] = (raw_judgment, usage)
                if raw_judgment.confidence >= 0.80:
                    self._micro_cache[global_key] = (raw_judgment, usage)
                while len(self._micro_cache) > self._cache_size:
                    self._micro_cache.popitem(last=False)

        # 4. Mood inertia stabilization
        t_stab = time.perf_counter()
        if update_state:
            stable_state = self.stabilizer.update(raw_judgment, now=now)
            if self.context_window > 0 and cleaned:
                self._recent_turns.append((cleaned, stable_state.cluster_id))
        else:
            stable_state = self.stabilizer.snapshot()
        stabilize_ms = round((time.perf_counter() - t_stab) * 1000.0, 3)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        raw_spec = self.taxonomy.get(raw_judgment.cluster_id)
        stable_spec = self.taxonomy.get(stable_state.cluster_id)
        directive = build_mood_directive(
            cluster_id=stable_spec.id,
            cluster_label=stable_spec.label,
            ema_valence=stable_state.ema_valence,
            ema_arousal=stable_state.ema_arousal,
            switched=stable_state.switched,
            switch_reason=stable_state.switch_reason,
        )

        return ClassificationResult(
            text=cleaned,
            provider=provider_label,
            model=model_label,
            raw=raw_judgment,
            stable=stable_state,
            timing=TimingStats(
                total_ms=total_ms,
                llm_ms=llm_ms,
                parse_ms=parse_ms,
                stabilize_ms=stabilize_ms,
                cache_hit=cache_hit,
                fast_path=fast_path,
            ),
            usage=usage,
            raw_cluster=raw_spec.to_dict(),
            stable_cluster=stable_spec.to_dict(),
            mood_directive=directive,
            error=error_msg,
        )

    def run_benchmark(
        self,
        *,
        trajectory: Sequence[str] | None = None,
        repeat_probe: str = "哎呀突然这么夸我，怪不好意思的…被你夸得都要脸红了！",
        repeat_count: int = 3,
    ) -> dict[str, Any]:
        """Measure latency (P50/P95/avg) and repeatability consistency without mutating live session."""
        samples = list(trajectory) if trajectory else list(DEFAULT_BENCHMARK_TRAJECTORY)

        # Isolated temporary classifier sharing the same provider connection pool
        probe = EmotionClassifier(
            taxonomy=self.taxonomy,
            provider=self.provider,
            stabilizer_config=self.stabilizer.config,
            ultra_fast=self.ultra_fast,
            enable_micro_cache=False,
            enable_fast_path=self.enable_fast_path,
            fallback_to_local=self.fallback_to_local,
            context_window=self.context_window,
        )

        trajectory_results: list[dict[str, Any]] = []
        latencies: list[float] = []
        cached_hits = 0

        for utterance in samples:
            res = probe.classify(utterance, bypass_cache=True)
            latencies.append(res.timing.total_ms)
            if res.usage.cached_tokens > 0:
                cached_hits += 1
            trajectory_results.append(
                {
                    "text": utterance,
                    "raw": res.raw.cluster_id,
                    "raw_conf": res.raw.confidence,
                    "stable": res.stable.cluster_id,
                    "switched": res.stable.switched,
                    "reason": res.stable.switch_reason,
                    "total_ms": res.timing.total_ms,
                    "fast_path": res.timing.fast_path,
                    "cached_tokens": res.usage.cached_tokens,
                    "error": res.error,
                }
            )

        # Repeatability stability check (same utterance N times, fresh state, no cache)
        repeat_labels: list[str] = []
        repeat_latencies: list[float] = []
        for _ in range(max(1, repeat_count)):
            probe.reset()
            res = probe.classify(repeat_probe, bypass_cache=True, bypass_fast_path=True)
            repeat_labels.append(res.raw.cluster_id)
            repeat_latencies.append(res.timing.total_ms)

        counts = Counter(repeat_labels)
        majority_label, majority_count = counts.most_common(1)[0]
        consistency_rate = round(majority_count / len(repeat_labels), 4)

        all_lat = sorted(latencies + repeat_latencies)
        p50 = all_lat[len(all_lat) // 2]
        p95 = all_lat[min(len(all_lat) - 1, int(len(all_lat) * 0.95))]
        avg = round(sum(all_lat) / len(all_lat), 2)

        return {
            "provider": self.provider.name,
            "model": self.provider.model,
            "ultra_fast": self.ultra_fast,
            "prompt_hash": self.prompt_hash,
            "summary": {
                "samples": len(all_lat),
                "avg_ms": avg,
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "consistency_rate": consistency_rate,
                "majority_cluster": majority_label,
                "repeat_labels": repeat_labels,
                "prefix_cache_hits": cached_hits,
            },
            "trajectory": trajectory_results,
        }

    def close(self) -> None:
        self.provider.close()
