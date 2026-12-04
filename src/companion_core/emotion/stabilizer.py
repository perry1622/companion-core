"""Mood inertia & hysteresis stabilizer preventing single-turn emotion jitter."""

from __future__ import annotations

import time

from .schema import ClusterTaxonomy, RawJudgment, StabilizerConfig, StableMoodState


class MoodInertiaStabilizer:
    """Stabilizes instantaneous LLM emotion judgments across turns.

    Combines:
    - Time-decayed mood inertia (EMA over cluster energy distribution + V/A)
    - Low-confidence damping (ambiguous utterances like "嗯" preserve current mood)
    - Hysteresis switch margin (prevents flip-flopping on close boundary scores)
    - Consecutive confirmation turns (smoothly accepts genuine gentle shifts)
    - Strong-signal fast override (high-confidence emotional spikes switch immediately)
    """

    def __init__(
        self,
        taxonomy: ClusterTaxonomy,
        config: StabilizerConfig | None = None,
    ) -> None:
        self.taxonomy = taxonomy
        self.config = config or StabilizerConfig()
        self.scores: dict[str, float] = {}
        self.active_cluster_id: str = taxonomy.default_cluster_id
        self.ema_valence: float = 0.0
        self.ema_arousal: float = 0.3
        self.pending_cluster_id: str | None = None
        self.pending_streak: int = 0
        self.turn_count: int = 0
        self.last_ts: float | None = None
        self.reset()

    def reset(self) -> None:
        default_spec = self.taxonomy.get(self.taxonomy.default_cluster_id)
        self.scores = {cid: 0.0 for cid in self.taxonomy.ids}
        self.scores[default_spec.id] = 1.0
        self.active_cluster_id = default_spec.id
        self.ema_valence = default_spec.valence
        self.ema_arousal = default_spec.arousal
        self.pending_cluster_id = None
        self.pending_streak = 0
        self.turn_count = 0
        self.last_ts = None

    def sync_taxonomy(self, taxonomy: ClusterTaxonomy) -> None:
        """Hot-reload a modified cluster taxonomy while preserving overlapping scores."""
        old_scores = dict(self.scores)
        self.taxonomy = taxonomy
        new_scores = {cid: old_scores.get(cid, 0.0) for cid in taxonomy.ids}
        total = sum(new_scores.values())
        if total <= 1e-9:
            new_scores[taxonomy.default_cluster_id] = 1.0
        else:
            new_scores = {cid: val / total for cid, val in new_scores.items()}
        self.scores = new_scores
        if self.active_cluster_id not in new_scores:
            self.active_cluster_id = max(new_scores, key=new_scores.get)  # type: ignore[arg-type]
        if self.pending_cluster_id not in new_scores:
            self.pending_cluster_id = None
            self.pending_streak = 0

    def snapshot(self) -> StableMoodState:
        return StableMoodState(
            cluster_id=self.active_cluster_id,
            previous_cluster_id=self.active_cluster_id,
            switched=False,
            switch_reason="snapshot",
            scores={cid: round(val, 4) for cid, val in self.scores.items()},
            ema_valence=round(self.ema_valence, 3),
            ema_arousal=round(self.ema_arousal, 3),
            pending_cluster_id=self.pending_cluster_id,
            pending_streak=self.pending_streak,
            turn_count=self.turn_count,
        )

    def update(self, raw: RawJudgment, *, now: float | None = None) -> StableMoodState:
        ts = time.monotonic() if now is None else now
        prev_cluster = self.active_cluster_id
        cfg = self.config

        # Ensure cluster exists in current taxonomy
        raw_cid = raw.cluster_id if raw.cluster_id in self.scores else self.taxonomy.default_cluster_id

        # First turn of a session: adopt clear signals immediately without cold-start lag
        if self.turn_count == 0:
            self.turn_count = 1
            self.last_ts = ts
            if raw.confidence >= cfg.low_confidence_threshold:
                self.scores = {cid: 0.0 for cid in self.taxonomy.ids}
                self.scores[raw_cid] = round(max(0.65, raw.confidence), 4)
                remainder = max(0.0, 1.0 - self.scores[raw_cid])
                if remainder > 0 and raw_cid != self.taxonomy.default_cluster_id:
                    self.scores[self.taxonomy.default_cluster_id] = round(remainder, 4)
                else:
                    self.scores[raw_cid] = 1.0
                self._normalize_scores()
                self.active_cluster_id = raw_cid
                self.ema_valence = raw.valence
                self.ema_arousal = raw.arousal
                switched = raw_cid != prev_cluster
                reason = "initial_turn" if switched else "initial_default"
            else:
                reason = "initial_low_conf"
                switched = False

            return StableMoodState(
                cluster_id=self.active_cluster_id,
                previous_cluster_id=prev_cluster,
                switched=switched,
                switch_reason=reason,
                scores={cid: round(val, 4) for cid, val in self.scores.items()},
                ema_valence=round(self.ema_valence, 3),
                ema_arousal=round(self.ema_arousal, 3),
                pending_cluster_id=self.pending_cluster_id,
                pending_streak=self.pending_streak,
                turn_count=self.turn_count,
            )

        # Compute time-decayed effective inertia
        dt = max(0.0, ts - self.last_ts) if self.last_ts is not None else 0.0
        self.last_ts = ts
        self.turn_count += 1
        effective_inertia = cfg.inertia * (0.5 ** (dt / cfg.half_life_seconds))

        is_strong_override = (
            raw.confidence >= cfg.strong_override_confidence
            and raw_cid != prev_cluster
            and raw_cid != self.taxonomy.default_cluster_id
        )
        is_low_conf = raw.confidence < cfg.low_confidence_threshold

        # Observation weight determines how much this turn shifts the mood distribution
        obs_weight = (1.0 - effective_inertia) * max(0.15, raw.confidence)
        if is_low_conf:
            obs_weight *= 0.40
        elif is_strong_override:
            obs_weight = max(obs_weight, 0.68)
        obs_weight = max(0.04, min(0.92, obs_weight))

        # Exponentially decay previous distribution and inject current observation
        keep = 1.0 - obs_weight
        for cid in self.scores:
            self.scores[cid] *= keep
        self.scores[raw_cid] += obs_weight
        self._normalize_scores()

        # Update continuous valence / arousal EMA
        va_alpha = obs_weight if not is_low_conf else obs_weight * 0.5
        self.ema_valence = (1.0 - va_alpha) * self.ema_valence + va_alpha * raw.valence
        self.ema_arousal = (1.0 - va_alpha) * self.ema_arousal + va_alpha * raw.arousal

        # Hysteresis switch decision
        switched = False
        reason = "hold_inertia"

        if raw_cid == prev_cluster:
            self.pending_cluster_id = None
            self.pending_streak = 0
            reason = "reinforced"
        elif is_strong_override:
            self.active_cluster_id = raw_cid
            self.pending_cluster_id = None
            self.pending_streak = 0
            switched = True
            reason = "strong_override"
        elif is_low_conf:
            # Do not switch or advance streak on ambiguous / low-confidence turns
            reason = "hold_low_conf"
        else:
            if self.pending_cluster_id == raw_cid:
                self.pending_streak += 1
            else:
                self.pending_cluster_id = raw_cid
                self.pending_streak = 1

            top_cid = max(self.scores, key=self.scores.get)  # type: ignore[arg-type]
            margin = self.scores[top_cid] - self.scores[prev_cluster]

            if top_cid != prev_cluster and margin >= cfg.switch_margin:
                self.active_cluster_id = top_cid
                self.pending_cluster_id = None
                self.pending_streak = 0
                switched = True
                reason = "score_margin"
            elif self.pending_streak >= cfg.confirm_turns and raw.confidence >= 0.55:
                # Confirmed multi-turn gentle transition: switch and align dominant score
                self.active_cluster_id = raw_cid
                if self.scores[raw_cid] <= self.scores[prev_cluster]:
                    self.scores[raw_cid] = self.scores[prev_cluster] + 0.08
                    self._normalize_scores()
                self.pending_cluster_id = None
                self.pending_streak = 0
                switched = True
                reason = "confirmed_shift"
            else:
                reason = "hold_inertia"

        return StableMoodState(
            cluster_id=self.active_cluster_id,
            previous_cluster_id=prev_cluster,
            switched=switched,
            switch_reason=reason,
            scores={cid: round(val, 4) for cid, val in self.scores.items()},
            ema_valence=round(self.ema_valence, 3),
            ema_arousal=round(self.ema_arousal, 3),
            pending_cluster_id=self.pending_cluster_id,
            pending_streak=self.pending_streak,
            turn_count=self.turn_count,
        )

    def _normalize_scores(self) -> None:
        total = sum(self.scores.values())
        if total <= 1e-9:
            self.scores = {cid: 0.0 for cid in self.taxonomy.ids}
            self.scores[self.taxonomy.default_cluster_id] = 1.0
            return
        for cid in self.scores:
            self.scores[cid] /= total
