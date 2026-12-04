"""KV-cache-friendly prompt builders for ultra-low-latency emotion clustering."""

from __future__ import annotations

import hashlib
from typing import Sequence

from .schema import ClusterTaxonomy


def build_system_prompt(taxonomy: ClusterTaxonomy, *, ultra_fast: bool = True) -> str:
    """Build a 100% static system prompt to maximize provider KV prefix cache hits.

    Never put dynamic per-turn variables in this prompt so every request shares
    an identical prefix and minimizes TTFT.
    """
    allowed = ", ".join(taxonomy.ids)
    if ultra_fast:
        schema_line = '{"c":"<id>","p":<0.00~1.00置信度>}'
    else:
        schema_line = '{"c":"<id>","p":<0.00~1.00置信度>,"v":<-1.0~1.0效价>,"a":<0.0~1.0唤醒度>}'

    cluster_lines: list[str] = []
    for spec in taxonomy.clusters:
        ex_part = f" | 例:{'/'.join(spec.examples[:3])}" if spec.examples else ""
        cluster_lines.append(f"- {spec.id}({spec.label}): {spec.description}{ex_part}")

    clusters_block = "\n".join(cluster_lines)
    return (
        "你是极速情绪聚类判定器。你会看到完整的历史对话作为语境，但**只判定最后一条标注为【待判定最新消息】的用户发言**的情绪聚类。\n"
        "硬性规则:\n"
        f"1. 仅输出单行合法JSON: {schema_line}，严禁代码块、严禁解释或多余文字。\n"
        f"2. c 必须严格为允许ID之一: [{allowed}]。\n"
        f"3. 若最新消息极短/中性/仅回应词(如“嗯”“好”“哦”)，选默认聚类 \"{taxonomy.default_cluster_id}\" 且将 p 设为 0.30~0.50。\n"
        "4. 完整上文仅用于理解指代、反讽、伏笔与语境；最终判定目标严格限定为【待判定最新消息】这一段本身。\n"
        "情绪聚类表:\n"
        f"{clusters_block}"
    )


def prompt_fingerprint(system_prompt: str) -> str:
    """Short deterministic hash for verifying static prefix cache stability."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:12]


def build_user_prompt(
    text: str,
    recent_turns: Sequence[tuple[str, str]] | None = None,
    current_mood_id: str | None = None,
    assistant_prev: str | None = None,
    *,
    has_full_history: bool = False,
) -> str:
    """Build the final user turn prompt focusing classification strictly on the latest message."""
    cleaned = text.strip()
    if has_full_history:
        # Full multi-turn messages are already passed append-only ahead of this turn
        mood_hint = f"(当前稳定状态:{current_mood_id}) " if current_mood_id else ""
        return f"【待判定最新消息】{mood_hint}\n{cleaned}"

    parts: list[str] = []
    if recent_turns:
        ctx_items = [f"{u[:48]}[{cid}]" for u, cid in recent_turns[-2:]]
        parts.append("上文:" + " -> ".join(ctx_items))
    if assistant_prev and assistant_prev.strip():
        parts.append(f"AI上一句:{assistant_prev.strip()[:64]}")
    if current_mood_id:
        parts.append(f"当前状态:{current_mood_id}")
    parts.append(f"【待判定最新消息】\n{cleaned}")
    return "\n".join(parts)


_TONE_HINTS: dict[str, str] = {
    "calm": "自然温和、轻松陪伴，顺着话题聊下去",
    "joy": "真心替对方开心，轻快活泼地接住喜悦与分享欲",
    "affection": "温柔回应亲近与信任，给予温暖笃定的陪伴感",
    "anxious": "先安抚情绪、放慢节奏，帮对方降低压迫感，不要说教",
    "down": "先温柔共情与接纳，不急着给大道理，让对方感到被理解",
    "angry": "先站在一起接住委屈与火气，不反驳不敷衍，帮对方顺气",
    "tired": "简短柔和、低负担陪伴，别追问太多，让对方可以放松喘口气",
    "confused": "陪对方一起温和理清思绪，最多轻抛1个小角度帮助聚焦",
}


def build_mood_directive(
    *,
    cluster_id: str,
    cluster_label: str,
    ema_valence: float,
    ema_arousal: float,
    switched: bool,
    switch_reason: str,
) -> str:
    """Build a concise one-line emotion directive injectable into the main reply prompt."""
    tone = _TONE_HINTS.get(cluster_id, "保持自然真诚、细腻共情的陪伴语气")
    trend = "刚切换" if switched else "持续稳定"
    return (
        f"[实时稳定情绪: {cluster_label}({cluster_id}) · {trend}({switch_reason}) | "
        f"效价:{ema_valence:+.2f} 唤醒:{ema_arousal:.2f} | 建议语气: {tone}]"
    )

