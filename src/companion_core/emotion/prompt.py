"""KV-cache-friendly prompt builders for ultra-low-latency AI reply emotion clustering."""

from __future__ import annotations

import hashlib
from typing import Sequence

from .schema import ClusterTaxonomy


def build_system_prompt(taxonomy: ClusterTaxonomy, *, ultra_fast: bool = True) -> str:
    """Build a 100% static system prompt to judge the AI companion's own reply emotion.

    Never put dynamic per-turn variables in this prompt so every request shares
    an identical prefix and maximizes provider KV prefix cache hits.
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
        "你是AI伴侣回复的极速情绪聚类判定器。你会看到完整对话上下文作为语境，但**只判定最后标注为【待判定AI最新回复】的这一段AI回复本身所表达的情绪聚类**（用于驱动AI角色的表情与情绪状态，而非识别用户情绪）。\n"
        "硬性规则:\n"
        f"1. 仅输出单行合法JSON: {schema_line}，严禁代码块、严禁解释或多余文字。\n"
        f"2. c 必须严格为允许ID之一: [{allowed}]。\n"
        f"3. 只要AI回复带有明显欢快、暖心害羞、心疼难过或气鼓鼓吐槽语气，优先归入对应非平静类别并给出 0.75~0.96 置信度；仅在纯客套或毫无情绪起伏的陈述句时选默认聚类 \"{taxonomy.default_cluster_id}\"（p 设为 0.35~0.55）。\n"
        "4. 历史对话与用户最新提问仅用于理解语境与反讽；最终判定目标严格限定为【待判定AI最新回复】这一段AI表达出的情绪。\n"
        "AI情绪聚类表:\n"
        f"{clusters_block}"
    )


def prompt_fingerprint(system_prompt: str) -> str:
    """Short deterministic hash for verifying static prefix cache stability."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:12]


def build_user_prompt(
    text: str,
    recent_turns: Sequence[tuple[str, str]] | None = None,
    current_mood_id: str | None = None,
    user_prev: str | None = None,
    *,
    has_full_history: bool = False,
) -> str:
    """Build the final classification trigger focusing strictly on the AI's latest reply."""
    cleaned = text.strip()
    if has_full_history:
        mood_hint = f"(AI当前稳定情绪:{current_mood_id}) " if current_mood_id else ""
        return f"【待判定AI最新回复】{mood_hint}\n{cleaned}"

    parts: list[str] = []
    if recent_turns:
        ctx_items = [f"{u[:48]}[{cid}]" for u, cid in recent_turns[-2:]]
        parts.append("AI此前回复:" + " -> ".join(ctx_items))
    if user_prev and user_prev.strip():
        parts.append(f"用户刚说:{user_prev.strip()[:64]}")
    if current_mood_id:
        parts.append(f"AI当前稳定情绪:{current_mood_id}")
    parts.append(f"【待判定AI最新回复】\n{cleaned}")
    return "\n".join(parts)


def build_mood_directive(
    *,
    cluster_id: str,
    cluster_label: str,
    ema_valence: float,
    ema_arousal: float,
    switched: bool,
    switch_reason: str,
) -> str:
    """Summarize the AI companion's current stabilized mood state."""
    trend = "刚切换" if switched else "持续稳定"
    return (
        f"[AI角色当前情绪: {cluster_label}({cluster_id}) · {trend}({switch_reason}) | "
        f"效价:{ema_valence:+.2f} 唤醒:{ema_arousal:.2f}]"
    )
