"""Strict JSON extraction, alias canonicalization, and safe fallback parsing."""

from __future__ import annotations

import json
import re
from typing import Any

from .schema import ClusterTaxonomy, RawJudgment

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_BRACE_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_PARTIAL_C_RE = re.compile(r'"(?:c|cluster|cluster_id|emotion|label)"\s*:\s*"([^"]+)"', re.IGNORECASE)
_PARTIAL_P_RE = re.compile(r'"(?:p|confidence|score)"\s*:\s*([0-9]+(?:\.[0-9]+)?)', re.IGNORECASE)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _strip_think(text: str) -> str:
    s = _THINK_RE.sub("", text)
    s = _THINK_OPEN_RE.sub("", s)
    return s.strip()


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = _strip_think(text)
    if not cleaned:
        return None

    # Fast path: valid JSON directly
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Strip fenced markdown block if present
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Search for the first flat JSON object in the output
    for match in _BRACE_RE.finditer(cleaned):
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # Truncated JSON rescue (e.g. '{"c":"warmth","p":0.9' cut off before '}')
    cm = _PARTIAL_C_RE.search(cleaned)
    if cm:
        rescued: dict[str, Any] = {"c": cm.group(1)}
        pm = _PARTIAL_P_RE.search(cleaned)
        if pm:
            rescued["p"] = float(pm.group(1))
        return rescued

    return None


def parse_llm_output(raw_text: str, taxonomy: ClusterTaxonomy) -> RawJudgment:
    """Parse raw LLM text into a strictly validated RawJudgment.

    Never raises on malformed model output; instead degrades safely to the
    taxonomy's default cluster with low confidence so downstream mood inertia
    holds steady rather than flickering.
    """
    payload = _extract_json_object(raw_text)
    if payload is not None:
        raw_label = (
            payload.get("c")
            if "c" in payload
            else payload.get("cluster")
            or payload.get("cluster_id")
            or payload.get("emotion")
            or payload.get("label")
        )
        resolved_id, match_type = taxonomy.resolve_id(raw_label)

        raw_conf = (
            payload.get("p")
            if "p" in payload
            else payload.get("confidence", payload.get("score", 0.72))
        )
        confidence = _clamp(_to_float(raw_conf, 0.72), 0.0, 1.0)

        if resolved_id is not None:
            spec = taxonomy.get(resolved_id)
            default_spec = taxonomy.get(taxonomy.default_cluster_id)
            # Synthesize calibrated valence/arousal in ultra-fast mode (when v/a omitted)
            if "v" in payload or "valence" in payload:
                valence = _clamp(
                    _to_float(payload.get("v", payload.get("valence")), spec.valence),
                    -1.0,
                    1.0,
                )
            else:
                valence = round(
                    default_spec.valence * (1.0 - confidence) + spec.valence * confidence,
                    3,
                )

            if "a" in payload or "arousal" in payload:
                arousal = _clamp(
                    _to_float(payload.get("a", payload.get("arousal")), spec.arousal),
                    0.0,
                    1.0,
                )
            else:
                arousal = round(
                    default_spec.arousal * (1.0 - confidence) + spec.arousal * confidence,
                    3,
                )

            return RawJudgment(
                cluster_id=resolved_id,
                confidence=round(confidence, 3),
                valence=round(valence, 3),
                arousal=round(arousal, 3),
                parse_status=match_type,
                raw_text=raw_text.strip(),
            )

    # Plain-text rescue (e.g. model returned just "anxious" or "焦虑")
    cleaned = _THINK_RE.sub("", raw_text).strip()
    resolved_id, match_type = taxonomy.resolve_id(cleaned)
    if resolved_id is not None:
        spec = taxonomy.get(resolved_id)
        return RawJudgment(
            cluster_id=resolved_id,
            confidence=0.65,
            valence=spec.valence,
            arousal=spec.arousal,
            parse_status=match_type,
            raw_text=raw_text.strip(),
        )

    # Safe fallback: default neutral cluster with low confidence
    fallback_spec = taxonomy.get(taxonomy.default_cluster_id)
    return RawJudgment(
        cluster_id=fallback_spec.id,
        confidence=0.35,
        valence=fallback_spec.valence,
        arousal=fallback_spec.arousal,
        parse_status="fallback",
        raw_text=raw_text.strip(),
    )
