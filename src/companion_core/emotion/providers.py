"""Emotion inference providers: ultra-fast OpenAI-compatible HTTP client & local offline fallback."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from .schema import ClusterTaxonomy, RawJudgment, TokenUsage

try:
    import httpx  # type: ignore[import-not-found]
except ImportError:
    httpx = None  # type: ignore[assignment]

try:
    import urllib3  # type: ignore[import-not-found]
except ImportError:
    urllib3 = None  # type: ignore[assignment]


@dataclass(slots=True)
class ProviderResponse:
    """Raw output and metadata returned by a provider call."""

    content: str
    latency_ms: float
    usage: TokenUsage
    model: str
    provider_name: str
    direct_judgment: RawJudgment | None = None


class EmotionProvider(Protocol):
    name: str
    model: str

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        text: str,
        taxonomy: ClusterTaxonomy,
        history: Sequence[dict[str, str]] | None = None,
        max_tokens: int = 32,
    ) -> ProviderResponse: ...

    def warmup(self, *, system_prompt: str, taxonomy: ClusterTaxonomy) -> dict[str, Any]: ...

    def close(self) -> None: ...


class OpenAICompatibleProvider:
    """Persistent keep-alive OpenAI-compatible client tuned for near-instant classification.

    Uses httpx (HTTP/2 if available) -> urllib3 PoolManager (HTTP/1.1 Keep-Alive)
    -> stdlib urllib.request as a zero-dependency fallback.
    """

    name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str = "deepseekv4flash1017",
        timeout: float = 10.0,
        use_json_mode: bool = True,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout = float(timeout)
        self.use_json_mode = use_json_mode
        self.extra_body = dict(extra_body or {})
        self._json_mode_rejected = False

        self._httpx_client: Any = None
        self._urllib3_pool: Any = None
        self._transport_name = "urllib"

        if httpx is not None:
            try:
                self._httpx_client = httpx.Client(
                    http2=True,
                    timeout=self.timeout,
                    limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
                )
                self._transport_name = "httpx-h2"
            except Exception:
                self._httpx_client = httpx.Client(
                    timeout=self.timeout,
                    limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
                )
                self._transport_name = "httpx"
        elif urllib3 is not None:
            self._urllib3_pool = urllib3.PoolManager(
                num_pools=4,
                maxsize=8,
                retries=False,
            )
            self._transport_name = "urllib3-keepalive"

    @property
    def transport_name(self) -> str:
        return self._transport_name

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: Sequence[dict[str, str]] | None,
        max_tokens: int,
        include_json_mode: bool,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            for item in history:
                role = item.get("role")
                content = item.get("content")
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "stream": False,
            "messages": messages,
        }
        if include_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.extra_body:
            payload.update(self.extra_body)
        return payload

    def _post_json(self, payload: dict[str, Any]) -> tuple[int, str]:
        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = self._headers()

        if self._httpx_client is not None:
            resp = self._httpx_client.post(self.endpoint, content=raw_body, headers=headers)
            return resp.status_code, resp.text

        if self._urllib3_pool is not None:
            resp = self._urllib3_pool.request(
                "POST",
                self.endpoint,
                body=raw_body,
                headers=headers,
                timeout=self.timeout,
            )
            return resp.status, resp.data.decode("utf-8", errors="replace")

        req = urllib.request.Request(
            self.endpoint,
            data=raw_body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return exc.code, body

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        text: str,
        taxonomy: ClusterTaxonomy,
        history: Sequence[dict[str, str]] | None = None,
        max_tokens: int = 32,
    ) -> ProviderResponse:
        del text, taxonomy  # unused by API provider
        t0 = time.perf_counter()
        use_json = self.use_json_mode and not self._json_mode_rejected
        payload = self._build_payload(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=history,
            max_tokens=max_tokens,
            include_json_mode=use_json,
        )
        status, body = self._post_json(payload)

        # Auto-fallback if a custom OpenAI-compatible gateway does not support response_format
        if status == 400 and use_json and "response_format" in body.lower():
            self._json_mode_rejected = True
            payload.pop("response_format", None)
            status, body = self._post_json(payload)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if status >= 400:
            raise RuntimeError(f"LLM API HTTP {status}: {body[:300]}")

        data = json.loads(body)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM API returned no choices: {body[:300]}")

        message = choices[0].get("message") or {}
        content = str(message.get("content") or "")

        usage_raw = data.get("usage") or {}
        cached_tokens = int(
            usage_raw.get("prompt_cache_hit_tokens")
            or (usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens")
            or 0
        )
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            total_tokens=int(usage_raw.get("total_tokens") or 0),
            cached_tokens=cached_tokens,
        )
        return ProviderResponse(
            content=content,
            latency_ms=latency_ms,
            usage=usage,
            model=str(data.get("model") or self.model),
            provider_name=f"api({self._transport_name})",
        )

    def warmup(self, *, system_prompt: str, taxonomy: ClusterTaxonomy) -> dict[str, Any]:
        """Establish TLS keep-alive connection and prime provider KV prefix cache."""
        resp = self.complete(
            system_prompt=system_prompt,
            user_prompt="【待判定AI最新回复】\n嗯嗯，我在听呢",
            text="嗯嗯，我在听呢",
            taxonomy=taxonomy,
            max_tokens=20,
        )
        return {
            "ok": True,
            "provider": resp.provider_name,
            "model": resp.model,
            "latency_ms": resp.latency_ms,
            "cached_tokens": resp.usage.cached_tokens,
            "raw_content": resp.content.strip(),
        }

    def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.75,
        max_tokens: int = 280,
    ):
        """Yield reply text deltas from an OpenAI-compatible SSE chat completion stream."""
        payload: dict[str, Any] = {
            "model": (model or self.model).strip(),
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if self.extra_body:
            payload.update(self.extra_body)

        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = self._headers()
        headers["Accept"] = "text/event-stream"

        def _parse_sse_line(raw_line: str) -> str | None:
            line = raw_line.strip()
            if not line or not line.startswith("data:"):
                return None
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                return None
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                return None
            choices = chunk.get("choices") or []
            if not choices:
                return None
            delta = choices[0].get("delta") or {}
            token = delta.get("content")
            return str(token) if token else None

        if self._httpx_client is not None:
            with self._httpx_client.stream(
                "POST",
                self.endpoint,
                content=raw_body,
                headers=headers,
                timeout=max(self.timeout, 30.0),
            ) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"Chat API HTTP {resp.status_code}: {resp.read().decode('utf-8', 'replace')[:240]}")
                for line in resp.iter_lines():
                    tok = _parse_sse_line(line)
                    if tok:
                        yield tok
            return

        if self._urllib3_pool is not None:
            resp = self._urllib3_pool.request(
                "POST",
                self.endpoint,
                body=raw_body,
                headers=headers,
                timeout=max(self.timeout, 30.0),
                preload_content=False,
            )
            try:
                if resp.status >= 400:
                    err_body = resp.read().decode("utf-8", "replace")[:240]
                    raise RuntimeError(f"Chat API HTTP {resp.status}: {err_body}")
                buf = b""
                for chunk in resp.stream(1024):
                    buf += chunk
                    while b"\n" in buf:
                        line_b, buf = buf.split(b"\n", 1)
                        tok = _parse_sse_line(line_b.decode("utf-8", "replace"))
                        if tok:
                            yield tok
                if buf:
                    tok = _parse_sse_line(buf.decode("utf-8", "replace"))
                    if tok:
                        yield tok
            finally:
                resp.release_conn()
            return

        req = urllib.request.Request(self.endpoint, data=raw_body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=max(self.timeout, 30.0)) as resp:
            for raw_line in resp:
                tok = _parse_sse_line(raw_line.decode("utf-8", "replace"))
                if tok:
                    yield tok

    def close(self) -> None:
        if self._httpx_client is not None:
            self._httpx_client.close()
        if self._urllib3_pool is not None:
            self._urllib3_pool.clear()


def generate_local_companion_reply(
    *,
    user_text: str,
    turn_count: int = 0,
) -> str:
    """Generate an expressive offline Momo reply whose own emotion is then clustered."""
    t = user_text.strip().lower()
    if any(k in t for k in ("可爱", "好看", "聪明", "厉害", "夸你", "真棒", "漂亮")):
        pool = [
            "哎呀突然这么夸我，怪不好意思的…被你夸得都要脸红了啦！",
            "哪、哪有你说的那么好啦，你再夸我我就要害羞捂脸了～",
        ]
    elif any(k in t for k in ("笨", "烦人", "滚", "讨厌你", "气死", "离谱", "过分", "受够")):
        pool = [
            "哼，这也太过分了吧！气鼓鼓，我站你这边一起吐槽出气！",
            "哼，怎么能这样说呢，真的太离谱了，气死我了！",
        ]
    elif any(k in t for k in ("通过", "开心", "太棒", "好消息", "赢了", "顺利", "哈哈", "拿到")):
        pool = [
            "太好啦！！真替你开心呀，好耶超棒的，快好好奖励一下自己～",
            "哈哈太棒啦！听完我都跟着雀跃起来了，快多给我讲讲细节！",
        ]
    elif any(k in t for k in ("想你", "喜欢你", "有你真好", "抱抱", "贴贴", "谢谢你", "陪我")):
        pool = [
            "听到你这么说心里暖暖的，抱抱你，我一直都在这里陪着你呀～",
            "贴贴～有你在我也很开心呢，乖啦随时想聊我都陪着你。",
        ]
    elif any(k in t for k in ("紧张", "担心", "来不及", "累", "加班", "发烧", "生病", "害怕", "慌", "崩溃")):
        pool = [
            "听着好心疼呀，你现在还好吗？先深呼吸别勉强自己，累了就歇一会儿吧。",
            "怎么这么让人担心呀，别一个人硬扛着，慢一点没关系的，我在呢。",
        ]
    elif any(k in t for k in ("难过", "想哭", "失落", "委屈", "孤单", "失败", "emo", "伤心")):
        pool = [
            "听起来好让人难过呀…唔，我也跟着心里空落落的，好遗憾呀，抱抱你。",
            "好让人委屈呀，叹气…不想强打精神也没关系，难过的时候我安静陪着你。",
        ]
    elif "?" in t or "？" in t or any(k in t for k in ("为什么", "居然", "猜猜", "怎么回事")):
        pool = [
            "诶？真的假的，后来怎么样了！哇居然还有这种事，快展开说说！",
            "让我想想哦，这件事还挺让人好奇的，为什么会这样呢？",
        ]
    else:
        pool = [
            "嗯嗯，我在听呢，那我们慢慢聊吧，今天还有什么有意思的事呀？",
            "好呀没问题，挺平和的节奏呢，随时想到什么都可以跟我说。",
        ]
    return pool[turn_count % len(pool)]


class LocalHeuristicProvider:
    """Zero-latency offline provider driven dynamically by the active ClusterTaxonomy.

    Allows testing the interactive demo, mood inertia, and live cluster editing
    immediately without requiring network access or an API key.
    """

    name = "local_heuristic"
    model = "local-heuristic-v1"

    _INTENSIFIERS = ("太", "超", "真", "好", "死了", "极了", "完全", "非常", "！", "!")
    _SHORT_NEUTRAL = {"嗯", "嗯嗯", "哦", "哦哦", "好", "好的", "行", "ok", "okay", "收到", "知道", "行吧", "嗯哼"}

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        text: str,
        taxonomy: ClusterTaxonomy,
        history: Sequence[dict[str, str]] | None = None,
        max_tokens: int = 32,
    ) -> ProviderResponse:
        del system_prompt, user_prompt, history, max_tokens
        t0 = time.perf_counter()
        normalized = text.strip().lower()
        stripped_punct = normalized.strip("。.!！?？~～,， ")

        default_spec = taxonomy.get(taxonomy.default_cluster_id)

        if not stripped_punct or stripped_punct in self._SHORT_NEUTRAL:
            judgment = RawJudgment(
                cluster_id=default_spec.id,
                confidence=0.38,
                valence=default_spec.valence,
                arousal=default_spec.arousal,
                parse_status="heuristic",
                raw_text=json.dumps({"c": default_spec.id, "p": 0.38}, ensure_ascii=False),
            )
        else:
            best_spec = default_spec
            best_score = 0.0

            for spec in taxonomy.clusters:
                score = 0.0
                for kw in spec.keywords:
                    k = kw.strip().lower()
                    if k and k in normalized:
                        score += 2.2 + min(len(k), 4) * 0.25
                for alias in spec.aliases:
                    a = alias.strip().lower()
                    if len(a) >= 2 and a in normalized:
                        score += 1.6
                if spec.label.lower() in normalized:
                    score += 1.8
                for ex in spec.examples:
                    ex_low = ex.strip().lower()
                    if ex_low and ex_low == normalized:
                        score += 4.0

                if spec.id == default_spec.id and score > 0:
                    score *= 0.65

                if score > best_score:
                    best_score = score
                    best_spec = spec

            if best_score <= 0.0:
                if "？" in text or "?" in text:
                    cid, _ = taxonomy.resolve_id("curious")
                    if cid:
                        best_spec = taxonomy.get(cid)
                        confidence = 0.56
                    else:
                        confidence = 0.42
                else:
                    confidence = 0.42
            else:
                intensifier_boost = 0.08 if any(tok in text for tok in self._INTENSIFIERS) else 0.0
                confidence = min(0.96, 0.58 + best_score * 0.09 + intensifier_boost)

            valence = round(
                default_spec.valence * (1.0 - confidence) + best_spec.valence * confidence,
                3,
            )
            arousal = round(
                default_spec.arousal * (1.0 - confidence) + best_spec.arousal * confidence,
                3,
            )
            judgment = RawJudgment(
                cluster_id=best_spec.id,
                confidence=round(confidence, 3),
                valence=valence,
                arousal=arousal,
                parse_status="heuristic",
                raw_text=json.dumps(
                    {"c": best_spec.id, "p": round(confidence, 3), "v": valence, "a": arousal},
                    ensure_ascii=False,
                ),
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ProviderResponse(
            content=judgment.raw_text,
            latency_ms=latency_ms,
            usage=TokenUsage(),
            model=self.model,
            provider_name=self.name,
            direct_judgment=judgment,
        )

    def warmup(self, *, system_prompt: str, taxonomy: ClusterTaxonomy) -> dict[str, Any]:
        del system_prompt, taxonomy
        return {
            "ok": True,
            "provider": self.name,
            "model": self.model,
            "latency_ms": 0.1,
            "cached_tokens": 0,
            "raw_content": "local_ready",
        }

    def close(self) -> None:
        return None
