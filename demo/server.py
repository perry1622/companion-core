#!/usr/bin/env python3
"""Lightweight FastAPI HTTP API + blush frosted-glass Companion Chat UI for companion-core."""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import anyio  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from companion_core import (  # noqa: E402
    ClusterTaxonomy,
    EmotionClassifier,
    LocalHeuristicProvider,
    OpenAICompatibleProvider,
    RuntimeSettings,
    StabilizerConfig,
)
from companion_core.emotion import generate_local_companion_reply  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"

COMPANION_SYSTEM_BASE = (
    "你是 Momo，一个温柔、真实、细腻的轻量情绪陪伴伙伴。"
    "回复要自然口语化、简短有温度（通常 1~3 句话），不要机械复述情绪标签，不要说教或列出长篇条目。"
    "你会根据系统提供的实时稳定情绪状态，柔和地调整共情方式与说话节奏。"
)


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    assistant_prev: str | None = None
    bypass_cache: bool = False
    bypass_fast_path: bool = False


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    bypass_cache: bool = False
    bypass_fast_path: bool = False


class StabilizerPatch(BaseModel):
    inertia: float | None = None
    switch_margin: float | None = None
    strong_override_confidence: float | None = None
    low_confidence_threshold: float | None = None
    confirm_turns: int | None = None
    half_life_seconds: float | None = None


class RuntimeConfigPatch(BaseModel):
    provider: str | None = None  # auto | api | local
    base_url: str | None = None
    model: str | None = None
    reply_model: str | None = None
    api_key: str | None = None
    clear_api_key: bool = False
    timeout: float | None = None
    ultra_fast: bool | None = None
    use_json_mode: bool | None = None
    extra_body: dict[str, Any] | None = None
    stabilizer: StabilizerPatch | None = None


class BenchmarkRequest(BaseModel):
    trajectory: list[str] | None = None
    repeat_probe: str = "明天就要面试了，好紧张怕发挥不好"
    repeat_count: int = Field(default=3, ge=1, le=10)


class DemoRuntime:
    """Holds live settings, EmotionClassifier, and lightweight conversation history."""

    def __init__(self, settings: RuntimeSettings | None = None) -> None:
        self.settings = settings or RuntimeSettings.from_env()
        self.default_clusters_path = self.settings.clusters_path
        self.taxonomy = ClusterTaxonomy.from_json_file(self.default_clusters_path)
        self.classifier = EmotionClassifier.from_settings(self.settings, taxonomy=self.taxonomy)
        self.chat_history: deque[dict[str, str]] = deque(maxlen=60)
        self.last_assistant_message: str | None = None

    def rebuild_provider(self) -> None:
        if self.settings.effective_provider == "api" and self.settings.has_api_key:
            provider = OpenAICompatibleProvider(
                base_url=self.settings.base_url,
                api_key=self.settings.api_key,
                model=self.settings.model,
                timeout=self.settings.timeout,
                use_json_mode=self.settings.use_json_mode,
                extra_body=self.settings.extra_body,
            )
        else:
            provider = LocalHeuristicProvider()
        self.classifier.set_provider(provider)
        self.classifier.set_ultra_fast(self.settings.ultra_fast)

    def reset_session(self) -> None:
        self.classifier.reset()
        self.chat_history.clear()
        self.last_assistant_message = None

    def build_reply_messages(self, user_text: str, mood_directive: str) -> list[dict[str, str]]:
        # Keep system prompt static and append mood directive on the latest turn
        # so the entire conversation prefix hits provider KV Prefix Cache!
        messages: list[dict[str, str]] = [{"role": "system", "content": COMPANION_SYSTEM_BASE}]
        for msg in self.chat_history:
            messages.append(msg)
        messages.append({"role": "user", "content": f"{user_text}\n\n{mood_directive}"})
        return messages

    def record_turn(self, user_text: str, assistant_reply: str) -> None:
        self.chat_history.append({"role": "user", "content": user_text})
        self.chat_history.append({"role": "assistant", "content": assistant_reply})
        self.last_assistant_message = assistant_reply

    def state_payload(self) -> dict[str, Any]:
        return {
            "provider": self.classifier.provider.name,
            "model": self.classifier.provider.model,
            "reply_model": self.settings.effective_reply_model,
            "prompt_hash": self.classifier.prompt_hash,
            "system_prompt": self.classifier.system_prompt,
            "settings": self.settings.public_dict(),
            "stabilizer_config": self.classifier.stabilizer.config.to_dict(),
            "mood_state": self.classifier.stabilizer.snapshot().to_dict(),
            "taxonomy": self.classifier.taxonomy.to_dict(),
        }


def _sse_frame(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(settings: RuntimeSettings | None = None) -> FastAPI:
    runtime = DemoRuntime(settings)
    app = FastAPI(title="companion-core · Momo Emotion Companion", version="0.1.0")
    app.state.runtime = runtime

    @app.get("/", response_class=HTMLResponse)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "provider": runtime.classifier.provider.name,
            "model": runtime.classifier.provider.model,
            "reply_model": runtime.settings.effective_reply_model,
            "prompt_hash": runtime.classifier.prompt_hash,
            "clusters_count": len(runtime.classifier.taxonomy.clusters),
        }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return runtime.state_payload()

    @app.post("/api/classify")
    async def classify(req: ClassifyRequest) -> dict[str, Any]:
        history_snapshot = list(runtime.chat_history)
        prev = req.assistant_prev if req.assistant_prev is not None else runtime.last_assistant_message
        result = await anyio.to_thread.run_sync(
            lambda: runtime.classifier.classify(
                req.text,
                conversation_history=history_snapshot if history_snapshot else None,
                assistant_prev=prev,
                bypass_cache=req.bypass_cache,
                bypass_fast_path=req.bypass_fast_path,
            )
        )
        return result.to_dict()

    @app.post("/api/chat")
    async def chat_once(req: ChatRequest) -> dict[str, Any]:
        cleaned = req.text.strip()
        history_snapshot = list(runtime.chat_history)
        emotion_res = await anyio.to_thread.run_sync(
            lambda: runtime.classifier.classify(
                cleaned,
                conversation_history=history_snapshot if history_snapshot else None,
                assistant_prev=runtime.last_assistant_message,
                bypass_cache=req.bypass_cache,
                bypass_fast_path=req.bypass_fast_path,
            )
        )

        t0 = time.perf_counter()
        reply_error: str | None = None
        provider = runtime.classifier.provider
        if isinstance(provider, OpenAICompatibleProvider):
            messages = runtime.build_reply_messages(cleaned, emotion_res.mood_directive)
            try:
                chunks = await anyio.to_thread.run_sync(
                    lambda: list(
                        provider.stream_chat(
                            messages=messages,
                            model=runtime.settings.effective_reply_model,
                        )
                    )
                )
                reply_text = "".join(chunks).strip()
            except Exception as exc:
                reply_error = str(exc)
                reply_text = ""
        else:
            reply_text = ""

        if not reply_text:
            reply_text = generate_local_companion_reply(
                text=cleaned,
                cluster_id=emotion_res.stable.cluster_id,
                cluster_label=emotion_res.stable_cluster["label"],
                switched=emotion_res.stable.switched,
                turn_count=emotion_res.stable.turn_count,
            )

        reply_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        runtime.record_turn(cleaned, reply_text)
        return {
            "emotion": emotion_res.to_dict(),
            "reply": reply_text,
            "reply_ms": reply_ms,
            "reply_error": reply_error,
        }

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        cleaned = req.text.strip()
        history_snapshot = list(runtime.chat_history)

        async def event_generator() -> AsyncIterator[str]:
            # Phase 1: Instant emotion clustering judgment (full history context, judging only latest turn!)
            emotion_res = await anyio.to_thread.run_sync(
                lambda: runtime.classifier.classify(
                    cleaned,
                    conversation_history=history_snapshot if history_snapshot else None,
                    assistant_prev=runtime.last_assistant_message,
                    bypass_cache=req.bypass_cache,
                    bypass_fast_path=req.bypass_fast_path,
                )
            )
            yield _sse_frame("emotion", emotion_res.to_dict())

            # Phase 2: Stream companion reply steered by the stabilized mood directive
            t_reply = time.perf_counter()
            provider = runtime.classifier.provider
            full_parts: list[str] = []
            reply_error: str | None = None

            if isinstance(provider, OpenAICompatibleProvider):
                messages = runtime.build_reply_messages(cleaned, emotion_res.mood_directive)
                token_q: queue.Queue[tuple[str, Any]] = queue.Queue()

                def _worker() -> None:
                    try:
                        for tok in provider.stream_chat(
                            messages=messages,
                            model=runtime.settings.effective_reply_model,
                        ):
                            token_q.put(("delta", tok))
                    except Exception as exc:
                        token_q.put(("error", str(exc)))
                    finally:
                        token_q.put(("eof", None))

                threading.Thread(target=_worker, daemon=True).start()

                while True:
                    kind, payload = await anyio.to_thread.run_sync(token_q.get)
                    if kind == "delta":
                        full_parts.append(payload)
                        yield _sse_frame("delta", {"token": payload})
                    elif kind == "error":
                        reply_error = payload
                    elif kind == "eof":
                        break

            # Graceful local companion reply when in offline mode or if reply API fails
            if not full_parts:
                fallback_reply = generate_local_companion_reply(
                    text=cleaned,
                    cluster_id=emotion_res.stable.cluster_id,
                    cluster_label=emotion_res.stable_cluster["label"],
                    switched=emotion_res.stable.switched,
                    turn_count=emotion_res.stable.turn_count,
                )
                step = 3
                for idx in range(0, len(fallback_reply), step):
                    piece = fallback_reply[idx : idx + step]
                    full_parts.append(piece)
                    yield _sse_frame("delta", {"token": piece})
                    await asyncio.sleep(0.018)

            reply_text = "".join(full_parts).strip()
            runtime.record_turn(cleaned, reply_text)
            reply_ms = round((time.perf_counter() - t_reply) * 1000.0, 2)
            yield _sse_frame(
                "done",
                {
                    "reply": reply_text,
                    "reply_ms": reply_ms,
                    "reply_error": reply_error,
                    "reply_model": (
                        runtime.settings.effective_reply_model
                        if isinstance(provider, OpenAICompatibleProvider) and not reply_error
                        else "local-companion"
                    ),
                },
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/reset")
    async def reset() -> dict[str, Any]:
        runtime.reset_session()
        return {"ok": True, "mood_state": runtime.classifier.stabilizer.snapshot().to_dict()}

    @app.post("/api/warmup")
    async def warmup() -> dict[str, Any]:
        try:
            info = await anyio.to_thread.run_sync(runtime.classifier.warmup)
            return info
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.put("/api/config")
    async def update_config(patch: RuntimeConfigPatch) -> dict[str, Any]:
        need_provider_rebuild = False
        s = runtime.settings

        if patch.clear_api_key:
            s.api_key = ""
            need_provider_rebuild = True
        if patch.provider is not None:
            mode = patch.provider.strip().lower()
            if mode not in {"auto", "api", "local"}:
                raise HTTPException(status_code=400, detail="provider must be auto | api | local")
            s.provider = mode
            need_provider_rebuild = True
        if patch.base_url is not None and patch.base_url.strip():
            s.base_url = patch.base_url.strip()
            need_provider_rebuild = True
        if patch.model is not None and patch.model.strip():
            s.model = patch.model.strip()
            need_provider_rebuild = True
        if patch.reply_model is not None:
            s.reply_model = patch.reply_model.strip()
        if patch.api_key is not None and patch.api_key.strip():
            s.api_key = patch.api_key.strip()
            need_provider_rebuild = True
        if patch.timeout is not None:
            s.timeout = max(1.0, float(patch.timeout))
            need_provider_rebuild = True
        if patch.use_json_mode is not None:
            s.use_json_mode = bool(patch.use_json_mode)
            need_provider_rebuild = True
        if patch.extra_body is not None:
            s.extra_body = dict(patch.extra_body)
            need_provider_rebuild = True
        if patch.ultra_fast is not None:
            s.ultra_fast = bool(patch.ultra_fast)
            runtime.classifier.set_ultra_fast(s.ultra_fast)

        if patch.stabilizer is not None:
            cur = runtime.classifier.stabilizer.config
            st = patch.stabilizer
            new_cfg = StabilizerConfig(
                inertia=cur.inertia if st.inertia is None else st.inertia,
                switch_margin=cur.switch_margin if st.switch_margin is None else st.switch_margin,
                strong_override_confidence=(
                    cur.strong_override_confidence
                    if st.strong_override_confidence is None
                    else st.strong_override_confidence
                ),
                low_confidence_threshold=(
                    cur.low_confidence_threshold
                    if st.low_confidence_threshold is None
                    else st.low_confidence_threshold
                ),
                confirm_turns=cur.confirm_turns if st.confirm_turns is None else st.confirm_turns,
                half_life_seconds=(
                    cur.half_life_seconds if st.half_life_seconds is None else st.half_life_seconds
                ),
            )
            runtime.classifier.update_stabilizer_config(new_cfg)

        if need_provider_rebuild:
            if s.provider == "api" and not s.has_api_key:
                raise HTTPException(status_code=400, detail="请先填入 DeepSeek API Key 再切换到 API 模式")
            runtime.rebuild_provider()

        return runtime.state_payload()

    @app.get("/api/clusters")
    async def get_clusters() -> dict[str, Any]:
        return runtime.classifier.taxonomy.to_dict()

    @app.put("/api/clusters")
    async def put_clusters(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            new_taxonomy = ClusterTaxonomy.from_dict(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"聚类配置无效: {exc}") from exc
        runtime.taxonomy = new_taxonomy
        runtime.classifier.update_taxonomy(new_taxonomy)
        return runtime.state_payload()

    @app.post("/api/clusters/reset")
    async def reset_clusters() -> dict[str, Any]:
        default_tax = ClusterTaxonomy.from_json_file(runtime.default_clusters_path)
        runtime.taxonomy = default_tax
        runtime.classifier.update_taxonomy(default_tax)
        runtime.reset_session()
        return runtime.state_payload()

    @app.post("/api/benchmark")
    async def benchmark(req: BenchmarkRequest) -> dict[str, Any]:
        return await anyio.to_thread.run_sync(
            lambda: runtime.classifier.run_benchmark(
                trajectory=req.trajectory,
                repeat_probe=req.repeat_probe,
                repeat_count=req.repeat_count,
            )
        )

    return app


app = create_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run companion-core Emotion Companion Web App")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
