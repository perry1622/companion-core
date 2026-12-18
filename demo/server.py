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
    ARDUINO_DEFAULT_BAUDRATE,
    ArduinoSerialBridge,
    ClusterTaxonomy,
    EmotionClassifier,
    LocalHeuristicProvider,
    OpenAICompatibleProvider,
    RuntimeSettings,
    StabilizerConfig,
    resolve_arduino_command,
)
from companion_core.emotion import generate_local_companion_reply  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"

COMPANION_SYSTEM_BASE = (
    "你是 Momo，一只情绪鲜明、喜怒哀乐都写在脸上的可爱陪伴小鲸鱼。"
    "回复要自然口语化、情绪起伏鲜明生动（通常 1~3 句话），不要总是平淡客气："
    "听到好消息、问候或有趣的事就真心雀跃欢呼；"
    "被夸奖、告白、道谢或想贴近时就热情害羞、暖心撒娇；"
    "对方累了、难过或委屈时就真心跟着心疼叹气；"
    "被怼、被敷衍或听到气人的事就直接气鼓鼓炸毛吐槽、替对方出气；"
    "只有纯事务性闲聊才保持平静。严禁说出情绪标签英文名或说教。"
)


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    user_prev: str | None = None
    bypass_cache: bool = False
    bypass_fast_path: bool = False


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    bypass_cache: bool = False
    bypass_fast_path: bool = False
    client_managed_feedback: bool = False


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
    repeat_probe: str = "听到你这么说心里暖暖的，抱抱你，我一直都在陪着你呀～"
    repeat_count: int = Field(default=3, ge=1, le=10)


class ArduinoConnectRequest(BaseModel):
    port: str = Field(..., min_length=1, max_length=200)
    baudrate: int = Field(default=ARDUINO_DEFAULT_BAUDRATE, ge=300, le=1000000)


class ArduinoSendRequest(BaseModel):
    cmd: str | None = None
    emotion_id: str | None = None


class ArduinoConfigPatch(BaseModel):
    auto_sync: bool | None = None
    trigger_mode: str | None = None  # on_switch | every_turn


class DemoRuntime:
    """Holds live settings, EmotionClassifier, Arduino serial bridge, and chat history."""

    def __init__(
        self,
        settings: RuntimeSettings | None = None,
        arduino: ArduinoSerialBridge | None = None,
    ) -> None:
        self.settings = settings or RuntimeSettings.from_env()
        self.default_clusters_path = self.settings.clusters_path
        self.taxonomy = ClusterTaxonomy.from_json_file(self.default_clusters_path)
        self.classifier = EmotionClassifier.from_settings(self.settings, taxonomy=self.taxonomy)
        self.arduino = arduino or ArduinoSerialBridge()
        self.chat_history: deque[dict[str, str]] = deque(maxlen=60)
        self.last_user_message: str | None = None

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
        self.last_user_message = None
        if self.arduino.connected:
            self.arduino.send_stop()

    def build_reply_messages(self, user_text: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [{"role": "system", "content": COMPANION_SYSTEM_BASE}]
        for msg in self.chat_history:
            messages.append(msg)
        messages.append({"role": "user", "content": user_text})
        return messages

    def record_turn(self, user_text: str, assistant_reply: str) -> None:
        self.chat_history.append({"role": "user", "content": user_text})
        self.chat_history.append({"role": "assistant", "content": assistant_reply})
        self.last_user_message = user_text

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
            "arduino": self.arduino.status(),
        }


def _sse_frame(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    settings: RuntimeSettings | None = None,
    arduino: ArduinoSerialBridge | None = None,
) -> FastAPI:
    runtime = DemoRuntime(settings, arduino=arduino)
    app = FastAPI(title="companion-core · Momo Emotion Companion", version="0.5.0")
    app.state.runtime = runtime

    @app.get("/", response_class=HTMLResponse)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/assets/{asset_path:path}")
    async def serve_asset(asset_path: str) -> FileResponse:
        assets_root = (STATIC_DIR / "assets").resolve()
        target = (assets_root / asset_path).resolve()
        if not str(target).startswith(str(assets_root)) or not target.is_file():
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(target, headers={"Cache-Control": "public, max-age=86400"})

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
        prev = req.user_prev if req.user_prev is not None else runtime.last_user_message
        result = await anyio.to_thread.run_sync(
            lambda: runtime.classifier.classify(
                req.text,
                conversation_history=history_snapshot if history_snapshot else None,
                user_prev=prev,
                bypass_cache=req.bypass_cache,
                bypass_fast_path=req.bypass_fast_path,
            )
        )
        return result.to_dict()

    @app.post("/api/chat")
    async def chat_once(req: ChatRequest) -> dict[str, Any]:
        cleaned = req.text.strip()
        history_with_user = list(runtime.chat_history) + [{"role": "user", "content": cleaned}]

        # Phase 1: Generate AI companion reply immediately
        t0 = time.perf_counter()
        reply_error: str | None = None
        provider = runtime.classifier.provider
        if isinstance(provider, OpenAICompatibleProvider):
            messages = runtime.build_reply_messages(cleaned)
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
                user_text=cleaned,
                turn_count=runtime.classifier.stabilizer.turn_count,
            )
        reply_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Phase 2: Immediately classify AI's own reply text with full conversation context
        emotion_res = await anyio.to_thread.run_sync(
            lambda: runtime.classifier.classify(
                reply_text,
                conversation_history=history_with_user,
                user_prev=cleaned,
                bypass_cache=req.bypass_cache,
                bypass_fast_path=req.bypass_fast_path,
            )
        )
        arduino_dispatch = await anyio.to_thread.run_sync(
            lambda: runtime.arduino.dispatch_from_classification(
                cluster_id=emotion_res.stable.cluster_id,
                switched=emotion_res.stable.switched,
                turn_count=emotion_res.stable.turn_count,
                cluster_spec=emotion_res.stable_cluster,
                client_managed_feedback=req.client_managed_feedback,
            )
        )

        runtime.record_turn(cleaned, reply_text)
        em_payload = emotion_res.to_dict()
        em_payload["arduino_dispatch"] = arduino_dispatch
        return {
            "emotion": em_payload,
            "reply": reply_text,
            "reply_ms": reply_ms,
            "reply_error": reply_error,
        }

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        cleaned = req.text.strip()
        history_with_user = list(runtime.chat_history) + [{"role": "user", "content": cleaned}]

        async def event_generator() -> AsyncIterator[str]:
            # Phase 1: Stream AI companion reply with zero pre-wait
            t_reply = time.perf_counter()
            provider = runtime.classifier.provider
            full_parts: list[str] = []
            reply_error: str | None = None

            if isinstance(provider, OpenAICompatibleProvider):
                messages = runtime.build_reply_messages(cleaned)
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

            if not full_parts:
                fallback_reply = generate_local_companion_reply(
                    user_text=cleaned,
                    turn_count=runtime.classifier.stabilizer.turn_count,
                )
                step = 3
                for idx in range(0, len(fallback_reply), step):
                    piece = fallback_reply[idx : idx + step]
                    full_parts.append(piece)
                    yield _sse_frame("delta", {"token": piece})
                    await asyncio.sleep(0.018)

            reply_text = "".join(full_parts).strip()
            reply_ms = round((time.perf_counter() - t_reply) * 1000.0, 2)

            # Phase 2: Immediately classify AI's reply text with full context
            emotion_res = await anyio.to_thread.run_sync(
                lambda: runtime.classifier.classify(
                    reply_text,
                    conversation_history=history_with_user,
                    user_prev=cleaned,
                    bypass_cache=req.bypass_cache,
                    bypass_fast_path=req.bypass_fast_path,
                )
            )
            arduino_dispatch = await anyio.to_thread.run_sync(
                lambda: runtime.arduino.dispatch_from_classification(
                    cluster_id=emotion_res.stable.cluster_id,
                    switched=emotion_res.stable.switched,
                    turn_count=emotion_res.stable.turn_count,
                    cluster_spec=emotion_res.stable_cluster,
                    client_managed_feedback=req.client_managed_feedback,
                )
            )
            em_payload = emotion_res.to_dict()
            em_payload["arduino_dispatch"] = arduino_dispatch
            yield _sse_frame("emotion", em_payload)

            runtime.record_turn(cleaned, reply_text)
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

    @app.get("/api/arduino/status")
    async def arduino_status() -> dict[str, Any]:
        return runtime.arduino.status()

    @app.get("/api/arduino/ports")
    async def arduino_ports() -> dict[str, Any]:
        ports = await anyio.to_thread.run_sync(runtime.arduino.list_ports)
        return {"ports": ports, "pyserial_available": runtime.arduino.pyserial_available}

    @app.post("/api/arduino/connect")
    async def arduino_connect(req: ArduinoConnectRequest) -> dict[str, Any]:
        try:
            return await anyio.to_thread.run_sync(
                lambda: runtime.arduino.connect(req.port, baudrate=req.baudrate)
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arduino/disconnect")
    async def arduino_disconnect() -> dict[str, Any]:
        return await anyio.to_thread.run_sync(runtime.arduino.disconnect)

    @app.put("/api/arduino/config")
    async def arduino_config(patch: ArduinoConfigPatch) -> dict[str, Any]:
        return runtime.arduino.configure(auto_sync=patch.auto_sync, trigger_mode=patch.trigger_mode)

    @app.post("/api/arduino/send")
    async def arduino_send(req: ArduinoSendRequest) -> dict[str, Any]:
        cmd = req.cmd
        if not cmd and req.emotion_id:
            spec = runtime.classifier.taxonomy.get(req.emotion_id).to_dict() if req.emotion_id in runtime.classifier.taxonomy.ids else None
            cmd = resolve_arduino_command(req.emotion_id, spec)
        if not cmd:
            raise HTTPException(status_code=400, detail="请提供有效的 Arduino 指令（0~5）或情绪 ID")
        try:
            res = await anyio.to_thread.run_sync(
                lambda: runtime.arduino.send_command(cmd, emotion_id=req.emotion_id)
            )
            res["status"] = runtime.arduino.status()
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arduino/stop")
    async def arduino_stop() -> dict[str, Any]:
        res = await anyio.to_thread.run_sync(runtime.arduino.send_stop)
        res["status"] = runtime.arduino.status()
        return res

    @app.post("/api/reset")
    async def reset() -> dict[str, Any]:
        runtime.reset_session()
        return {
            "ok": True,
            "mood_state": runtime.classifier.stabilizer.snapshot().to_dict(),
            "arduino": runtime.arduino.status(),
        }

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
