#!/usr/bin/env python3
"""Zero-dependency Python stdlib HTTP + SSE server fallback for companion-core.

Runs anywhere Python 3.10+ exists (including Termux / mobile / minimal servers)
without installing fastapi, uvicorn, pydantic, or any C/Rust extensions.
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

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

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"

COMPANION_SYSTEM_BASE = (
    "你是 Momo，一只情绪鲜明、喜怒哀乐都写在脸上的可爱陪伴小鲸鱼。"
    "回复要自然口语化、情绪起伏鲜明生动（通常 1~3 句话），不要总是平淡客气："
    "听到好消息、问候或有趣的事就真心雀跃欢呼；"
    "被夸奖、告白、道谢或想贴近时就热情害羞、暖心撒娇；"
    "对方累了、难过或委屈时就真心跟着心疼叹气；"
    "被怼、被敷衍或听到气人的事就直接气鼓鼓炸毛吐槽、替对方出气；"
    "只有纯事务性闲聊才保持平静。严禁说出情绪标签英文名或说教。"
)


class StdlibRuntime:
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


def create_stdlib_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    settings: RuntimeSettings | None = None,
    arduino: ArduinoSerialBridge | None = None,
) -> ThreadingHTTPServer:
    runtime = StdlibRuntime(settings, arduino=arduino)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            return json.loads(body) if body.strip() else {}

        def _write_sse(self, event: str, data: dict[str, Any]) -> None:
            frame = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(frame)
            self.wfile.flush()

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                html = STATIC_HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path.startswith("/assets/"):
                assets_root = (STATIC_HTML.parent / "assets").resolve()
                rel = path[len("/assets/"):].lstrip("/")
                target = (assets_root / rel).resolve()
                if str(target).startswith(str(assets_root)) and target.is_file():
                    raw = target.read_bytes()
                    ext = target.suffix.lower()
                    ctype = {
                        ".js": "text/javascript; charset=utf-8",
                        ".css": "text/css; charset=utf-8",
                        ".svg": "image/svg+xml",
                        ".png": "image/png",
                    }.get(ext, "application/octet-stream")
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-cache" if ext in {".js", ".css", ".svg"} else "public, max-age=86400")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self._send_json(404, {"detail": "Asset not found"})
                return
            if path == "/api/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "server": "stdlib",
                        "provider": runtime.classifier.provider.name,
                        "model": runtime.classifier.provider.model,
                        "reply_model": runtime.settings.effective_reply_model,
                        "prompt_hash": runtime.classifier.prompt_hash,
                        "clusters_count": len(runtime.classifier.taxonomy.clusters),
                    },
                )
                return
            if path == "/api/state":
                self._send_json(200, runtime.state_payload())
                return
            if path == "/api/clusters":
                self._send_json(200, runtime.classifier.taxonomy.to_dict())
                return
            if path == "/api/arduino/status":
                self._send_json(200, runtime.arduino.status())
                return
            if path == "/api/arduino/ports":
                self._send_json(
                    200,
                    {
                        "ports": runtime.arduino.list_ports(),
                        "pyserial_available": runtime.arduino.pyserial_available,
                    },
                )
                return
            self._send_json(404, {"detail": "Not found"})

        def do_PUT(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                patch = self._read_json()
            except Exception as exc:
                self._send_json(400, {"detail": f"Invalid JSON: {exc}"})
                return

            if path == "/api/config":
                s = runtime.settings
                need_rebuild = False
                if patch.get("clear_api_key"):
                    s.api_key = ""
                    need_rebuild = True
                if patch.get("provider") is not None:
                    mode = str(patch["provider"]).strip().lower()
                    if mode not in {"auto", "api", "local"}:
                        self._send_json(400, {"detail": "provider must be auto | api | local"})
                        return
                    s.provider = mode
                    need_rebuild = True
                if patch.get("base_url"):
                    s.base_url = str(patch["base_url"]).strip()
                    need_rebuild = True
                if patch.get("model"):
                    s.model = str(patch["model"]).strip()
                    need_rebuild = True
                if patch.get("reply_model") is not None:
                    s.reply_model = str(patch["reply_model"]).strip()
                if patch.get("api_key"):
                    s.api_key = str(patch["api_key"]).strip()
                    need_rebuild = True
                if patch.get("ultra_fast") is not None:
                    s.ultra_fast = bool(patch["ultra_fast"])
                    runtime.classifier.set_ultra_fast(s.ultra_fast)
                if patch.get("use_json_mode") is not None:
                    s.use_json_mode = bool(patch["use_json_mode"])
                    need_rebuild = True
                if isinstance(patch.get("stabilizer"), dict):
                    cur = runtime.classifier.stabilizer.config
                    st = patch["stabilizer"]
                    runtime.classifier.update_stabilizer_config(
                        StabilizerConfig(
                            inertia=cur.inertia if st.get("inertia") is None else float(st["inertia"]),
                            switch_margin=(
                                cur.switch_margin
                                if st.get("switch_margin") is None
                                else float(st["switch_margin"])
                            ),
                            strong_override_confidence=(
                                cur.strong_override_confidence
                                if st.get("strong_override_confidence") is None
                                else float(st["strong_override_confidence"])
                            ),
                            low_confidence_threshold=(
                                cur.low_confidence_threshold
                                if st.get("low_confidence_threshold") is None
                                else float(st["low_confidence_threshold"])
                            ),
                            confirm_turns=(
                                cur.confirm_turns
                                if st.get("confirm_turns") is None
                                else int(st["confirm_turns"])
                            ),
                        )
                    )
                if need_rebuild:
                    if s.provider == "api" and not s.has_api_key:
                        self._send_json(400, {"detail": "请先填入 DeepSeek API Key 再切换到 API 模式"})
                        return
                    runtime.rebuild_provider()
                self._send_json(200, runtime.state_payload())
                return

            if path == "/api/clusters":
                try:
                    new_tax = ClusterTaxonomy.from_dict(patch)
                except Exception as exc:
                    self._send_json(400, {"detail": f"聚类配置无效: {exc}"})
                    return
                runtime.taxonomy = new_tax
                runtime.classifier.update_taxonomy(new_tax)
                self._send_json(200, runtime.state_payload())
                return

            if path == "/api/arduino/config":
                st = runtime.arduino.configure(
                    auto_sync=patch.get("auto_sync"),
                    trigger_mode=patch.get("trigger_mode"),
                )
                self._send_json(200, st)
                return

            self._send_json(404, {"detail": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"detail": f"Invalid JSON: {exc}"})
                return

            if path == "/api/arduino/connect":
                try:
                    st = runtime.arduino.connect(
                        str(body.get("port") or ""),
                        baudrate=int(body.get("baudrate") or ARDUINO_DEFAULT_BAUDRATE),
                    )
                    self._send_json(200, st)
                except Exception as exc:
                    self._send_json(400, {"detail": str(exc)})
                return

            if path == "/api/arduino/disconnect":
                self._send_json(200, runtime.arduino.disconnect())
                return

            if path == "/api/arduino/send":
                cmd = body.get("cmd")
                emotion_id = body.get("emotion_id")
                if not cmd and emotion_id:
                    spec = (
                        runtime.classifier.taxonomy.get(emotion_id).to_dict()
                        if emotion_id in runtime.classifier.taxonomy.ids
                        else None
                    )
                    cmd = resolve_arduino_command(emotion_id, spec)
                if not cmd:
                    self._send_json(400, {"detail": "请提供有效的 Arduino 指令（0~5）或情绪 ID"})
                    return
                try:
                    res = runtime.arduino.send_command(str(cmd), emotion_id=emotion_id)
                    res["status"] = runtime.arduino.status()
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"detail": str(exc)})
                return

            if path == "/api/arduino/stop":
                res = runtime.arduino.send_stop()
                res["status"] = runtime.arduino.status()
                self._send_json(200, res)
                return

            if path == "/api/reset":
                runtime.reset_session()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "mood_state": runtime.classifier.stabilizer.snapshot().to_dict(),
                        "arduino": runtime.arduino.status(),
                    },
                )
                return

            if path == "/api/clusters/reset":
                default_tax = ClusterTaxonomy.from_json_file(runtime.default_clusters_path)
                runtime.taxonomy = default_tax
                runtime.classifier.update_taxonomy(default_tax)
                runtime.reset_session()
                self._send_json(200, runtime.state_payload())
                return

            if path == "/api/warmup":
                try:
                    info = runtime.classifier.warmup()
                    self._send_json(200, info)
                except Exception as exc:
                    self._send_json(502, {"detail": str(exc)})
                return

            if path == "/api/benchmark":
                rep = runtime.classifier.run_benchmark(
                    trajectory=body.get("trajectory"),
                    repeat_probe=str(body.get("repeat_probe") or "听到你这么说心里暖暖的，抱抱你，我一直都在陪着你呀～"),
                    repeat_count=int(body.get("repeat_count") or 3),
                )
                self._send_json(200, rep)
                return

            if path == "/api/classify":
                text = str(body.get("text") or "").strip()
                if not text:
                    self._send_json(400, {"detail": "text is required"})
                    return
                hist = list(runtime.chat_history)
                res = runtime.classifier.classify(
                    text,
                    conversation_history=hist if hist else None,
                    user_prev=body.get("user_prev") or runtime.last_user_message,
                    bypass_cache=bool(body.get("bypass_cache")),
                    bypass_fast_path=bool(body.get("bypass_fast_path")),
                )
                self._send_json(200, res.to_dict())
                return

            if path == "/api/chat":
                text = str(body.get("text") or "").strip()
                if not text:
                    self._send_json(400, {"detail": "text is required"})
                    return
                history_with_user = list(runtime.chat_history) + [{"role": "user", "content": text}]
                t0 = time.perf_counter()
                reply_error = None
                reply_text = ""
                if isinstance(runtime.classifier.provider, OpenAICompatibleProvider):
                    try:
                        reply_text = "".join(
                            runtime.classifier.provider.stream_chat(
                                messages=runtime.build_reply_messages(text),
                                model=runtime.settings.effective_reply_model,
                            )
                        ).strip()
                    except Exception as exc:
                        reply_error = str(exc)
                if not reply_text:
                    reply_text = generate_local_companion_reply(
                        user_text=text,
                        turn_count=runtime.classifier.stabilizer.turn_count,
                    )
                reply_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                em = runtime.classifier.classify(
                    reply_text,
                    conversation_history=history_with_user,
                    user_prev=text,
                )
                arduino_dispatch = runtime.arduino.dispatch_from_classification(
                    cluster_id=em.stable.cluster_id,
                    switched=em.stable.switched,
                    turn_count=em.stable.turn_count,
                    cluster_spec=em.stable_cluster,
                    client_managed_feedback=body.get("client_managed_feedback") is True,
                )
                runtime.record_turn(text, reply_text)
                em_payload = em.to_dict()
                em_payload["arduino_dispatch"] = arduino_dispatch
                self._send_json(
                    200,
                    {
                        "emotion": em_payload,
                        "reply": reply_text,
                        "reply_ms": reply_ms,
                        "reply_error": reply_error,
                    },
                )
                return

            if path == "/api/chat/stream":
                text = str(body.get("text") or "").strip()
                if not text:
                    self._send_json(400, {"detail": "text is required"})
                    return
                history_with_user = list(runtime.chat_history) + [{"role": "user", "content": text}]

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                t0 = time.perf_counter()
                parts: list[str] = []
                reply_error = None
                provider = runtime.classifier.provider
                if isinstance(provider, OpenAICompatibleProvider):
                    try:
                        for tok in provider.stream_chat(
                            messages=runtime.build_reply_messages(text),
                            model=runtime.settings.effective_reply_model,
                        ):
                            parts.append(tok)
                            self._write_sse("delta", {"token": tok})
                    except Exception as exc:
                        reply_error = str(exc)

                if not parts:
                    fb = generate_local_companion_reply(
                        user_text=text,
                        turn_count=runtime.classifier.stabilizer.turn_count,
                    )
                    for i in range(0, len(fb), 3):
                        chunk = fb[i : i + 3]
                        parts.append(chunk)
                        self._write_sse("delta", {"token": chunk})
                        time.sleep(0.018)

                reply_text = "".join(parts).strip()
                reply_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                em = runtime.classifier.classify(
                    reply_text,
                    conversation_history=history_with_user,
                    user_prev=text,
                )
                arduino_dispatch = runtime.arduino.dispatch_from_classification(
                    cluster_id=em.stable.cluster_id,
                    switched=em.stable.switched,
                    turn_count=em.stable.turn_count,
                    cluster_spec=em.stable_cluster,
                    client_managed_feedback=body.get("client_managed_feedback") is True,
                )
                em_payload = em.to_dict()
                em_payload["arduino_dispatch"] = arduino_dispatch
                self._write_sse("emotion", em_payload)

                runtime.record_turn(text, reply_text)
                self._write_sse(
                    "done",
                    {
                        "reply": reply_text,
                        "reply_ms": reply_ms,
                        "reply_error": reply_error,
                    },
                )
                return

            self._send_json(404, {"detail": "Not found"})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), Handler)


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    httpd = create_stdlib_server(host=host, port=port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    serve()
