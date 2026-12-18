"""End-to-end tests for companion-core 5-emotion Arduino-aligned clustering, mood inertia, serial linkage, and API demo."""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from companion_core import (  # noqa: E402
    ARDUINO_EMOTION_COMMANDS,
    ArduinoSerialBridge,
    ClusterTaxonomy,
    DEFAULT_MODEL,
    EmotionClassifier,
    LocalHeuristicProvider,
    MoodInertiaStabilizer,
    OpenAICompatibleProvider,
    RawJudgment,
    RuntimeSettings,
    StabilizerConfig,
    resolve_arduino_command,
)
from companion_core.emotion.parser import parse_llm_output  # noqa: E402
from companion_core.emotion.prompt import build_system_prompt, prompt_fingerprint  # noqa: E402

DEFAULT_CLUSTERS = ROOT / "configs" / "default_clusters.json"


class _FakeSerialPort:
    """In-memory stand-in for serial.Serial used to test Arduino UNO R3 protocol."""

    def __init__(self, port: str, baudrate: int, timeout: float = 0.2) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.is_open = True
        self.written: list[bytes] = []
        self._rx: queue.Queue[bytes] = queue.Queue()
        self._rx.put(b"1=JOY 2=WARMTH 3=CALM 4=SADNESS 5=ANGER\r\n")

    def write(self, data: bytes) -> int:
        self.written.append(bytes(data))
        cmd = data.decode("ascii", errors="ignore").strip()
        if cmd in {"0", "1", "2", "3", "4", "5"}:
            self._rx.put(f"VENT / pending mode: {cmd}\r\n".encode("ascii"))
        return len(data)

    def flush(self) -> None:
        return None

    def readline(self) -> bytes:
        if not self.is_open:
            return b""
        try:
            return self._rx.get(timeout=0.05)
        except queue.Empty:
            return b""

    def close(self) -> None:
        self.is_open = False


class TestTaxonomyAndParser(unittest.TestCase):
    def setUp(self) -> None:
        self.taxonomy = ClusterTaxonomy.from_json_file(DEFAULT_CLUSTERS)

    def test_default_model_constant(self) -> None:
        self.assertEqual(DEFAULT_MODEL, "deepseek-chat")

    def test_default_taxonomy_matches_five_arduino_modes(self) -> None:
        self.assertEqual(self.taxonomy.ids, ["joy", "warmth", "calm", "sadness", "anger"])
        self.assertEqual(self.taxonomy.default_cluster_id, "calm")
        for cid, expected_cmd in ARDUINO_EMOTION_COMMANDS.items():
            self.assertEqual(self.taxonomy.get(cid).arduino_cmd, expected_cmd)

    def test_alias_and_exact_resolution(self) -> None:
        self.assertEqual(self.taxonomy.resolve_id("warmth"), ("warmth", "exact"))
        self.assertEqual(self.taxonomy.resolve_id("害羞"), ("warmth", "alias"))
        self.assertEqual(self.taxonomy.resolve_id("happy"), ("joy", "alias"))
        self.assertEqual(self.taxonomy.resolve_id("joy (开心喜悦)"), ("joy", "substring"))
        self.assertEqual(self.taxonomy.resolve_id("unknown_xyz"), (None, "miss"))

    def test_parser_handles_ultra_fast_json(self) -> None:
        raw = parse_llm_output('{"c":"sadness","p":0.9}', self.taxonomy)
        self.assertEqual(raw.cluster_id, "sadness")
        self.assertEqual(raw.parse_status, "exact")
        self.assertAlmostEqual(raw.confidence, 0.9, places=3)
        self.assertLess(raw.valence, 0.0)

    def test_parser_strips_think_and_fences_and_aliases(self) -> None:
        messy = '<think>AI reply is angry</think>\n```json\n{"cluster":"生气","confidence":0.88,"v":-0.7,"a":0.85}\n```'
        raw = parse_llm_output(messy, self.taxonomy)
        self.assertEqual(raw.cluster_id, "anger")
        self.assertEqual(raw.parse_status, "alias")
        self.assertAlmostEqual(raw.confidence, 0.88, places=3)

    def test_parser_safe_fallback_on_garbage(self) -> None:
        raw = parse_llm_output("completely invalid unparsable response", self.taxonomy)
        self.assertEqual(raw.cluster_id, "calm")
        self.assertEqual(raw.parse_status, "fallback")
        self.assertLess(raw.confidence, 0.45)

    def test_static_prompt_hash_is_deterministic(self) -> None:
        p1 = build_system_prompt(self.taxonomy, ultra_fast=True)
        p2 = build_system_prompt(self.taxonomy, ultra_fast=True)
        self.assertEqual(p1, p2)
        self.assertIn("待判定AI最新回复", p1)
        self.assertEqual(prompt_fingerprint(p1), prompt_fingerprint(p2))


class TestMoodInertiaStabilizer(unittest.TestCase):
    def setUp(self) -> None:
        self.taxonomy = ClusterTaxonomy.from_json_file(DEFAULT_CLUSTERS)
        self.stabilizer = MoodInertiaStabilizer(self.taxonomy, StabilizerConfig())

    def test_initial_turn_adopts_clear_emotion_immediately(self) -> None:
        s1 = self.stabilizer.update(RawJudgment("sadness", 0.82, -0.72, 0.28), now=100.0)
        self.assertEqual(s1.cluster_id, "sadness")
        self.assertTrue(s1.switched)
        self.assertEqual(s1.switch_reason, "initial_turn")

    def test_low_confidence_backchannel_does_not_cause_jitter(self) -> None:
        self.stabilizer.update(RawJudgment("sadness", 0.85, -0.72, 0.28), now=100.0)
        s2 = self.stabilizer.update(RawJudgment("calm", 0.36, 0.1, 0.25), now=102.0)
        self.assertEqual(s2.cluster_id, "sadness")
        self.assertFalse(s2.switched)
        self.assertEqual(s2.switch_reason, "hold_low_conf")

    def test_strong_signal_overrides_immediately(self) -> None:
        self.stabilizer.update(RawJudgment("sadness", 0.85, -0.72, 0.28), now=100.0)
        s2 = self.stabilizer.update(RawJudgment("joy", 0.93, 0.88, 0.78), now=105.0)
        self.assertEqual(s2.cluster_id, "joy")
        self.assertTrue(s2.switched)
        self.assertEqual(s2.switch_reason, "strong_override")

    def test_gentle_shift_requires_confirmation_then_switches(self) -> None:
        self.stabilizer.update(RawJudgment("joy", 0.90, 0.88, 0.78), now=100.0)
        s2 = self.stabilizer.update(RawJudgment("warmth", 0.58, 0.82, 0.48), now=103.0)
        self.assertEqual(s2.cluster_id, "joy")
        self.assertFalse(s2.switched)
        self.assertEqual(s2.pending_cluster_id, "warmth")
        self.assertEqual(s2.pending_streak, 1)

        s3 = self.stabilizer.update(RawJudgment("warmth", 0.62, 0.82, 0.48), now=106.0)
        self.assertEqual(s3.cluster_id, "warmth")
        self.assertTrue(s3.switched)
        self.assertIn(s3.switch_reason, {"confirmed_shift", "score_margin"})

    def test_truncated_think_and_partial_json_rescue(self) -> None:
        partial = '<think>分析中</think> {"c":"warmth","p":0.92'
        raw = parse_llm_output(partial, self.taxonomy)
        self.assertEqual(raw.cluster_id, "warmth")
        self.assertAlmostEqual(raw.confidence, 0.92, places=2)

    def test_empty_llm_output_rescued_by_heuristic(self) -> None:
        class _EmptyProvider:
            name = "stub_empty"
            model = "stub-empty"

            def complete(self, **kwargs: Any) -> Any:
                from companion_core.emotion.providers import ProviderResponse
                from companion_core.emotion.schema import TokenUsage

                return ProviderResponse(
                    content="<think>cut off before closing",
                    latency_ms=12.0,
                    usage=TokenUsage(),
                    model=self.model,
                    provider_name=self.name,
                )

            def warmup(self, **kwargs: Any) -> dict[str, Any]:
                return {"ok": True}

            def close(self) -> None:
                return None

        clf = EmotionClassifier(self.taxonomy, _EmptyProvider())
        clf.classify("听着好心疼好难过呀…累坏了吧先歇一会儿")
        res = clf.classify("欸？！突然这么直接…（脸有点热）谢谢你这么说呀，我心里暖暖的～")
        self.assertEqual(res.raw.parse_status, "heuristic_fallback")
        self.assertEqual(res.raw.cluster_id, "warmth")
        self.assertEqual(res.stable.cluster_id, "warmth")
        self.assertTrue(res.stable.switched)

    def test_hot_reload_taxonomy_preserves_valid_scores(self) -> None:
        self.stabilizer.update(RawJudgment("joy", 0.90, 0.88, 0.78), now=100.0)
        custom = ClusterTaxonomy.from_dict(
            {
                "default_cluster_id": "calm",
                "clusters": [
                    {"id": "calm", "label": "平静", "description": "平稳"},
                    {"id": "joy", "label": "喜悦", "description": "开心"},
                    {"id": "playful", "label": "调皮", "description": "俏皮"},
                ],
            }
        )
        self.stabilizer.sync_taxonomy(custom)
        self.assertEqual(self.stabilizer.active_cluster_id, "joy")
        self.assertIn("playful", self.stabilizer.scores)
        self.assertAlmostEqual(sum(self.stabilizer.scores.values()), 1.0, places=4)


class TestArduinoSerialBridgeAndLinkage(unittest.TestCase):
    def test_client_managed_feedback_never_dispatches_before_window_completes(self) -> None:
        port = _FakeSerialPort("COM3", 9600, 0.2)
        bridge = ArduinoSerialBridge(serial_factory=lambda *args: port, reset_wait_s=0.0)
        try:
            bridge.connect("COM3")
            bridge.configure(trigger_mode="every_turn")
            for turn in range(1, 5):
                result = bridge.dispatch_from_classification(
                    cluster_id="anger", switched=True, turn_count=turn, client_managed_feedback=True
                )
                self.assertEqual(result["reason"], "client_managed_feedback")
                self.assertFalse(result["sent"])
            self.assertEqual(port.written, [])
            bridge.send_command("4", emotion_id="sadness")
            self.assertEqual(port.written, [b"4\n"])
        finally:
            bridge.disconnect()

    def test_first_calm_reply_runs_breathing_once(self) -> None:
        bridge = ArduinoSerialBridge(serial_factory=_FakeSerialPort, reset_wait_s=0.0)
        try:
            bridge.connect("COM3")
            first = bridge.dispatch_from_classification(cluster_id="calm", switched=False, turn_count=1)
            self.assertTrue(first["sent"])
            self.assertEqual(first["cmd"], "3")
            second = bridge.dispatch_from_classification(cluster_id="calm", switched=False, turn_count=2)
            self.assertEqual(second["reason"], "unchanged_mood")
        finally:
            bridge.disconnect()

    def test_command_resolution_and_serial_dispatch(self) -> None:
        self.assertEqual(resolve_arduino_command("joy"), "1")
        self.assertEqual(resolve_arduino_command("warmth"), "2")
        self.assertEqual(resolve_arduino_command("calm"), "3")
        self.assertEqual(resolve_arduino_command("sadness"), "4")
        self.assertEqual(resolve_arduino_command("anger"), "5")
        self.assertEqual(resolve_arduino_command("happy"), "1")

        opened: list[_FakeSerialPort] = []

        def factory(port: str, baudrate: int, timeout: float) -> _FakeSerialPort:
            sp = _FakeSerialPort(port, baudrate, timeout)
            opened.append(sp)
            return sp

        bridge = ArduinoSerialBridge(serial_factory=factory, reset_wait_s=0.0)
        try:
            st = bridge.connect("COM3", baudrate=9600)
            self.assertTrue(st["connected"])
            self.assertEqual(st["baudrate"], 9600)

            # Switched to joy -> sends '1\n'
            r1 = bridge.dispatch_from_classification(cluster_id="joy", switched=True, turn_count=1)
            self.assertTrue(r1["sent"])
            self.assertEqual(r1["cmd"], "1")

            # Unchanged mood under default on_switch -> does not re-trigger vent cycle
            r2 = bridge.dispatch_from_classification(cluster_id="joy", switched=False, turn_count=2)
            self.assertFalse(r2["sent"])
            self.assertEqual(r2["reason"], "unchanged_mood")

            # Switching to every_turn triggers even when unchanged
            bridge.configure(trigger_mode="every_turn")
            r3 = bridge.dispatch_from_classification(cluster_id="warmth", switched=False, turn_count=3)
            self.assertTrue(r3["sent"])
            self.assertEqual(r3["cmd"], "2")

            # Emergency stop sends '0\n'
            r_stop = bridge.send_stop()
            self.assertTrue(r_stop["sent"])
            self.assertEqual(r_stop["cmd"], "0")

            self.assertEqual(opened[0].written, [b"1\n", b"2\n", b"0\n"])
        finally:
            bridge.disconnect()


class TestOpenAICompatibleProviderAndClassifier(unittest.TestCase):
    def setUp(self) -> None:
        self.taxonomy = ClusterTaxonomy.from_json_file(DEFAULT_CLUSTERS)
        self.received_payloads: list[dict[str, Any]] = []
        self.reject_json_mode_once = True

        test_case = self

        class StubHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                test_case.received_payloads.append(body)

                if test_case.reject_json_mode_once and "response_format" in body:
                    test_case.reject_json_mode_once = False
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error":"response_format not supported"}')
                    return

                target_msg = body["messages"][-1]["content"]
                if "太好啦" in target_msg or "替你开心" in target_msg:
                    content = '{"c":"joy","p":0.94}'
                elif "脸红" in target_msg or "暖暖的" in target_msg:
                    content = '{"c":"warmth","p":0.91}'
                elif "心疼" in target_msg or "难过" in target_msg:
                    content = '{"c":"sadness","p":0.88}'
                else:
                    content = '{"c":"calm","p":0.42}'

                resp = {
                    "id": "chatcmpl-test",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                    "usage": {
                        "prompt_tokens": 220,
                        "completion_tokens": 11,
                        "total_tokens": 231,
                        "prompt_cache_hit_tokens": 180,
                    },
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_provider_auto_fallback_and_cache_metrics(self) -> None:
        provider = OpenAICompatibleProvider(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            api_key="test-key",
            model=DEFAULT_MODEL,
            use_json_mode=True,
        )
        classifier = EmotionClassifier(self.taxonomy, provider, ultra_fast=True)
        try:
            r1 = classifier.classify("听着好心疼好难过呀，先歇一会儿别勉强自己")
            self.assertEqual(r1.model, "deepseek-chat")
            self.assertEqual(r1.raw.cluster_id, "sadness")
            self.assertEqual(r1.stable.cluster_id, "sadness")
            self.assertEqual(r1.usage.cached_tokens, 180)
            self.assertIsNone(r1.error)

            before_calls = len(self.received_payloads)
            r2 = classifier.classify("嗯")
            self.assertTrue(r2.timing.fast_path)
            self.assertEqual(len(self.received_payloads), before_calls)
            self.assertEqual(r2.stable.cluster_id, "sadness")

            r3 = classifier.classify("听着好心疼好难过呀，先歇一会儿别勉强自己")
            self.assertTrue(r3.timing.cache_hit)
            self.assertEqual(len(self.received_payloads), before_calls)

            r4 = classifier.classify("太好啦！！真替你开心呀！")
            self.assertEqual(r4.raw.cluster_id, "joy")
            self.assertEqual(r4.stable.cluster_id, "joy")
            self.assertEqual(r4.stable.switch_reason, "strong_override")
        finally:
            classifier.close()

    def test_full_conversation_history_append_only_messages(self) -> None:
        provider = OpenAICompatibleProvider(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            api_key="test-key",
            model=DEFAULT_MODEL,
            use_json_mode=False,
        )
        classifier = EmotionClassifier(self.taxonomy, provider, ultra_fast=True)
        try:
            history = [
                {"role": "user", "content": "你今天怎么这么可爱呀"},
                {"role": "assistant", "content": "哈哈哪有啦"},
                {"role": "user", "content": "真的超级可爱，最喜欢跟你聊天了"},
            ]
            res = classifier.classify("听到你这么说心里暖暖的，都要脸红了", conversation_history=history)
            self.assertEqual(res.raw.cluster_id, "warmth")
            sent_messages = self.received_payloads[-1]["messages"]
            self.assertEqual(len(sent_messages), 5)
            self.assertEqual(sent_messages[0]["role"], "system")
            self.assertEqual(sent_messages[1:4], history)
            self.assertIn("【待判定AI最新回复】", sent_messages[4]["content"])
            self.assertIn("暖暖的", sent_messages[4]["content"])
        finally:
            classifier.close()

    def test_benchmark_local_provider(self) -> None:
        classifier = EmotionClassifier(self.taxonomy, LocalHeuristicProvider())
        report = classifier.run_benchmark(repeat_count=3)
        self.assertEqual(report["summary"]["consistency_rate"], 1.0)
        self.assertGreaterEqual(len(report["trajectory"]), 5)


class TestFastAPIDemoEndpoints(unittest.TestCase):
    def test_fastapi_routes_and_arduino_dispatch_via_asgi(self) -> None:
        demo_dir = ROOT / "demo"
        if str(demo_dir) not in sys.path:
            sys.path.insert(0, str(demo_dir))
        from server import create_app  # noqa: E402

        opened_ports: list[_FakeSerialPort] = []

        def fake_serial(port: str, baudrate: int, timeout: float) -> _FakeSerialPort:
            sp = _FakeSerialPort(port, baudrate, timeout)
            opened_ports.append(sp)
            return sp

        bridge = ArduinoSerialBridge(serial_factory=fake_serial, reset_wait_s=0.0)
        app = create_app(RuntimeSettings(provider="local", clusters_path=DEFAULT_CLUSTERS), arduino=bridge)

        async def call_asgi_raw(method: str, path: str, body_obj: dict[str, Any] | None = None) -> tuple[int, str]:
            raw_body = json.dumps(body_obj).encode("utf-8") if body_obj is not None else b""
            sent = False
            status_code = 0
            chunks: list[bytes] = []
            response_done = asyncio.Event()

            async def receive() -> dict[str, Any]:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                await response_done.wait()
                return {"type": "http.disconnect"}

            async def send(message: dict[str, Any]) -> None:
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = message["status"]
                elif message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))
                    if not message.get("more_body", False):
                        response_done.set()

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("utf-8"),
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8000),
            }
            await app(scope, receive, send)
            return status_code, b"".join(chunks).decode("utf-8")

        async def call_asgi(method: str, path: str, body_obj: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
            st, text = await call_asgi_raw(method, path, body_obj)
            return st, json.loads(text)

        async def scenario() -> None:
            for script in ("hc05-ble.js", "hc05-page.js"):
                st, text = await call_asgi_raw("GET", f"/assets/ble/{script}")
                self.assertEqual(st, 200)
                self.assertEqual(text, (ROOT / "demo/static/assets/ble" / script).read_bytes().decode("utf-8"))

            st, health = await call_asgi("GET", "/api/health")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["clusters_count"], 5)

            # Connect mock Arduino UNO R3
            st, ard = await call_asgi("POST", "/api/arduino/connect", {"port": "COM3", "baudrate": 9600})
            self.assertEqual(st, 200)
            self.assertTrue(ard["connected"])

            # Direct AI reply classification -> warmth
            st, c1 = await call_asgi("POST", "/api/classify", {"text": "听到你这么说心里暖暖的，抱抱你，我一直都在陪着你呀～"})
            self.assertEqual(st, 200)
            self.assertEqual(c1["stable"]["cluster_id"], "warmth")
            self.assertEqual(c1["stable_cluster"]["arduino_cmd"], "2")

            # Reset before chat
            st, _ = await call_asgi("POST", "/api/reset")
            self.assertEqual(st, 200)

            # Chat: user shares good news -> Momo replies joyfully -> classified as joy -> Arduino receives '1\n'!
            st, chat_res = await call_asgi("POST", "/api/chat", {"text": "好消息我通过终面啦！"})
            self.assertEqual(st, 200)
            self.assertEqual(chat_res["emotion"]["stable"]["cluster_id"], "joy")
            self.assertEqual(chat_res["emotion"]["text"], chat_res["reply"])
            self.assertTrue(chat_res["emotion"]["arduino_dispatch"]["sent"])
            self.assertEqual(chat_res["emotion"]["arduino_dispatch"]["cmd"], "1")

            # SSE Stream: user says angry prompt -> delta arrives BEFORE emotion, and Arduino receives '5\n'!
            st, sse_text = await call_asgi_raw("POST", "/api/chat/stream", {"text": "哼，你刚才是不是在敷衍我，好过分！"})
            self.assertEqual(st, 200)
            self.assertIn("event: delta", sse_text)
            self.assertIn("event: emotion", sse_text)
            self.assertIn("event: done", sse_text)
            self.assertLess(sse_text.index("event: delta"), sse_text.index("event: emotion"))
            self.assertIn('"cmd": "5"', sse_text)

            # Verify exact serial bytes written: reset('0'), joy('1'), anger('5')
            self.assertEqual(opened_ports[0].written, [b"0\n", b"1\n", b"5\n"])

            # Browser-managed requests classify normally, but only the browser's
            # completed personality window may issue the physical command.
            for route in ("/api/chat", "/api/chat/stream"):
                st, response = await call_asgi_raw("POST", route, {"text": "好消息！太开心啦", "client_managed_feedback": True})
                self.assertEqual(st, 200)
                self.assertIn('"client_managed_feedback"', response)
                self.assertEqual(opened_ports[0].written, [b"0\n", b"1\n", b"5\n"])
            st, manual = await call_asgi("POST", "/api/arduino/send", {"cmd": "4", "emotion_id": "sadness"})
            self.assertTrue(manual["sent"])
            self.assertEqual(opened_ports[0].written[-1], b"4\n")

            st, bench = await call_asgi("POST", "/api/benchmark", {"repeat_count": 3})
            self.assertEqual(st, 200)
            self.assertEqual(bench["summary"]["consistency_rate"], 1.0)

        try:
            asyncio.run(scenario())
        finally:
            bridge.disconnect()


class TestStdlibServerFallback(unittest.TestCase):
    def test_stdlib_server_health_and_sse(self) -> None:
        import urllib.request

        demo_dir = ROOT / "demo"
        if str(demo_dir) not in sys.path:
            sys.path.insert(0, str(demo_dir))
        from stdlib_server import create_stdlib_server  # noqa: E402

        mock_port = _FakeSerialPort("COM3", 9600, 0.2)
        bridge = ArduinoSerialBridge(serial_factory=lambda *args: mock_port, reset_wait_s=0.0)
        bridge.connect("COM3")
        bridge.configure(trigger_mode="every_turn")
        httpd = create_stdlib_server(
            host="127.0.0.1",
            port=0,
            settings=RuntimeSettings(provider="local", clusters_path=DEFAULT_CLUSTERS),
            arduino=bridge,
        )
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            for script in ("hc05-ble.js", "hc05-page.js"):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/assets/ble/{script}", timeout=5) as resp:
                    self.assertIn("javascript", resp.headers["Content-Type"])
                    self.assertEqual(resp.read(), (ROOT / "demo/static/assets/ble" / script).read_bytes())

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["server"], "stdlib")
                self.assertEqual(health["clusters_count"], 5)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat/stream",
                data=json.dumps({"text": "你今天好可爱呀"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                sse = resp.read().decode("utf-8")
                self.assertIn("event: delta", sse)
                self.assertIn("event: emotion", sse)
                self.assertIn("event: done", sse)
                self.assertIn('"cluster_id": "warmth"', sse)
                self.assertLess(sse.index("event: delta"), sse.index("event: emotion"))
            before = list(mock_port.written)
            self.assertTrue(before)
            for route in ("/api/chat", "/api/chat/stream"):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{route}",
                    data=json.dumps({"text": "好消息！太开心啦", "client_managed_feedback": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertIn('"client_managed_feedback"', resp.read().decode("utf-8"))
                self.assertEqual(mock_port.written, before)
        finally:
            httpd.shutdown()
            httpd.server_close()
            bridge.disconnect()


if __name__ == "__main__":
    unittest.main()
