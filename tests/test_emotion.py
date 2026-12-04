"""End-to-end tests for companion-core AI-reply emotion clustering, mood inertia, and API demo."""

from __future__ import annotations

import asyncio
import json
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
    ClusterTaxonomy,
    DEFAULT_MODEL,
    EmotionClassifier,
    LocalHeuristicProvider,
    MoodInertiaStabilizer,
    OpenAICompatibleProvider,
    RawJudgment,
    RuntimeSettings,
    StabilizerConfig,
)
from companion_core.emotion.parser import parse_llm_output  # noqa: E402
from companion_core.emotion.prompt import build_system_prompt, prompt_fingerprint  # noqa: E402

DEFAULT_CLUSTERS = ROOT / "configs" / "default_clusters.json"


class TestTaxonomyAndParser(unittest.TestCase):
    def setUp(self) -> None:
        self.taxonomy = ClusterTaxonomy.from_json_file(DEFAULT_CLUSTERS)

    def test_default_model_constant(self) -> None:
        self.assertEqual(DEFAULT_MODEL, "deepseekv4flash1017")

    def test_alias_and_exact_resolution(self) -> None:
        self.assertEqual(self.taxonomy.resolve_id("shy"), ("shy", "exact"))
        self.assertEqual(self.taxonomy.resolve_id("害羞"), ("shy", "alias"))
        self.assertEqual(self.taxonomy.resolve_id("joy"), ("happy", "alias"))
        self.assertEqual(self.taxonomy.resolve_id("happy (开心雀跃)"), ("happy", "substring"))
        self.assertEqual(self.taxonomy.resolve_id("unknown_xyz"), (None, "miss"))

    def test_parser_handles_ultra_fast_json(self) -> None:
        raw = parse_llm_output('{"c":"caring","p":0.9}', self.taxonomy)
        self.assertEqual(raw.cluster_id, "caring")
        self.assertEqual(raw.parse_status, "exact")
        self.assertAlmostEqual(raw.confidence, 0.9, places=3)
        self.assertLess(raw.valence, 0.0)
        self.assertGreater(raw.arousal, 0.5)

    def test_parser_strips_think_and_fences_and_aliases(self) -> None:
        messy = '<think>AI reply is pouting</think>\n```json\n{"cluster":"生气","confidence":0.88,"v":-0.7,"a":0.85}\n```'
        raw = parse_llm_output(messy, self.taxonomy)
        self.assertEqual(raw.cluster_id, "pouting")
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
        s1 = self.stabilizer.update(RawJudgment("caring", 0.82, -0.3, 0.65), now=100.0)
        self.assertEqual(s1.cluster_id, "caring")
        self.assertTrue(s1.switched)
        self.assertEqual(s1.switch_reason, "initial_turn")

    def test_low_confidence_backchannel_does_not_cause_jitter(self) -> None:
        self.stabilizer.update(RawJudgment("caring", 0.85, -0.3, 0.65), now=100.0)
        s2 = self.stabilizer.update(RawJudgment("calm", 0.36, 0.1, 0.25), now=102.0)
        self.assertEqual(s2.cluster_id, "caring")
        self.assertFalse(s2.switched)
        self.assertEqual(s2.switch_reason, "hold_low_conf")

    def test_strong_signal_overrides_immediately(self) -> None:
        self.stabilizer.update(RawJudgment("caring", 0.85, -0.3, 0.65), now=100.0)
        s2 = self.stabilizer.update(RawJudgment("happy", 0.93, 0.88, 0.78), now=105.0)
        self.assertEqual(s2.cluster_id, "happy")
        self.assertTrue(s2.switched)
        self.assertEqual(s2.switch_reason, "strong_override")

    def test_gentle_shift_requires_confirmation_then_switches(self) -> None:
        self.stabilizer.update(RawJudgment("happy", 0.90, 0.88, 0.78), now=100.0)
        s2 = self.stabilizer.update(RawJudgment("shy", 0.65, 0.65, 0.6), now=103.0)
        self.assertEqual(s2.cluster_id, "happy")
        self.assertFalse(s2.switched)
        self.assertEqual(s2.pending_cluster_id, "shy")
        self.assertEqual(s2.pending_streak, 1)

        s3 = self.stabilizer.update(RawJudgment("shy", 0.68, 0.65, 0.6), now=106.0)
        self.assertEqual(s3.cluster_id, "shy")
        self.assertTrue(s3.switched)
        self.assertIn(s3.switch_reason, {"confirmed_shift", "score_margin"})

    def test_hot_reload_taxonomy_preserves_valid_scores(self) -> None:
        self.stabilizer.update(RawJudgment("happy", 0.90, 0.88, 0.78), now=100.0)
        custom = ClusterTaxonomy.from_dict(
            {
                "default_cluster_id": "calm",
                "clusters": [
                    {"id": "calm", "label": "平静", "description": "平稳"},
                    {"id": "happy", "label": "开心", "description": "雀跃"},
                    {"id": "playful", "label": "调皮", "description": "俏皮"},
                ],
            }
        )
        self.stabilizer.sync_taxonomy(custom)
        self.assertEqual(self.stabilizer.active_cluster_id, "happy")
        self.assertIn("playful", self.stabilizer.scores)
        self.assertAlmostEqual(sum(self.stabilizer.scores.values()), 1.0, places=4)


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
                    content = '{"c":"happy","p":0.94}'
                elif "脸红" in target_msg or "不好意思" in target_msg:
                    content = '{"c":"shy","p":0.91}'
                elif "心疼" in target_msg or "担心" in target_msg:
                    content = '{"c":"caring","p":0.88}'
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
            r1 = classifier.classify("听着好心疼呀，先深呼吸别勉强自己")
            self.assertEqual(r1.model, "deepseekv4flash1017")
            self.assertEqual(r1.raw.cluster_id, "caring")
            self.assertEqual(r1.stable.cluster_id, "caring")
            self.assertEqual(r1.usage.cached_tokens, 180)
            self.assertIsNone(r1.error)

            before_calls = len(self.received_payloads)
            r2 = classifier.classify("嗯")
            self.assertTrue(r2.timing.fast_path)
            self.assertEqual(len(self.received_payloads), before_calls)
            self.assertEqual(r2.stable.cluster_id, "caring")

            r3 = classifier.classify("听着好心疼呀，先深呼吸别勉强自己")
            self.assertTrue(r3.timing.cache_hit)
            self.assertEqual(len(self.received_payloads), before_calls)

            r4 = classifier.classify("太好啦！！真替你开心呀！")
            self.assertEqual(r4.raw.cluster_id, "happy")
            self.assertEqual(r4.stable.cluster_id, "happy")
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
            res = classifier.classify("哎呀突然这么夸我，怪不好意思的…都要脸红了", conversation_history=history)
            self.assertEqual(res.raw.cluster_id, "shy")
            sent_messages = self.received_payloads[-1]["messages"]
            # system + 3 historical messages (including user's latest prompt) + 1 target AI reply trigger = 5
            self.assertEqual(len(sent_messages), 5)
            self.assertEqual(sent_messages[0]["role"], "system")
            self.assertEqual(sent_messages[1:4], history)
            self.assertIn("【待判定AI最新回复】", sent_messages[4]["content"])
            self.assertIn("都要脸红了", sent_messages[4]["content"])
        finally:
            classifier.close()

    def test_benchmark_local_provider(self) -> None:
        classifier = EmotionClassifier(self.taxonomy, LocalHeuristicProvider())
        report = classifier.run_benchmark(repeat_count=3)
        self.assertEqual(report["summary"]["consistency_rate"], 1.0)
        self.assertGreaterEqual(len(report["trajectory"]), 5)


class TestFastAPIDemoEndpoints(unittest.TestCase):
    def test_fastapi_routes_via_asgi(self) -> None:
        demo_dir = ROOT / "demo"
        if str(demo_dir) not in sys.path:
            sys.path.insert(0, str(demo_dir))
        from server import create_app  # noqa: E402

        app = create_app(RuntimeSettings(provider="local", clusters_path=DEFAULT_CLUSTERS))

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
            st, health = await call_asgi("GET", "/api/health")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            # Direct AI reply classification
            st, c1 = await call_asgi("POST", "/api/classify", {"text": "哎呀突然这么夸我，怪不好意思的…都要脸红了！"})
            self.assertEqual(st, 200)
            self.assertEqual(c1["stable"]["cluster_id"], "shy")
            self.assertIn("害羞脸红", c1["mood_directive"])

            # Chat: user praises Momo -> Momo replies shyly -> classified as shy!
            st, chat_res = await call_asgi("POST", "/api/chat", {"text": "你今天怎么这么可爱呀！"})
            self.assertEqual(st, 200)
            self.assertEqual(chat_res["emotion"]["stable"]["cluster_id"], "shy")
            self.assertEqual(chat_res["emotion"]["text"], chat_res["reply"])

            # SSE Stream: delta (AI reply) arrives BEFORE emotion (AI reply judgment)
            st, sse_text = await call_asgi_raw("POST", "/api/chat/stream", {"text": "好消息我通过终面啦！"})
            self.assertEqual(st, 200)
            self.assertIn("event: delta", sse_text)
            self.assertIn("event: emotion", sse_text)
            self.assertIn("event: done", sse_text)
            self.assertLess(sse_text.index("event: delta"), sse_text.index("event: emotion"))

            st, bench = await call_asgi("POST", "/api/benchmark", {"repeat_count": 3})
            self.assertEqual(st, 200)
            self.assertEqual(bench["summary"]["consistency_rate"], 1.0)

        asyncio.run(scenario())


class TestStdlibServerFallback(unittest.TestCase):
    def test_stdlib_server_health_and_sse(self) -> None:
        import urllib.request

        demo_dir = ROOT / "demo"
        if str(demo_dir) not in sys.path:
            sys.path.insert(0, str(demo_dir))
        from stdlib_server import create_stdlib_server  # noqa: E402

        httpd = create_stdlib_server(
            host="127.0.0.1",
            port=0,
            settings=RuntimeSettings(provider="local", clusters_path=DEFAULT_CLUSTERS),
        )
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["server"], "stdlib")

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
                self.assertLess(sse.index("event: delta"), sse.index("event: emotion"))
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
