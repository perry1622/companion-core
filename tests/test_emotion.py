"""End-to-end tests for companion-core emotion clustering, mood inertia, and API demo."""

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
        self.assertEqual(self.taxonomy.resolve_id("anxious"), ("anxious", "exact"))
        self.assertEqual(self.taxonomy.resolve_id("焦虑"), ("anxious", "alias"))
        self.assertEqual(self.taxonomy.resolve_id("happy"), ("joy", "alias"))
        self.assertEqual(self.taxonomy.resolve_id("joy (愉悦)"), ("joy", "substring"))
        self.assertEqual(self.taxonomy.resolve_id("unknown_xyz"), (None, "miss"))

    def test_parser_handles_ultra_fast_json(self) -> None:
        raw = parse_llm_output('{"c":"anxious","p":0.9}', self.taxonomy)
        self.assertEqual(raw.cluster_id, "anxious")
        self.assertEqual(raw.parse_status, "exact")
        self.assertAlmostEqual(raw.confidence, 0.9, places=3)
        self.assertLess(raw.valence, 0.0)
        self.assertGreater(raw.arousal, 0.6)

    def test_parser_strips_think_and_fences_and_aliases(self) -> None:
        messy = '<think>user seems very mad</think>\n```json\n{"cluster":"生气","confidence":0.88,"v":-0.8,"a":0.9}\n```'
        raw = parse_llm_output(messy, self.taxonomy)
        self.assertEqual(raw.cluster_id, "angry")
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
        self.assertEqual(prompt_fingerprint(p1), prompt_fingerprint(p2))


class TestMoodInertiaStabilizer(unittest.TestCase):
    def setUp(self) -> None:
        self.taxonomy = ClusterTaxonomy.from_json_file(DEFAULT_CLUSTERS)
        self.stabilizer = MoodInertiaStabilizer(self.taxonomy, StabilizerConfig())

    def test_initial_turn_adopts_clear_emotion_immediately(self) -> None:
        s1 = self.stabilizer.update(RawJudgment("anxious", 0.82, -0.55, 0.8), now=100.0)
        self.assertEqual(s1.cluster_id, "anxious")
        self.assertTrue(s1.switched)
        self.assertEqual(s1.switch_reason, "initial_turn")

    def test_low_confidence_backchannel_does_not_cause_jitter(self) -> None:
        self.stabilizer.update(RawJudgment("anxious", 0.85, -0.55, 0.8), now=100.0)
        s2 = self.stabilizer.update(RawJudgment("calm", 0.36, 0.05, 0.25), now=102.0)
        self.assertEqual(s2.cluster_id, "anxious")
        self.assertFalse(s2.switched)
        self.assertEqual(s2.switch_reason, "hold_low_conf")

    def test_strong_signal_overrides_immediately(self) -> None:
        self.stabilizer.update(RawJudgment("anxious", 0.85, -0.55, 0.8), now=100.0)
        s2 = self.stabilizer.update(RawJudgment("joy", 0.93, 0.85, 0.8), now=105.0)
        self.assertEqual(s2.cluster_id, "joy")
        self.assertTrue(s2.switched)
        self.assertEqual(s2.switch_reason, "strong_override")

    def test_gentle_shift_requires_confirmation_then_switches(self) -> None:
        self.stabilizer.update(RawJudgment("joy", 0.90, 0.85, 0.75), now=100.0)
        # First moderate tired signal should hold due to inertia
        s2 = self.stabilizer.update(RawJudgment("tired", 0.65, -0.35, 0.15), now=103.0)
        self.assertEqual(s2.cluster_id, "joy")
        self.assertFalse(s2.switched)
        self.assertEqual(s2.pending_cluster_id, "tired")
        self.assertEqual(s2.pending_streak, 1)

        # Second consecutive tired signal confirms shift
        s3 = self.stabilizer.update(RawJudgment("tired", 0.68, -0.35, 0.15), now=106.0)
        self.assertEqual(s3.cluster_id, "tired")
        self.assertTrue(s3.switched)
        self.assertIn(s3.switch_reason, {"confirmed_shift", "score_margin"})

    def test_hot_reload_taxonomy_preserves_valid_scores(self) -> None:
        self.stabilizer.update(RawJudgment("joy", 0.90, 0.85, 0.75), now=100.0)
        custom = ClusterTaxonomy.from_dict(
            {
                "default_cluster_id": "calm",
                "clusters": [
                    {"id": "calm", "label": "平静", "description": "平稳"},
                    {"id": "joy", "label": "愉悦", "description": "开心"},
                    {"id": "curious", "label": "好奇", "description": "探索欲"},
                ],
            }
        )
        self.stabilizer.sync_taxonomy(custom)
        self.assertEqual(self.stabilizer.active_cluster_id, "joy")
        self.assertIn("curious", self.stabilizer.scores)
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

                user_msg = body["messages"][-1]["content"]
                if "开心" in user_msg or "通过" in user_msg:
                    content = '{"c":"joy","p":0.94}'
                elif "紧张" in user_msg or "慌" in user_msg:
                    content = '{"c":"anxious","p":0.88}'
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
            r1 = classifier.classify("明天面试好紧张")
            self.assertEqual(r1.model, "deepseekv4flash1017")
            self.assertEqual(r1.raw.cluster_id, "anxious")
            self.assertEqual(r1.stable.cluster_id, "anxious")
            self.assertEqual(r1.usage.cached_tokens, 180)
            self.assertIsNone(r1.error)

            # Fast path for backchannel "嗯" should not hit stub server
            before_calls = len(self.received_payloads)
            r2 = classifier.classify("嗯")
            self.assertTrue(r2.timing.fast_path)
            self.assertEqual(len(self.received_payloads), before_calls)
            self.assertEqual(r2.stable.cluster_id, "anxious")

            # Micro-cache hit on identical message under same state
            r3 = classifier.classify("明天面试好紧张")
            self.assertTrue(r3.timing.cache_hit)
            self.assertEqual(len(self.received_payloads), before_calls)

            # Strong joy message triggers instant override
            r4 = classifier.classify("太开心了通过了！")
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
                {"role": "user", "content": "明天答辩我好怕搞砸"},
                {"role": "assistant", "content": "我在呢，一步一步来别慌。"},
                {"role": "user", "content": "刚看到分组名单我在第一个"},
                {"role": "assistant", "content": "第一个虽然紧张，但讲完就能早点轻松啦。"},
            ]
            res = classifier.classify("还是好紧张手都在抖", conversation_history=history)
            self.assertEqual(res.raw.cluster_id, "anxious")
            sent_messages = self.received_payloads[-1]["messages"]
            # system + 4 historical messages + 1 target user message = 6 messages
            self.assertEqual(len(sent_messages), 6)
            self.assertEqual(sent_messages[0]["role"], "system")
            self.assertEqual(sent_messages[1:5], history)
            self.assertIn("【待判定最新消息】", sent_messages[5]["content"])
            self.assertIn("还是好紧张手都在抖", sent_messages[5]["content"])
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

            st, c1 = await call_asgi("POST", "/api/classify", {"text": "明天答辩好紧张怕来不及"})
            self.assertEqual(st, 200)
            self.assertEqual(c1["stable"]["cluster_id"], "anxious")
            self.assertIn("焦虑紧绷", c1["mood_directive"])

            st, c2 = await call_asgi("POST", "/api/classify", {"text": "嗯"})
            self.assertEqual(st, 200)
            self.assertEqual(c2["stable"]["cluster_id"], "anxious")
            self.assertTrue(c2["timing"]["fast_path"])

            st, chat_res = await call_asgi("POST", "/api/chat", {"text": "太开心了通过预审啦！"})
            self.assertEqual(st, 200)
            self.assertEqual(chat_res["emotion"]["stable"]["cluster_id"], "joy")
            self.assertTrue(len(chat_res["reply"]) > 0)

            st, sse_text = await call_asgi_raw("POST", "/api/chat/stream", {"text": "加班到麻木好累啊"})
            self.assertEqual(st, 200)
            self.assertIn("event: emotion", sse_text)
            self.assertIn("event: delta", sse_text)
            self.assertIn("event: done", sse_text)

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
                data=json.dumps({"text": "明天答辩好紧张怕来不及"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                sse = resp.read().decode("utf-8")
                self.assertIn("event: emotion", sse)
                self.assertIn("event: delta", sse)
                self.assertIn("event: done", sse)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
