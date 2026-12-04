#!/usr/bin/env python3
"""Lightweight interactive CLI demo for companion-core emotion clustering."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from companion_core import (  # noqa: E402
    ClusterTaxonomy,
    EmotionClassifier,
    LocalHeuristicProvider,
    OpenAICompatibleProvider,
    RuntimeSettings,
    StabilizerConfig,
)

# ANSI escape helpers
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
RED = "\033[31m"


def _bar(value: float, width: int = 16) -> str:
    filled = int(round(max(0.0, min(1.0, value)) * width))
    return "█" * filled + "░" * (width - filled)


def _print_header(classifier: EmotionClassifier, settings: RuntimeSettings) -> None:
    print(f"\n{BOLD}{CYAN}=== companion-core · 轻量情绪聚类判定 CLI Demo ==={RESET}")
    print(
        f"{DIM}Provider: {classifier.provider.name} | Model: {classifier.provider.model} | "
        f"UltraFast: {classifier.ultra_fast} | PromptHash: {classifier.prompt_hash}{RESET}"
    )
    if settings.effective_provider == "local":
        print(
            f"{YELLOW}提示: 当前未配置 API Key，已自动运行在离线模拟模式。"
            f"设置 COMPANION_LLM_API_KEY 或运行 `/mode api <key>` 可切换至 {settings.model}。{RESET}"
        )
    print(f"{DIM}输入任意句子即时判定；输入 /help 查看命令，/quit 退出。{RESET}\n")


def _print_help() -> None:
    print(
        f"""
{BOLD}可用命令:{RESET}
  /clusters              查看当前可配置的情绪聚类表
  /state                 查看当前稳定情绪状态与各聚类分数分布
  /inertia <0.0~0.95>    调整情绪惯性系数 (默认 0.55)
  /margin <0.0~0.6>      调整切换迟滞阈值 (默认 0.12)
  /fast <on|off>         切换极速 2 字段输出模式 (ultra_fast)
  /mode local            切换为离线零延迟启发式模式
  /mode api [key] [url]  切换为 OpenAI 兼容 API 模式 (默认 deepseekv4flash1017)
  /warmup                预热 TLS 连接与 Provider KV Prefix Cache
  /bench                 运行多轮轨迹抗抖动 + 重复一致性与延迟基准测试
  /reset                 重置当前会话的情绪状态
  /quit                  退出
"""
    )


def _print_result(res) -> None:  # type: ignore[no-untyped-def]
    raw_c = res.raw_cluster
    stb_c = res.stable_cluster
    tag = (
        f"{GREEN}SWITCHED({res.stable.switch_reason}){RESET}"
        if res.stable.switched
        else f"{DIM}HOLD({res.stable.switch_reason}){RESET}"
    )
    speed_flags = []
    if res.timing.fast_path:
        speed_flags.append("fast-path")
    if res.timing.cache_hit:
        speed_flags.append("micro-cache")
    if res.usage.cached_tokens > 0:
        speed_flags.append(f"kv-cache:{res.usage.cached_tokens}tok")
    flag_str = f" · {', '.join(speed_flags)}" if speed_flags else ""

    print(
        f"  {BOLD}Raw   :{RESET} {raw_c['emoji']} {raw_c['label']} ({res.raw.cluster_id}) "
        f"conf={res.raw.confidence:.2f}  V={res.raw.valence:+.2f} A={res.raw.arousal:.2f} "
        f"{DIM}[{res.raw.parse_status}]{RESET}"
    )
    print(
        f"  {BOLD}Stable:{RESET} {MAGENTA}{stb_c['emoji']} {stb_c['label']} ({res.stable.cluster_id}){RESET} "
        f"{tag}  EMA(V={res.stable.ema_valence:+.2f}, A={res.stable.ema_arousal:.2f})"
    )
    print(
        f"  {DIM}Latency: total={res.timing.total_ms:.1f}ms (llm={res.timing.llm_ms:.1f}ms) | "
        f"tokens={res.usage.prompt_tokens}+{res.usage.completion_tokens}{flag_str}{RESET}"
    )
    if res.error:
        print(f"  {RED}API Error (已降级本地): {res.error}{RESET}")

    top3 = sorted(res.stable.scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
    bars = "  ".join(f"{cid}:{_bar(score, 8)} {score:.2f}" for cid, score in top3 if score > 0.01)
    print(f"  {DIM}Top   : {bars}{RESET}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="companion-core emotion clustering CLI demo")
    parser.add_argument("--mode", choices=["auto", "api", "local"], default=None)
    parser.add_argument("--model", default=None, help="LLM model name (default: deepseekv4flash1017)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default=None, help="API key")
    parser.add_argument("--clusters", default=None, help="Path to clusters JSON file")
    parser.add_argument("--bench", action="store_true", help="Run benchmark once and exit")
    args = parser.parse_args()

    settings = RuntimeSettings.from_env()
    if args.mode:
        settings.provider = args.mode
    if args.model:
        settings.model = args.model
    if args.base_url:
        settings.base_url = args.base_url
    if args.api_key:
        settings.api_key = args.api_key
    if args.clusters:
        settings.clusters_path = Path(args.clusters)

    taxonomy = ClusterTaxonomy.from_json_file(settings.clusters_path)
    classifier = EmotionClassifier.from_settings(settings, taxonomy=taxonomy)

    if args.bench:
        report = classifier.run_benchmark()
        s = report["summary"]
        print(
            f"Benchmark [{report['provider']} / {report['model']}] "
            f"avg={s['avg_ms']}ms p50={s['p50_ms']}ms p95={s['p95_ms']}ms "
            f"consistency={s['consistency_rate']*100:.1f}% ({s['repeat_labels']})"
        )
        for row in report["trajectory"]:
            print(
                f"  {row['total_ms']:6.1f}ms | raw={row['raw']:9s}({row['raw_conf']:.2f}) -> "
                f"stable={row['stable']:9s} [{row['reason']:15s}] | {row['text']}"
            )
        classifier.close()
        return

    _print_header(classifier, settings)
    try:
        while True:
            try:
                user_input = input(f"{CYAN}You > {RESET}").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue

            if user_input.startswith("/"):
                parts = user_input.split()
                cmd = parts[0].lower()

                if cmd in {"/quit", "/exit", "/q"}:
                    break
                if cmd == "/help":
                    _print_help()
                elif cmd == "/clusters":
                    print(f"\n{BOLD}当前聚类配置 (default={classifier.taxonomy.default_cluster_id}):{RESET}")
                    for spec in classifier.taxonomy.clusters:
                        print(
                            f"  {spec.emoji} {spec.id:10s} ({spec.label}) "
                            f"V={spec.valence:+.2f} A={spec.arousal:.2f} | {spec.description}"
                        )
                    print()
                elif cmd == "/state":
                    snap = classifier.stabilizer.snapshot()
                    print(
                        f"\n{BOLD}Active:{RESET} {snap.cluster_id} | turns={snap.turn_count} | "
                        f"EMA(V={snap.ema_valence:+.2f}, A={snap.ema_arousal:.2f})"
                    )
                    for cid, score in sorted(snap.scores.items(), key=lambda kv: kv[1], reverse=True):
                        print(f"  {cid:10s} {_bar(score, 20)} {score:.3f}")
                    print()
                elif cmd == "/reset":
                    classifier.reset()
                    print(f"{GREEN}已重置当前情绪状态。{RESET}\n")
                elif cmd == "/inertia" and len(parts) >= 2:
                    val = float(parts[1])
                    cfg = classifier.stabilizer.config
                    classifier.update_stabilizer_config(
                        StabilizerConfig(
                            inertia=val,
                            switch_margin=cfg.switch_margin,
                            strong_override_confidence=cfg.strong_override_confidence,
                            low_confidence_threshold=cfg.low_confidence_threshold,
                            confirm_turns=cfg.confirm_turns,
                            half_life_seconds=cfg.half_life_seconds,
                        )
                    )
                    print(f"{GREEN}已更新 inertia = {classifier.stabilizer.config.inertia}{RESET}\n")
                elif cmd == "/margin" and len(parts) >= 2:
                    val = float(parts[1])
                    cfg = classifier.stabilizer.config
                    classifier.update_stabilizer_config(
                        StabilizerConfig(
                            inertia=cfg.inertia,
                            switch_margin=val,
                            strong_override_confidence=cfg.strong_override_confidence,
                            low_confidence_threshold=cfg.low_confidence_threshold,
                            confirm_turns=cfg.confirm_turns,
                            half_life_seconds=cfg.half_life_seconds,
                        )
                    )
                    print(f"{GREEN}已更新 switch_margin = {classifier.stabilizer.config.switch_margin}{RESET}\n")
                elif cmd == "/fast" and len(parts) >= 2:
                    enabled = parts[1].lower() in {"on", "true", "1"}
                    classifier.set_ultra_fast(enabled)
                    print(
                        f"{GREEN}ultra_fast = {classifier.ultra_fast} (prompt_hash={classifier.prompt_hash}){RESET}\n"
                    )
                elif cmd == "/mode" and len(parts) >= 2:
                    mode = parts[1].lower()
                    if mode == "local":
                        classifier.set_provider(LocalHeuristicProvider())
                        print(f"{GREEN}已切换为离线模式 (local-heuristic-v1)。{RESET}\n")
                    elif mode == "api":
                        key = parts[2] if len(parts) >= 3 else settings.api_key
                        url = parts[3] if len(parts) >= 4 else settings.base_url
                        if not key:
                            print(f"{RED}请提供 API Key: /mode api <api_key> [base_url]{RESET}\n")
                            continue
                        settings.api_key = key
                        settings.base_url = url
                        classifier.set_provider(
                            OpenAICompatibleProvider(
                                base_url=settings.base_url,
                                api_key=settings.api_key,
                                model=settings.model,
                                timeout=settings.timeout,
                                use_json_mode=settings.use_json_mode,
                                extra_body=settings.extra_body,
                            )
                        )
                        print(f"{GREEN}已切换为 API 模式: {settings.model} @ {settings.base_url}{RESET}\n")
                    else:
                        print(f"{RED}未知模式: {mode}，可选 local | api{RESET}\n")
                elif cmd == "/warmup":
                    try:
                        info = classifier.warmup()
                        print(f"{GREEN}预热完成: {info}{RESET}\n")
                    except Exception as exc:
                        print(f"{RED}预热失败: {exc}{RESET}\n")
                elif cmd == "/bench":
                    print(f"{DIM}正在运行多轮稳定性与延迟基准测试...{RESET}")
                    report = classifier.run_benchmark()
                    s = report["summary"]
                    print(
                        f"\n{BOLD}Benchmark 汇总:{RESET} avg={s['avg_ms']}ms | "
                        f"P50={s['p50_ms']}ms | P95={s['p95_ms']}ms | "
                        f"一致性={s['consistency_rate']*100:.1f}% ({s['repeat_labels']})"
                    )
                    for row in report["trajectory"]:
                        print(
                            f"  {row['total_ms']:6.1f}ms | raw={row['raw']:9s}({row['raw_conf']:.2f}) -> "
                            f"stable={row['stable']:9s} [{row['reason']:15s}] | {row['text']}"
                        )
                    print()
                else:
                    print(f"{YELLOW}未识别命令，输入 /help 查看帮助。{RESET}\n")
                continue

            result = classifier.classify(user_input)
            _print_result(result)
    finally:
        classifier.close()


if __name__ == "__main__":
    main()
