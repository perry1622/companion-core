#!/usr/bin/env python3
"""Turnkey launcher for companion-core Momo Emotion Companion (Release v0.1.0)."""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DEMO = ROOT / "demo"
for p in (str(SRC), str(DEMO)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _find_free_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch companion-core Momo Companion Chat")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Preferred port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print("缺少运行依赖 (fastapi / uvicorn)，请先执行：")
        print("  python3 -m pip install fastapi uvicorn")
        sys.exit(1)

    from server import app  # noqa: E402

    port = _find_free_port(args.host, args.port)
    open_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    url = f"http://{open_host}:{port}"

    print("\n🌸 companion-core · Momo 情绪陪伴 (Release v0.1.0)")
    print(f"   访问地址: {url}")
    print("   点击页面右上角「DeepSeek API」即可填入 Key（默认模型 deepseekv4flash1017）")
    print("   按 Ctrl+C 退出服务\n")

    if not args.no_browser:
        def _open() -> None:
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=args.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
