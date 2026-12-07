#!/usr/bin/env python3
"""Zero-dependency turnkey launcher for companion-core Momo Emotion Companion."""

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
    parser = argparse.ArgumentParser(description="Launch companion-core Momo Companion Chat (zero-dependency)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Preferred port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    parser.add_argument("--stdlib", action="store_true", help="Force pure Python stdlib server")
    args = parser.parse_args()

    use_fastapi = False
    if not args.stdlib:
        try:
            import fastapi  # noqa: F401
            import uvicorn  # noqa: F401
            use_fastapi = True
        except ImportError:
            use_fastapi = False

    port = _find_free_port(args.host, args.port)
    open_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    url = f"http://{open_host}:{port}"
    engine_label = "FastAPI + Uvicorn" if use_fastapi else "Python 内置标准库（零依赖模式）"

    print("\n🌸 companion-core · Momo 情绪陪伴 (Release v0.5.0 · 双形象大肥鱼 + Arduino UNO R3 气动联动)")
    print(f"   运行引擎: {engine_label}")
    print(f"   访问地址: {url}")
    print("   点击左上角小大肥鱼或情绪胶囊可切换形象并连接 Arduino UNO R3（9600 baud）")
    print("   按 Ctrl+C 退出服务\n")

    if not args.no_browser:
        def _open() -> None:
            time.sleep(0.7)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=_open, daemon=True).start()

    if use_fastapi:
        import uvicorn
        from server import app  # noqa: E402

        uvicorn.run(app, host=args.host, port=port, log_level="warning")
    else:
        from stdlib_server import serve  # noqa: E402

        serve(host=args.host, port=port)


if __name__ == "__main__":
    main()
