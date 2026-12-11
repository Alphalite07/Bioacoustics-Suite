"""Desktop launcher shared by the unified CLI and root compatibility script."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import urllib.request

import uvicorn


def _find_free_port(start_port: int = 8000, max_tries: int = 20) -> int:
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def _wait_for_server(url: str, timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return True
        except OSError:
            time.sleep(0.25)
    return False


def main() -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    if getattr(sys, "frozen", False):
        os.chdir(os.path.dirname(sys.executable))

    import webview

    from ..api import app

    host = "127.0.0.1"
    port = _find_free_port(8000)
    base_url = f"http://{host}:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        if not _wait_for_server(f"{base_url}/api/health"):
            raise RuntimeError("Bioacoustics backend server failed to start in time.")
        webview.create_window(
            title="Bioacoustics Suite",
            url=base_url,
            width=1440,
            height=920,
            min_size=(1024, 700),
        )
        webview.start()
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
