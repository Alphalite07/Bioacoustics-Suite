"""Desktop launcher shared by the unified CLI and root compatibility script."""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

import uvicorn


def _ensure_stdio_streams() -> None:
    """PyInstaller --windowed builds set sys.stdout/sys.stderr to None; redirect to devnull."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _find_free_port(start_port: int = 8000, max_tries: int = 30) -> int:
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def _wait_for_server(url: str, timeout: float = 30.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with opener.open(url, timeout=1.0) as response:
                if response.status == 200:
                    return True
        except OSError:
            time.sleep(0.25)
    return False


def main() -> None:
    _ensure_stdio_streams()
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    if getattr(sys, "frozen", False):
        os.chdir(os.path.dirname(sys.executable))

    os.makedirs("runs", exist_ok=True)
    log_path = os.path.join("runs", "desktop.log")
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    from ..api import app

    host = "127.0.0.1"
    port = _find_free_port(8000)
    base_url = f"http://{host}:{port}"
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        log_config=None,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # safe inside background thread
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        if not _wait_for_server(f"{base_url}/api/health", timeout=35.0):
            logging.error("Backend server failed to start at %s", base_url)
            raise RuntimeError(f"Bioacoustics backend server failed to start at {base_url}.")

        try:
            import webview

            webview.create_window(
                title="Bioacoustics Suite v1.0",
                url=base_url,
                width=1440,
                height=920,
                min_size=(1024, 700),
            )
            webview.start()
        except Exception as exc:
            logging.exception("PyWebView failed (%s); falling back to default browser.", exc)
            webbrowser.open(base_url)
            thread.join()
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
