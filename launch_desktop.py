"""Desktop window launcher using PyWebView over the FastAPI Bioacoustics Server."""

import os
import subprocess
import sys
import time
import urllib.request

import webview


def wait_for_server(url: str, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.35)
    return False


def main() -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    host = "127.0.0.1"
    port = "8000"
    base_url = f"http://{host}:{port}"

    proc = subprocess.Popen(
        [sys.executable, "server.py", "--host", host, "--port", port],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        if not wait_for_server(f"{base_url}/api/health", timeout=25.0):
            raise RuntimeError("Bioacoustics backend server failed to start in time.")

        webview.create_window(
            title="Omni-Modal Bioacoustics Suite",
            url=base_url,
            width=1440,
            height=920,
            min_size=(1024, 700),
        )
        webview.start()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
