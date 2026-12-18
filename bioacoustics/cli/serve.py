"""Server launcher shared by the unified CLI and root compatibility script."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import webbrowser
from typing import Sequence

import uvicorn


def _is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", port)) == 0


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch Bioacoustics Suite Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    if getattr(sys, "frozen", False):
        os.chdir(os.path.dirname(sys.executable))

    port = args.port
    while _is_port_in_use(args.host, port) and port < args.port + 20:
        port += 1

    browse_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        os.environ["BIOSUITE_BOUND_NON_LOOPBACK"] = "1"
        if not os.environ.get("BIOSUITE_API_TOKEN"):
            print(
                "[SECURITY] Bound to non-loopback host without BIOSUITE_API_TOKEN. "
                "Set BIOSUITE_API_TOKEN to require Bearer authentication on /api/* endpoints."
            )
    url = f"http://{browse_host}:{port}"
    print(f"Bioacoustics Suite running at {url}")
    if args.open:
        webbrowser.open(url)

    if args.reload and not getattr(sys, "frozen", False):
        uvicorn.run("bioacoustics.api:app", host=args.host, port=port, reload=True)
    else:
        from ..api import app

        uvicorn.run(app, host=args.host, port=port)
