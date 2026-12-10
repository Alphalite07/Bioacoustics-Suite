"""Main entrypoint for the Bioacoustics Suite web server (source & frozen .exe compatible)."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import webbrowser

import uvicorn


def _is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", port)) == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Bioacoustics Suite Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    parser.add_argument("--reload", action="store_true", help="Enable hot reload for development")
    args = parser.parse_args()

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    if getattr(sys, "frozen", False):
        os.chdir(os.path.dirname(sys.executable))

    port = args.port
    while _is_port_in_use(args.host, port) and port < args.port + 20:
        port += 1

    browse_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{browse_host}:{port}"
    print(f"Bioacoustics Suite running at {url}")

    if args.open:
        webbrowser.open(url)

    if args.reload and not getattr(sys, "frozen", False):
        uvicorn.run("bioacoustics.api:app", host=args.host, port=port, reload=True)
    else:
        from bioacoustics.api import app

        uvicorn.run(app, host=args.host, port=port)


if __name__ == "__main__":
    main()
