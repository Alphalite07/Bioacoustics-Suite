"""Main entrypoint for the Omni-Modal Bioacoustics Suite web server."""

import argparse
import os
import webbrowser

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Omni-Modal Bioacoustics Suite Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    parser.add_argument("--reload", action="store_true", help="Enable hot reload for development")
    args = parser.parse_args()

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    url = f"http://{args.host}:{args.port}"
    print(f"Omni-Modal Bioacoustics Suite running at {url}")

    if args.open:
        webbrowser.open(url)

    uvicorn.run("bioacoustics.api:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
