"""Build standalone Windows .exe bundles (Desktop App & Server) via PyInstaller."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Package Bioacoustics Suite as Windows .exe")
    parser.add_argument(
        "--mode",
        choices=["desktop", "server", "both"],
        default="both",
        help="Which executable target to build (default: both)",
    )
    parser.add_argument("--onefile", action="store_true", help="Bundle into single .exe file")
    args = parser.parse_args(argv)

    if not os.path.isdir(os.path.join("frontend", "dist")):
        raise SystemExit("Missing frontend/dist. Run 'npm --prefix frontend run build' first.")

    try:
        import PyInstaller  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyInstaller is not installed in this environment.\n"
            "Install it with: uv pip install pyinstaller (or pip install pyinstaller)"
        ) from exc

    sep = ";" if os.name == "nt" else ":"
    common_flags = [
        "--noconfirm",
        "--clean",
        "--onefile" if args.onefile else "--onedir",
        "--add-data",
        f"frontend/dist{sep}frontend/dist",
        "--add-data",
        f"bioacoustics{sep}bioacoustics",
        "--collect-all",
        "parselmouth",
        "--collect-all",
        "librosa",
        "--collect-all",
        "soundfile",
        "--collect-all",
        "torchvision",
        "--collect-data",
        "ultralytics",
        "--collect-submodules",
        "bioacoustics",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.protocols.websockets.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
    ]

    # The desktop build loads pywebview through pythonnet/clr_loader. PyInstaller does
    # not follow those imports on its own, so collect the whole packages and pin the
    # desktop entry module; otherwise the .exe raises "No module named 'webview'" at start.
    desktop_flags: list[str] = []
    for package in ("webview", "pythonnet", "clr_loader"):
        if importlib.util.find_spec(package) is None:
            print(f"Warning: {package} is not installed; skipping --collect-all {package}.")
            continue
        desktop_flags.extend(["--collect-all", package])
    desktop_flags.extend(
        [
            "--hidden-import",
            "bioacoustics.cli.desktop",
            "--hidden-import",
            "webview.platforms.edgechromium",
        ]
    )

    targets: list[tuple[str, str, list[str]]] = []
    if args.mode in ("server", "both"):
        targets.append(("BioacousticsSuite_Server", "server.py", []))
    if args.mode in ("desktop", "both"):
        targets.append(
            ("BioacousticsSuite_Desktop", "launch_desktop.py", ["--windowed", *desktop_flags])
        )

    for name, entry, extra in targets:
        cmd = [sys.executable, "-m", "PyInstaller", "--name", name, *common_flags, *extra, entry]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
