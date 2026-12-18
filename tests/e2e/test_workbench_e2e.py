"""Real Playwright browser E2E tests for Live Full-Stack Mode and GitHub Pages Static Demo Mode."""

from __future__ import annotations

import functools
import http.server
import io
import os
import socket
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_sync.sync_playwright

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT / "frontend"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_http(url: str, timeout: float = 25.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout}s")


def test_live_fullstack_workbench_e2e(tmp_path):
    """Boot FastAPI + built frontend/dist and verify full-stack interactive workflows."""
    dist_index = FRONTEND_DIR / "dist" / "index.html"
    if not dist_index.is_file():
        pytest.skip("frontend/dist is not built; run npm --prefix frontend run build first.")

    port = _free_port()
    env = os.environ.copy()
    env["BIOSUITE_PROJECT_DB"] = str(tmp_path / "e2e_projects.db")
    env.pop("BIOSUITE_API_TOKEN", None)

    proc = subprocess.Popen(
        [
            os.sys.executable,
            "-m",
            "uvicorn",
            "bioacoustics.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    console_errors: list[str] = []
    failed_requests: list[tuple[int, str]] = []
    api_ok: list[str] = []

    try:
        base_url = f"http://127.0.0.1:{port}"
        _wait_http(f"{base_url}/api/health")

        with sync_playwright() as p:
            browser = p.chromium.launch()
            context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
            page = context.new_page()
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: console_errors.append(str(err)))

            def _on_response(resp):
                if resp.status >= 400:
                    failed_requests.append((resp.status, resp.url))
                elif "/api/" in resp.url and resp.status == 200:
                    api_ok.append(resp.url)

            page.on("response", _on_response)

            page.goto(base_url, wait_until="networkidle")
            page.wait_for_selector(".wk-root", timeout=10000)

            # 1. Load 96 kHz Dolphin demo via real Python backend
            page.get_by_role("button", name="96 kHz Dolphin").click()
            page.wait_for_function("() => document.body.innerText.includes('Backend detectors')", timeout=25000)

            # 2. Assert Canvas spectrogram renders non-blank pixels
            non_blank = page.evaluate(
                """() => {
                    const canvases = Array.from(document.querySelectorAll('canvas.wk-canvas'));
                    if (canvases.length < 2) return false;
                    const c = canvases[1];
                    const ctx = c.getContext('2d');
                    const data = ctx.getImageData(0, 0, Math.min(200, c.width), Math.min(200, c.height)).data;
                    let distinct = new Set();
                    for (let i = 0; i < data.length; i += 16) {
                        distinct.add((data[i] << 16) | (data[i+1] << 8) | data[i+2]);
                        if (distinct.size > 8) return true;
                    }
                    return false;
                }"""
            )
            assert non_blank, "Spectrogram canvas appears blank"

            # 3. Draw a Raven selection box
            canvases = page.locator("canvas.wk-canvas").all()
            box = canvases[1].bounding_box()
            assert box is not None
            page.mouse.move(box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.35)
            page.mouse.down()
            page.mouse.move(box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.65, steps=6)
            page.mouse.up()
            page.wait_for_function("() => document.body.innerText.includes('1 selections')", timeout=10000)

            # 4. Run Praat forensics + Acoustic indices in AI & Forensics preset
            page.locator(".wk-preset", has_text="AI & Forensics").click()
            page.wait_for_timeout(300)
            with page.expect_response(
                lambda r: "/api/analyze/forensics" in r.url and r.status == 200,
                timeout=30000,
            ):
                page.get_by_role("button", name="Run on selection").click()
            page.wait_for_function("() => document.body.innerText.includes('HNR')", timeout=20000)
            with page.expect_response(
                lambda r: "/api/indices" in r.url and r.status == 200,
                timeout=30000,
            ):
                page.get_by_role("button", name="Run 60 s").click()
            page.wait_for_function("() => document.body.innerText.includes('NDSI')", timeout=20000)

            # 5. Open Help -> About & Citations modal (verify ORCID + Copy BibTeX)
            page.locator(".wk-menu-button", has_text="Help").click()
            page.locator(".wk-menu-item", has_text="About & Citations").click()
            page.wait_for_selector(".wk-about", timeout=5000)
            about_html = page.locator(".wk-about").inner_html()
            assert "0009-0009-1770-7700" in about_html
            assert "Anbu Saravanan" in about_html
            page.get_by_role("button", name="Close").click()

            # 6. Download Thesis Bundle .zip via File menu link
            page.locator(".wk-menu-button", has_text="File").click()
            bundle_href = page.locator(".wk-menu-item", has_text="Export Thesis Bundle").get_attribute("href")
            assert bundle_href and bundle_href.endswith(".zip")
            with urllib.request.urlopen(f"{base_url}{bundle_href}", timeout=15) as zresp:
                assert zresp.status == 200
                zbytes = zresp.read()
                with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                    assert "run_manifest.json" in zf.namelist()

            browser.close()

        assert not console_errors, f"Console errors: {console_errors}"
        assert not failed_requests, f"Failed HTTP requests: {failed_requests}"
        assert any("/api/analyze/dolphin" in u for u in api_ok)
        assert any("/api/analyze/forensics" in u for u in api_ok)
        assert any("/api/indices" in u for u in api_ok)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_static_github_pages_demo_e2e(tmp_path):
    """Build and serve the VITE_STATIC_DEMO=true GitHub Pages bundle and verify responsive + interactive E2E."""
    out_dir = tmp_path / "pages_dist"
    env = os.environ.copy()
    env["VITE_BASE_PATH"] = "/Bioacoustics-Suite/"
    env["VITE_STATIC_DEMO"] = "true"
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    subprocess.run(
        [npm_cmd, "--prefix", str(FRONTEND_DIR), "run", "build", "--", "--outDir", str(out_dir)],
        cwd=str(ROOT),
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Mount out_dir under <serve_root>/Bioacoustics-Suite to mirror GitHub Pages routing
    serve_root = tmp_path / "www"
    serve_root.mkdir()
    target_mount = serve_root / "Bioacoustics-Suite"
    out_dir.rename(target_mount)

    port = _free_port()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_root))

    class _QuietHTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    httpd = _QuietHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    console_errors: list[str] = []
    failed_requests: list[tuple[int, str]] = []

    try:
        url = f"http://127.0.0.1:{port}/Bioacoustics-Suite/"
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: console_errors.append(str(err)))
            page.on("response", lambda resp: failed_requests.append((resp.status, resp.url)) if resp.status >= 400 else None)

            page.goto(url, wait_until="networkidle")
            assert "Bioacoustics Suite" in page.locator("h1").inner_text()
            assert "0009-0009-1770-7700" in page.content()

            # Verify every image loaded cleanly
            imgs = page.locator("img").all()
            assert len(imgs) >= 6
            for img in imgs:
                img.scroll_into_view_if_needed()
                page.wait_for_timeout(80)
                assert img.evaluate("el => el.naturalWidth > 0"), f"Broken image: {img.get_attribute('src')}"

            # Responsive overflow check across mobile (390), tablet (768), and desktop (1440)
            for width, height in ((390, 844), (768, 1024), (1440, 900)):
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_timeout(120)
                overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth")
                assert not overflow, f"Horizontal overflow detected at {width}x{height}"

            # Launch Live Workbench Demo and verify precomputed Python outputs + preset switching
            page.get_by_role("button", name="Launch Live Workbench Demo").click()
            page.wait_for_selector(".wk-root", timeout=10000)
            page.wait_for_function("() => document.body.innerText.includes('84 clicks')", timeout=15000)

            for preset_name in ("Triton LTSA", "PAMGuard", "AI & Forensics", "Raven Pro"):
                page.locator(".wk-preset", has_text=preset_name).click()
                page.wait_for_timeout(200)

            page.get_by_role("button", name="← Back to Project Overview").click()
            page.wait_for_selector(".lp-hero", timeout=5000)
            browser.close()

        assert not console_errors, f"Static Pages console errors: {console_errors}"
        assert not failed_requests, f"Static Pages failed requests: {failed_requests}"
    finally:
        httpd.shutdown()
        httpd.server_close()
