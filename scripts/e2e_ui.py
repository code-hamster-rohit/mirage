"""Browser end-to-end test of the Mirage web app (Playwright + headless Chromium).

    pip install playwright && python -m playwright install chromium
    python scripts/e2e_ui.py --clips a.wav b.wav c.wav --out runs/e2e_ui

Starts the real server, walks through consent -> upload -> build -> speak -> verify -> delete,
records browser console errors and saves screenshots of every step (light and dark theme).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = ("Hello! This is a short demonstration of Mirage. The voice you are hearing was cloned from three short, "
        "consented recordings, and every sentence it produces carries an inaudible watermark.")


def wait_http(url: str, timeout: float = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise TimeoutError(url)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", default="runs/e2e_ui")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--preset", default="quality", choices=["fast", "balanced", "quality"])
    ap.add_argument("--device", default=None, help="e.g. cpu (default: auto)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MIRAGE_HOME=str(out / "home"), HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    cmd = [sys.executable, "-m", "mirage"] + (["--device", a.device] if a.device else []) + ["serve", "--port", str(a.port)]
    server = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    errors: list[str] = []
    report: dict = {}
    try:
        wait_http(base + "/api/health")
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.goto(base + "/")
            page.wait_for_selector("#status.pill-good", timeout=240_000)  # models warmed up
            page.screenshot(path=str(out / "01_create_empty.png"), full_page=True)

            page.check("#consent-check")
            page.fill("#voice-label", "E2E demo voice")
            page.set_input_files("#file-input", [str(Path(c).resolve()) for c in a.clips])
            page.wait_for_function("document.querySelectorAll('#clip-list .clip').length >= %d" % len(a.clips))
            page.wait_for_timeout(500)
            page.screenshot(path=str(out / "02_clips_added.png"), full_page=True)
            t0 = time.time()
            page.click("#build-btn")
            page.wait_for_selector("#cartridge-view .card", timeout=300_000)
            report["onboard_sec"] = round(time.time() - t0, 1)
            page.screenshot(path=str(out / "03_cartridge.png"), full_page=True)

            page.click("#go-speak")
            page.fill("#text", TEXT)
            report["default_preset"] = page.get_attribute("#preset button.on", "data-preset")
            page.click(f"#preset button[data-preset={a.preset}]")
            report["takes_per_chunk_shown"] = page.input_value("#a-takes")
            t0 = time.time()
            page.click("#speak-btn")
            page.wait_for_selector("#speak-result audio", timeout=900_000)
            report["synth_sec"] = round(time.time() - t0, 1)
            page.wait_for_timeout(800)
            report["result_tiles"] = " | ".join(page.inner_text("#speak-result .tiles").split("\n"))
            report["takes_kept"] = [c.inner_text() for c in page.query_selector_all("#speak-result tbody tr td:nth-child(4)")]
            page.screenshot(path=str(out / "04_speech.png"), full_page=True)
            audio_url = page.get_attribute("#speak-result audio", "src")
            wav = urllib.request.urlopen(base + audio_url).read()
            (out / "speech.wav").write_bytes(wav)
            # hover the identity chart, if present, to exercise the tooltip
            if page.query_selector("#identity-chart svg rect"):
                box = page.query_selector("#identity-chart svg rect").bounding_box()
                page.mouse.move(box["x"] + box["width"] * 0.6, box["y"] + box["height"] / 2)
                page.wait_for_timeout(200)
                page.screenshot(path=str(out / "05_chart_hover.png"))

            page.click(".tab[data-tab=verify]")
            page.set_input_files("#verify-input", str(out / "speech.wav"))
            page.wait_for_selector("#verify-result .card", timeout=120_000)
            report["verify_badge"] = page.inner_text("#verify-result .badge")
            page.screenshot(path=str(out / "06_verify.png"), full_page=True)

            page.click(".tab[data-tab=voices]")
            page.wait_for_selector("#voices-table table")
            page.screenshot(path=str(out / "07_voices.png"), full_page=True)
            page.click("#theme")
            page.click(".tab[data-tab=speak]")
            page.wait_for_timeout(300)
            page.screenshot(path=str(out / "08_speak_dark.png"), full_page=True)
            page.click("#theme")

            page.click(".tab[data-tab=voices]")
            page.once("dialog", lambda d: d.accept())
            page.click("[data-del]")
            page.wait_for_selector("text=No voice cartridges yet", timeout=30_000)
            report["deleted"] = True
            page.click(".tab[data-tab=about]")
            page.screenshot(path=str(out / "09_about.png"), full_page=True)
            browser.close()
        report["console_errors"] = errors
        (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report, indent=1))
        return 0 if not [e for e in errors if e.startswith(("error", "pageerror"))] else 1
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    sys.exit(main())
