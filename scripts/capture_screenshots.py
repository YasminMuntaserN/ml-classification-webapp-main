"""Automated screenshot capture for the deliverable.

Launches the Streamlit app on a temporary port, drives it end-to-end with
Playwright (using the system Chrome — no browser download), and saves PNGs of
the Data, Results and Prediction views to ``screenshots/``.

Run from the project root (after `pip install playwright`):

    python -m scripts.capture_screenshots

Requires Google Chrome to be installed (Playwright launches it via
``channel="chrome"``).
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

PORT = 8502
BASE_URL = f"http://localhost:{PORT}"
HEALTH_URL = f"{BASE_URL}/_stcore/health"


def _wait_for_server(timeout: float = 60.0) -> None:
    """Poll Streamlit's health endpoint until it reports ok."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(HEALTH_URL, timeout=2).text.strip() == "ok":
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1)
    raise RuntimeError("Streamlit server did not become ready in time.")


def _start_streamlit() -> subprocess.Popen:
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    exe = str(python) if python.exists() else sys.executable
    return subprocess.Popen(
        [exe, "-m", "streamlit", "run", "app.py",
         "--server.port", str(PORT),
         "--server.headless", "true",
         "--browser.gatherUsageStats", "false"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> int:
    from playwright.sync_api import sync_playwright

    config.SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = _start_streamlit()
    try:
        _wait_for_server()

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1320, "height": 1000})
            page.goto(BASE_URL, wait_until="networkidle")

            # ---- 1. Data view ------------------------------------------------
            page.get_by_role(
                "button", name=re.compile("Use sample Heart Disease dataset")
            ).click()
            # Wait for the sidebar status delta to settle (it renders last, so
            # this guarantees a consistent screenshot — not a one-run-stale one).
            page.get_by_text(re.compile(r"rows=303")).wait_for(timeout=30_000)
            page.get_by_text("Target distribution").wait_for(timeout=30_000)
            page.wait_for_timeout(1500)
            page.screenshot(
                path=str(config.SCREENSHOTS_DIR / "01_data.png"), full_page=True
            )
            print("saved 01_data.png")

            # ---- 2. Train ----------------------------------------------------
            page.get_by_role("tab", name=re.compile("Train")).click()
            page.wait_for_timeout(500)
            page.get_by_role("button", name=re.compile("Train models")).click()
            # Wait for the training-complete banner (generous for SVM).
            page.get_by_text(re.compile("Best so far")).wait_for(timeout=180_000)
            print("training finished")

            # ---- 3. Results view --------------------------------------------
            page.get_by_role("tab", name=re.compile("Results")).click()
            page.get_by_text("Comparison table").wait_for(timeout=30_000)
            # Ensure the sidebar reflects the trained state before capturing.
            page.get_by_text(
                re.compile(r"trained \(this session\)")
            ).wait_for(timeout=30_000)
            page.wait_for_timeout(2500)  # let matplotlib figures paint
            page.screenshot(
                path=str(config.SCREENSHOTS_DIR / "02_results.png"), full_page=True
            )
            print("saved 02_results.png")

            # ---- 4. Prediction view -----------------------------------------
            page.get_by_role("tab", name=re.compile("Predict")).click()
            page.get_by_text("Enter feature values").wait_for(timeout=30_000)
            page.wait_for_timeout(800)
            page.get_by_role("button", name=re.compile("Predict")).click()
            page.get_by_text("Predicted class").wait_for(timeout=30_000)
            page.wait_for_timeout(1200)
            page.screenshot(
                path=str(config.SCREENSHOTS_DIR / "03_prediction.png"),
                full_page=True,
            )
            print("saved 03_prediction.png")

            browser.close()

        print("\nScreenshots written to", config.SCREENSHOTS_DIR)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
