"""Smoke-test the installed Studio interface in headless Chromium."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

from playwright.sync_api import sync_playwright


def wait_for_server(url: str, process: subprocess.Popen[bytes]) -> None:
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Studio exited before startup with status {process.returncode}.")
        try:
            with opener.open(url, timeout=2):
                return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Studio did not start at {url}.")


def main() -> None:
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7865"))
    url = f"http://127.0.0.1:{port}"
    environment = os.environ.copy()
    environment.update({"NO_PROXY": "127.0.0.1,localhost,::1", "no_proxy": "127.0.0.1,localhost,::1"})
    process = subprocess.Popen(
        ["chimera-ml", "studio", "--host", "127.0.0.1", "--port", str(port)],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_server(url, process)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_timeout(1000)
            assert page.locator("body").inner_text()
            browser.close()
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    print(f"Studio Chromium smoke passed on {sys.platform}")


if __name__ == "__main__":
    main()
