"""A real browser for the page tests: headless Edge or Chrome, driven by node. Tests that need it are skipped where one of them is missing."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PLACES = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
BROWSER = next((x for x in (shutil.which(n) for n in ("google-chrome", "chromium", "chromium-browser", "msedge", "chrome")) if x), None) or next((p for p in PLACES if Path(p).is_file()), None)


def _node() -> bool:
    n = shutil.which("node")
    return bool(n) and subprocess.run([n, "-e", "process.exit(typeof WebSocket === 'function' ? 0 : 1)"], capture_output=True).returncode == 0


needs_browser = pytest.mark.skipif(not (BROWSER and _node()), reason="needs Edge or Chrome, and node 22 or newer")


def drive(tmp_path: Path, page: str, steps: list, width: int = 1280) -> list:
    """Opens ``page`` (HTML, or an address) and returns the result of each step; "SEEN" gives all that a reader sees or hears. A script error on the page fails the test."""
    url = page
    if not page.startswith("http"):
        f = tmp_path / "page.html"
        f.write_text(page, encoding="utf-8")
        url = f.as_uri()
    r = subprocess.run(["node", str(Path(__file__).with_name("browser_drive.js")), BROWSER, url, str(width), str(tmp_path / f"profile{width}")], input=json.dumps(steps),
                       capture_output=True, text=True, encoding="utf-8", timeout=100)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert not got["errors"], got["errors"]
    return got["out"]
