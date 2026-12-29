"""Small HTTP helper shared by venue adapters (stdlib only, polite retries)."""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

__all__ = ["HttpClient", "HttpError", "parse_float", "parse_json_field", "decode_body"]

USER_AGENT = "implied-research/0.1 (+https://github.com/JunLogic)"


class HttpError(RuntimeError):
    pass


class HttpClient:
    def __init__(self, base_url: str, min_interval: float = 0.25, retries: int = 3, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.min_interval = min_interval
        self.retries = retries
        self.timeout = timeout
        self._last = 0.0

    def get(self, path: str, params: Optional[dict] = None) -> Any:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        url = f"{self.base_url}/{path.lstrip('/')}"
        if params:
            url += "?" + urllib.parse.urlencode(params, doseq=True)
        delay = 1.0
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json",
                                                       "Accept-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(decode_body(resp.read(), resp.headers.get("Content-Encoding", "")))
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                body = e.read().decode("utf-8", "replace")[:300]
                raise HttpError(f"GET {url} -> {e.code}: {body}") from e
            except urllib.error.URLError as e:
                if attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise HttpError(f"GET {url} failed: {e.reason}") from e
        raise HttpError(f"GET {url} failed after retries")  # pragma: no cover


def decode_body(raw: bytes, encoding: str = "") -> str:
    """Decode a response body; Polymarket serves large pages gzip-only (406 without Accept-Encoding)."""
    if "gzip" in (encoding or "").lower() or raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw.decode("utf-8")


def parse_float(value: Any, cents: bool = False) -> Optional[float]:
    """Accept numbers, numeric strings, fixed-point strings; optional cents -> dollars."""
    if value is None or value == "":
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x / 100.0 if cents else x


def parse_json_field(value: Any) -> Any:
    """Polymarket encodes some arrays as JSON strings ("[\"Yes\", \"No\"]")."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value
