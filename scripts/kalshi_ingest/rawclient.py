"""Cached, rate-limited, unauthenticated Kalshi GET client for the D-49 ingest.

* Public market-data endpoints only: no keys, no account, no orders.
* Shared throttle across worker threads, default 2.5 req/s (KALSHI_SCOPE K1: 2.5 drew no 429s).
* Exponential backoff on 429 / 5xx / network errors (2 s doubling to 120 s, 8 attempts).
* 429 control: over any trailing 10-minute window with >= MIN_WINDOW_REQ attempts, if more than
  2% were 429s the rate is halved and the window restarts. After MAX_HALVINGS halvings a further
  breach, or STREAK_STOP consecutive 429s, raises :class:`StopIngest` so the run stops cleanly.
* Every response is redacted (seal.redact_payload) before it is cached or returned; candle
  requests with end_ts after 2026-11-30T23:59:59Z are refused before any network call.
* Cache: <raw_dir>/<first path part>/<h[:2]>/<h>.json.gz, keyed by path + sorted params, so a
  re-run replays cached responses and is idempotent.
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from seal import check_candle_request, redact_payload

BASE_URL = "https://external-api.kalshi.com/trade-api/v2"
USER_AGENT = "implied-research-ingest/0.1"
WINDOW_S = 600
MAX_429_SHARE = 0.02
MIN_WINDOW_REQ = 100
MAX_HALVINGS = 3
STREAK_STOP = 20
ATTEMPTS = 8


class StopIngest(RuntimeError):
    """Persistent 429s: stop the whole run cleanly (it is resumable)."""


class NotFound(RuntimeError):
    pass


class BadRequest(RuntimeError):
    pass


class RawClient:
    def __init__(self, raw_dir: str, rps: float = 2.5, log=print, base_url: str = BASE_URL, offline: bool = False):
        self.raw_dir = raw_dir
        self.base_url = base_url.rstrip("/")
        self.rps = float(rps)
        self.log = log
        self.offline = offline
        self._last = 0.0
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self.window = collections.deque()  # (t, is_429)
        self.halvings = 0
        self.streak429 = 0
        self.stopped = None
        self.stats = {"requests": 0, "ok": 0, "cache_hits": 0, "n429": 0, "n5xx": 0, "net_err": 0, "n404": 0,
                      "n400": 0, "bytes": 0, "rate_halvings": 0}
        os.makedirs(raw_dir, exist_ok=True)

    # ------------------------------------------------------------------ cache
    def key(self, path, params):
        q = urllib.parse.urlencode(sorted((k, v) for k, v in params.items() if v is not None))
        label = f"{path}?{q}"
        h = hashlib.sha1(label.encode()).hexdigest()[:24]
        sub = path.strip("/").split("/")[0] or "root"
        if sub == "historical" and "candlesticks" in path:
            sub = "historical_candles"
        elif sub == "series" and "candlesticks" in path:
            sub = "live_candles"
        elif path.startswith("markets/candlesticks"):
            sub = "batch_candles"
        return os.path.join(self.raw_dir, sub, h[:2], f"{h}.json.gz"), label

    def cached(self, path, params):
        fpath, _ = self.key(path, {k: v for k, v in (params or {}).items() if v is not None})
        if os.path.exists(fpath):
            with gzip.open(fpath, "rt", encoding="utf-8") as f:
                return json.load(f)["body"]
        return None

    # --------------------------------------------------------------- throttle
    def _throttle(self):
        with self._lock:
            now = time.time()
            slot = max(now, self._last + 1.0 / self.rps)
            self._last = slot
        if slot > now:
            time.sleep(slot - now)

    def _note(self, is429: bool):
        with self._stats_lock:
            now = time.time()
            self.window.append((now, is429))
            while self.window and self.window[0][0] < now - WINDOW_S:
                self.window.popleft()
            self.streak429 = self.streak429 + 1 if is429 else 0
            if self.streak429 >= STREAK_STOP:
                self.stopped = f"{self.streak429} consecutive 429s"
                return
            n = len(self.window)
            k = sum(1 for _, b in self.window if b)
            if n >= MIN_WINDOW_REQ and k / n > MAX_429_SHARE:
                if self.halvings >= MAX_HALVINGS:
                    self.stopped = f"429 share {k}/{n} > 2% over 10 min after {self.halvings} halvings (rate {self.rps:.3f}/s)"
                    return
                self.halvings += 1
                self.stats["rate_halvings"] += 1
                self.rps /= 2.0
                self.window.clear()
                self.log(f"RATE: 429 share {k}/{n} > 2% in 10 min; halving rate to {self.rps:.3f} req/s")

    def window_stats(self):
        with self._stats_lock:
            n = len(self.window)
            return n, sum(1 for _, b in self.window if b)

    # -------------------------------------------------------------------- GET
    def get(self, path, params=None):
        params = {k: v for k, v in (params or {}).items() if v is not None}
        if "candlesticks" in path:
            check_candle_request(params)
        fpath, label = self.key(path, params)
        if os.path.exists(fpath):
            with self._stats_lock:
                self.stats["cache_hits"] += 1
            with gzip.open(fpath, "rt", encoding="utf-8") as f:
                return json.load(f)["body"]
        if self.offline:
            raise NotFound(f"offline and not cached: {label}")
        url = f"{self.base_url}/{path.lstrip('/')}" + (("?" + urllib.parse.urlencode(params)) if params else "")
        delay = 2.0
        for attempt in range(ATTEMPTS):
            if self.stopped:
                raise StopIngest(self.stopped)
            self._throttle()
            with self._stats_lock:
                self.stats["requests"] += 1
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json",
                                                       "Accept-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read()
                    if "gzip" in (resp.headers.get("Content-Encoding") or "") or raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                self._note(False)
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    with self._stats_lock:
                        self.stats["n429"] += 1
                    self._note(True)
                elif e.code >= 500:
                    with self._stats_lock:
                        self.stats["n5xx"] += 1
                    self._note(False)
                else:
                    self._note(False)
                    body = e.read()[:300].decode("utf-8", "replace")
                    with self._stats_lock:
                        self.stats["n404" if e.code == 404 else "n400"] += 1
                    exc = NotFound if e.code == 404 else BadRequest
                    raise exc(f"GET {label} -> {e.code}: {body}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                with self._stats_lock:
                    self.stats["net_err"] += 1
            if attempt < ATTEMPTS - 1:
                time.sleep(delay)
                delay = min(delay * 2, 120.0)
        else:
            raise RuntimeError(f"GET {label} failed after {ATTEMPTS} attempts")
        body = redact_payload(json.loads(raw.decode("utf-8")))
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        tmp = fpath + ".tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump({"label": label, "fetched": int(time.time()), "bytes": len(raw), "body": body}, f)
        os.replace(tmp, fpath)
        with self._stats_lock:
            self.stats["ok"] += 1
            self.stats["bytes"] += len(raw)
        return body
