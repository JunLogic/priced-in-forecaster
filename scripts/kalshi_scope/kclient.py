"""Polite, unauthenticated Kalshi client for the K1-K5 scoping job (counting only).

- Public market-data endpoints only; no keys, no account, no orders.
- Rate: at most MAX_RPS requests/s. Kalshi documents no number for unauthenticated
  limits; the only documented read budget is Basic = 200 tokens/s at 10 tokens/request
  = 20 req/s. MAX_RPS = 2.5 after 5.0 drew ~16% 429s (run 1 stopped); 2.5 is 1/8 of Basic.
- Exponential backoff on 429/5xx; abort the run after MAX_429_STREAK consecutive 429s.
- Every response is cached (gzip JSON) under CACHE_DIR, after redaction: any market that
  is open, unsettled, or closing/settling after 2026-11-30 keeps only ids, titles,
  category/tags and dates (G3 December window is sealed). Redaction happens before the
  bytes touch disk and before anything is returned to callers.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

BASE_URL = "https://external-api.kalshi.com/trade-api/v2"
CACHE_DIR = r"E:\priced-in-pc\kalshi_scope_cache"
MAX_RPS = 2.5
MAX_429_STREAK = 5
USER_AGENT = "implied-research-scope/0.1"
SEAL_TS = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())  # first sealed second

# Fields a sealed market may keep (ids, titles, category/tags, dates).
SEALED_KEEP = {
    "ticker", "event_ticker", "series_ticker", "market_type", "title", "subtitle", "yes_sub_title",
    "no_sub_title", "category", "tags", "open_time", "close_time", "created_time", "expiration_time",
    "latest_expiration_time", "expected_expiration_time", "mve_collection_ticker",
}
FINAL_STATUSES = {"settled", "finalized", "determined"}


class TooMany429(RuntimeError):
    pass


def iso_ts(s):
    if not s:
        return None
    if isinstance(s, (int, float)):
        return int(s)
    try:
        return int(datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def market_is_sealed(m: dict) -> bool:
    """True unless the market is final AND closed and settled before 2026-12-01 00:00 UTC."""
    status = str(m.get("status") or "").lower()
    if status not in FINAL_STATUSES:
        return True
    close = iso_ts(m.get("close_time"))
    settle = iso_ts(m.get("settlement_ts")) or iso_ts(m.get("expiration_time")) or close
    if close is None or close >= SEAL_TS:
        return True
    if settle is not None and settle >= SEAL_TS:
        return True
    open_t = iso_ts(m.get("open_time"))
    return open_t is not None and open_t >= SEAL_TS


def redact_market(m: dict) -> dict:
    if not market_is_sealed(m):
        return m
    out = {k: v for k, v in m.items() if k in SEALED_KEEP}
    out["_sealed"] = True
    return out


def redact_payload(payload):
    if not isinstance(payload, dict):
        return payload
    if isinstance(payload.get("markets"), list):
        payload["markets"] = [redact_market(m) for m in payload["markets"]]
    if isinstance(payload.get("market"), dict):
        payload["market"] = redact_market(payload["market"])
    for e in payload.get("events") or []:
        if isinstance(e, dict) and isinstance(e.get("markets"), list):
            e["markets"] = [redact_market(m) for m in e["markets"]]
    return payload


class Client:
    def __init__(self, base_url=BASE_URL, cache_dir=CACHE_DIR, max_rps=MAX_RPS, log_path=None):
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self.min_interval = 1.0 / max_rps
        self._last = 0.0
        self._lock = threading.Lock()
        self._loglock = threading.Lock()
        self.abort = False
        self.streak429 = 0
        self.stats = {"requests": 0, "cache_hits": 0, "bytes": 0, "seconds": 0.0, "n429": 0, "n5xx": 0}
        self.log_path = log_path or os.path.join(cache_dir, "_requests.log")
        os.makedirs(cache_dir, exist_ok=True)

    def _key(self, path, params):
        q = urllib.parse.urlencode(sorted((k, v) for k, v in params.items() if v is not None))
        h = hashlib.sha1(f"{path}?{q}".encode()).hexdigest()[:20]
        sub = path.strip("/").split("/")[0].replace("{", "").replace("}", "") or "root"
        return os.path.join(self.cache_dir, sub, h[:2], f"{h}.json.gz"), f"{path}?{q}"

    def _throttle(self):
        with self._lock:
            now = time.time()
            slot = max(now, self._last + self.min_interval)
            self._last = slot
        if slot > now:
            time.sleep(slot - now)

    def get(self, path, params=None):
        params = {k: v for k, v in (params or {}).items() if v is not None}
        fpath, label = self._key(path, params)
        if os.path.exists(fpath):
            self.stats["cache_hits"] += 1
            with gzip.open(fpath, "rt", encoding="utf-8") as f:
                return json.load(f)["body"]
        url = f"{self.base_url}/{path.lstrip('/')}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        delay = 2.0
        for attempt in range(8):
            if self.abort:
                raise TooMany429("aborted after repeated 429s")
            self._throttle()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json",
                                                       "Accept-Encoding": "gzip"})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read()
                    if "gzip" in (resp.headers.get("Content-Encoding") or "") or raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                dt = time.time() - t0
                self.streak429 = 0
                break
            except urllib.error.HTTPError as e:
                code = e.code
                if code == 429:
                    self._log(label, 429, 0, 0.0)
                    self.stats["n429"] += 1
                    self.streak429 += 1
                    if self.streak429 >= MAX_429_STREAK:
                        self.abort = True
                        raise TooMany429(f"{self.streak429} consecutive 429s at {label}")
                elif code >= 500:
                    self.stats["n5xx"] += 1
                else:
                    body = e.read()[:300].decode("utf-8", "replace")
                    self._log(label, code, 0, 0.0)
                    raise RuntimeError(f"GET {label} -> {code}: {body}") from e
                time.sleep(delay)
                delay = min(delay * 2, 120)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                self.stats["n5xx"] += 1
                time.sleep(delay)
                delay = min(delay * 2, 120)
        else:
            raise RuntimeError(f"GET {label} failed after retries")
        self.stats["requests"] += 1
        self.stats["bytes"] += len(raw)
        self.stats["seconds"] += dt
        body = redact_payload(json.loads(raw.decode("utf-8")))
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        with gzip.open(fpath, "wt", encoding="utf-8") as f:
            json.dump({"label": label, "fetched": int(time.time()), "bytes": len(raw), "seconds": round(dt, 3),
                       "body": body}, f)
        self._log(label, 200, len(raw), dt)
        return body

    def _log(self, label, code, nbytes, dt):
        with self._loglock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"{int(time.time())}\t{code}\t{nbytes}\t{dt:.3f}\t{label}\n")

    def paginate(self, path, key, params=None, limit=None, max_pages=10_000):
        params = dict(params or {})
        if limit:
            params["limit"] = limit
        cursor, pages, seen = None, 0, set()
        while pages < max_pages:
            body = self.get(path, {**params, "cursor": cursor})
            for item in body.get(key) or []:
                yield item
            pages += 1
            cursor = body.get("cursor")
            if not cursor or not body.get(key) or cursor in seen:
                return
            seen.add(cursor)
