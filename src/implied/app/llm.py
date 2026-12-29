"""LLM layer for the app: local Ollama with JSON-schema structured outputs.

The app asks the LLM for exactly three things (D-13): parse a question, label
candidate markets, and (M7) compile a plain-English edit into a patch. Each call
is ``chat_json(task, system, user, schema_model) -> schema_model instance``:

* :class:`OllamaLLM` posts to ``/api/chat`` with ``format`` = the Pydantic model's
  JSON schema, ``think: false``, temperature 0 and a fixed seed (D-14). Output is
  validated against the schema; invalid output is retried (2 retries), then
  raises :class:`LLMError` so callers fall back to rules.
* :class:`FakeLLM` returns recorded JSON per task (tests, CI: no Ollama needed).
* :class:`NoLLM` is always unavailable: callers use the rule-based path.
* :class:`CachedLLM` wraps another LLM and stores every response on disk keyed by
  a hash of (model, task, prompt, schema). The demo pack and repeated evaluations
  use it so the same question never needs the model twice.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Type, TypeVar, Union

from pydantic import BaseModel, ValidationError

__all__ = ["AppLLM", "LLMError", "LLMUnavailable", "OllamaLLM", "FakeLLM", "NoLLM", "CachedLLM",
           "make_llm", "llm_check"]

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model answered, but not with valid output (after retries), or the server failed."""


class LLMUnavailable(LLMError):
    """No model to ask (NoLLM, Ollama down, or a cache miss in cache-only mode)."""


class AppLLM(Protocol):
    name: str

    def available(self) -> bool: ...  # pragma: no cover

    def chat_json(self, task: str, system: str, user: str, schema: Type[T]) -> T: ...  # pragma: no cover


def _strip_think(text: str) -> str:
    import re

    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _parse(text: str, schema: Type[T]) -> T:
    body = _strip_think(text)
    try:
        return schema.model_validate_json(body)
    except ValidationError:
        from ..nl.planner import extract_json  # tolerate code fences / prose around the JSON

        return schema.model_validate(extract_json(body))


class OllamaLLM:
    def __init__(self, model: str = "qwen3:4b", base_url: str = "http://localhost:11434", timeout: float = 60.0,
                 retries: int = 2, seed: int = 0, temperature: float = 0.0, num_ctx: int = 8192,
                 embed_model: str = "nomic-embed-text", keep_alive: str = "30m"):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.timeout, self.retries, self.seed, self.temperature = timeout, retries, seed, temperature
        self.num_ctx, self.embed_model, self.keep_alive = num_ctx, embed_model, keep_alive
        self.name = f"ollama:{model}"
        self.last_stats: dict = {}
        self._available: Optional[bool] = None

    # ---------------------------------------------------------------- http
    def _req(self, path: str, body: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        url = f"{self.base_url}{path}"
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                     method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise LLMError(f"{url} -> {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise LLMUnavailable(f"{url} unreachable: {e}") from e

    def models(self) -> list[str]:
        return [m.get("name", "") for m in self._req("/api/tags", timeout=2.0).get("models", [])]

    def available(self, refresh: bool = False) -> bool:
        if self._available is None or refresh:
            try:
                names = set(self.models())
                self._available = self.model in names or f"{self.model}:latest" in names
            except LLMError:
                self._available = False
        return self._available

    # ---------------------------------------------------------------- chat
    def chat_raw(self, system: str, user: str, fmt: Any = None, num_predict: int = 2048) -> dict:
        body = {"model": self.model, "stream": False, "think": False, "keep_alive": self.keep_alive,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx,
                            "num_predict": num_predict}}
        if fmt is not None:
            body["format"] = fmt
        t0 = time.time()
        out = self._req("/api/chat", body)
        ns = 1e-9
        self.last_stats = {
            "wall_s": round(time.time() - t0, 3),
            "load_s": round(out.get("load_duration", 0) * ns, 3),
            "prompt_tokens": out.get("prompt_eval_count", 0),
            "prompt_s": round(out.get("prompt_eval_duration", 0) * ns, 3),
            "eval_tokens": out.get("eval_count", 0),
            "eval_s": round(out.get("eval_duration", 0) * ns, 3),
        }
        ev = self.last_stats["eval_s"]
        self.last_stats["tokens_per_s"] = round(self.last_stats["eval_tokens"] / ev, 1) if ev else None
        return out

    def chat_json(self, task: str, system: str, user: str, schema: Type[T]) -> T:
        last: Optional[Exception] = None
        for _ in range(self.retries + 1):
            out = self.chat_raw(system, user, fmt=schema.model_json_schema())
            text = (out.get("message") or {}).get("content", "")
            try:
                return _parse(text, schema)
            except (ValidationError, ValueError) as e:
                last = e
        raise LLMError(f"{task}: invalid output after {self.retries + 1} tries: {str(last)[:300]}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = self._req("/api/embed", {"model": self.embed_model, "input": texts, "keep_alive": self.keep_alive})
        return out.get("embeddings") or []


Response = Union[dict, list, Callable[[str, str], dict]]


class FakeLLM:
    """Recorded responses per task. A list cycles through its items; a callable gets (system, user)."""

    def __init__(self, responses: Optional[dict] = None, name: str = "fake"):
        self.responses = dict(responses or {})
        self.calls: list[tuple[str, str, str]] = []
        self.name = name
        self._i: dict[str, int] = {}

    def available(self) -> bool:
        return True

    def chat_json(self, task: str, system: str, user: str, schema: Type[T]) -> T:
        self.calls.append((task, system, user))
        if task not in self.responses:
            raise LLMError(f"FakeLLM has no response for task {task!r}")
        r = self.responses[task]
        if callable(r):
            r = r(system, user)
        elif isinstance(r, list):
            i = self._i.get(task, 0)
            self._i[task] = i + 1
            r = r[min(i, len(r) - 1)]
        if isinstance(r, str):
            return _parse(r, schema)
        return schema.model_validate(r)


class NoLLM:
    name = "none"

    def available(self) -> bool:
        return False

    def chat_json(self, task: str, system: str, user: str, schema: Type[T]) -> T:
        raise LLMUnavailable("no LLM configured (no-LLM mode)")


class CachedLLM:
    """Disk cache in front of another LLM. ``cache_only=True`` never calls the inner model."""

    def __init__(self, inner, cache_dir: Path, cache_only: bool = False, read_cache: Optional[Path] = None,
                 namespace: Optional[str] = None):
        self.read_cache = read_cache
        self.namespace = namespace
        self.inner, self.dir, self.cache_only = inner, Path(cache_dir), cache_only
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = getattr(inner, "name", "llm")
        self.hits = self.misses = 0

    def available(self) -> bool:
        return True if self.cache_only else self.inner.available()

    def key(self, task: str, system: str, user: str, schema) -> str:
        parts = [self.name, task, system, user, schema.model_json_schema()]
        if self.namespace is not None:
            parts.append(self.namespace)
        h = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        return h[:32]

    def chat_json(self, task: str, system: str, user: str, schema: Type[T]) -> T:
        path = self.dir / f"{task}-{self.key(task, system, user, schema)}.json"
        if self.read_cache and (self.read_cache / path.name).is_file():
            path = self.read_cache / path.name
        if path.exists():
            self.hits += 1
            return schema.model_validate_json(path.read_text(encoding="utf-8"))
        self.misses += 1
        if self.cache_only:
            raise LLMUnavailable(f"cache miss for {task} (cache-only mode)")
        out = self.inner.chat_json(task, system, user, schema)
        path.write_text(out.model_dump_json(), encoding="utf-8")
        return out


def make_llm(cfg, mode: str = "auto"):
    """``mode``: auto (Ollama if up, else NoLLM) | ollama | none."""
    if mode == "none" or cfg.no_llm:
        return NoLLM()
    llm = OllamaLLM(cfg.llm_model, cfg.ollama_url, seed=cfg.seed)
    if mode == "ollama":
        return llm
    return llm if llm.available() else NoLLM()


def llm_check(llm: OllamaLLM) -> dict:
    """Load the model, then time one small structured call. Returns the numbers to print."""

    class Ping(BaseModel):
        answer: str
        n: int

    out: dict = {"model": llm.model, "base_url": llm.base_url}
    try:
        out["installed_models"] = llm.models()
    except LLMError as e:
        out["error"] = str(e)
        out["ok"] = False
        return out
    out["model_present"] = llm.available(refresh=True)
    if not out["model_present"]:
        out["ok"] = False
        out["error"] = f"model {llm.model} not pulled (run: ollama pull {llm.model})"
        return out
    t0 = time.time()
    llm.chat_raw("Reply with OK.", "OK?", num_predict=4)
    out["load_s"] = round(time.time() - t0, 2)
    out["load_stats"] = dict(llm.last_stats)
    t1 = time.time()
    r = llm.chat_json("ping", "Return JSON.", "Give answer='pong' and n=the number of letters in 'pong'.", Ping)
    out["latency_s"] = round(time.time() - t1, 2)
    out["call_stats"] = dict(llm.last_stats)
    out["tokens_per_s"] = llm.last_stats.get("tokens_per_s")
    out["reply"] = r.model_dump()
    # a longer generation gives a steadier tokens/s figure
    llm.chat_raw("You are terse.", "List the twelve months of the year, comma-separated.", num_predict=120)
    out["tokens_per_s_long"] = llm.last_stats.get("tokens_per_s")
    out["ok"] = True
    return out
