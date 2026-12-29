"""Provider-agnostic LLM interface.

The engine needs exactly one capability: ``complete(system, user) -> str``.
Implementations:

* :class:`OpenAICompatibleLLM`: any server speaking the OpenAI chat-completions
  protocol, including local Ollama (``http://localhost:11434/v1``), Groq,
  OpenRouter, Together and Google's OpenAI-compatible Gemini endpoint. This is
  the free/cheap route: point it at a local model or a free tier.
* :class:`AnthropicLLM`: the Anthropic Messages API.
* :class:`ScriptedLLM`: returns canned responses (tests, offline demos, and
  "human planner" mode where an analyst writes the plan JSON by hand).

Configuration comes from arguments or environment variables
(``IMPLIED_LLM_BASE_URL``, ``IMPLIED_LLM_API_KEY``, ``IMPLIED_LLM_MODEL``,
``ANTHROPIC_API_KEY``). Nothing is hard-coded to a paid service.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Optional, Protocol, Sequence

__all__ = ["LLM", "LLMError", "OpenAICompatibleLLM", "AnthropicLLM", "ScriptedLLM", "llm_from_env", "PRESETS"]


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - protocol
        ...


PRESETS = {
    "ollama": "http://localhost:11434/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "together": "https://api.together.xyz/v1",
    "openai": "https://api.openai.com/v1",
}


def _post(url: str, headers: dict, body: dict, timeout: float) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise LLMError(f"{url} -> {e.code}: {e.read().decode('utf-8', 'replace')[:500]}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"{url} unreachable: {e.reason}") from e


class OpenAICompatibleLLM:
    def __init__(self, model: str, base_url: str = PRESETS["ollama"], api_key: Optional[str] = None,
                 temperature: float = 0.2, max_tokens: int = 4000, json_mode: bool = True, timeout: float = 180.0):
        self.model, self.base_url = model, PRESETS.get(base_url, base_url).rstrip("/")
        self.api_key, self.temperature, self.max_tokens = api_key, temperature, max_tokens
        self.json_mode, self.timeout = json_mode, timeout
        self.name = f"openai-compatible:{self.model}@{self.base_url}"

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            out = _post(f"{self.base_url}/chat/completions", headers, body, self.timeout)
        except LLMError:
            if not self.json_mode:
                raise
            body.pop("response_format", None)  # some servers reject json mode
            out = _post(f"{self.base_url}/chat/completions", headers, body, self.timeout)
        try:
            return out["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected response: {str(out)[:300]}") from e


class AnthropicLLM:
    def __init__(self, model: str, api_key: Optional[str] = None, max_tokens: int = 4000,
                 temperature: float = 0.2, timeout: float = 180.0):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise LLMError("ANTHROPIC_API_KEY not set")
        self.max_tokens, self.temperature, self.timeout = max_tokens, temperature, timeout
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user: str) -> str:
        out = _post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
             "system": system, "messages": [{"role": "user", "content": user}]},
            self.timeout,
        )
        try:
            return "".join(b.get("text", "") for b in out["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as e:
            raise LLMError(f"Unexpected response: {str(out)[:300]}") from e


class ScriptedLLM:
    """Returns responses in order (cycling the last one). Records every prompt it sees."""

    def __init__(self, responses: Sequence[str], name: str = "scripted"):
        if not responses:
            raise ValueError("ScriptedLLM needs at least one response")
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []
        self.name = name

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        i = min(len(self.calls) - 1, len(self.responses) - 1)
        return self.responses[i]


def llm_from_env(provider: Optional[str] = None, model: Optional[str] = None) -> LLM:
    """Build an LLM from CLI flags / environment variables."""
    provider = provider or os.environ.get("IMPLIED_LLM_PROVIDER", "ollama")
    model = model or os.environ.get("IMPLIED_LLM_MODEL")
    if provider == "anthropic":
        if not model:
            raise LLMError("Set --model or IMPLIED_LLM_MODEL for the Anthropic provider")
        return AnthropicLLM(model)
    base = os.environ.get("IMPLIED_LLM_BASE_URL", PRESETS.get(provider, provider))
    if not model:
        raise LLMError("Set --model or IMPLIED_LLM_MODEL (e.g. a local Ollama model name)")
    return OpenAICompatibleLLM(model=model, base_url=base, api_key=os.environ.get("IMPLIED_LLM_API_KEY"))
