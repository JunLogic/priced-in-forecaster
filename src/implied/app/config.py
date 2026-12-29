"""App configuration: paths, model choice, defaults.

Everything the app writes lives under ``~/.implied/`` (override with ``IMPLIED_HOME``,
which tests always set to a temporary directory). Optional ``~/.implied/config.toml``:

    [llm]
    model = "qwen3:4b"
    base_url = "http://localhost:11434"

    [data]
    pm_db = "/path/to/pm.db"

Environment variables win over the file: ``IMPLIED_LLM_MODEL``, ``IMPLIED_OLLAMA_URL``,
``IMPLIED_PM_DB``, ``IMPLIED_LIVE_DB``, ``IMPLIED_NO_LLM=1``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

__all__ = ["AppConfig", "load_config", "implied_home", "DEFAULT_MODEL", "DEFAULT_SEED"]

DEFAULT_MODEL = "qwen3:4b"
DEFAULT_OLLAMA = "http://localhost:11434"
DEFAULT_SEED = 0


def implied_home() -> Path:
    return Path(os.environ.get("IMPLIED_HOME") or (Path.home() / ".implied")).expanduser()


def _read_toml(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python 3.10
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass
class AppConfig:
    home: Path
    llm_model: str = DEFAULT_MODEL
    ollama_url: str = DEFAULT_OLLAMA
    no_llm: bool = False
    pm_db: Optional[Path] = None
    live_db: Optional[Path] = None
    seed: int = DEFAULT_SEED
    top_k: int = 30
    min_volume_live: float = 1000.0
    stale_hours_live: float = 24.0
    stale_days_asof: float = 3.0
    extra: dict = field(default_factory=dict)

    @property
    def scenarios_dir(self) -> Path:
        return self.home / "scenarios"

    @property
    def cache_dir(self) -> Path:
        return self.home / "cache"


def load_config(home: Optional[Path] = None) -> AppConfig:
    home = Path(home) if home else implied_home()
    t = _read_toml(home / "config.toml")
    llm, data = t.get("llm", {}), t.get("data", {})
    env = os.environ
    pm = env.get("IMPLIED_PM_DB") or data.get("pm_db")
    if not pm:
        for cand in (Path.cwd() / "pm.db", _repo_root() / "pm.db"):
            if cand.exists():
                pm = str(cand)
                break
    live = env.get("IMPLIED_LIVE_DB") or data.get("live_db") or str(home / "live.db")
    return AppConfig(
        home=home,
        llm_model=env.get("IMPLIED_LLM_MODEL") or llm.get("model") or DEFAULT_MODEL,
        ollama_url=(env.get("IMPLIED_OLLAMA_URL") or llm.get("base_url") or DEFAULT_OLLAMA).rstrip("/"),
        no_llm=env.get("IMPLIED_NO_LLM", "") not in ("", "0") or bool(llm.get("disabled", False)),
        pm_db=Path(pm).expanduser() if pm else None,
        live_db=Path(live).expanduser(),
        seed=int(t.get("seed", DEFAULT_SEED)),
        top_k=int(t.get("top_k", 30)),
        extra=t,
    )
