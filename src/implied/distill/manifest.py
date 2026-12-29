"""The run manifest: configuration, data hash, code commit, seeds and adapter hash, written next to the adapter."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Optional

__all__ = ["sha256_file", "sha256_json", "git_commit", "build_manifest", "write_manifest", "read_manifest"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    """Hash of the canonical JSON of a dict or dataclass (sorted keys, no whitespace)."""
    if is_dataclass(obj):
        obj = asdict(obj)
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def git_commit(cwd=None) -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def build_manifest(config, data_path, adapter_dir, *, extra: Optional[dict] = None, cwd=None) -> dict:
    """``config``: the run config (dataclass or dict). ``adapter_dir``: holds adapter_model.safetensors and head.pt."""
    adapter_dir = Path(adapter_dir)
    hashes = {p.name: sha256_file(p) for p in sorted(adapter_dir.glob("*")) if p.name in ("adapter_model.safetensors",
                                                                                        "head.pt")}
    cfg = asdict(config) if is_dataclass(config) else dict(config)
    m = {"config": cfg, "config_sha256": sha256_json(cfg), "data_file": str(data_path),
         "data_sha256": sha256_file(data_path), "adapter_sha256": hashes.get("adapter_model.safetensors"),
         "head_sha256": hashes.get("head.pt"), "code_commit": git_commit(cwd), "python": platform.python_version(),
         "seed": cfg.get("seed"), "written_at_unix": int(time.time())}
    try:
        import torch
        import transformers
        m["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
        import peft
        m["versions"]["peft"] = peft.__version__
    except ImportError:  # the manifest of a data-only run
        pass
    m.update(extra or {})
    return m


def write_manifest(manifest: dict, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return sha256_file(path)


def read_manifest(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
