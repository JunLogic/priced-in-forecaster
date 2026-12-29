"""Shared helpers for the train-v1 GPU scripts (Windows RTX 3080).

* :func:`check_db` verifies the read-only snapshot hash before and after a job.
* :func:`require_gpu_free` refuses to start while Ollama holds a model (one GPU consumer at a time).
* :func:`device_memory` samples total board use with nvidia-smi.
* :func:`process_gpu_memory` samples this process's dedicated and *shared* GPU memory from the Windows
  ``GPU Process Memory`` performance counters. Shared usage above a few hundred MiB means the WDDM driver
  has spilled CUDA allocations into system RAM (the sysmem fallback), which is slow and must be avoided.
* :func:`classify_failure` buckets an invalid completion (think-block, truncated, bad JSON, unknown op,
  schema violation, other).
* :func:`generated_lengths` counts generated tokens and whether each sequence ended with EOS.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from threading import Thread
from typing import Optional

DB_SHA256 = "1add9857231e88d4a045a86ad362a73c11d434c39d2d476ed58e62aea8be8bf5"
SHARED_FALLBACK_BYTES = 512 * 2**20  # shared GPU memory above this is treated as a sysmem fallback

FAILURE_CATEGORIES = ("think-block", "truncated", "bad JSON", "unknown op", "schema violation", "other")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_db(path: str, expected: str = DB_SHA256) -> str:
    got = sha256_file(path)
    if got.lower() != expected.lower():
        raise SystemExit(f"{path}: SHA-256 {got} != expected {expected}; the snapshot changed")
    return got


def ollama_loaded(url: str = "http://127.0.0.1:11434/api/ps", timeout: float = 3.0) -> Optional[list]:
    """Models Ollama holds in memory, or None if no server answers."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return [m.get("name", "?") for m in json.load(r).get("models", [])]
    except OSError:
        return None


def require_gpu_free() -> None:
    loaded = ollama_loaded()
    if loaded:
        raise SystemExit(f"Ollama holds {loaded} in memory; run `ollama stop <model>` before a torch job")


@contextmanager
def device_memory():
    """Sample total board use (all processes, including the desktop) every 250 ms."""
    cmd = ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms=250"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as monitor:
        samples = monitor.stdout
        baseline = int(samples.readline().strip()) * 2**20
        memory = {"baseline_device_bytes": baseline, "peak_device_bytes": baseline}

        def sample():
            for line in samples:
                if line.strip().isdigit():
                    memory["peak_device_bytes"] = max(memory["peak_device_bytes"], int(line) * 2**20)

        worker = Thread(target=sample, daemon=True)
        worker.start()
        try:
            yield memory
        finally:
            monitor.terminate()
            worker.join()


def _parse_typeperf(line: str) -> list:
    return [c.strip('"') for c in line.strip().split('","')]


@contextmanager
def process_gpu_memory(pid: Optional[int] = None, interval_s: int = 1):
    """Peak dedicated and shared GPU memory of one process (Windows only; empty dict elsewhere).

    Start it after CUDA is initialised: the counter instance for the process exists only then.
    """
    memory: dict = {}
    if sys.platform != "win32":
        yield memory
        return
    pid = pid or os.getpid()
    counters = [rf"\GPU Process Memory(pid_{pid}_*)\Shared Usage", rf"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage"]
    cmd = ["typeperf", *counters, "-si", str(interval_s)]
    memory.update(peak_shared_bytes=0, peak_dedicated_bytes=0, shared_samples_over_fallback=0, samples=0)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as monitor:
        def sample():
            header = None
            for line in monitor.stdout:
                cols = _parse_typeperf(line)
                if header is None:
                    if cols and cols[0].startswith("(PDH-CSV"):
                        header = cols
                    continue
                if len(cols) != len(header):
                    continue
                shared = dedicated = 0.0
                for name, value in zip(header[1:], cols[1:]):
                    try:
                        v = float(value)
                    except ValueError:
                        continue
                    if name.endswith("Shared Usage"):
                        shared += v
                    elif name.endswith("Dedicated Usage"):
                        dedicated += v
                memory["samples"] += 1
                memory["peak_shared_bytes"] = max(memory["peak_shared_bytes"], int(shared))
                memory["peak_dedicated_bytes"] = max(memory["peak_dedicated_bytes"], int(dedicated))
                memory["shared_samples_over_fallback"] += int(shared > SHARED_FALLBACK_BYTES)

        worker = Thread(target=sample, daemon=True)
        worker.start()
        try:
            yield memory
        finally:
            time.sleep(interval_s + 0.5)  # let the last sample land
            monitor.terminate()
            worker.join(timeout=5)
            memory["sysmem_fallback"] = memory["peak_shared_bytes"] > SHARED_FALLBACK_BYTES


def generated_lengths(ids, prompt_len: int, eos_ids: set, pad_id: Optional[int]) -> list[tuple[int, bool]]:
    """(generated tokens up to and including EOS, ended with EOS) for each returned sequence."""
    out = []
    for row in ids[:, prompt_len:].tolist():
        n, eos = 0, False
        for tok in row:
            n += 1
            if tok in eos_ids:
                eos = True
                break
        if not eos and pad_id is not None:  # trailing pads after a shorter batch member
            while n and row[n - 1] == pad_id and pad_id not in eos_ids:
                n -= 1
        out.append((n, eos))
    return out


def classify_failure(text: str, ctx, ended_with_eos: bool = True) -> tuple[str, str]:
    """Category and detail for a completion that fails ``parse_completion``."""
    from implied.forecaster.policies import _THINK
    from implied.forecaster.spec import SpecError, validate_spec
    from implied.nl.planner import PlanError, extract_json

    if "<think>" in (text or "") or "</think>" in (text or ""):
        return "think-block", (text or "")[:120]
    if not ended_with_eos:
        return "truncated", (text or "")[-120:]
    body = _THINK.sub("", text or "")
    try:
        d = extract_json(body)
    except (PlanError, ValueError) as e:
        return "bad JSON", str(e)[:160]
    try:
        validate_spec(d, ctx.allowed_ids, ctx.task["mode"], ctx.task["target_id"])
    except SpecError as e:
        msg = str(e)
        if msg.startswith("family must be one of") or "needs the target's history" in msg:
            return "unknown op", msg[:160]
        return "schema violation", msg[:160]
    except Exception as e:  # noqa: BLE001 - anything else is "other", reported verbatim
        return "other", f"{type(e).__name__}: {e}"[:160]
    return "other", "valid on re-check"


def gpu_memory_now(pid: Optional[int] = None) -> dict:
    """One sample of this process's dedicated and shared GPU memory (bytes; Windows only, else empty)."""
    if sys.platform != "win32":
        return {}
    pid = pid or os.getpid()
    cmd = ["typeperf", rf"\GPU Process Memory(pid_{pid}_*)\Shared Usage",
           rf"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage", "-sc", "1"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    header = None
    for line in out.splitlines():
        cols = _parse_typeperf(line)
        if header is None:
            if cols and cols[0].startswith("(PDH-CSV"):
                header = cols
            continue
        if len(cols) != len(header):
            continue
        shared = dedicated = 0.0
        for name, value in zip(header[1:], cols[1:]):
            try:
                v = float(value)
            except ValueError:
                continue
            if name.endswith("Shared Usage"):
                shared += v
            elif name.endswith("Dedicated Usage"):
                dedicated += v
        return {"shared_bytes": int(shared), "dedicated_bytes": int(dedicated)}
    return {}
