"""Check a presenter's full build and demo environment without changing it."""
import argparse
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from implied.app.api import store_info
from implied.app.config import load_config
from implied.app.demo import DemoBundleError, file_digest, load_demo_bundle
from implied.app.llm import LLMError, OllamaLLM
from implied.app.offline import maybe_install_from_env, offline_enabled


def ram_bytes():
    if sys.platform == "darwin":
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (key, ctypes.c_ulonglong) for key in
                ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual",
                 "avail_virtual", "avail_extended")]
        info = MemoryStatus()
        info.length = ctypes.sizeof(info)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            raise OSError("Cannot read physical memory")
        return info.total_phys
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def check(bundle_dir):
    cfg = load_config()
    fixes = []
    print(f"OS       {platform.system()} {platform.release()} · {platform.machine()}")
    print(f"Python   {platform.python_version()} · {sys.executable}")
    try:
        print(f"RAM      {ram_bytes() / 2**30:.1f} GiB")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        fixes.append(f"Check system memory reporting ({exc})")
    free = shutil.disk_usage(Path(bundle_dir).resolve().anchor).free
    print(f"Disk     {free / 2**30:.1f} GiB free")
    print(f"Offline  {offline_enabled()}")
    model = OllamaLLM(cfg.llm_model, cfg.ollama_url)
    present = model.available()
    try:
        names = model.models()
        up = True
    except LLMError:
        names, up = [], False
    embed = any(n.split(":")[0] == model.embed_model for n in names)
    print(f"Ollama   {'up' if up else 'down'} · {cfg.ollama_url}")
    print(f"Models   {cfg.llm_model} {'present' if present else 'missing'} · "
          f"{model.embed_model} {'present' if embed else 'missing'}")
    if not up:
        fixes.append("Start the Ollama app or run ollama serve")
    if not present or not embed:
        if free < 10_000_000_000:
            fixes.append("Make at least 10 GB available before pulling models")
        else:
            if not present:
                fixes.append(f"Once Ollama is up, check ollama list and run ollama pull {cfg.llm_model} if missing")
            if not embed:
                fixes.append(f"Once Ollama is up, check ollama list and run ollama pull {model.embed_model} if missing")
    pm_hash = None
    for name, path, fix in (("pm", cfg.pm_db, "Set IMPLIED_PM_DB to the matching pm.db"),
                            ("live", cfg.live_db, "Run implied sync online to prepare live.db")):
        try:
            info = store_info(path)
            if not info["present"] or not info["markets"]:
                raise ValueError("missing or empty")
            if name == "pm":
                pm_hash = file_digest(path)
                detail = f"sha256 {pm_hash}"
            else:
                if not info["last_synced"]:
                    raise ValueError("missing meta.last_synced")
                from ..data.models import from_ts
                detail = f"last_synced {from_ts(info['last_synced'])}"
            print(f"{name}.db   {path} · {info['markets']} markets · {detail}")
        except (OSError, sqlite3.Error, ValueError) as exc:
            print(f"{name}.db   {path} · {exc}")
            fixes.append(fix)
    try:
        bundle = load_demo_bundle(bundle_dir)
        if file_digest(bundle.live_db) != bundle.manifest.live_db_hash:
            raise DemoBundleError("live.db hash mismatch")
        if pm_hash != bundle.manifest.pm_db_hash:
            raise DemoBundleError("pm.db hash mismatch")
        if not all(any(bundle.llm_cache.glob(task+"-*.json")) for task in ("parse", "label")):
            raise DemoBundleError("missing cached model outputs")
        print(f"Demo     {len(bundle.questions)} questions · {bundle.manifest.snapshot_at.isoformat()}")
    except (OSError, DemoBundleError) as exc:
        print(f"Demo     {exc}")
        fixes.append("Use the matching demo-pack.zip and pm.db, or run implied demo-pack in a new directory")
    for fix in fixes:
        print(f"Fix      {fix}")
    return int(bool(fixes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("demo"))
    args = parser.parse_args()
    maybe_install_from_env()
    return check(args.bundle)


if __name__ == "__main__":
    sys.exit(main())
