"""A throwaway git repository (plus a bare 'origin') that looks like the g3-prereg branch at stage 2, for the guard,
builder-script and pull tests. Nothing here touches the real repository or the network."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from implied.forecaster.g3.common import sha256_bytes
from implied.forecaster.g3.guards import GuardConfig

START, END = "<!-- FREEZE-BLOCK START -->", "<!-- FREEZE-BLOCK END -->"

BODY = """# G3 pre-registration (test copy)

Status: FINAL — STAGE 1 (text). Stage 2 (code) pending.

{block}

Frozen text. H1 only.

## 13. Stage 2 checklist

- [ ] things

## Amendment 1 (test)

{amend}
"""

BLOCK = """{start}
**Freeze record.**

- Stage 1 (text) commit: `{s1}`
- SHA-256 of this file at the stage-1 commit: `{s1sha}`
- Stage 2 (code) commit: {s2}
- Amendment 1 commit: `{am}`
- **SHA-256 of this file at the Amendment 1 commit (the reference copy):** `{amsha}`
{end}"""


def run(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                        *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {args} failed: {r.stderr}")
    return r.stdout.strip()


@dataclass
class Repo:
    path: Path
    remote: Path
    cfg: GuardConfig
    s1: str
    amend: str
    stage2: str

    def commit_all(self, msg: str, push: bool = True) -> str:
        run(self.path, "add", "-A")
        run(self.path, "commit", "-q", "-m", msg)
        if push:
            run(self.path, "push", "-q", "origin", "HEAD:g3-prereg")
        return run(self.path, "rev-parse", "HEAD")

    def write(self, rel: str, text: str) -> None:
        p = self.path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))


def freeze_block(s1="pending", s1sha="", s2="pending.", am="", amsha=""):
    return BLOCK.format(start=START, end=END, s1=s1, s1sha=s1sha, s2=s2, am=am, amsha=amsha)


def make_repo(tmp: Path, *, with_stage2: bool = True) -> Repo:
    repo, remote = tmp / "work", tmp / "origin.git"
    remote.mkdir()
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "g3-prereg", str(repo)], check=True)
    run(repo, "remote", "add", "origin", str(remote))
    r = Repo(repo, remote, None, "", "", "")  # type: ignore[arg-type]
    for f in ("src/implied/forecaster/shrinkage.py", "src/implied/forecaster/policies.py", "src/implied/data/ingest.py",
              "src/implied/data/sources/polymarket.py"):
        r.write(f, f"# frozen {f}\n")
    r.write("src/implied/forecaster/other.py", "x = 1\n")
    r.write("src/implied/app/not_scoring.py", "y = 1\n")
    v12 = r.commit_all("v1.2 and ingest", push=False)
    r.write("docs/build/G3_PREREG_DRAFT.md", BODY.format(block=freeze_block(), amend="(none yet)"))
    r.write("eval/TEST_LOG.md", "# Test log\n\n## earlier\n\n- nothing\n")
    s1 = r.commit_all("stage 1", push=False)
    s1_text = run(repo, "show", f"{s1}:docs/build/G3_PREREG_DRAFT.md")
    r.write("docs/build/G3_PREREG_DRAFT.md", BODY.format(block=freeze_block(), amend="Amendment 1 text."))
    am = r.commit_all("amendment", push=False)
    am_bytes = subprocess.run(["git", "-C", str(repo), "show", f"{am}:docs/build/G3_PREREG_DRAFT.md"],
                              capture_output=True).stdout
    s1_bytes = subprocess.run(["git", "-C", str(repo), "show", f"{s1}:docs/build/G3_PREREG_DRAFT.md"],
                              capture_output=True).stdout
    assert s1_text
    r.write("docs/build/G3_PREREG_DRAFT.md", BODY.format(
        block=freeze_block(s1=s1, s1sha=sha256_bytes(s1_bytes), am=am, amsha=sha256_bytes(am_bytes)),
        amend="Amendment 1 text."))
    r.commit_all("record hashes")
    stage2 = ""
    if with_stage2:
        r.write("scripts/g3/score.py", "print('scorer')\n")
        r.write("src/implied/forecaster/g3_marker.py", "z = 1\n")
        stage2 = r.commit_all("stage 2 code")
        r.write("docs/build/G3_PREREG_DRAFT.md", BODY.format(
            block=freeze_block(s1=s1, s1sha=sha256_bytes(s1_bytes), s2=f"`{stage2}`, pushed.", am=am,
                               amsha=sha256_bytes(am_bytes)), amend="Amendment 1 text."))
        r.commit_all("record stage 2")
    blobs = tuple((f, run(repo, "rev-parse", f"{s1}:{f}")) for f in
                  ("src/implied/data/ingest.py", "src/implied/data/sources/polymarket.py"))
    r.cfg = GuardConfig(repo=repo, stage1_commit=s1, stage1_sha256=sha256_bytes(s1_bytes), amendment_commit=am,
                        amendment_sha256=sha256_bytes(am_bytes), v12_commit=v12, ingest_blobs=blobs)
    r.s1, r.amend, r.stage2 = s1, am, stage2
    return r
