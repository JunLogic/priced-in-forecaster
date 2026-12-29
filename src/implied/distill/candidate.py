"""TUNE predict, freeze and the single logged look for one finished candidate C2..C5 (Prompt 58). Torch-free.

Used by ``scripts/qwen_test/tune_candidate.py`` (called by ``tune_candidate.ps1``) and by ``train.py predict-tune``.

* :func:`paths`: where every file of a candidate lives. Inputs: the queue's run folders
  ``<runs-root>/<id>/{main,oof0,oof1,oof2}`` (read only) and the TUNE contexts. Outputs, in this worktree:
  ``runs/qwen_select/<id>/`` (predictions, truth: gitignored) and ``eval/qwen_select/<id>_*`` (freeze, truth record,
  report, not_run: committed). The looks log is the one log, ``eval/qwen_train1/tune_looks.log``.
* :func:`main_run_config`: the run's own config, read from its ``run_manifest.json`` (never from command-line
  flags), so the readout is the trained one: C2 (text mode) decodes the answer text, soft candidates read the value
  head (D-71, D-73). Refuses a fold run, an unfinished run, a data file or adapter that changed since training.
* :func:`check_registered`: the run is the registered candidate (``eval/qwen_test/candidates.json``): model, target
  mode, NF4, caps, max prompt tokens, realised target (teacher targets are ablations, D-69), and the registered data
  file (Kalshi-only 35dbc72b..., +Polymarket 700b891a..., D-78).
* :func:`precheck`: all four runs done, OOF provenance (``tunetruth._oof_checks``: K = 3, fold_seed 0, same config
  and data, each file exactly its held-out fold) and the same TUNE rows as C1 (:func:`check_tune_rows`; the final
  selection needs them equal) BEFORE the GPU predict and so before any look.
* :func:`look_state`: whether ``-Look`` may run, and from where: ``"truth"`` (nothing read yet) or ``"evaluate"`` (the
  truth was read, recorded, logged and committed, no evaluate yet). Anything else refuses. The candidate's earlier looks
  are found by hash (``tunetruth.prior_looks``, the function that ``tune-truth`` and ``evaluate`` use themselves), so a
  look taken under other file names counts.
* :func:`check_guard_state`: before a look, the looks log is committed, HEAD equals its branch on origin (fetched now),
  and every version of the log ever committed on any ref or in the reflog is a prefix of this one: a look that was reverted, or taken
  in another worktree or on another branch, is seen.
* :func:`check_cleared`: ``-Look`` runs only on code an independent review cleared: a full 40-hex commit SHA, an
  ancestor of HEAD with no code change since, named in a committed ``docs/reviews/*.md`` whose verdict is CLEAR.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Optional

from implied.distill import config as CF, data as D, tunetruth as TT
from implied.distill.manifest import read_manifest, sha256_file

ROOT = Path(__file__).resolve().parents[3]

__all__ = ["CandidateRefused", "IDS", "RUNS", "DATA_SHA256", "RUNS_ROOT", "CONTEXTS_TUNE", "paths", "main_run_config",
           "check_registered", "precheck", "look_state", "check_cleared", "check_guard_state", "train_args",
           "tune_rows_of", "TUNE_KEYS", "tune_rows_sha256", "C1_ROOT", "C1_FREEZE", "c1_tune_rows", "check_tune_rows"]

IDS = ("C2", "C3", "C4", "C5")
RUNS = ("main", "oof0", "oof1", "oof2")
# the registered data files (queue_plan.py on qwen-c2c5; D-78: C3 and C5 train on the dataset as built)
DATA_SHA256 = {False: "35dbc72bf46a2f6e35552f8191ec02d1dd78ca9173effdc81ade992935f8b0f1",
               True: "700b891aee9e8efab2bde09bd37bc8a582aa5293eeb001809999680658bdb8f4"}
RUNS_ROOT = r"E:\priced-in-pc\priced-in-c25\runs\qwen_c"
CONTEXTS_TUNE = r"E:\priced-in-pc\priced-in-ddata\runs\distill_data\contexts_tune.json"
CANDIDATES = ROOT / "eval" / "qwen_test" / "candidates.json"
CODE_PATHS = ("src", "scripts", "pyproject.toml")
REVIEWS = "docs/reviews"
# C1's freeze is committed here; its relative paths (run manifest, data file) are under C1_ROOT
C1_FREEZE = Path("eval") / "qwen_train1" / "c1_tune_inputs_freeze_v2.json"
C1_ROOT = r"E:\priced-in-pc\priced-in-ddata"
TUNE_KEYS = ("task_id", "event_id", "stratum", "as_of", "prompt", "b", "v12_p", "split")


class CandidateRefused(RuntimeError):
    pass


def paths(cid: str, runs_root: str = RUNS_ROOT, contexts: str = CONTEXTS_TUNE) -> dict:
    """Every path of candidate ``cid``. Outputs are relative to the worktree root (as C1's were), inputs absolute."""
    if cid not in IDS:
        raise CandidateRefused(f"{cid!r}: only {IDS} (C1's look is spent and committed)")
    base = Path(runs_root) / cid
    out_run, out_eval = Path("runs") / "qwen_select" / cid, Path("eval") / "qwen_select"
    return {"id": cid, "runs_root": str(runs_root), "base": str(base),
            "runs": {r: str(base / r) for r in RUNS},
            "main_manifest": str(base / "main" / "run_manifest.json"),
            "oof": [str(base / f"oof{k}" / f"oof_fold{k}.jsonl") for k in range(3)],
            "contexts": str(contexts),
            "pred": str(out_run / "tune_pred.jsonl"), "pred_manifest": str(out_run / "tune_pred_manifest.json"),
            "truth": str(out_run / "tune_truth.json"),
            "freeze": str(out_eval / f"{cid}_tune_inputs_freeze_v2.json"),
            "record": str(out_eval / f"{cid}_tune_truth_record.json"),
            "report": str(out_eval / f"{cid}_tune_eval.json"),
            "not_run_src": str(base / "not_run.json"), "not_run": str(out_eval / f"{cid}_not_run.json"),
            "log": str(Path("eval") / "qwen_train1" / "tune_looks.log")}


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def main_run_config(run_dir, device: str = "auto", *, check_hashes: bool = True):
    """(TrainConfig, manifest) of a finished all-TRAIN run, from its own manifest."""
    run_dir = Path(run_dir)
    if not (run_dir / "done.json").exists():
        raise CandidateRefused(f"{run_dir}: no done.json (the run has not finished)")
    man = read_manifest(run_dir / "run_manifest.json")
    fields = CF.TrainConfig.__dataclass_fields__
    c = dict({k: v for k, v in man["config"].items() if k in fields}, device=device)
    if c.get("quant4") and device == "cpu":
        raise CandidateRefused("quant4 needs CUDA")
    cfg = CF.TrainConfig(**c)
    if cfg.fold != -1 or cfg.folds not in (0, 1):
        raise CandidateRefused(f"{run_dir} is a fold run (fold {cfg.fold}); TUNE predictions come from the main run")
    if check_hashes:
        if not Path(cfg.data).exists() or sha256_file(cfg.data) != man["data_sha256"]:
            raise CandidateRefused(f"{cfg.data} is missing or changed since {run_dir} was trained")
        final = run_dir / "final"
        if sha256_file(final / "adapter_model.safetensors") != man["adapter_sha256"]:
            raise CandidateRefused(f"{final} is not the adapter the manifest records")
        if man.get("head_sha256") and sha256_file(final / "head.pt") != man["head_sha256"]:
            raise CandidateRefused(f"{final}/head.pt is not the head the manifest records")
    return cfg, man


def load_candidates(path=CANDIDATES) -> dict:
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    if body.get("status") != "registered":
        raise CandidateRefused("candidates.json is not registered")
    return {c["id"]: c for c in body["candidates"]}


def check_registered(cid: str, man: dict, candidates: Optional[dict] = None) -> dict:
    """The run is candidate ``cid`` as registered (D-73). Returns the registered entry."""
    reg = (candidates or load_candidates())
    if cid not in reg:
        raise CandidateRefused(f"{cid} is not registered")
    cand, cfg = reg[cid], man["config"]
    caps = {"max_clues": D.MAX_CLUES, "question_chars": D.QUESTION_CHARS, "target_chars": D.TARGET_CHARS}
    bad = []
    if cfg.get("target_source", "realised_t7") != "realised_t7":
        bad.append(f"target {cfg.get('target_source')!r} (teacher targets are ablations, D-69)")
    if cfg.get("target_mode") != cand["target_mode"]:
        bad.append(f"target_mode {cfg.get('target_mode')!r}, registered {cand['target_mode']!r}")
    if cand["model"] not in str(cfg.get("model_path", "")).replace("\\", "/").replace("--", "/"):
        bad.append(f"model {cfg.get('model_path')!r}, registered {cand['model']!r}")
    if bool(cfg.get("quant4")) != bool(cand.get("quant4")):
        bad.append(f"quant4 {cfg.get('quant4')}, registered {bool(cand.get('quant4'))}")
    if cfg.get("max_prompt_tokens") != cand["max_prompt_tokens"]:
        bad.append(f"max_prompt_tokens {cfg.get('max_prompt_tokens')}, registered {cand['max_prompt_tokens']}")
    if cand["caps"] != caps:
        bad.append(f"registered caps {cand['caps']} are not the module constants {caps}")
    if man.get("data_sha256") != DATA_SHA256[bool(cand["polymarket_train"])]:
        bad.append(f"data {str(man.get('data_sha256'))[:12]}..., registered "
                   f"{DATA_SHA256[bool(cand['polymarket_train'])][:12]}... (polymarket_train {cand['polymarket_train']})")
    if bad:
        raise CandidateRefused(f"{cid}: the run is not the registered candidate: " + "; ".join(bad))
    return cand


def tune_rows_of(data_path) -> tuple:
    """(TRAIN rows, TUNE rows) of a run's data file, through the loader guard (the file holds both splits)."""
    return TT.split_rows(D.load_rows(data_path))


def _project(rows) -> list:
    return [{k: r.get(k) for k in TUNE_KEYS} for r in sorted(rows, key=lambda r: r["task_id"])]


def tune_rows_sha256(rows) -> str:
    """The TUNE rows as the evaluation sees them (projection: extra metadata fields do not count)."""
    return D.rows_sha256(_project(rows))


def c1_tune_rows(*, root=None, c1_root=C1_ROOT) -> list:
    """C1's TUNE rows, the reference of every candidate, re-read from C1's data file through its committed freeze
    (freeze -> run manifest -> data file, each checked by hash). A data file holds no realised TUNE value."""
    base = Path(c1_root)
    try:
        frz = json.loads((Path(root or ROOT) / C1_FREEZE).read_text(encoding="utf-8"))
        man_path = base / frz["main_manifest"]
        man = json.loads(man_path.read_text(encoding="utf-8"))
        data = base / man["config"]["data"]
        if sha256_file(man_path) != frz["main_manifest_sha256"] or sha256_file(data) != frz["inputs"]["tune_data_sha256"]:
            raise CandidateRefused(f"C1's run manifest or data file under {base} is not the one its freeze recorded")
    except FileNotFoundError as e:
        raise CandidateRefused(f"C1's TUNE rows are needed for the comparison and a file is missing: {e}") from e
    return tune_rows_of(data)[1]


def check_tune_rows(tune_rows, *, root=None, c1_root=C1_ROOT) -> str:
    """Review S4: this candidate's TUNE rows equal C1's in every field the evaluation uses. ``select_final`` refuses
    candidates with different TUNE rows, so this must hold before a look is spent. Reads no truth. Returns the hash."""
    mine, ref = _project(tune_rows), _project(c1_tune_rows(root=root, c1_root=c1_root))
    got = tune_rows_sha256(tune_rows)
    if mine != ref:
        a, b = {r["task_id"]: r for r in mine}, {r["task_id"]: r for r in ref}
        fields = sorted(k for k in TUNE_KEYS if any(a[t][k] != b[t][k] for t in set(a) & set(b)))
        raise CandidateRefused(
            f"the TUNE rows are not C1's: {len(a)} rows vs {len(b)}, {len(set(a) ^ set(b))} task ids in only one of them, "
            f"fields that differ on the shared tasks: {fields}. select_final would refuse this candidate after its look; "
            "no look is taken")
    return got


def precheck(p: dict, *, candidates: Optional[dict] = None, check_hashes: bool = True, root=None,
             c1_root=C1_ROOT) -> dict:
    """CPU checks before the GPU predict. Refuses a candidate the queue recorded not_run (record it instead)."""
    if Path(p["not_run_src"]).exists():
        raise CandidateRefused(f"{p['id']}: the queue recorded not_run ({p['not_run_src']}); commit it with "
                               "-RecordNotRun instead of predicting")
    for name, d in p["runs"].items():
        if not (Path(d) / "done.json").exists():
            raise CandidateRefused(f"{p['id']}/{name}: no done.json (the queue has not finished this candidate)")
    for f in p["oof"]:
        if not Path(f).exists():
            raise CandidateRefused(f"{f}: missing")
    if _abs(p["freeze"]).exists():
        raise CandidateRefused(f"{p['freeze']} exists: this candidate's inputs are frozen already")
    cfg, man = main_run_config(p["runs"]["main"], check_hashes=check_hashes)
    cand = check_registered(p["id"], man, candidates)
    train_rows, tune_rows = tune_rows_of(cfg.data)
    rows_sha = check_tune_rows(tune_rows, root=root, c1_root=c1_root)
    oof = TT._oof_checks(man, p["oof"], train_rows)
    fallbacks = sum(bool(x.get("fallback")) for f in p["oof"] for x in TT.read_jsonl_preds(f))
    return {"id": p["id"], "target_mode": cfg.target_mode, "quant4": cfg.quant4, "model_path": cfg.model_path,
            "data": cfg.data, "data_sha256": man["data_sha256"], "adapter_sha256": man["adapter_sha256"],
            "polymarket_train": bool(cand["polymarket_train"]), "train_rows": len(train_rows),
            "tune_rows": len(tune_rows), "tune_rows_sha256": rows_sha, "oof": [{k: o[k] for k in ("fold", "n", "sha256")} for o in oof],
            "oof_fallbacks": fallbacks, "readout": "answer text (greedy, fallback b)" if cfg.target_mode == "text"
            else "value head"}


def train_args(p: dict, data: str) -> dict:
    """The ``train.py`` argument lists of each step (``--data`` = ``--tune-data`` = the main run's data file, as for
    C1: one guarded read, then split)."""
    common = ["--data", data, "--tune-data", data, "--contexts-tune", p["contexts"], "--freeze", p["freeze"],
              "--tune-pred", p["pred"], "--oof", *p["oof"]]
    look = ["--tune-truth", p["truth"], "--truth-record", p["record"], "--eval-log", p["log"]]
    return {"predict": ["predict-tune", "--run", p["runs"]["main"], "--pred-out", p["pred"]],
            "freeze": ["freeze-tune", "--data", data, "--tune-data", data, "--contexts-tune", p["contexts"],
                       "--main-manifest", p["main_manifest"], "--tune-pred", p["pred"], "--oof", *p["oof"],
                       "--freeze", p["freeze"]],
            "truth": ["tune-truth", *common, *look],
            "evaluate": ["evaluate", *common, *look, "--report", p["report"]]}


def _git(*args, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd or ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace")


def _git_ok(*args, cwd=None) -> str:
    r = _git(*args, cwd=cwd)
    if r.returncode != 0:
        raise CandidateRefused(f"git {' '.join(args[:3])} failed: {r.stderr.strip()[:200]}")
    return r.stdout


# a verdict line: "**Verdict: CLEAR.** ..." or "Verdict: CLEAR on <sha>"; "CLEAR once X is fixed" is not a CLEAR verdict
_VERDICT = re.compile(r"^[\s>*_#-]*verdict[\s*_]*:[\s*_]*(.*)$", re.IGNORECASE | re.MULTILINE)
_CLEAR = re.compile(r"CLEAR(\s*$|[.*_]|\s+(on|at|for)\s)")


def review_clears(text: str, sha: str) -> bool:
    """A review file clears ``sha``: it names the full SHA, its first verdict line says CLEAR and no verdict line says
    BLOCK."""
    verdicts = [v.strip() for v in _VERDICT.findall(text)]
    return (re.search(rf"(?<![0-9a-f]){sha}(?![0-9a-f])", text) is not None and bool(verdicts)
            and _CLEAR.match(verdicts[0]) is not None and not any(v.upper().startswith("BLOCK") for v in verdicts))


def find_review(sha: str, repo=None) -> str:
    """``<ref>:<path>`` of the committed review that clears ``sha`` (origin/main or HEAD), else refuses."""
    for ref in ("origin/main", "HEAD"):
        names = _git("ls-tree", "-r", "-z", "--name-only", ref, "--", REVIEWS, cwd=repo).stdout.split("\0")
        for name in names:
            if name.endswith(".md") and review_clears(_git_ok("show", f"{ref}:{name}", cwd=repo), sha):
                return f"{ref}:{name}"
    raise CandidateRefused(f"no committed review clears {sha}: need a {REVIEWS}/*.md on origin/main or on this branch that "
                           "names the full SHA and whose first verdict line is \"Verdict: CLEAR\"")


def check_cleared(cleared: str, repo=None) -> str:
    """The commit an independent review cleared: its full SHA (a branch name or HEAD would always pass), an ancestor of
    HEAD, with no committed or uncommitted change to the code since (src/, scripts/, pyproject.toml), and named by a
    committed CLEAR review (:func:`find_review`). Returns HEAD."""
    if not re.fullmatch(r"[0-9a-f]{40}", cleared or ""):
        raise CandidateRefused("-Look needs -Cleared <commit>: the full 40-character SHA of the commit the independent "
                               f"review cleared, not a branch name, HEAD or a short SHA (got {cleared!r})")
    if _git("cat-file", "-t", cleared, cwd=repo).stdout.strip() != "commit" or _git(
            "merge-base", "--is-ancestor", cleared, "HEAD", cwd=repo).returncode != 0:
        raise CandidateRefused(f"{cleared} is not an ancestor of HEAD")
    changed = _git_ok("diff", "--name-only", cleared, "HEAD", "--", *CODE_PATHS, cwd=repo).split()
    dirty = _git_ok("status", "--porcelain", "--", *CODE_PATHS, cwd=repo).strip()
    if changed or dirty:
        raise CandidateRefused(f"code changed since the cleared commit {cleared}: {changed or dirty.splitlines()[:5]}")
    find_review(cleared, repo)
    return _git_ok("rev-parse", "HEAD", cwd=repo).strip()


def check_guard_state(*, repo=None, log_path=None) -> dict:
    """Review S3: what the one-look rule rests on (the committed looks log) is complete and pushed. Refuses unless the
    log is committed, HEAD is on a branch and equals it on origin (after a fetch), and every version of the log that was
    ever committed (all refs, this clone's reflogs) is a prefix of the current one. Returns ``{"head", "branch"}``."""
    repo = Path(repo or ROOT)
    log_path = Path(log_path or TT.LOOKS_LOG)
    rel = log_path.resolve().relative_to(repo.resolve()).as_posix()
    TT.require_committed([log_path], repo=repo)
    branch = _git("symbolic-ref", "--short", "-q", "HEAD", cwd=repo).stdout.strip()
    if not branch:
        raise CandidateRefused("HEAD is detached: check out the branch that holds the looks log")
    if _git("fetch", "--quiet", "origin", cwd=repo).returncode != 0:
        raise CandidateRefused("git fetch origin failed: a look needs the pushed state, so it needs the network")
    head = _git_ok("rev-parse", "HEAD", cwd=repo).strip()
    remote = _git("rev-parse", "--verify", "-q", f"refs/remotes/origin/{branch}", cwd=repo).stdout.strip()
    if head != remote:
        raise CandidateRefused(f"HEAD ({head[:12]}) is not origin/{branch} ({remote[:12] or 'absent'}): push (git push origin "
                               f"{branch}) or pull first, so that every look is on origin before the next step")
    mine = _blob(repo, f"HEAD:{rel}")
    listed = _git_ok("rev-list", "--objects", "--full-history", "--all", "--reflog", "--", rel, cwd=repo).splitlines()
    for blob in sorted({x.split(" ", 1)[0] for x in listed if x.endswith(" " + rel)}):
        if not mine.startswith(_blob(repo, blob)):
            raise CandidateRefused(f"a version of {rel} that was committed elsewhere or earlier (blob {blob[:12]}; find it with "
                                   f"git log --all --reflog --find-object={blob[:12]}) holds entries this one lacks: looks "
                                   "were reverted or taken on another branch. Bring that log here first")
    return {"head": head, "branch": branch}


def _blob(repo, name: str) -> bytes:
    r = subprocess.run(["git", "cat-file", "blob", name], cwd=repo, capture_output=True)
    if r.returncode != 0:
        raise CandidateRefused(f"git cannot read {name}")
    return r.stdout


def _norm(path) -> str:
    return os.path.normcase(os.path.normpath(str(_abs(path))))


def look_state(p: dict, *, log_path=None, committed=TT.require_committed) -> str:
    """``"truth"`` or ``"evaluate"``; refuses (:class:`CandidateRefused` or ``tunetruth.LookRefused``) when the one look
    of this candidate cannot (or can no longer) be taken. Earlier looks are found by the hashes in the freeze, with the
    functions that ``tune-truth`` and ``evaluate`` call themselves; the file names are checked on top."""
    log_path = _abs(log_path or p["log"])
    freeze, truth, record, report = (_abs(p[k]) for k in ("freeze", "truth", "record", "report"))
    if not freeze.exists():
        raise CandidateRefused(f"{p['freeze']}: no freeze; run tune_candidate.ps1 -Id {p['id']} (no -Look) first")
    committed([freeze, log_path])
    entries = TT.log_read(log_path)  # raises on a broken chain
    if report.exists():
        raise CandidateRefused(f"{p['report']} exists: the look of {p['id']} is taken")
    key = TT.look_key(freeze)
    prior = TT.prior_looks(entries, key)
    for run in TT.look_runs(entries):  # this candidate's file names, logged with other hashes
        e, kind = run["started"], run["kind"]
        field, canon = ("truth_file", truth) if kind == "truth" else ("report_file", report)
        if run not in prior[kind] and e.get(field) and _norm(e[field]) == _norm(canon):
            raise CandidateRefused(f"looks log entry {e['seq']} ({e['event']}) wrote to {p['id']}'s {field} from other inputs; "
                                   "needs a decision")
    TT.check_no_evaluate(entries, key)
    if not prior["truth"]:
        if truth.exists() or record.exists():
            raise CandidateRefused(f"{p['id']}: a truth file or record exists without a truth read in the looks log; needs a "
                                   "decision")
        return "truth"
    TT.check_one_truth_read(entries, key, truth_path=truth, record_path=record)
    committed([record])
    return "evaluate"
