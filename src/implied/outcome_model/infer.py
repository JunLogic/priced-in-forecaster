"""Forecasts of an untrained or trained model: by the scores of Yes and No, or as the mean of four reasoned answers.

Both write one line per row to a file and go on from it after a stop. The rows are worked off in a fixed order in fixed
groups, and the sampling seed depends only on the group, so a stopped run and an unbroken run give the same forecasts.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .data import hash_int
from .messages import DIRECT, REASONED, clip, parse_probability
from .models import (append_jsonl, autocast, encode, gpu_stats, now, progress, read_jsonl, seed_all, should_stop, stop_now)

__all__ = ["answer_ids", "direct", "reasoned", "reasoned_ollama", "collect", "most_common_share", "SAMPLING"]

SAMPLING = {"samples": 4, "temperature": 0.7, "top_p": 0.95, "max_new_tokens": 200}  # plan, section 3


def answer_ids(tok) -> tuple:
    """The token of ``Yes`` and of ``No`` at the start of an answer; each must be one token."""
    out = []
    for word in ("Yes", "No"):
        ids = tok(word, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"{word!r} is {len(ids)} tokens in this tokenizer")
        out.append(ids[0])
    return tuple(out)


def _groups(tok, rows, field, message, budget, answers=1, extra=0):
    """Rows of similar length together, as many as fit in ``budget`` tokens of memory (rows x answers x longest length)."""
    enc = [(r["row_id"], encode(tok, r[field], message)) for r in rows]
    enc.sort(key=lambda x: (-len(x[1]), x[0]))  # longest first: memory trouble shows at once, and little padding
    out: list = []
    for item in enc:
        if out and (len(out[-1]) + 1) * answers * (len(out[-1][0][1]) + extra) <= budget:
            out[-1].append(item)
        else:
            out.append([item])
    return out


def _left_pad(torch, group, pad, device):
    n = max(len(ids) for _, ids in group)
    ids = torch.full((len(group), n), pad, dtype=torch.long)
    mask = torch.zeros((len(group), n), dtype=torch.long)
    for i, (_, x) in enumerate(group):
        ids[i, n - len(x):] = torch.tensor(x)
        mask[i, n - len(x):] = 1
    return ids.to(device), mask.to(device)


def _finished(done: dict, group) -> bool:
    return all(rid in done for rid, _ in group)


def direct(lm, tok, rows: Sequence[dict], out, *, field: str = "prompt", device: str = "cuda", budget: int = 8000,
           label: str = "direct") -> dict:
    """p = score(Yes) / (score(Yes) + score(No)) of the first answer token. Also stored: the share of all probability that
    the two words hold together (low = the model wanted to say something else)."""
    import torch

    yes, no = answer_ids(tok)
    done = {x["row_id"]: x for x in read_jsonl(out)}
    groups = _groups(tok, rows, field, DIRECT, budget)
    lm.eval()
    t0, seen = now(), 0
    for g, group in enumerate(groups):
        if _finished(done, group):
            continue
        if should_stop():
            stop_now(f"{label}: {len(done)} of {len(rows)} rows are written")
        ids, mask = _left_pad(torch, group, tok.pad_token_id, device)
        with torch.no_grad(), autocast(device):
            z = lm(input_ids=ids, attention_mask=mask, logits_to_keep=1).logits[:, -1].float()
        logp = torch.log_softmax(z, -1)
        a, b = logp[:, yes], logp[:, no]
        p, both = torch.sigmoid(a - b).tolist(), (a.exp() + b.exp()).tolist()
        new = [{"row_id": rid, "p": float(x), "mass": float(m), "tokens": len(i)} for (rid, i), x, m in zip(group, p, both)]
        append_jsonl(out, new)
        done.update({x["row_id"]: x for x in new})
        seen += len(group)
        if g % 10 == 0:
            progress(f"{label}: {len(done)}/{len(rows)} rows, {(now() - t0) / seen:.2f} s a row")
    return {"rows": len(done), "rows_this_start": seen, "seconds_this_start": now() - t0, **gpu_stats()}


def _summary(rid, answers, tokens) -> dict:
    p = [parse_probability(a) for a in answers]
    good = [clip(x) for x in p if x is not None]
    return {"row_id": rid, "p": float(np.mean(good)) if good else None, "readable": len(good), "parts": p, "tokens": tokens,
            "answers": answers}


def reasoned(lm, tok, rows: Sequence[dict], out, *, field: str = "prompt", device: str = "cuda", budget: int = 22000, seed: int = 0,
             label: str = "reasoned", sampling: Optional[dict] = None) -> dict:
    """Four sampled answers a row. ``p`` is the mean of the readable ones, or null (the caller then uses the starting rate)."""
    import torch

    s = {**SAMPLING, **(sampling or {})}
    done = {x["row_id"]: x for x in read_jsonl(out)}
    groups = _groups(tok, rows, field, REASONED, budget, s["samples"], s["max_new_tokens"])
    lm.eval()
    end = [i for i in {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} if isinstance(i, int)]
    t0, seen, made = now(), 0, 0
    for g, group in enumerate(groups):
        if _finished(done, group):
            continue
        if should_stop():
            stop_now(f"{label}: {len(done)} of {len(rows)} rows are written")
        ids, mask = _left_pad(torch, group, tok.pad_token_id, device)
        seed_all(hash_int(f"sample|{seed}", "|".join(rid for rid, _ in group)))
        with torch.no_grad(), autocast(device):
            gen = lm.generate(input_ids=ids, attention_mask=mask, do_sample=True, temperature=s["temperature"], top_k=0,
                              top_p=s["top_p"], max_new_tokens=s["max_new_tokens"], num_return_sequences=s["samples"],
                              eos_token_id=end, pad_token_id=tok.pad_token_id)[:, ids.shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        n = s["samples"]
        new = [_summary(rid, texts[i * n:(i + 1) * n], len(x)) for i, (rid, x) in enumerate(group)]
        append_jsonl(out, new)
        done.update({x["row_id"]: x for x in new})
        seen += len(group)
        made += int((gen != tok.pad_token_id).sum())
        progress(f"{label}: {len(done)}/{len(rows)} rows, {(now() - t0) / seen:.2f} s a row")
    return {"rows": len(done), "rows_this_start": seen, "seconds_this_start": now() - t0, "new_tokens": made,
            "readable": sum(x["readable"] for x in done.values()), "asked": s["samples"] * len(done), **gpu_stats()}


def reasoned_ollama(rows: Sequence[dict], out, *, model: str = "qwen3:8b", field: str = "prompt", seed: int = 0,
                    label: str = "ollama", url: str = "http://127.0.0.1:11434", sampling: Optional[dict] = None) -> dict:
    """The same four answers from a model in ollama, thinking off, with ollama's normal API and no changed settings."""
    s = {**SAMPLING, **(sampling or {})}

    def call(path, body, timeout=600):
        req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    done = {x["row_id"]: x for x in read_jsonl(out)}
    t0, seen, cut = now(), 0, 0
    try:
        for r in sorted(rows, key=lambda r: r["row_id"]):
            if r["row_id"] in done:
                continue
            if should_stop():
                call("/api/generate", {"model": model, "keep_alive": 0})
                stop_now(f"{label}: {len(done)} of {len(rows)} rows are written")
            answers, tokens = [], 0
            for i in range(s["samples"]):
                d = call("/api/chat", {"model": model, "stream": False, "think": False, "keep_alive": "5m",
                                       "messages": [{"role": "system", "content": REASONED}, {"role": "user", "content": r[field]}],
                                       "options": {"temperature": s["temperature"], "top_p": s["top_p"], "top_k": 0, "num_ctx": 2560,
                                                   "num_predict": s["max_new_tokens"],
                                                   "seed": hash_int(f"sample|{seed}|{i}", r["row_id"]) % 2**31}})
                answers.append(d["message"]["content"])
                tokens = max(tokens, int(d.get("prompt_eval_count") or 0))
                cut += d.get("done_reason") == "length"
            new = _summary(r["row_id"], answers, tokens)
            append_jsonl(out, [new])
            done[r["row_id"]] = new
            seen += 1
            if seen % 5 == 1:
                progress(f"{label}: {len(done)}/{len(rows)} rows, {(now() - t0) / seen:.2f} s a row")
    finally:
        call("/api/generate", {"model": model, "keep_alive": 0})  # unload it: the next job needs the memory
    return {"rows": len(done), "rows_this_start": seen, "seconds_this_start": now() - t0, "cut_at_the_limit": cut,
            "readable": sum(x["readable"] for x in done.values()), "asked": s["samples"] * len(done)}


def most_common_share(parts: Sequence) -> dict:
    """How often a model writes its favourite number. Above 30% it probably repeats something instead of judging the question:
    with the first wording of the message every answer of the 4B was the example's 0.37 (amendment 4)."""
    from collections import Counter

    v = [round(float(p), 4) for p in parts if p is not None]
    if not v:
        return {"value": None, "share": 0.0, "answers": 0, "warning": True}
    value, n = Counter(v).most_common(1)[0]
    return {"value": value, "share": n / len(v), "answers": len(v), "warning": n / len(v) > 0.30}


def collect(path, rows: Sequence[dict], raw: bool = False) -> dict:
    """{row_id: p} for these rows from a forecast file; a row with no readable answer gets its starting rate (plan, section 3).
    ``raw``: not clipped, for the input of a calibration only (amendment 5)."""
    from .baselines import topic_rate

    got = {x["row_id"]: x for x in read_jsonl(path)}
    keep = float if raw else clip
    return {r["row_id"]: (topic_rate(r) if got[r["row_id"]]["p"] is None else keep(got[r["row_id"]]["p"]))
            for r in rows if r["row_id"] in got}
