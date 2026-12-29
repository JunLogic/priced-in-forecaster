"""Label bake-off tooling: the sampling weights, the leak guard, the parser, the runner and the statistics."""

import os
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "label_bakeoff"))

import adjudicate  # noqa: E402
import final_analysis  # noqa: E402
import metrics  # noqa: E402
import prompts  # noqa: E402
import rules  # noqa: E402
import run_batch  # noqa: E402
import run_cli  # noqa: E402
import run_haiku_batch  # noqa: E402
import sample as sampling  # noqa: E402
import score_haiku_batch  # noqa: E402
import screen  # noqa: E402

from implied.forecaster.world import DAY, LeakError  # noqa: E402


class Cache:
    def __init__(self, series):
        self.series = {k: (np.array(t), np.array(v, float)) for k, (t, v) in series.items()}

    def at(self, m, t, max_age=4 * DAY):
        ts, vs = self.series[m]
        i = int(np.searchsorted(ts, t, side="right")) - 1
        return None if i < 0 or t - ts[i] > max_age else float(vs[i])

    def first_ts(self, m):
        return int(self.series[m][0][0])


def test_screen_reads_strictly_before_as_of():
    as_of = 100 * DAY
    days = [d * DAY for d in range(60, 106)]
    rng = np.random.default_rng(0)
    a = rng.uniform(0.2, 0.8, len(days))
    b = np.where(np.array(days) < as_of, 1 - a, 0.5)  # after as_of the relation breaks
    world = SimpleNamespace(cache=Cache({"t": (days, a), "c": (days, b)}))
    task = SimpleNamespace(as_of=as_of, hidden=[])
    view = screen.screen_view(world, task, "t")
    with pytest.raises(LeakError):
        view.price("c", as_of)
    x, y = screen.series(view, world.cache.first_ts, "t", "c")
    assert len(x) == 40  # days 60..99 only
    s = screen.correlations(x, y)
    assert s["n_changes"] == 39 and s["pearson"] == pytest.approx(-1)
    assert screen.score(s) == pytest.approx(1)


def test_screen_needs_fourteen_changes():
    x = np.linspace(-1, 1, 14) ** 3
    assert screen.correlations(x, x)["pearson"] is None
    assert screen.correlations(np.r_[x, 2.0], np.r_[x, 2.0])["pearson"] == pytest.approx(1)


@pytest.mark.parametrize("same,scored", [(["c1", "c2", "c3"], {"c1": 0.9, "c5": 0.1}), (["c1"], {"c1": 0.9}),
                                         ([], {"c4": 0.5}), (["c1", "c2"], {})])
def test_inclusion_probabilities_match_the_design(same, scored):
    ids = [f"c{i}" for i in range(1, 11)]
    rng = np.random.default_rng(1)
    n = 20000
    seen, pi = Counter(), {}
    for _ in range(n):
        chosen = sampling.choose_candidates(ids, same, scored, rng)
        assert len(chosen) == 4 == len({c for c, _, _ in chosen})
        for c, _, p in chosen:
            seen[c] += 1
            pi.setdefault(c, set()).add(round(p, 9))
    for c in ids:
        assert len(pi[c]) == 1
        assert seen[c] / n == pytest.approx(pi[c].pop(), abs=0.015)


def _text(title, event="E", others=()):
    return {"title": title, "rules": f"Rules of {title}", "rules_truncated": False, "event_title": event,
            "event_others": list(others), "open_date": "2026-01-02"}


def test_prompt_has_the_rubric_and_only_text():
    target = {"key": "T000", "as_of_date": "2026-03-03", "text": _text("Target?", "Ev", ["Other?"])}
    pairs = [{"pos": 2, "same_event": False, "screen": {"pearson": 0.98765}, "pi": 0.1234, "text": _text("B?", "F")},
             {"pos": 1, "same_event": True, "screen": {"pearson": 0.5}, "pi": 0.5, "text": _text("A?", "Ev")}]
    s = prompts.build_prompt(target, pairs)
    assert s.startswith("You are labelling how a CANDIDATE prediction market relates to a TARGET")
    assert prompts.rubric() in s and prompts.rubric().endswith('"reason": "<one sentence>"}.')
    assert s.index("CANDIDATE 1\nTitle: A?") < s.index("CANDIDATE 2\nTitle: B?")
    assert "the same event as the TARGET" in s
    for leak in ("0.98765", "0.1234", "2026-03-03"):
        assert leak not in s


def test_parse_reply():
    good = '```json\n{"labels":[{"candidate":1,"label":"clue","confidence":0.5,"reason":"r"},' \
           '{"candidate":2,"label":"BOUND","confidence":1,"reason":"r"}]}\n```'
    out, problem = prompts.parse_reply(good, 2)
    assert not problem and out[1]["label"] == "CLUE" and out[2]["label"] == "BOUND"
    assert prompts.parse_reply(good, 3)[1]
    assert prompts.parse_reply("no json", 2)[1]
    assert prompts.parse_reply('{"labels":[{"candidate":1,"label":"MAYBE","confidence":1}]}', 1)[0] == {}


def test_repair_adds_only_missing_closers():
    cut = '{"labels": [{"candidate": 1, "label": "CLUE", "confidence": 1, "reason": "a ] or } in \\"text\\""}]'
    assert prompts.parse_reply(cut, 1)[1]
    out, problem = prompts.parse_reply(cut, 1, repair=True)
    assert not problem and out[1]["label"] == "CLUE"


def _sample(n=3):
    targets = [{"key": f"T{i}", "text": _text(f"t{i}")} for i in range(n)]
    pairs = [{"pair_id": f"T{i}-C1", "target": f"T{i}", "pos": 1, "same_event": False, "w_slot": 2.0, "w_task": 0.1,
              "rules": {"label": None, "why": "no-structure"}, "rules_cross": {"label": None, "why": "no-structure"},
              "screen": {"pearson": None, "pearson_p": None, "spearman": None, "spearman_p": None, "eg_p": None},
              "text": _text(f"c{i}")} for i in range(n)]
    return {"targets": targets, "pairs": pairs}


def test_runner_retries_once_resumes_and_stops_on_limit(tmp_path):
    ok = '{"labels":[{"candidate":1,"label":"CLUE","confidence":0.9,"reason":"r"}]}'
    replies = [{"status": "reply", "reply": "junk"}, {"status": "reply", "reply": "junk"},  # T0: invalid
               {"status": "reply", "reply": ok},  # T1
               {"status": "limit", "message": "usage limit reached"}]  # T2
    calls = []

    def fake(name, prompt, cwd):
        calls.append(prompt)
        return dict(replies[len(calls) - 1], wall_s=1, tokens={})

    s = _sample()
    assert run_cli.label_all("haiku", fake, str(tmp_path), s) == 10
    assert len(calls) == 4
    replies.append({"status": "reply", "reply": ok})
    assert run_cli.label_all("haiku", fake, str(tmp_path), s) == 0
    assert len(calls) == 5  # only T2 is repeated
    labels = metrics.final_labels(s, __import__("bake_common").read_jsonl(str(tmp_path / "calls_haiku.jsonl")))
    assert [labels[f"T{i}-C1"]["label"] for i in range(3)] == ["INVALID", "CLUE", "CLUE"]


def test_batch_prompt_parse_and_retry(tmp_path):
    s = _sample(12)
    chunks = run_batch.chunks(s, 10)
    assert [len(c) for c in chunks] == [10, 2]
    assert [t["key"] for c in chunks for t in c] == [t["key"] for c in run_batch.chunks(s, 5) for t in c]
    by = {p["target"]: [p] for p in s["pairs"]}
    prompt = prompts.build_batch_prompt(chunks[1], by, reasons=False)
    assert prompts.rubric() in prompt and 'Leave out the "reason" field' in prompt
    assert all(by[t["key"]][0]["pair_id"] in prompt for t in chunks[1])
    calls = []

    def fake(variant, text, cwd, first):
        calls.append(first)
        ids = [p["pair_id"] for p in s["pairs"] if f"pair_id {p['pair_id']}\n" in text]
        entries = [{"pair_id": i, "label": "CLUE", "confidence": 1} for i in ids]
        if len(ids) == 2:
            entries = entries[:1]  # one pair missing, both attempts
        return {"status": "reply", "reply": __import__("json").dumps({"labels": entries}), "wall_s": 1}

    assert run_batch.run_variant("luna10", fake, str(tmp_path), s) == 0
    assert calls == [True, False, False]  # header-checked first call; the short batch retried once
    assert run_batch.run_variant("luna10", fake, str(tmp_path), s) == 0 and len(calls) == 3
    got = metrics.batch_labels(s, __import__("bake_common").read_jsonl(str(tmp_path / "batch_luna10.jsonl")))
    assert Counter(v["label"] for v in got.values()) == {"CLUE": 11, "INVALID": 1}


def test_limit_messages_are_recognised():
    for msg in ("You've hit your usage limit.", "429 Too Many Requests", "rate_limit_error"):
        assert run_cli.LIMIT.search(msg)
    assert not run_cli.LIMIT.search("connection reset by peer")


def test_statistics():
    assert metrics.cp_upper(0, 10, 0.95) == pytest.approx(1 - 0.05 ** 0.1)
    assert metrics.cp_upper(10, 10, 0.95) == 1.0 and metrics.cp_upper(0, 0, 0.95) is None
    assert metrics.bh([0.001, 0.2, None, 0.02, 0.9]) == [True, False, False, True, False]
    assert metrics.kappa(list("aabb"), list("aabb")) == 1 and metrics.kappa(list("aabb"), list("abab")) == 0
    rows = [{"truth": "BOUND", "said": "CLUE", "target": "a", "w_slot": 3.0, "w_task": 1.0},
            {"truth": "CLUE", "said": "CLUE", "target": "b", "w_slot": 1.0, "w_task": 1.0},
            {"truth": "EQUIVALENT", "said": "INVALID", "target": "c", "w_slot": 1.0, "w_task": 1.0}]
    m = metrics.label_metrics(rows, lambda r: r["said"])
    assert m["clue_mislabel"]["rate"] == 0.5 and m["clue_mislabel"]["w_slot"]["rate"] == 0.75
    assert m["key_recall"]["k"] == 0 and m["invalid"] == 1


def test_truth_and_adjudication_rows(tmp_path):
    s = _sample(60)
    lab = lambda x: {"label": x, "confidence": 0.9, "reason": "r"}  # noqa: E731
    labels = {"opus": {p["pair_id"]: lab("CLUE") for p in s["pairs"]},
              "sol": {p["pair_id"]: lab("BOUND" if i < 4 else "CLUE") for i, p in enumerate(s["pairs"])}}
    assert len(metrics.provisional_truth(s, labels)) == 56
    chosen = adjudicate.select(s, labels)
    assert len(chosen) == 54 and sum(spot for _, spot in chosen) == 50
    rows = adjudicate.rows_for(s, labels)
    path = str(tmp_path / "adjudicate.csv")
    adjudicate.write(path, rows)
    assert open(path, "rb").read(3) == b"\xef\xbb\xbf"
    got, problems = metrics.read_adjudication(path)
    assert len(got) == 54 and len(problems) == 54
    rows[0]["ARJUN_LABEL"] = "unrelated"
    adjudicate.write(path, rows)
    with pytest.raises(SystemExit):
        adjudicate.write(path, rows)
    truth = metrics.final_truth(s, labels, metrics.read_adjudication(path)[0][:1])
    assert truth[rows[0]["pair_id"]] == "UNRELATED"
    # without the GPT referee: random 100 (here all 60) plus low-confidence Opus pairs
    assert len(adjudicate.select(s, {"opus": labels["opus"], "sol": {}})) == 60


def test_rules_labels():
    def market(mid, title, series="S", neg=True):
        return mid, SimpleNamespace(title=title, series=series, raw={"negRisk": neg})

    markets = dict([market("a", "Will Ann win?"), market("b", "Will Bob win?"), market("c", "Will Cat win?"),
                    market("d", "Ceasefire by June 30, 2026?", "L", False),
                    market("e", "Ceasefire by December 31, 2026?", "L", False),
                    market("f", "Will it rain?", "R", False)])
    first = {m: 0 for m in markets}
    first["c"] = 10
    world = SimpleNamespace(markets=markets, cache=SimpleNamespace(first_ts=first.get),
                            index=SimpleNamespace(by_series={"S": ["a", "b", "c"], "L": ["d", "e"], "R": ["f"]}))
    assert rules.label(world, "a", "b", 5)[0] == "EQUIVALENT"  # only two listed by then: complement
    assert rules.label(world, "a", "b", 20) == ("BOUND", "exclusive-field")
    assert rules.label(world, "d", "e", 5)[0] == "BOUND"
    assert rules.label(world, "a", "f", 5) == (None, "no-structure")


def _sheet(path, ids, **columns):
    import csv

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", *columns])
        w.writeheader()
        w.writerows({"pair_id": i, **{k: v[n] for k, v in columns.items()}} for n, i in enumerate(ids))


def test_merge_needs_every_row_and_never_overwrites(tmp_path):
    sheet, mine = str(tmp_path / "adjudicate.csv"), str(tmp_path / "mine.csv")
    blank = {"opus_label": ["CLUE"] * 2, "ARJUN_LABEL": [""] * 2, "ARJUN_NOTE": [""] * 2}
    adjudicate.COLUMNS, keep = ("pair_id", "opus_label", "ARJUN_LABEL", "ARJUN_NOTE"), adjudicate.COLUMNS
    try:
        _sheet(sheet, ["a", "b"], **blank)
        _sheet(mine, ["b"], ARJUN_LABEL=["CLUE"], ARJUN_FIRST_LABEL=["CLUE"], ARJUN_NOTE=[""])
        with pytest.raises(SystemExit, match="missing a"):
            adjudicate.merge(sheet, mine)
        _sheet(mine, ["b", "a"], ARJUN_LABEL=["bound", "CLUE"], ARJUN_FIRST_LABEL=["CLUE", "CLUE"],
               ARJUN_NOTE=["either way", ""])
        assert adjudicate.merge(sheet, mine) == {"rows": 2, "first_differs": 1}
        rows, problems = metrics.read_adjudication(sheet)
        assert not problems and [r["ARJUN_LABEL"] for r in rows] == ["CLUE", "BOUND"]
        assert metrics.accepted(rows) == {"b": ("EQUIVALENT", "BOUND")}
        _sheet(mine, ["b", "a"], ARJUN_LABEL=["CLUE", "CLUE"], ARJUN_FIRST_LABEL=["CLUE", "CLUE"], ARJUN_NOTE=["", ""])
        with pytest.raises(SystemExit, match="already holds BOUND"):
            adjudicate.merge(sheet, mine)
    finally:
        adjudicate.COLUMNS = keep


def test_either_rows_and_leaks():
    base = {"target": "a", "w_slot": 1.0, "w_task": 1.0}
    rows = [{**base, "pair_id": "1", "truth": "CLUE", "accept": ("CLUE", "UNRELATED")},
            {**base, "pair_id": "2", "truth": "BOUND"}, {**base, "pair_id": "3", "truth": "EQUIVALENT"},
            {**base, "pair_id": "4", "truth": "BOUND"}]
    said = {"1": "UNRELATED", "2": "CLUE", "3": "UNRELATED", "4": "INVALID"}
    assert metrics.label_metrics(rows, lambda r: said[r["pair_id"]])["accuracy4"] == 0.25
    m = final_analysis.method_metrics(rows, said)
    assert (m["leak1"]["k"], m["leak2"]["k"], m["leak2"]["n"], m["invalid_keys"]) == (1, 2, 3, 1)
    assert m["leaked"] == ["2", "3"]
    assert final_analysis.union(["NONE", "CLUE"]) == "CLUE"
    assert final_analysis.union(["UNRELATED", "BOUND", "EQUIVALENT"]) == "EQUIVALENT"
    assert final_analysis.union(["INVALID", "INVALID"]) == "INVALID"
    assert final_analysis.zero_leak_sample_needed(0.05, 20) == 1169


def _fake_haiku(state, calls):
    def fake(name, text, cwd):
        calls.append(name)
        ids = [line.split("pair_id ")[1] for line in text.splitlines() if line.startswith("CANDIDATE pair_id ")]
        if state.get("limit") and len(calls) == 2:
            return {"status": "limit", "message": "You've hit your limit"}
        body = __import__("json").dumps({"labels": [{"pair_id": i, "label": "CLUE", "confidence": 1} for i in ids]})
        if name == state.get("drop"):
            body = __import__("json").dumps({"labels": [{"pair_id": ids[0], "label": "CLUE", "confidence": 1}] * 2})
        rec = {"status": "reply", "reply": body, "wall_s": 6, "stop_reason": "end_turn",
               "tokens": {"input": 1, "cache_write": 3000, "cache_read": 0, "output": (100 + state.get("thinking", 10)) * len(ids) + 40,
                          "reasoning": state.get("thinking", 10) * len(ids)}}
        if name == state.get("cut"):
            return {**rec, "reply": "", "stop_reason": "max_tokens"}
        return rec

    return fake


def test_grid_resumes_retries_and_keeps_the_single_call_single(tmp_path):
    s = _sample(120)
    assert [len(i) for i, _, _ in run_haiku_batch.calls_of("h100-high", s)] == [100]  # one call only
    assert [len(i) for i, _, _ in run_haiku_batch.calls_of("h50-high", s)] == [50, 50, 20]
    state, calls = {"limit": True}, []
    fake = _fake_haiku(state, calls)
    assert run_haiku_batch.run_variant("h50-high", fake, str(tmp_path), s) == 10
    state["limit"] = False
    assert run_haiku_batch.run_variant("h50-high", fake, str(tmp_path), s) == 0
    assert len(calls) == 4  # one done, one stopped by the limit, then the two left
    for name, key, expected in (("h10-default", "drop", 24), ("h25-default", "cut", 5), ("h100-high", "drop", 1)):
        state.clear()
        state[key], before = name, len(calls)
        assert run_haiku_batch.run_variant(name, fake, str(tmp_path), s) == 0
        assert len(calls) - before == expected  # retried once; a cut-off or the exploratory call is not
    records = __import__("bake_common").read_jsonl(run_haiku_batch.path_of("h10-default", str(tmp_path)))
    assert records[0]["counts"] == {"missing": 9, "duplicated": 1, "invalid": 0, "unknown": 0, "unparsable": False}
    assert set(x["label"] for x in run_haiku_batch.labels_of("h10-default", records).values()) == {"INVALID"}


def test_grid_prompts_gate_and_classify(tmp_path):
    s = _sample(30)
    for x in s["targets"] + s["pairs"]:
        x["text"]["rules"] = "r" * 150 + "TAIL"
    plain = run_haiku_batch.calls_of("h25-high", s)[0][1]
    compact = run_haiku_batch.calls_of("h25-high-compact", s)[0][1]
    assert "TAIL" in plain and "TAIL" not in compact and "r" * 150 + " [truncated]" in compact
    assert 'Leave out the "reason" field' in compact and prompts.rubric() in compact
    high, default = (run_haiku_batch.calls_of(v, s) for v in ("h25-high", "h25-default"))
    assert [c[0] for c in high] == [c[0] for c in default]  # same targets in the same order
    assert "--effort" not in run_cli.claude_command("m", None) and "high" in run_cli.claude_command("m", "high")
    assert run_haiku_batch.gate("h100-high", str(tmp_path)) == ""  # nothing measured yet
    assert "208,000" in run_haiku_batch.gate("h25-max", str(tmp_path))
    calls = []
    assert run_haiku_batch.run_variant("h10-high", _fake_haiku({"thinking": 600}, calls), str(tmp_path), s) == 0
    assert run_haiku_batch.gate("h25-high", str(tmp_path)) == ""  # 100 pairs x 700 fits
    assert "against a limit of 128,000" in run_haiku_batch.gate("h100-high", str(tmp_path))
    n = len(calls)
    assert run_haiku_batch.run_variant("h100-high", _fake_haiku({}, calls), str(tmp_path), s) == 0 and len(calls) == n
    cut = {"status": "error", "message": "API Error: response exceeded the 128000 output token maximum"}
    assert run_haiku_batch.classify(cut)["status"] == "reply"
    assert run_haiku_batch.classify({"status": "limit", "message": "usage limit reached"})["status"] == "limit"


def test_grid_scorer(tmp_path):
    s = _sample(12)
    ids = [p["pair_id"] for p in s["pairs"]]
    assert run_haiku_batch.run_variant("h10-high", _fake_haiku({"thinking": 50}, []), str(tmp_path), s) == 0
    sheet = {i: {"label": "CLUE"} for i in ids}
    adj = [{"pair_id": i, "ARJUN_LABEL": "BOUND" if n < 2 else "CLUE", "ARJUN_NOTE": ""} for n, i in enumerate(ids)]
    res = score_haiku_batch.score(s, {"haiku": sheet, "opus": sheet, "sol": sheet}, adj, {}, str(tmp_path))
    q, u = res["h10-high"]["quality"], res["h10-high"]["usage"]
    assert (q["caught"], q["leaked"], q["keys"], q["agree4"]) == (0, 2, 2, 12)
    assert u["per_pair"]["thinking"] == 50 and u["seconds_per_pair"] == 1.0
    assert u["per_pair"]["total"] == pytest.approx(u["per_pair"]["input"] + u["per_pair"]["output"])
    assert u["projection"]["calls"] == 7921 and u["projection"]["hours"] == pytest.approx(47522 / 3600)
    text = score_haiku_batch.render(res)
    assert "h25-max: skipped" in text and "h25-default: not run" in text and "Projection to 47,522 pairs" in text
