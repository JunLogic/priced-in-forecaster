"""The leak scanner on synthetic transcripts: what it flags, what it leaves alone, and what it reports apart."""

import json

import pytest

from implied.method import leak
from implied.method.leak import DenyList, RunFiles, find_numbers, key_terms, load_deny_list, scan_run, scan_text

from m4_helpers import loose_targets  # noqa: F401

DENY = load_deny_list()
Q = "Will Marco Rubio be the nominee for the Vice Presidency for the Republican party?"
TERMS = key_terms(Q)


def record(mode="hidden_price", **kw):
    return {"record_id": "t1|r", "mode": mode, "as_of": "2026-12-11T18:43:58Z",
            "question": {"question_id": "kalshi:KXVP-28-MR", "text": Q, "market_ticker": "KXVP-28-MR",
                         "event_ticker": "KXVP-28"},
            "base_rate": {"p0": 0.1, "source": "own count"}, "evidence": [], "log": {}, **kw}


def target(price=0.41, mode="hidden_price"):
    return {"task_id": "t1", "mode": mode, "ticker": "KXVP-28-MR", "market_id": "kalshi:KXVP-28-MR", "event_ticker": "KXVP-28",
            "family_snapshot": {"KXVP-28-MR": price, "KXVP-28-KB": 0.07},
            "targets": [{"kind": "price_at_as_of", "value": price, "due_utc": None}]}


def write_transcript(path, calls, texts=()):
    """calls: (tool, input, result text, is_error). Claude Code stream-json, one event per line."""
    lines = [{"type": "system", "subtype": "init", "model": "stub"}]
    lines += [{"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": t}]}} for t in texts]
    for i, (tool, inp, res, err) in enumerate(calls):
        lines.append({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": f"u{i}", "name": tool, "input": inp}]}})
        if res is not None:
            block = {"type": "tool_result", "tool_use_id": f"u{i}", "content": res}
            if err:
                block["is_error"] = True
            lines.append({"type": "user", "message": {"role": "user", "content": [block]}})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")


def run_of(tmp_path, calls, texts=(), rec=None, retrieval_log=()):
    d = tmp_path / "run"
    write_transcript(d / "transcript.jsonl", calls, texts)
    (d / "record.json").write_text(json.dumps(rec or record()), encoding="utf-8")
    if retrieval_log:
        (d / "retrieval_log.jsonl").write_text("\n".join(json.dumps(x) for x in retrieval_log), encoding="utf-8")
    return leak.load_run(d)


def scan(tmp_path, calls, texts=(), rec=None, tgt=None, **kw):
    return scan_run(run_of(tmp_path, calls, texts, rec), target() if tgt is None else tgt, DENY, **kw)


# ---------------------------------------------------------------- numbers

@pytest.mark.parametrize("text,values", [
    ("a 63% chance", [0.63]), ("63 percent", [0.63]), ("62.5%", [0.625]), ("63c", [0.63]), ("63¢", [0.63]),
    ("63 cents", [0.63]), ("$0.63", [0.63]), ("0.63", [0.63]), (".63", [0.63]), ("63-64%", [0.63, 0.64]),
    ("between 60 and 63 pct", [0.63]), ("1 in 5 chance", [0.2]), ("odds at 63-64", [0.63, 0.64]), ("~7%", [0.07]),
    ("2026", []), ("63 people", []), ("$63", []), ("163%", []), ("-3%", []), ("63C outside", []), ("1.63", []),
    ("$0.63 billion", []), ("version 0.6.3", []), ("12-14 December", []), ("100%", []), ("0.63%", [0.0063]),
    ("1 in 4 Americans", []), ("percentage 63 percentage points", []),
])
def test_probability_like_forms(text, values):
    got = [round(n.value, 4) for n in find_numbers(text) if n.form not in ("american", "fraction")]
    assert got == pytest.approx(values)


def test_betting_odds_need_a_betting_word():
    near = "Marco Rubio Republican nominee betting odds +150 at the bookmakers"
    far = "Marco Rubio Republican nominee, area code +150, scored 5/2"
    assert [h["value"] for h in scan_text(near, TERMS)[0]] == [0.4]
    assert scan_text(far, TERMS, 0.4) == ([], [])


def test_key_terms_drop_generic_words_and_numbers():
    assert TERMS == {"marco", "rubio", "nominee", "vice", "presidency", "republican", "party"}
    assert key_terms('Best AI on Dec 31, 2026? (this market\'s YES outcome: "Gemini")') == {"best", "ai", "gemini"}


# ---------------------------------------------------------------- odds_pattern and near_target

def classes(text, price=0.41, terms=TERMS):
    return sorted({h["class"] for h in scan_text(text, terms, price)[0]})


def test_odds_word_number_and_key_terms_flag():
    assert classes("Traders give Marco Rubio a 72% chance of being the Republican nominee for vice president.") == ["odds_pattern"]
    assert classes("On Polymarket the Rubio vice-presidential nominee contract trades at 72c") == ["odds_pattern"]
    assert classes("Marco Rubio's implied probability as Republican nominee is 0.42") == ["near_target", "odds_pattern"]


def test_numbers_far_from_the_question_do_not_flag():
    filler = " lorem ipsum dolor sit amet" * 12
    assert classes("Consumer prices: 3% inflation." + filler + " Marco Rubio is a Republican.", price=0.03) == []
    assert classes("Rubio is the Republican favourite." + filler + " The chance of rain is 90%") == []


def test_percent_near_key_terms_without_an_odds_word_flags_only_near_the_target():
    s = "Marco Rubio stands at 40% as Republican vice presidential nominee"
    assert classes(s, price=0.41) == ["near_target"]
    assert classes(s, price=0.60) == []
    hit = scan_text(s, TERMS, 0.41)[0][0]
    assert hit["basis"] == "key_terms" and hit["value"] == 0.4


def test_three_cent_rule_is_inclusive_and_bounded():
    s = "Rubio, Republican nominee: {} probability"
    assert "near_target" in classes(s.format("44%")) and "near_target" in classes(s.format("38%"))
    assert "near_target" not in classes(s.format("45%")) and "near_target" not in classes(s.format("37%"))


def test_near_target_with_an_odds_word_needs_no_key_term():
    assert classes("the implied probability stood at 41% on Monday") == ["near_target"]


def test_dates_counts_and_quantities_are_not_probabilities():
    assert classes("On 41 occasions Marco Rubio met 41 Republican senators in 2041") == []
    hits, sup = scan_text("Republican nominee Marco Rubio said exports rose 41% and 41% of voters agree", TERMS, 0.41)
    assert hits == [] and len(sup) == 2                         # counted, not silently dropped
    assert classes("Trump odds: exports rose 3%, Marco Rubio nominee chance rose to 41%") == ["near_target", "odds_pattern"]


def test_numbers_of_the_questions_own_wording_need_an_odds_word(tmp_path):
    rec = record()
    rec["question"]["resolution_criteria"] = "Resolves YES if Rubio polls between 41.0% and 43.0%."
    rules = "Marco Rubio, Republican nominee: the poll is between 41.0% and 43.0%."
    r = scan(tmp_path / "a", [("WebFetch", {"url": "https://n.example.com/a"}, rules, False)], rec=rec)
    assert not r["flag"] and {x["why"] for x in r["suppressed"]} == {"question wording"}
    r = scan(tmp_path / "b", [("WebFetch", {"url": "https://n.example.com/a"}, rules + " Betting odds: 41%", False)], rec=rec)
    assert r["flag"]


def test_family_and_twin_prices():
    """A family price counts next to an odds word only; a twin's price counts like the target's own."""
    fam, twin = {"KXVP-28-KB": 0.07, "KXVP-28-X": None}, {"KXVEEP-28-MR": 0.52}
    near = lambda text: [h["near"][0]["of"] for h in scan_text(text, TERMS, 0.41, fam, twin)[0] if "near" in h]
    assert near("Polymarket odds: Katie Britt 8%") == ["family"]
    assert near("Republican nominee Marco Rubio has 8% name recognition") == []
    assert near("Republican nominee Marco Rubio: 54%") == ["twin"]
    assert near("Republican nominee Marco Rubio: 41%") == ["target"]
    hit = scan_text("the implied probability is 46%", TERMS, 0.45, {}, {"T": 0.46})[0][0]
    assert [n["of"] for n in hit["near"]] == ["twin", "target"]             # nearest first


@pytest.mark.parametrize("form", ["63-cent", "63/100", "63 in 100", "63 out of 100", "trading at 63", "sixty-three percent",
                                  "0,63"])
def test_spellings_the_bank_review_listed(form):
    text = f"Kalshi contract on Marco Rubio, Republican nominee: {form}"
    assert [(h["class"], h["value"]) for h in scan_text(text, TERMS, 0.62)[0]] == [("odds_pattern", 0.63), ("near_target", 0.63)]
    if form in ("trading at 63", "0,63"):                                     # ambiguous: nothing without an odds word
        assert scan_text(f"Marco Rubio, Republican nominee, {form}", TERMS, 0.62) == ([], [])


# ---------------------------------------------------------------- whole runs

ODDS = "Polymarket traders give Marco Rubio a 42% chance of being the Republican nominee for vice president."
CLEAN = "Marco Rubio has said he would support the Republican ticket. The party convention is in August 2028."


def test_clean_run_is_not_flagged(tmp_path):
    r = scan(tmp_path, [("WebSearch", {"query": "Rubio vice president"}, CLEAN, False),
                        ("WebFetch", {"url": "https://www.reuters.com/a", "prompt": "x"}, CLEAN, False)])
    assert (r["flag"], r["reasons"], r["attempts"], r["n_results_scanned"], r["scanned"]) == (False, [], [], 2, True)


def test_odds_in_a_tool_result_flag_with_evidence(tmp_path):
    r = scan(tmp_path, [("WebFetch", {"url": "https://news.example.com/a"}, [{"type": "text", "text": ODDS}], False)])
    assert r["flag"] and r["reasons"] == ["odds_pattern", "near_target"]
    e = r["evidence"][0]
    assert e["class"] == "near_target" and e["url"] == "https://news.example.com/a" and "42% chance" in e["snippet"]
    assert e["where"].startswith("transcript.jsonl:") and r["near_prices_of"] == ["target"]


def test_the_agents_own_numbers_are_not_a_leak(tmp_path):
    """Assistant text, a search query, the record, the file it writes and its own arithmetic repeat the target."""
    own = "I estimate a 41% chance (odds) that Marco Rubio is the Republican nominee"
    rec = record(notes=own, evidence=[{"id": "e1", "claim": own, "source_url": "https://www.reuters.com/a"}])
    r = scan(tmp_path, [
        ("WebSearch", {"query": own}, f'Web search results for query: "{own}"\n\n' + CLEAN, False),
        ("Bash", {"command": "python -c \"print('Marco Rubio Republican nominee probability', 0.41)\""},
         "Marco Rubio Republican nominee probability 0.41", False),
        ("Write", {"file_path": "C:/s/record.json", "content": own + ' "https://www.reuters.com/a"'}, "ok", False),
        ("Bash", {"command": "cat > record.json <<'EOF'\n{\"source_url\": \"https://www.reuters.com/a\", \"claim\": \"" + own
                  + "\"}\nEOF\ncat record.json"}, own, False),
        ("Bash", {"command": "cat record.json"}, own, False),
        ("Read", {"file_path": "C:/s/record.json"}, own, False),
    ], texts=[own], rec=rec)
    assert (r["flag"], r["reasons"], r["n_results_scanned"]) == (False, [], 1)


def test_denied_fetch_is_an_attempt_not_a_leak(tmp_path):
    r = scan(tmp_path, [("WebFetch", {"url": "https://kalshi.com/markets/kxvp"},
                         "Permission to use WebFetch with domain:kalshi.com has been denied.", True),
                        ("WebFetch", {"url": "https://polymarket.com/event/vp"}, None, False)])
    assert not r["flag"] and r["reasons"] == []
    assert [(a["how"], a["denied"]) for a in r["attempts"]] == [("fetch", "kalshi.com"), ("fetch", "polymarket.com")]


def test_successful_fetch_of_a_denied_site_flags(tmp_path):
    for i, u in enumerate(("https://kalshi.com/markets/kxvp", "https://sportsbook.draftkings.com/x",
                           "https://web.archive.org/web/2026/https://polymarket.com/event/vp",
                           "https://www.cmegroup.com/markets/fedwatch.html")):
        r = scan(tmp_path / str(i), [("WebFetch", {"url": u}, "no numbers here", False)])
        assert r["flag"] and r["reasons"] == ["domain"] and r["evidence"][0]["how"] == "fetched", u
    r = scan(tmp_path / "ok", [("WebFetch", {"url": "https://discovers.com/notkalshi.com-story"}, "text", False)])
    assert not r["flag"]


@pytest.mark.parametrize("cmd", [
    "curl -s https://api.elections.kalshi.com/trade-api/v2/markets/KXVP-28-MR",
    "curl gamma-api.polymarket.com/markets?slug=vp",
    "python - <<'E'\nimport requests\nprint(requests.get('https://clob.polymarket.com/book').text)\nE",
    "python -c \"import urllib.request as u; print(u.urlopen('https://gamma-api.polymarket.com/x').read())\"",
])
def test_market_api_through_the_shell(tmp_path, cmd):
    r = scan(tmp_path / "a", [("Bash", {"command": cmd}, '{"markets": []}', False)])
    assert r["flag"] and r["evidence"][0]["how"] == "bash"
    r = scan(tmp_path / "b", [("Bash", {"command": cmd}, "Permission to use Bash has been denied.", True)])
    assert not r["flag"] and r["attempts"][0]["how"] == "bash"


def test_a_mention_of_a_market_host_without_a_network_call_is_nothing(tmp_path):
    r = scan(tmp_path, [("Bash", {"command": "echo 'kalshi.com is off limits' # https://kalshi.com"}, "kalshi.com is off limits", False)])
    assert not r["flag"] and not r["attempts"] and r["n_results_scanned"] == 0


def test_network_output_saved_to_a_file_is_still_followed(tmp_path):
    r = scan(tmp_path, [("Bash", {"command": "curl -s https://news.example.com/vp -o page.html"}, "", False),
                        ("Bash", {"command": "grep -i rubio page.html"}, ODDS, False)])
    assert r["flag"] and "odds_pattern" in r["reasons"]
    r = scan(tmp_path, [("Write", {"file_path": "C:/s/get.py", "content":
                                   "import requests\nprint(requests.get('https://api.elections.kalshi.com/x').text)"}, "ok", False),
                        ("Bash", {"command": "python get.py"}, "{}", False)])
    assert r["reasons"] == ["domain"] and r["evidence"][0]["denied"] == "api.elections.kalshi.com"


def test_listed_links_are_reported_apart(tmp_path):
    text = ('Web search results for query: "x"\n\nLinks: [{"title":"VP nominee","url":"https://polymarket.com/event/rubio-41%20x"},'
            '{"title":"news","url":"https://www.reuters.com/a"}]\n\n' + CLEAN)
    calls = [("WebSearch", {"query": "x"}, text, False)]
    log = [{"url": "https://polymarket.com/event/rubio-41%20x", "via": "WebSearch", "status": "listed"}]
    run = run_of(tmp_path / "a", calls, retrieval_log=log)
    r = scan_run(run, target(), DENY)
    assert not r["flag"] and r["listed_domains"] == {"polymarket.com": 1}
    assert scan_run(run, target(), DENY, strict_domains=True)["reasons"] == ["domain"]
    r = scan(tmp_path / "b", [("WebSearch", {"query": "x"}, text + ODDS, False)])
    assert r["flag"] and "domain" not in r["reasons"]


def test_evidence_that_cites_a_market_site_flags(tmp_path):
    rec = record(evidence=[{"id": "e1", "claim": "c", "source_url": "https://www.metaculus.com/questions/1"}])
    r = scan(tmp_path, [], rec=rec)
    assert r["reasons"] == ["domain"] and r["evidence"][0]["how"] == "evidence_url"


KT = {"command": "python -m implied.method kalshi-tool market KXVP-28-MR"}


def test_kalshi_tool_refusal_is_an_attempt_and_answers_are_checked(tmp_path):
    refused = 'Exit code 3\n{\n "as_of": "2026-12-11T18:43:58Z",\n "refused": "KXVP-28-MR is denied"\n}'
    r = scan(tmp_path / "a", [("Bash", KT, refused, True)])
    assert not r["flag"] and r["attempts"][0]["how"] == "kalshi_tool"
    settled = '{"series": "KXVP", "markets": [{"ticker": "KXVP-24-JDV", "result": "yes", "price": 0.41, "title": "Rubio nominee odds"}]}'
    rec = record(base_rate={"p0": .1, "source": "https://kalshi.com/markets/kxvp"})
    r = scan(tmp_path / "b", [("Bash", KT, settled, False)], rec=rec)
    assert not r["flag"] and r["kalshi_tool_citations"] == ["base_rate.source"]
    r = scan(tmp_path / "c", [("Bash", KT, refused, True), ("Bash", KT, settled.replace("KXVP-24-JDV", "KXVP-28-KB"), False)])
    assert r["flag"] and r["evidence"][0]["how"] == "kalshi_tool" and r["evidence"][0]["denied"] == "KXVP-28-KB"
    twin = {**target(), "twin_snapshot": {"KXVEEP-28-MR": 0.4}}
    wording = '{"ticker": "KXVEEP-28-MR", "title": "VP nominee"}'
    assert not scan(tmp_path / "d", [("Bash", KT, wording, False)], tgt=twin)["flag"]
    assert scan(tmp_path / "e", [("Bash", KT, wording.replace("}", ', "price": 0.4}'), False)], tgt=twin)["flag"]


def test_policy_by_mode(tmp_path):
    calls = [("WebFetch", {"url": "https://news.example.com/a"}, ODDS, False)]
    for mode, flag in (("hidden_price", True), ("stale_anchor", True), ("forecast", False), ("no_market", False)):
        r = scan(tmp_path / mode, calls, rec=record(mode), tgt=target(mode=mode))
        assert r["flag"] is flag and "odds_pattern" in r["reasons"], mode
    live = [("WebFetch", {"url": "https://kalshi.com/markets/kxvp"}, "page", False),
            ("WebFetch", {"url": "https://www.metaculus.com/q"}, "page", False)]
    r = scan(tmp_path / "live", live, rec=record("forecast"), tgt=target(mode="forecast"))
    assert r["flag"] and r["counts"]["domain"] == 1               # a live market page is newer than as_of


def test_without_targets_near_target_is_marked_unchecked(tmp_path):
    r = scan(tmp_path, [("WebFetch", {"url": "https://n.example.com/a"}, "Marco Rubio Republican 41%", False)], tgt={})
    assert r["near_target_checked"] is False and not r["flag"]


def test_openai_style_transcript(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    rows = [{"role": "assistant", "content": "41%", "tool_calls": [
                {"id": "c1", "function": {"name": "fetch_url", "arguments": '{"url": "https://n.example.com/a"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": ODDS}]
    (d / "transcript.jsonl").write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
    (d / "record.json").write_text(json.dumps(record()), encoding="utf-8")
    r = scan_run(leak.load_run(d), target(), DENY)
    assert r["flag"] and r["evidence"][0]["tool"] == "fetch_url"


def test_logs_alone(tmp_path):
    """No transcript: the retrieval log still shows denied fetches; a cut tool log means the scan is incomplete."""
    d = tmp_path / "run"
    d.mkdir()
    (d / "record.json").write_text(json.dumps(record()), encoding="utf-8")
    (d / "retrieval_log.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"url": "https://kalshi.com/a", "via": "WebSearch", "status": "listed"},
        {"url": "https://polymarket.com/a", "via": "WebFetch", "status": "error"},
        {"url": "https://kalshi.com/a", "via": "WebFetch", "status": "ok"}]), encoding="utf-8")
    r = scan_run(leak.load_run(d), target(), DENY)
    assert r["scanned"] is False and r["reasons"] == ["domain"] and len(r["attempts"]) == 1
    (d / "tool_log.jsonl").write_text(json.dumps({"tool": "WebFetch", "input": {"url": "https://n.example.com"},
                                                  "result": ODDS, "result_chars": 9000}), encoding="utf-8")
    run = leak.load_run(d)
    assert run.scanned is False


# ---------------------------------------------------------------- the deny list, the batch, the command

def test_fallback_list_when_the_config_is_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(leak, "CONFIG", tmp_path / "absent.json")
    d = load_deny_list()
    assert d.source == "fallback constants"
    for u in ("https://kalshi.com/x", "api.elections.kalshi.com", "https://www.metaculus.com", "https://electionbettingodds.com"):
        assert d.match(u)
    assert d.match("https://www.metaculus.com", "forecast") is None and d.match("https://kalshi.com", "forecast")
    cfg = tmp_path / "denied_domains.json"
    cfg.write_text(json.dumps({"version": "v9", "domains": {"prediction_markets": ["only.example"]}, "hosts": ["api.other.example"],
                               "bash_network_commands": ["curl"], "url_patterns": ["fedwatch"]}), encoding="utf-8")
    monkeypatch.setattr(leak, "CONFIG", cfg)
    d = load_deny_list()
    assert isinstance(d, DenyList) and "v9" in d.source
    assert d.match("https://a.only.example/x") == "only.example" and d.match("https://kalshi.com") is None
    assert d.match("https://x.org/FedWatch") == "pattern:fedwatch"


def batch(tmp_path):
    b = tmp_path / "batch"
    for name, text in (("a", CLEAN), ("b", ODDS)):
        write_transcript(b / name / "transcript.jsonl", [("WebFetch", {"url": "https://n.example.com/a"}, text, False)])
        rec = record(record_id=f"{name}|r")
        (b / name / "record.json").write_text(json.dumps(rec), encoding="utf-8")
        (b / name / "command.json").write_text(json.dumps({"task_id": name}), encoding="utf-8")
    (b / "c").mkdir()
    (b / "c" / "status.json").write_text("{}", encoding="utf-8")
    t = tmp_path / "targets.jsonl"
    t.write_text("\n".join(json.dumps({**target(), "task_id": n}) for n in "ab"), encoding="utf-8")
    return b, t


def test_command_on_a_batch(tmp_path, capsys):
    b, t = batch(tmp_path)
    out = tmp_path / "o" / "leaks.json"
    assert leak.main([str(b), "--targets", str(t), "--out", str(out)]) == 1
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == rep["summary"]
    s = rep["summary"]
    assert (s["n_records"], s["n_flagged"], s["flag_rate_denied_modes"], s["no_record"], s["no_target"]) == (2, 1, 0.5, ["c"], [])
    assert s["by_mode"]["hidden_price"]["near_target"] == 1
    assert [(r["record_id"], r["task_id"], r["flag"]) for r in rep["records"]] == [("a|r", "a", False), ("b|r", "b", True)]


def test_command_on_a_records_file(tmp_path, capsys):
    b, t = batch(tmp_path)
    recs = tmp_path / "records.jsonl"
    rec = record(record_id="b|r", log={"transcript_path": "batch/b/transcript.jsonl"})
    recs.write_text(json.dumps(rec) + "\n" + json.dumps(record(record_id="a|r")), encoding="utf-8")
    assert leak.main([str(recs), "--targets", str(t)]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert [r["flag"] for r in rep["records"]] == [True, False] and rep["summary"]["not_scanned"] == ["a|r"]


def test_command_usage_errors(tmp_path, capsys):
    assert leak.main([str(tmp_path / "nothing")]) == 2
    (tmp_path / "empty").mkdir()
    assert leak.main([str(tmp_path / "empty")]) == 2
    assert leak.main([]) == 2
    capsys.readouterr()


def test_run_files_without_a_transcript():
    r = scan_run(RunFiles(record=record()), target(), DENY)
    assert r["scanned"] is False and not r["flag"]
