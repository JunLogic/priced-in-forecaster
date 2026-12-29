"""harness-v0.4.5: the faults that the independent review A6 found (docs/reviews/REVIEW_skill_explain.md), one group per finding."""

from __future__ import annotations

import json
import re
import shutil

import pytest

from implied.method.harness import counts as C
from implied.method.harness import cli, counts as C, explain as X, find as F, odds_seen as O, plan as PL, reason as R, report, run4, skill_data as K
from implied.method.harness.pack import question_for_text
from implied.method.signals.same_kind import SameKind

from browser_helper import drive, needs_browser
from test_explain import old_record
from test_harness_v4 import (ALB, CHAIN, HOUSE, SPEC, TEXT, Stub, _au_snapshot, _count, _hist, _item, _judgement, _past, _reveal, _run, _web, choose_reply, news_search)

LI = {"text": "Will Li Qiang be a member of the Politburo Standing Committee of the Chinese Communist Party after the 21st Party Congress?", "resolution_criteria": "", "edge_cases": []}
PM = {**SPEC}
PRICE = "**Prediction markets:** Polymarket odds put Li's chance of membership at about 80–86%, but these are trader-implied probabilities."
ODDS = "Mr Albanese's odds drifted from $1.91 just a few months ago to $2.75 at the start of December."


# ------------------------------------------------------------------ M1: odds in a web search
@pytest.mark.parametrize("question, text, kind", [
    (LI, PRICE, "betting"), (PM, ODDS, "betting"), (LI, "The premier’s chance of staying on is 82% on Polymarket.", "betting"),
    (LI, "Kalshi has Cai Qi at 12% to be the next general secretary of the Communist Party.", "betting"),  # a rival: nearly the answer
    (PM, "One model gives Anthony Albanese a 35% chance of staying Prime Minister.", "chance"),
    (LI, "Traders gave Vance a 41% chance in the Republican race.", None), (LI, "On Polymarket, an invasion of Taiwan by 2027 trades at 6%.", None),
    (PM, "Albanese leads as preferred PM, 28% to 23%.", ""), (PM, "Petrol rose to $2.05 a litre, Albanese said.", ""), (LI, "The economy grew 5.2%, Li Qiang said.", "")])
def test_odds_on_the_question_are_found_and_others_are_not(question, text, kind):
    hits, other = O.odds_in(text, question)
    assert (bool(hits), bool(other)) == (bool(kind), kind is None)
    if kind:
        assert hits[0]["kind"] == kind and len(hits[0]["quote"]) <= 170


class Sees(Stub):
    """A model whose web search shows ``text`` in the steps named in ``where``."""

    def __init__(self, judgements, where, text=ODDS, **kw):
        super().__init__(judgements, **kw)
        self.where, self.text = where, text

    def run(self, prompt, out_dir, **kw):
        r = super().run(prompt, out_dir, **kw)
        (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        if kw["news"] == "none":
            return r
        t = out_dir / "transcript.jsonl"
        body = self.text if out_dir.name in self.where else "Albanese spoke in Sydney."
        t.write_text("\n".join(json.dumps({"message": m}) for m in (
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "WebSearch", "input": {"query": "Albanese news"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": body}]})), encoding="utf-8")
        return {**r, "transcript": str(t)}


def _files(d):
    return [json.loads((d / f).read_text(encoding="utf-8")) for f in ("record.json", "result.json")] + [(d / "report.html").read_text(encoding="utf-8")]


def test_a_try_that_saw_odds_is_dropped_and_asked_again(tmp_path):
    low, fine = _judgement([_item("m1", "B", -0.9)], web_items=[]), _judgement([_item("m1", "B")], web_items=[])
    st = Sees([low, fine], ["judge"])
    res, n = _run(tmp_path, st, "claude")
    rec, saved, page = _files(tmp_path / "o")
    assert n == ["plan", "choose", "count", "judge", "judge-again"] and "was thrown away" in st.prompts[-1] and "$2.75" not in st.prompts[-1]
    assert res["valid"] and [e["log_lr"] for e in rec["evidence"] if e["id"] == "m1"] == [-0.2]  # the second try is the forecast
    assert saved["harness"]["answer_hidden"]["ok"] and "none" in saved["harness"]["answer_hidden"]["detail"] and saved["price_seen"] is None
    assert any("dropped and asked again" in f for f in saved["flags"]) and "came across betting odds" not in page


def test_a_run_that_saw_odds_twice_says_so_at_the_top_and_in_the_record(tmp_path):
    st = Sees([_judgement([_item("m1", "B")], web_items=[]) for _ in range(2)], ["judge", "judge-again"])
    res, n = _run(tmp_path, st, "claude")
    rec, saved, page = _files(tmp_path / "o")
    assert res["valid"] and n[-1] == "judge-again" and len(n) == 5  # asked again once, not for ever
    assert saved["harness"]["answer_hidden"]["ok"] is False and "$2.75" in saved["harness"]["answer_hidden"]["detail"] and "betting odds" in rec["notes"]
    top, rest = page.split('<div class="answer">')[0], page.split("What we don’t know</h2>")[1]
    assert "This run came across betting odds on this question" in top and "$2.75" in top
    assert "How much the betting odds moved it" in rest and "a web search showed it odds on the question" in rest and "never saw this price" not in page
    from implied.method.harness import scoreboard
    assert scoreboard.append(tmp_path / "o", path=tmp_path / "log.jsonl")["market_price_seen"] is True  # no longer compared with the market


@pytest.mark.parametrize("where, words", [(["judge", "judge-again"], "One of the three runs behind this forecast, though not the one shown here, came across"),
                                          (["judge3", "judge3-again"], "The run shown here came across"), (["count", "count-again"], "While it looked for past cases, the AI model came across")])
def test_the_page_says_which_run_saw_them(tmp_path, where, words):
    js = [_judgement([_item("m1", "B", lr)], web_items=[]) for lr in (-0.4, -0.1, -0.2)]
    if where[0].startswith("judge"):
        k = 0 if where[0] == "judge" else 2
        js.insert(k, js[k])
    res, n = _run(tmp_path, Sees(js, where), "claude", votes=3)
    page = _files(tmp_path / "o")[2]
    assert res["valid"] and words in page.split('<div class="answer">')[0], n


def test_a_rerun_scans_the_steps_it_takes_over_and_pays_for_one_call(tmp_path):
    js = [_judgement([_item("m1", "B", lr)], web_items=[]) for lr in (-0.4, -0.1, -0.2)]
    st = Sees([js[0], js[1], js[1], js[2]], ["judge2", "judge2-again"])
    _run(tmp_path, st, "claude", votes=3)
    old = (tmp_path / "o").rename(tmp_path / "moved")  # the stored transcript path is stale now
    shutil.rmtree(old / "steps" / "judge2-again")      # as in a run from before v0.4.5, which never scanned
    st = Sees([js[1]], [])
    st.prompts = ["plan", "choose"]
    res, n = _run(tmp_path, st, "claude", votes=3, reuse=old)
    saved = _files(tmp_path / "o")[1]
    assert n == ["judge2-again"] and res["valid"] and saved["price_seen"] is None and saved["harness"]["answer_hidden"]["ok"]
    assert (tmp_path / "o" / "steps" / "judge" / "transcript.jsonl").is_file()


def test_a_kept_choice_needs_the_same_markets_on_offer(tmp_path):
    js = [_judgement([_item("m1", "B")], web_items=[])]
    _run(tmp_path, Sees(js, []), "claude")
    old = (tmp_path / "o").rename(tmp_path / "old")
    (old / "steps" / "choose" / "prompt.txt").write_text("the prompt of an older version", encoding="utf-8")
    st = Sees([], [])
    res, n = _run(tmp_path, st, "claude", reuse=old, keep_steps=("plan", "choose"))
    assert n == [] and res["valid"] and res["meta"]["kept_steps"] == ["plan", "choose"]
    assert (tmp_path / "o" / "steps" / "choose" / "prompt.txt").read_text(encoding="utf-8") == "the prompt of an older version"
    pk = json.loads((old / "pack.json").read_text(encoding="utf-8"))
    pk["choice"]["offered_markets"]["c1"] = "KXOTHER-1"
    (old / "pack.json").write_text(json.dumps(pk), encoding="utf-8")
    with pytest.raises(ValueError, match="another list of markets"):
        _run(tmp_path / "2", Sees([], []), "claude", reuse=old, keep_steps=("plan", "choose"))


def test_a_headline_with_odds_is_left_out():
    pk, _ = _reveal()
    assert pk["news"]["items"]
    news = lambda term, as_of=None: [{"title": "Bookmakers give Albanese a 30% chance of staying Prime Minister", "url": "https://www.abc.net.au/z", "snippet": "first seen 2026-12-06T00:00:00Z"}]  # noqa: E731
    snap, q = _au_snapshot(), question_for_text(SPEC)
    pl, _ = PL.clean_plan(CHAIN, q, "elections")
    cand, hidden = R.open_candidates(snap, q, pl, None)
    assert not R.reveal(snap, q, pl, cand, hidden, {}, news="gkg", search=news)["news"]["items"]


def test_a_session_cannot_claim_a_check_that_nobody_made():
    pk, _ = _reveal()
    pk["news"]["source"] = "web"
    res, errs = run4.session_finish(pk, _judgement([_item("m1", "B")], web_items=[_web()]))
    assert not errs and res["harness"]["answer_hidden"]["unchecked"] and "nobody checked" in res["harness"]["answer_hidden"]["detail"]
    v = X.build_view(res["record"], {**res, "target": pk["_target"]}, pk)
    assert "never saw" not in v["market_says"]["note"] and any("saw betting odds" in (u["title"] or "") for u in v["unknowns"])
    res, _ = run4.session_finish(pk, _judgement([_item("m1", "B")], web_items=[_web()], saw_odds="A summary said 80% on Polymarket"))
    assert res["harness"]["answer_hidden"]["ok"] is False and res["valid"] and "80% on Polymarket" in X.build_view(res["record"], res, pk)["alerts"][0]


# ------------------------------------------------------------------ M2: a likeness of words is not the market's view
def _single(text, choice, deadline="2028-12-31"):
    spec = {**SPEC, "text": text, "resolution_criteria": f"YES if {text[5:-1]}.", "deadline": deadline}
    return _reveal(plan={**CHAIN, "structure": "single", "parts": [CHAIN["parts"][1]]}, spec=spec, choice=choice)


NOTHING = {"same_question": [], "opposite_question": [], "markets": [], "same_kind": []}


def test_a_market_that_only_sounds_alike_sets_no_limit_and_is_not_the_markets_view():
    pk, prompt = _single(SPEC["text"], NOTHING)
    assert pk["denied"]["tickers"] == [f"{ALB}-AALB"] and "ALREADY SET ASIDE" in prompt  # still hidden
    assert pk["_target"] is None and not pk["market"]["bounds"] and not pk["market"]["items"]


def test_a_market_that_the_check_names_is_hidden_but_not_compared_if_it_names_somebody_else():
    def choice(prompt):
        return {**NOTHING, "same_question": [i for i in re.findall(r"^  (c\d+): Angus Taylor", prompt, re.M)]}
    pk, _ = _single(SPEC["text"], choice)
    assert pk["_target"] is None and {f"{ALB}-ATAY", f"{ALB}-AALB"} <= set(pk["denied"]["tickers"])  # since harness-v0.4.8; before, Taylor's price stood beside Albanese


def test_a_market_that_the_user_names_is_hidden_and_shown_at_the_end():
    pk, _ = _single("Will the leader of Labor still be there after the vote?", NOTHING)
    assert pk["_target"] is None
    pk, _ = _reveal(choice=NOTHING, compare_with=f"{ALB}-AALB")
    assert pk["_target"]["price"] == 0.27 and f"{ALB}-AALB" in pk["denied"]["tickers"] and not pk["market"]["bounds"]


# ------------------------------------------------------------------ M3: the opposite question
@pytest.mark.parametrize("text, turned", [("Will someone other than Anthony Albanese be Prime Minister?", "Will Anthony Albanese be Prime Minister?"),
                                          ("Will JD Vance fail to win the nomination?", "Will JD Vance win the nomination?"), ("Will Labor lose the election?", "Will Labor win the election?"),
                                          ("Will Labor win the election?", None)])
def test_the_question_without_its_negation(text, turned):
    assert F.opposite_text(text) == turned


@pytest.mark.parametrize("named", ["same_question", "opposite_question"])
def test_the_opposite_question_is_hidden_and_its_price_turned_round(named):
    text = "Will someone other than Anthony Albanese be Prime Minister of Australia after the next Australian federal election?"
    pk, prompt = _single(text, lambda p: {**NOTHING, named: re.findall(r"^  (h\d+): Anthony Albanese", p, re.M)})
    assert f"{ALB}-AALB" in pk["denied"]["tickers"] and "exactly the reverse" in prompt
    t = pk["_target"]
    if named == "same_question":  # the model and the wording disagree on the direction: hidden, and no price is shown rather than a guess (re-review A6b, R1)
        assert t is None or t.get("price") is None
        return
    assert t["price"] == pytest.approx(0.73) and t["bid"] < 0.73 < t["ask"] and "asks the opposite question and stands at 27%" in t["caveat"]
    assert not any(x["kind"] == "market_implied" for x in pk["market"]["items"]) and not pk["market"]["bounds"]


# re-review A6b, R1: the market's own title says "not" too, so it asks the same thing and its price must not be turned round
@pytest.mark.parametrize("title, says", [("Will Trump's first 2028 endorsee lose the GOP nomination?", True), ("Will the United States acquire any territory not under its sovereignty (as of Issuance)?", True),
                                         ("Will any OPEC member other than the UAE agree to or announce an OPEC exit?", True), ("Will a provider hasn't complied with the AI Act?", True),
                                         ("Who will be Prime Minister after the next election?", False)])
def test_a_market_title_with_its_own_negation(title, says):
    assert F.carries_negation({"market_title": title}) is says


@pytest.mark.parametrize("negated", [True, False])
def test_only_a_market_without_the_negation_is_the_opposite(negated, monkeypatch):
    snap = _au_snapshot()
    q = {"text": "Will someone other than Anthony Albanese be Prime Minister of Australia after the next Australian federal election?", "resolution_criteria": "", "deadline": "2028-12-31"}
    if negated:
        monkeypatch.setattr(F, "carries_negation", lambda row: True)
    got = F.same_question(snap, q, None)
    assert f"{ALB}-AALB" in got["tickers"] and (f"{ALB}-AALB" in got["opposite"]) is not negated


# re-review A6b, R2
@pytest.mark.parametrize("text", ["Sportsbet has Mr Albanese at 9/4 to stay prime minister.", "Bookmakers rate Mr Albanese a 3-1 shot to stay prime minister.", "Oddschecker: Anthony Albanese 11/4, Angus Taylor 6/4."])
def test_fractional_odds_are_seen(text):
    hits, _ = O.odds_in(text, {"text": "Will Anthony Albanese be Prime Minister of Australia after the next election?", "resolution_criteria": ""})
    assert hits


def test_futures_prices_are_seen_and_scores_or_dates_are_not():
    fed = {"text": "Will the Federal Reserve cut interest rates at its January 2027 meeting?", "resolution_criteria": ""}
    assert O.odds_in("According to the CME FedWatch Tool, the probability of a January rate cut is 22%.", fed)[0]
    assert not O.odds_in("The Federal Reserve voted 9-3 to hold interest rates at its January meeting.", fed)[0]


def test_a_market_that_the_model_calls_the_opposite_is_hidden_and_never_evidence():
    def choice(prompt):
        i = re.findall(r"^  (c\d+): Australian Labor Party", prompt, re.M)
        return {**NOTHING, "opposite_question": i, "markets": [{"id": i[0], "part": "A", "relation": "bears_on"}]}
    pk, _ = _single("Will the Coalition return to government in Australia?", choice)
    assert f"{HOUSE}-ALP" in pk["denied"]["tickers"] and not any(f"{HOUSE}-ALP" in x["sources"] for x in pk["market"]["items"]) and pk["_target"]["price"] == 0.5


# ------------------------------------------------------------------ M4: "Where do you disagree?"
@needs_browser
@pytest.mark.parametrize("p0, lrs, start, picks, most", [
    (0.18, [0.2, 0.4, 0.2, -0.1], 8, {1: 0.9, 2: 0.9}, "step 1"),                  # Li Qiang: the start is 20 points DOWN, the reader is higher
    (0.495, [0.25, 0.25, 0.2, -0.2, -0.15, 0.08], 45, {4: 0.4, 5: 0.4, 6: 0.4}, "step 4")])  # Albanese
def test_the_cause_of_the_difference_points_the_way_of_the_difference(p0, lrs, start, picks, most, tmp_path):
    r = old_record([(f"w{i}", f"Claim {i}.", f"https://www.abc.net.au/{i}", "2026-12-01", x, "Because.", True) for i, x in enumerate(lrs, 1)], p0=p0)
    page = report.render_page(X.build_view(r))
    mine = {k: X.CHOICE_WORDS[X.CHOICES.index(picks[k])] if k in picks else X.strength_words(x) for k, x in enumerate(lrs, 1)}
    click = "".join(f"[...document.querySelectorAll('input[name=s{k}]')].find(e => e.parentNode.innerText.trim() === '{w}').click();" for k, w in mine.items())
    gap = drive(tmp_path, page, [f"const o = document.querySelector('[data-start=\"0\"]'); o.value = '{start}'; o.dispatchEvent(new Event('input')); {click} document.getElementById('compare').click();"
                                 " document.getElementById('gap').textContent"])[0]
    assert "higher than we are" in gap, gap
    cause = gap.split("difference comes from")[1].split(".")[0]
    assert most in cause and "starting point" not in cause and "The starting point pulls the other way." in gap


# ------------------------------------------------------------------ S1, S2, S3 and the notes
def test_the_hidden_price_is_not_on_disk_before_the_finish(tmp_path, monkeypatch, capsys):
    snap = _au_snapshot(alb=0.2713)
    snap.path = "fixture"
    monkeypatch.setattr(K, "DEFAULT_ROOT", tmp_path / "skill")
    monkeypatch.setattr(cli, "get_snapshot", lambda a: snap)
    monkeypatch.setattr(run4.S, "load", lambda p: snap)
    monkeypatch.setattr(run4, "_same_kind", lambda: SameKind(_past()))
    monkeypatch.setattr(C, "open_page", lambda u: TEXT)
    real = R.news_for
    monkeypatch.setattr(R, "news_for", lambda *a, **k: real(*a, **{**k, "search": news_search}))
    out = tmp_path / "o"

    def stage(name, *more):
        rc = cli.main_forecast(["--stage", name, "--out", str(out), *more])
        return rc, json.loads(capsys.readouterr().out)
    stage("plan", "Will Albanese still be prime minister after the election?")
    (out / "plan.json").write_text(json.dumps({"question": {k: v for k, v in SPEC.items() if k != "search_terms"}, **CHAIN}), encoding="utf-8")
    stage("choose")
    (out / "choice.json").write_text(json.dumps(choose_reply((out / "choose_prompt.txt").read_text(encoding="utf-8"))), encoding="utf-8")
    (out / "count.json").write_text(json.dumps({"counts": [_count()], "none_found": ""}), encoding="utf-8")
    assert stage("prepare")[0] == 0
    (out / "judgement.json").write_text(json.dumps(_judgement([_item("m1", "B", why="A 95% chance.")], web_items=[])), encoding="utf-8")
    assert stage("finish")[0] == 1
    price = re.compile(r"(?<!\d)(?:0?\.2713|27\.13)")  # the price itself, not the digits inside another number (0.327135)
    assert not [f.name for f in out.rglob("*") if f.is_file() and price.search(f.read_text(encoding="utf-8"))]
    assert json.loads((out / "pack.json").read_text(encoding="utf-8"))["_target_ref"]["ticker"] == f"{ALB}-AALB"
    (out / "judgement.json").write_text(json.dumps(_judgement([_item("m1", "B")], web_items=[_web()])), encoding="utf-8")
    rc, m = stage("finish")
    assert rc == 0 and m["market_price_shown_last"] == 0.2713 and "27%" in (out / "report.html").read_text(encoding="utf-8")
    assert stage("finish")[1]["market_price_shown_last"] == 0.2713


@pytest.mark.parametrize("siblings, words, never", [("all", "together say much the same", "simply be copied"), ("some", "hint at it", "simply be copied"), (None, "could not simply be copied", "It did see")])
def test_the_page_says_what_the_other_outcomes_gave_away(siblings, words, never):
    r = old_record([("w1", "A claim.", "https://www.abc.net.au/a", "2026-12-01", 0.2, "Because.", True)])
    note = X.build_view(r, {"valid": True, "target": {"ticker": "KXX-1", "price": 0.4, "siblings": siblings}})["market_says"]["note"]
    assert words in note and never not in note


def test_two_small_counts_make_a_weak_start():
    a, b = _hist([(f"{x} 2010", True) for x in "Attlee Blair Cameron Disraeli Eden".split()]), _hist([(f"{x} 2010", x != "Fox") for x in "Fox Gladstone Heath Johnson Law".split()])
    s = C.pool(a, b)
    assert (s["k"], s["n"]) == (9, 10) and s["weak"] and "fewer than 10" in s["note"]
    big = _hist([(f"{x} 2010", True) for x in "Adams Bush Clinton Dole Ford Grant Hayes Jackson Kerry Lincoln Monroe Nixon".split()])
    assert not C.pool(a, big)["weak"]
    s = C.pool(a, {**big, "rule": "All the steps belong to one programme, so they are not independent."})
    assert s["weak"] and "belong together" in s["note"]
    old = {**C.pool(a, b), "weak": False, "note": None}  # a record from before the rule: the page marks it all the same
    assert X._start(old, 0.5)["weak"]


def test_a_wiki_page_shows_its_date_as_an_edit():
    r = old_record([("w1", "The list ends in 2024.", "https://en.wikipedia.org/wiki/Trade_war", "2026-11-27", -0.3, "Because.", True)])
    assert "last edited on 27 November 2026" in report.render_page(X.build_view(r))


def test_odds_in_words_near_two_in_five_and_routes_near_one():
    assert X.odds_words(0.415) == "a little more than 2 in 5" and X.odds_words(0.36) == "a little more than 1 in 3"
    ours, yours = [(X.logit(0.6), [0.1]), (X.logit(0.3), [0.2])], [(X.logit(0.6), [0.4]), (X.logit(0.3), [0.255])]
    g = X.gap_shares("routes", ours, yours)
    assert sum(v for r in g["shares"] for v in r) == pytest.approx(g["gap"], abs=1e-9)


def test_a_price_that_was_counted_with_another_one_is_counted():
    price = "https://api.elections.kalshi.com/trade-api/v2/markets/KXX-"
    r = old_record([(f"m{k}", f"Related market (keyword): \"Will X{k}?\" trades at 0.3", price + str(k), "2026-12-21T17:30:05Z", x, "r", x != 0) for k, x in ((1, 0.2), (2, 0.0))])
    few = lambda j: next(u["text"] for u in X.build_view(r, judgement=j)["unknowns"] if (u["title"] or "").startswith("Few market"))  # noqa: E731
    assert "one market price" in few(None) and "two market prices" in few({"items": [{"id": "m1", "use": True}, {"id": "m2", "use": False, "same_fact_as": "m1"}]})


# ------------------------------------------------------------------ A5: a start halfway between two counts was called invalid
def _a_count(k, n, cases=None):
    p = (k + 1) / (n + 2)
    return {"kind": "history", "p": p, "lo": p / 2, "hi": (1 + p) / 2, "weak": False, "sentence": f"{k} of {n}.", "said": f"{k} of {n}.", "k": k, "n": n, "rule": "r", "note": None,
            "cases": cases, "pages": None, "source_label": "Wikipedia", "source_url": "https://en.wikipedia.org/wiki/X"}


def _as_start(d):
    from implied.method.schema import PartStart
    return PartStart(**{k: v for k, v in d.items() if k != "said"})


@pytest.mark.parametrize("made", [lambda: C.pool(_a_count(41, 50), _a_count(20, 50)), lambda: C.one_sided(_a_count(3, 55), {"p": 0.6274, "lo": 0.5, "hi": 0.7})])
def test_the_final_check_accepts_a_halfway_start_and_only_the_right_one(made):
    from implied.method.l1 import _halfway
    d = made()
    assert d["n"] is None and _halfway(_as_start(d))
    assert not _halfway(_as_start({**d, "p": d["p"] + 0.03, "hi": 0.99}))
    assert not _halfway(_as_start({**d, "counts": [{**d["counts"][0], "k": d["counts"][0]["k"] + 1}, *d["counts"][1:]]}))
    assert not _halfway(_as_start({**d, "sentence": "no rate named", "counts": d["counts"][:1]}))


# ------------------------------------------------------------------ third review (23 Dec)
def test_the_heading_over_a_market_is_not_its_own_negation():
    row = {"event_title": "Which vaccines will the CDC no longer recommend in 2026?", "market_title": "Will the CDC end its recommendation for the COVID-19 vaccine?"}
    assert not F.carries_negation(row) and F.carries_negation({"event_title": "Who will not run?", "yes_sub_title": "A"})


@pytest.mark.parametrize("text, title, unclear", [
    ("Will no country leave the EU by 2030?", "Will any country leave the EU?", True), ("Will the United States end 2027 without acquiring new territory?", "Will the United States acquire any new territory?", True),
    ("Will the United States end 2027 without acquiring new territory?", "Will the United States acquire any territory not under its sovereignty?", True),
    ("Will Netanyahu remain leader of the opposition?", "Will Netanyahu leave as leader of the opposition?", True), ("Will Anthony Albanese remain Prime Minister?", "Will Anthony Albanese be Prime Minister?", False),
    ("Will Labor not win?", "Will Labor fail to win?", False), ("Will the United States not acquire any territory before Jan 1, 2028?", "Will the United States acquire any territory not under its sovereignty?", True),
    ("Will the United States fail to expand its territory?", "Will the United States acquire any territory not under its sovereignty?", True),
    ("Will Netanyahu retain the post of leader of the opposition?", "Will Netanyahu be out as leader of the opposition?", True), ("Will Netanyahu resign?", "Will Netanyahu leave office?", False),
    ("Will Labor lose?", "Will Labor not win?", False), ("Will any OPEC member other than the UAE leave OPEC?", "Will any OPEC member other than the UAE agree to or announce an OPEC exit?", True),
    ("Will Labor win?", "Will Labor win?", False), ("Will Labor win?", "Will Labor lose?", True)])
def test_a_price_is_shown_only_if_both_ask_in_the_same_direction(text, title, unclear):
    assert F.direction_unclear(text, {"market_title": title}) is unclear


ALB_Q = {"text": "Will Anthony Albanese be Prime Minister of Australia after the next election?", "resolution_criteria": ""}


@pytest.mark.parametrize("text", ["Albanese is paying for the 24/7 clinics.", "Albanese, paying tribute to the victims of 9/11, spoke in Canberra.", "Albanese named his favourite AC/DC album at a 10/1 gig.",
                                  "On 3/11 Albanese announced a ban on betting ads.", "Albanese bet on the Broncos, who won 3-2.", "Albanese's Rabbitohs won 3-2, despite long odds."])
def test_dates_scores_and_splits_are_no_odds(text):
    assert not O.odds_in(text, ALB_Q)[0]


@pytest.mark.parametrize("text", ["Albanese is at 2 to 1 to remain Prime Minister, bookmakers say.", "Bet365 has Albanese at 100/30.", "Sportsbet prices Albanese at -250 to remain PM.", "Paddy Power offers 4/7 on Albanese.",
                                  "Ladbrokes have Albanese to win 2/7.", "Albanese to win 1/3 with Sportsbet.", "Bookmakers have Albanese to win at 1/3.", "Ladbrokes have Albanese on 9/4.", "Albanese is the 4/9 favourite with Sportsbet.", "Punters can get Albanese, the 7-2 shot.", "William Hill make Albanese 9/4.", "Odds on Albanese are now evens."])
def test_more_ways_to_write_odds_are_seen(text):
    assert O.odds_in(text, ALB_Q)[0]


@pytest.mark.parametrize("text", ["Futures now price just 22% for a January cut by the Federal Reserve.", "Fed fund futures show a 22% probability of a January cut.", "CME data put the probability of a January Fed rate cut at 22%."])
def test_futures_in_other_words_are_seen(text):
    assert O.odds_in(text, {"text": "Will the Federal Reserve cut interest rates at its January 2027 meeting?", "resolution_criteria": ""})[0]
