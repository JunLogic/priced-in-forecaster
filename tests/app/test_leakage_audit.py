from types import SimpleNamespace

import pytest

from implied.app import api, pipeline, planner
from implied.app.cli import open_data
from implied.app.config import load_config
from implied.app.data import AppView, LeakError, MarketData
from implied.app.evaluate import build_tasks, near_duplicates, run_eval
from implied.app.llm import FakeLLM
from implied.app.retrieve import EmbeddingCache, retrieve
from implied.data.models import Market, PricePoint, to_ts

from .helpers import DAY, make_store

T = to_ts("2026-10-01")


def market(mid, title, event="", **kwargs):
    dates = {"open_time": T - DAY, "close_time": T + 300 * DAY}
    return Market(mid, "polymarket", title, series=event, **(dates | kwargs))


@pytest.mark.parametrize("path", ["unlisted_member", "one_rung"])
def test_hidden_target_and_duplicates_stop_before_retrieval_prompts_and_execution(tmp_path, monkeypatch, path):
    if path == "unlisted_member":
        title = "Will Alice Wu win the North District election?"
        visible = [
            market(name, f"Will {name} win the North District election?", "event", raw={"negRisk": True})
            for name in ("Ben Green", "Carol Jones")
        ]
    else:
        title = "Will the North District treaty pass by November 15, 2026?"
        visible = [market("rung", title.replace("November 15", "December 31"), "event")]
    markets = visible + [
        market("target", title, "event"),
        market("same-event-copy", title.removesuffix("?"), "event"),
        market("other-event-copy", title, "other", raw={"event_title": "PRIVATE DUPLICATE SENTINEL"}),
    ]
    pts = [PricePoint(m.id, T, p) for m, p in zip(visible, [0.40, 0.24])]
    pts += [PricePoint(mid, T, p) for mid, p in [("target", .91), ("same-event-copy", .93), ("other-event-copy", .96)]]
    data = MarketData(make_store(tmp_path / "pm.db", markets, pts))
    hidden = frozenset({"target"} | near_duplicates(data.view(T), "target"))
    assert hidden == {"target", "same-event-copy", "other-event-copy"}
    allowed = {m.id for m in visible}
    trace = set()

    def observed_retrieve(*args, **kwargs):
        hits = retrieve(*args, **kwargs)
        assert {h.market_id for h in hits} == allowed
        trace.add("retrieval")
        return hits

    def observed_plan(q, view, labels, prices):
        assert {label.market_id for label in labels} == allowed
        assert set(prices) == allowed
        trace.add("planner")
        return planner.plan(q, view, labels, prices)

    execute = planner.evaluate

    def observed_execute(candidate, prices, *args, **kwargs):
        assert set(prices) == allowed
        assert set(candidate.spec["inputs"]) == allowed
        trace.add("executor")
        return execute(candidate, prices, *args, **kwargs)

    monkeypatch.setattr(pipeline, "retrieve", observed_retrieve)
    monkeypatch.setattr(pipeline, "make_plan", observed_plan)
    monkeypatch.setattr(planner, "evaluate", observed_execute)
    monkeypatch.setattr(pipeline, "evaluate", observed_execute)
    llm = FakeLLM()
    answer = pipeline.Pipeline(data, llm).ask(title, T, hidden=hidden)
    assert {call[0] for call in llm.calls} == {"parse", "label"}
    for _, system, user in llm.calls:
        for token in (*hidden, "PRIVATE DUPLICATE SENTINEL", "[0.91]", "[0.93]", "[0.96]"):
            assert token not in system + user
    label_prompt = next(user for task, _, user in llm.calls if task == "label")
    assert all(m.title in label_prompt for m in visible)
    assert trace == {"retrieval", "planner", "executor"}
    assert answer.selected == path
    assert {r.market_id for r in answer.inputs if r.role == "used"} == allowed


def test_as_of_retrieval_and_heuristic_ignore_later_listed_markets(tmp_path):
    title = "Will the North District treaty pass?"
    visible = market("visible", title, "group")
    late = market("late", title, "group", raw={"listed_at": T + DAY})
    target = market("target", title, "another")
    prices = [PricePoint("visible", T, .31), PricePoint("late", T, .89), PricePoint("late", T + DAY, .90),
              PricePoint("target", T, .42)]
    data = MarketData(make_store(tmp_path / "pm.db", [visible, late, target], prices))
    assert "late" in {h.market_id for h in retrieve(data.view(T + DAY), title)}
    view = data.view(T, hidden={"target"})
    expected = retrieve(view, title)
    assert [h.market_id for h in expected] == ["visible"]
    only_visible = MarketData(make_store(tmp_path / "visible.db", [visible], prices[:1]))
    assert expected == retrieve(only_visible.view(T), title)
    with pytest.raises(ValueError, match="unavailable"):
        retrieve(view, title, force_ids=("late",))
    tasks = build_tasks(data, "dev", 8, window=("2026-10-01", "2026-10-01"), hide_event_frac=0)
    task = next(t for t in tasks if t.market_id == "target")
    assert task.hidden == ["target", "visible"]
    row = run_eval(data, [task], pipeline.Pipeline(data))[0]
    assert row["systems"]["nearest"]["nearest_id"] is None
    assert row["systems"]["heuristic"]["family"] == "prior"
    assert row["systems"]["app"]["used"] == []


def test_market_metadata_and_listing_reads_are_guarded(tmp_path, monkeypatch):
    markets = [market("visible", "Will the treaty pass?", "event"),
               market("hidden", "Will the treaty pass later?", "event"),
               market("future", "Will the treaty pass soon?", "event", raw={"listed_at": T + DAY})]
    data = MarketData(make_store(tmp_path / "pm.db", markets, [PricePoint(m.id, T, .41) for m in markets]))
    view = data.view(T, hidden={"hidden"})
    reads = []
    guarded_market = AppView.market

    def observed_market(self, mid):
        reads.append(mid)
        return guarded_market(self, mid)

    monkeypatch.setattr(AppView, "market", observed_market)
    assert [h.market_id for h in retrieve(view, "Will the treaty pass?", venues=["polymarket"])] == ["visible"]
    assert reads == ["visible", "visible", "visible", "visible"]  # venue, BM25 document, event, siblings
    assert view.event_first_listing("visible") == T
    for mid in ("hidden", "future"):
        for read in (view.market, view.key, view.event_first_listing, view.first_price_at, view.siblings):
            with pytest.raises(LeakError):
                read(mid)


def test_live_store_and_caches_do_not_feed_as_of_questions(tmp_path, monkeypatch):
    title = "Will the North District treaty pass?"
    m = market("shared-id", title)
    cfg = load_config()
    cfg.pm_db = make_store(tmp_path / "pm.db", [m], [PricePoint(m.id, T, .31)])
    cfg.live_db = make_store(tmp_path / "live.db", [m], [PricePoint(m.id, T, .89)])

    class LocalModel(FakeLLM):
        def embed(self, texts):
            embedded.extend(texts)
            return [[1., 0.] for _ in texts]

    embedded = []
    llm = LocalModel({"parse": {"kind": "exact", "event_text": title}, "label": {"matches": []}})
    monkeypatch.setattr(api, "OllamaLLM", lambda *args, **kwargs: llm)
    card_provenance = SimpleNamespace(store_hash="fixture")
    answer = SimpleNamespace(provenance=card_provenance)
    bundle = SimpleNamespace(llm_cache=tmp_path / "bundle-cache", questions=[
        SimpleNamespace(mode=mode, answer=answer) for mode in ("as_of", "live")
    ])
    state = api.AppState(cfg, bundle)
    live = state.pipeline("live")
    assert live.ask(title, T).p == pytest.approx(.89)
    assert llm.calls and live.llm.misses > 0
    embed_cache = EmbeddingCache(tmp_path / "embeddings.jsonl", llm)
    retrieve(live.data.view(T), title, embedder=embed_cache)
    assert embedded.count(title) == 1
    monkeypatch.setattr(llm, "available", lambda: False)

    history = state.pipeline("as_of")
    result = history.ask(title, T)
    assert result.p == pytest.approx(.31)
    assert result.provenance.mode == "as_of"
    assert result.question.parser == "rules"
    assert history.llm.hits == 0 and history.llm.misses > 0
    retrieve(history.data.view(T), title, embedder=EmbeddingCache(embed_cache.path, llm))
    assert embedded.count(title) == 2
    assert open_data(cfg, as_of_given=True)[0].path == cfg.pm_db
    with pytest.raises(SystemExit, match="historical store"):
        open_data(cfg, as_of_given=True, db=cfg.live_db, live=True)


def test_eval_titles_exclude_quote_annotations_and_keep_event_thresholds(tmp_path):
    titles = {
        "leak-quote": "Will the North District treaty pass? (42%)",
        "leak-odds": "Will the North District treaty pass (current odds: 42%)?",
        "leak-status": "Will the North District treaty pass (resolved: yes)?",
        "leak-self": "Will this market trade at 42 cents tomorrow?",
        "threshold": "Will Bitcoin hit $42,000 by December 31, 2026?",
        "percentage": "Will the party win more than 42% of the vote?",
    }
    data = MarketData(make_store(tmp_path / "pm.db", [market(mid, title) for mid, title in titles.items()],
                                 [PricePoint(mid, T, .42) for mid in titles]))
    tasks = build_tasks(data, "dev", 16, window=("2026-10-01", "2026-10-01"))
    assert {t.title for t in tasks} == {titles["threshold"], titles["percentage"]}


def test_pm_snapshot_book_and_volume_never_surface_as_of(tmp_path):
    m = market("treaty", "Will the North District treaty pass?", bid=.87, ask=.93, volume=123456,
               last_price=.90, resolve_time=T + DAY,
               raw={"bestBid": .87, "bestAsk": .93, "volumeNum": 123456, "outcomePrices": "[.90,.10]",
                    "event_title": "North District treaty"})
    data = MarketData(make_store(tmp_path / "pm.db", [m], [PricePoint(m.id, T, .40), PricePoint(m.id, T + DAY, .90)]))
    metadata = data.view(T).market(m.id)
    assert (metadata.bid, metadata.ask, metadata.volume, metadata.last_price, metadata.resolve_time) == (None,) * 5
    assert metadata.raw == {"event_title": "North District treaty"}
    answer = pipeline.Pipeline(data, reconstruction_padding=0).ask(m.title, T)
    assert answer.p == pytest.approx(.40)
    assert answer.range == pytest.approx((.38, .42))
    calibrated = pipeline.Pipeline(data).ask(m.title, T)
    assert calibrated.p == answer.p
    assert calibrated.range == pytest.approx((.38 - calibrated.reconstruction_padding,
                                               .42 + calibrated.reconstruction_padding))
    assert answer.inputs[0].bid is answer.inputs[0].ask is answer.inputs[0].volume is None
