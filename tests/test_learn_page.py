"""The "How a model learns" page: it loads nothing from outside, its numbers are the stored ones, and the network that runs in
the page calculates the same as the Python one.

The first tests need only the repository. The others compare the finished page with the stored runs, and are skipped where those
files are missing (they live in E:/priced-in-pc, outside the repository). Other places: LEARN_PAGE and LEARN_DATA.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "learn"
sys.path.insert(0, str(SCRIPTS))
import build_page as B  # noqa: E402
import tiny_transformer as T  # noqa: E402

PAGE = Path(os.environ.get("LEARN_PAGE", "E:/priced-in-pc/DEMO/how_a_model_learns.html"))
B.LEARN = Path(os.environ.get("LEARN_DATA", B.LEARN))
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")
needs_page = pytest.mark.skipif(not (PAGE.exists() and (B.LEARN / "measured_tiny.json").exists()), reason="the page or its stored runs are not on this computer")

LOADS = {
    "an address": r"(?:https?:)?//(?:[a-z0-9-]+\.)+[a-z]{2,}", "a src": r"<[^>]*\ssrc\s*=", "a link element": r"<link\b", "a frame": r"<(?:iframe|object|embed|base)\b", "a css import": r"@import",
    "a css url": r"\burl\(", "a request": r"\b(?:fetch|importScripts|import)\s*\(|XMLHttpRequest|WebSocket|EventSource|sendBeacon|new (?:Worker|Image)\b", "a refresh": r"http-equiv",
}


HARMLESS = ('<link rel="icon" href="data:,">',  # an empty icon, so that the browser asks nobody for one
            "http://www.w3.org/2000/svg")  # the name of the drawing language; nothing is fetched from it


def outside_loads(text: str) -> list[str]:
    for h in HARMLESS:
        text = text.replace(h, "")
    found = [name for name, pattern in LOADS.items() if re.search(pattern, text, re.I)]
    return found + [h for h in re.findall(r'href="([^"]*)"', text) if not h.startswith("#")]


def split_page(text: str) -> tuple[dict, dict, str]:
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)[1])
    weights = dict(re.findall(r'<script type="text/plain" id="w-(\w+)">(.*?)</script>', text, re.S))
    return data, weights, re.search(r"<script>\s*(/\* The tiny network.*?)</script>", text, re.S)[1]


def in_node(tmp_path: Path, engine: str, shape: dict, packed: str, numbers: list[int]) -> tuple:
    """Scores after every symbol, and all attention shares, calculated by the code of the page."""
    (tmp_path / "engine.js").write_text(engine, encoding="utf-8")
    (tmp_path / "in.json").write_text(json.dumps({"shape": shape, "packed": packed, "numbers": numbers}), encoding="utf-8")
    (tmp_path / "run.js").write_text(
        'const T=require("./engine.js"),q=JSON.parse(require("fs").readFileSync(__dirname+"/in.json"));const n=new T(q.shape,q.packed),s=n.start();'
        "const scores=q.numbers.map(i=>Array.from(n.read(s,i)));console.log(JSON.stringify({scores,share:s.share}))", encoding="utf-8")
    out = json.loads(subprocess.run([NODE, str(tmp_path / "run.js")], capture_output=True, text=True, check=True, timeout=60).stdout)
    return np.array(out["scores"]), out["share"]


def rounded(weights: dict) -> dict:
    """The same rounding as in the page, for the Python network."""
    def one(v):
        if v.dim() != 2:
            return v
        whole, scale = B.round_row_by_row(v.numpy())
        return torch.tensor(whole * scale[:, None], dtype=torch.float32)
    return {k: one(v) for k, v in weights.items()}


def assert_same_network(tmp_path, engine, shape, packed, weights, numbers):
    net = T.TinyTransformer(**shape, drop=0.0).eval()
    net.load_state_dict(rounded(weights))
    with torch.no_grad():
        inner, shares = net.look(torch.tensor([numbers]))
        scores = net.output(inner)[0].numpy()
    got, share = in_node(tmp_path, engine, shape, packed, numbers)
    np.testing.assert_allclose(got, scores, atol=2e-3)
    for t in range(len(numbers)):
        for layer, s in enumerate(shares):
            np.testing.assert_allclose(share[t][layer], s[0, :, t, : t + 1].numpy(), atol=1e-4)


# --- with the repository alone -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ['<img src="a.png">', '<link rel="stylesheet" href="x.css">', "@import 'a'", "a{background:url(x)}", 'fetch("a")', '<a href="https://example.com">x</a>'])
def test_the_check_for_loads_can_fail(bad):
    assert outside_loads(bad)


def test_the_sources_load_nothing():
    for f in sorted((SCRIPTS / "page").iterdir()):
        assert outside_loads(f.read_text(encoding="utf-8")) == [], f.name


def test_no_measured_number_is_typed_by_hand():
    """In the text, a number with a decimal point must come from a mark. Allowed: the size of our small push, model names, the coin,
    and the worked example of a squared miss (0.3 x 0.3 = 0.09; always 50% costs 0.25), which is arithmetic and not a result."""
    text = re.sub(r"\{\{.*?\}\}", "", (SCRIPTS / "page" / "page.html").read_text(encoding="utf-8").split("<main", 1)[1].split("</main>", 1)[0])
    text = re.sub(r"<[^>]*>", " ", text)
    assert set(re.findall(r"\d+\.\d+", text)) <= {"0.01", "1.7", "0.50", "0.8", "0.3", "0.09", "0.25"}


@needs_node
def test_the_network_in_the_page_calculates_like_the_python_one(tmp_path):
    torch.manual_seed(1)
    shape = dict(symbols=11, width=16, heads=4, layers=2, longest=20)
    net = T.TinyTransformer(**shape)
    with torch.no_grad():
        for p in net.parameters():
            p.mul_(8).add_(torch.randn_like(p) * 0.05)  # far from the quiet start, so that every part matters
    weights = {k: v.clone() for k, v in net.state_dict().items()}
    assert_same_network(tmp_path, (SCRIPTS / "page" / "engine.js").read_text(encoding="utf-8"), shape, B.pack({k: v.numpy() for k, v in weights.items()}), weights, [0, 3, 7, 7, 1, 10, 2, 5, 9])


def test_a_letter_never_sees_what_comes_after_it():
    torch.manual_seed(0)
    net = T.TinyTransformer(symbols=9, width=16, heads=2, layers=2, longest=12).eval()
    a, b = torch.tensor([[0, 1, 2, 3, 4]]), torch.tensor([[0, 1, 2, 8, 7]])
    assert torch.equal(net(a)[0, :3], net(b)[0, :3]) and not torch.equal(net(a)[0, 3], net(b)[0, 3])


# --- the finished page against the stored runs -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def page():
    return PAGE.read_text(encoding="utf-8")


def stored(name: str) -> dict:
    return json.loads((B.LEARN / name).read_text(encoding="utf-8"))


@needs_page
def test_the_page_loads_nothing(page):
    code = re.sub(r'<script type="text/plain".*?</script>', "", page, flags=re.S)  # the weights are letters by chance
    assert outside_loads(code) == []


@needs_page
def test_the_page_is_what_the_stored_runs_give(page):
    assert B.build() == page, "the page is older than its sources or its data: build it again"


@needs_page
def test_curves_and_samples_are_those_of_the_runs(page):
    data, _, _ = split_page(page)
    for run, key in (("main", "film"), ("memorise", "twin")):
        moments = stored(f"{run}/film.json")["moments"]
        assert [m["step"] for m in data[key]] == [m["step"] for m in moments] and moments[0]["step"] == 0 and moments[-1]["step"] == 6000
        for shown, m in zip(data[key], moments):
            assert shown["l"] == pytest.approx(m["loss_learned_titles"], abs=6e-5) and shown["h"] == pytest.approx(m["loss_held_out"], abs=6e-5)
            assert shown["written"] == m["written"][:4] and shown["copies"] == m["copies"]
    hand = stored("measured_tiny.json")["by_hand"]
    assert data["hand"]["curve"] == [pytest.approx(v, abs=1e-6) for _, v in hand["curve"]]


@needs_page
def test_the_results_of_the_big_model_are_the_stored_ones(page):
    q = stored("measured_qwen.json")
    data, _, _ = split_page(page)
    for shown, r in zip(data["qwen"]["results"], (q["imitation"]["vs_formula"], q["practice"]["vs_formula"], q["c1_result"]["vs_reference"])):
        assert [shown[k] for k in ("mean", "lo", "hi")] == [pytest.approx(r[k], abs=1e-5) for k in ("mean", "lo", "hi")]
    text = page.split("<main", 1)[1].split("</main>", 1)[0]
    assert "+0.0080" in text and "−0.0025" in text and "+0.0182" in text  # the interval of STATUS.md, with zero inside
    assert set(q["not_scored"]) == {"C2", "C3", "C4", "C5"}
    assert all(set(r) <= {"steps", "rows", "model", "loss", "seconds", "target"} for r in q["not_scored"].values()), "C2 to C5: training logs only"
    assert "not run yet" not in text and "nobody has looked" not in text


@needs_page
def test_attempt_4_shows_the_stored_results_and_says_that_it_is_not_the_final_test(page):
    o = stored("measured_outcome.json")
    data, _, _ = split_page(page)
    box = page.split('id="outcome-runs"', 1)[1].split("</dl>", 1)[0]
    b = o["brier"]
    assert [x[1] for x in data["outcome"]["bars"]] == [pytest.approx(v, abs=6e-4) for v in (b["B1"], b["U7"], b["G1"], b["U3"], o["g2_mean"])]
    assert "not the final test" in box and "No. None of the models we trained was." in box
    assert o["best_trained"] > b["B1"] and b["G1"] < b["U7"]  # what the words say
    assert set(o) & {"test", "locked"} == set()


@needs_page
def test_the_final_test_is_the_result_of_the_one_look(page):
    r = json.loads((Path(__file__).resolve().parents[1] / "docs/model/TEST_RESULT.json").read_text(encoding="utf-8"))
    data, _, _ = split_page(page)
    mean = lambda k: sum(x["brier"] for x in r["scores"][k]) / len(r["scores"][k])
    assert [x[1] for x in data["final"]] == [pytest.approx(mean(k), abs=6e-4) for k in ("B2", "constant", "C3", "G2", "U3", "B1")]
    box = page.split('id="final-test"', 1)[1].split("</section>", 1)[0]
    assert r["P1 training helps"]["holds"] is False and "Did training help? We could not show it." in box and "about 0.017 or more" in box and "+0.010" in box and "−0.002" in box and "+0.023" in box
    assert "still locked" not in page


@needs_page
def test_the_weights_in_the_page_are_the_weights_of_the_run(page):
    _, weights, _ = split_page(page)
    assert list(weights) == [i for i, *_ in B.AGES]
    for i, run, step, _ in B.AGES:
        real = torch.load(B.LEARN / run / "weights" / f"step{step:05d}.pt", weights_only=True)
        assert weights[i] == B.pack({k: v.numpy() for k, v in real.items()})


@needs_page
@needs_node
@pytest.mark.parametrize("age", ["start", "final", "twin"])
def test_the_live_network_gives_the_scores_of_the_real_one(page, age, tmp_path):
    data, weights, engine = split_page(page)
    run, step = next((r, s) for i, r, s, _ in B.AGES if i == age)
    real = torch.load(B.LEARN / run / "weights" / f"step{step:05d}.pt", weights_only=True)
    numbers = [0] + [data["alphabet"].index(c) for c in data["watched"]]
    assert_same_network(tmp_path, engine, data["shape"], weights[age], real, numbers)


@needs_page
def test_held_out_titles_were_never_learned():
    titles = stored("titles.json")
    learned, held = titles["train"], titles["held_out"]
    assert not {r["title"] for r in learned} & {r["title"] for r in held}
    assert not {r["series"] for r in learned} & {r["series"] for r in held}
