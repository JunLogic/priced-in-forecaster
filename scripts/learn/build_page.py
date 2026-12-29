"""Step 4 of the "How a model learns" page: put the stored numbers, the weights, the text and the drawings into one file.

    python scripts/learn/build_page.py --out E:/priced-in-pc/DEMO/how_a_model_learns.html

No number of the text is typed by hand: `page/page.html` holds marks like {{n:main.weights|int}}, and this file fills them from
the stored results in model_data/learn/. An unknown mark, or a number that is missing, stops the build.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import random
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "page"
LEARN = Path("E:/priced-in-pc/model_data/learn")
LADDER = [0, 25, 50, 200, 400, 1100, 6000]  # the seven lines at the top: always the first title of that moment
AGES = [("start", "main", 0, "0"), ("s25", "main", 25, "25"), ("s100", "main", 100, "100"), ("s400", "main", 400, "400"),
        ("s1100", "main", 1100, "1,100"), ("final", "main", 6000, "6,000"), ("twin", "memorise", 6000, "the twin that learns by heart")]
LOOK_AT = 28  # the letter that is chosen first in the attention picture


# --- weights ------------------------------------------------------------------------------------------------------------

def round_row_by_row(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whole numbers from -127 to 127, and one scale per row that turns them back."""
    scale = np.maximum(np.abs(table).max(1), 1e-12) / 127
    return np.round(table / scale[:, None]).astype(np.int8), scale.astype(np.float32)


def pack(weights: dict) -> str:
    """All tables of one network in the order in which engine.js reads them (the order of the Python file)."""
    out = b""
    for value in weights.values():
        value = np.asarray(value, dtype=np.float32)
        if value.ndim == 2:
            whole, scale = round_row_by_row(value)
            out += scale.astype("<f4").tobytes() + whole.tobytes()
        else:
            out += value.astype("<f4").tobytes()
    return base64.b64encode(out).decode()


# --- mathematics (MathML, which browsers can typeset without any outside file) ------------------------------------------

def mi(s, cls=""):
    return f'<mi{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}>{s}</mi>'


def mn(s, cls=""):
    return f'<mn{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}>{s}</mn>'


def mo(s):
    return f'<mo stretchy="false">{s}</mo>' if s in "()" else f"<mo>{s}</mo>"


def frac(a, b):
    return f"<mfrac><mrow>{a}</mrow><mrow>{b}</mrow></mfrac>"


def sub(a, b):
    return f"<msub><mrow>{a}</mrow><mrow>{b}</mrow></msub>"


def sup(a, b):
    return f"<msup><mrow>{a}</mrow><mrow>{b}</mrow></msup>"


def block(*parts):
    """One formula. The word BREAK marks a place where it may go on in a new line on a narrow screen."""
    pieces = "".join(parts).split("BREAK")
    return '<div class="formula">' + "".join(f'<math display="block"><mrow>{p}</mrow></math>' for p in pieces) + "</div>"


def signed(v, n):
    return mn(f"{abs(v):.{n}f}") if v >= 0 else f"<mrow>{mo('−')}{mn(f'{abs(v):.{n}f}')}</mrow>"


def formulas(hand: dict) -> dict:
    one, ln, d = hand["one_lesson"], '<mspace width=".12em"/><mi>ln</mi><mspace width=".17em"/>', "∂"
    total = "<munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover>"
    return {
        "cost": block("<mtext>cost</mtext>", mo("="), mo("−"), ln, mi("p"), "BREAK<mtext>because&#8195;</mtext>", mo("−"), ln, mo("("), mi("p"), mi("q"), mo(")"),
                      mo("="), mo("−"), ln, mi("p"), mo("−"), ln, mi("q")),
        "loss": block(mi("L", "mr"), mo("="), mo("−"), frac(mn(1), mi("N")), total, ln, sub(mi("p"), "<mtext>true letter&#160;</mtext><mi>i</mi>")),
        "honest": block(frac(mi("d"), mi("d") + mi("p")), mo("("), mo("−"), mi("f"), ln, mi("p"), mo("−"), mo("("), mn(1), mo("−"), mi("f"), mo(")"), ln, mo("("), mn(1), mo("−"),
                        mi("p"), mo(")"), mo(")"), "BREAK", mo("="), mo("−"), frac(mi("f"), mi("p")), mo("+"), frac(mn(1) + mo("−") + mi("f"), mn(1) + mo("−") + mi("p")), mo("="), mn(0),
                        "<mtext>&#8195;when&#8195;</mtext>", mi("p"), mo("="), mi("f")),
        "softmax": block(sub(mi("p", "mb"), mi("j")), mo("="), frac(sup(mi("e"), sub(mi("s"), mi("j"))), "<munder><mo>∑</mo><mi>k</mi></munder>" + sup(mi("e"), sub(mi("s"), mi("k"))))),
        "step": block(sub(mi("w"), "<mtext>new</mtext>"), mo("="), mi("w"), mo("−"), mi("η"), frac(mi(d) + mi("L", "mr"), mi(d) + mi("w"))),
        "chain": block(frac(mi(d) + mi("L", "mr"), mi(d) + mi("w")), mo("="), frac(mi(d) + mi("L", "mr"), mi(d) + mi("s")), mo("·"), frac(mi(d) + mi("s"), mi(d) + mi("w")), mo("="),
                       mo("("), mi("p", "mb"), mo("−"), mn(1), mo(")"), mo("·"), mi("x")),
        "chainnumbers": block(mo("("), mn(f"{one['p']:.4f}", "mb"), mo("−"), mn(1), mo(")"), mo("·"), signed(one["input"], 3), mo("="), signed(one["slope"], 3)),
        "attention": block("<mtext>share of&#160;</mtext>", mi("j"), mo("="), frac(sup(mi("e"), mi("q") + mo("·") + sub(mi("k"), mi("j")) + mo("/") + "<msqrt><mi>d</mi></msqrt>"),
                           "<munder><mo>∑</mo><mi>i</mi></munder>" + sup(mi("e"), mi("q") + mo("·") + sub(mi("k"), mi("i")) + mo("/") + "<msqrt><mi>d</mi></msqrt>")),
                           "BREAK<mtext>result</mtext>", mo("="), "<munder><mo>∑</mo><mi>j</mi></munder>", mo("("), "<mtext>share of&#160;</mtext>", mi("j"), mo(")"), sub(mi("v"), mi("j"))),
    }


# --- numbers in the text ------------------------------------------------------------------------------------------------

def minus(s: str) -> str:
    return s.replace("-", "−")


FORMATS = {
    "int": lambda v: f"{round(v):,}", "1": lambda v: minus(f"{v:.1f}"), "2": lambda v: minus(f"{v:.2f}"), "3": lambda v: minus(f"{v:.3f}"), "4": lambda v: minus(f"{v:.4f}"),
    "8": lambda v: minus(f"{v:.8f}"), "signed2": lambda v: minus(f"{v:+.2f}"), "signed3": lambda v: minus(f"{v:+.3f}"), "signed4": lambda v: minus(f"{v:+.4f}"), "pct0": lambda v: f"{100 * v:.0f}%", "pct1": lambda v: f"{100 * v:.1f}%",
    "pct2": lambda v: f"{100 * v:.2f}%", "points": lambda v: f"{100 * v:.0f}", "points1": lambda v: f"{100 * v:.1f}", "billion": lambda v: f"{v / 1e9:.1f}", "million": lambda v: f"{v / 1e6:.0f}",
    "minutes": lambda v: f"{v / 60:.0f} minutes" if v > 90 else f"{v:.0f} seconds", "text": lambda v: html.escape(str(v)),
}


def look_up(facts: dict, path: str):
    v = facts
    for key in path.split("."):
        v = v[int(key)] if isinstance(v, list) else v[key]
    return v


def fill(template: str, facts: dict) -> str:
    return re.sub(r"\{\{n:([\w.]+)\|(\w+)\}\}", lambda m: FORMATS[m[2]](look_up(facts, m[1])), template)


# --- the page -----------------------------------------------------------------------------------------------------------

def read(name: str) -> dict:
    return json.loads((LEARN / name).read_text(encoding="utf-8"))


def moments(film: dict, full: bool) -> list[dict]:
    symbols, out = film["alphabet"], []
    for m in film["moments"]:
        row = {"step": m["step"], "l": round(m["loss_learned_titles"], 4), "h": round(m["loss_held_out"], 4), "copies": m["copies"], "written_count": m["written_count"],
               "written": m["written"][:4]}
        if full:
            row["real"] = round(m["real_words"] / max(1, m["words"]), 4)
            row["cost"] = [round(c, 3) for c in m["watched_cost"]]
            row["next"] = {b: [[symbols[i], round(p[i], 4)] for i in sorted(range(len(p)), key=lambda i: -p[i])[:6]] for b, p in m["next_letter"].items()
                           if b in ("", "W", "Will ", "Will the Fe", "Who will win the 2026 ", "Will the U")}
        out.append(row)
    return out


def quiz(measured: dict, titles: dict) -> list[dict]:
    """The first four written titles that are not copies, and four held-out titles drawn blindly from four topics, all of 28 to 70 letters."""
    near = measured["written"]["nearest"]
    made = [{"title": t, "real": False, "nearest": near[t][0]} for t in near if 28 <= len(t) <= 70][:4]
    dice = random.Random(4)
    real = [{"title": dice.choice([r["title"] for r in titles["held_out"] if r["category"] == topic and 28 <= len(r["title"]) <= 70]), "real": True, "nearest": ""}
            for topic in ("politics", "elections", "economics", "companies")]
    both = made + real
    dice.shuffle(both)
    return both


def final_test() -> dict:
    """The one look at the locked test (24 December 2026), as the scorer wrote it. Stops the build if the words of #final-test no longer fit."""
    r = json.loads((HERE.parents[2] / "docs" / "model" / "TEST_RESULT.json").read_text(encoding="utf-8"))
    p1, u3, y = r["P1 training helps"], r["candidate against (descriptive)"]["U3"], r["planned checks (descriptive)"]["yardstick"]
    s = {k: sum(x["brier"] for x in v) / len(v) for k, v in r["scores"].items()}
    if p1["holds"] or min(p1["seeds"]) <= 0 or not p1["lo"] < 0 < p1["hi"] or not u3["lo"] < 0 < u3["hi"] or not s["B2"] < s["constant"] < s["G2"] < s["B1"]:
        raise SystemExit("the words of the page no longer fit the result: read #final-test again")
    cut = lambda d: {k: d[k] for k in ("diff", "lo", "hi")}  # noqa: E731
    plan = (HERE.parents[2] / "docs" / "model" / "TRAINING_PLAN.md").read_text(encoding="utf-8")
    seen = float(re.search(r"can detect an improvement of \*\*(0\.\d+) for P1", plan)[1])  # amendment 3, written before the look
    return {"detectable": seen, "rows": r["rows"], "clusters": r["clusters"], "p1": cut(p1), "u3": cut(u3), "scores": s, "market": y["market"]["brier"], "market_rows": y["rows with a market price"],
            "candidate_there": y["candidate on the same rows"]}


def collect() -> tuple[dict, dict]:
    """The numbers for the text (`facts`) and the numbers for the drawings (`data`)."""
    film, twin, measured, qwen, titles = read("main/film.json"), read("memorise/film.json"), read("measured_tiny.json"), read("measured_qwen.json"), read("titles.json")
    now = read("measured_outcome.json")
    test = final_test()
    hand = measured["by_hand"]
    will_t = measured["after_will_t"]

    def ends(f: dict) -> dict:
        first, last = f["moments"][0], f["moments"][-1]
        best = min(f["moments"], key=lambda m: m["loss_held_out"])
        return {"first": {"h": first["loss_held_out"]}, "last": {"h": last["loss_held_out"], "l": last["loss_learned_titles"], "copies": last["copies"], "written_count": last["written_count"]},
                "best_step": best["step"], "moment_count": len(f["moments"])}
    keep = {k: film[k] for k in ("weights", "seconds", "steps", "titles_learned", "titles_held_out", "watched", "device")}
    part = qwen["c1_weights"]["by_part"]
    b, old = now["brier"], now["older"]
    if min(r["lo"] for r in old.values()) >= 0 or any(r["lo"] > 0 for r in old.values()) or not now["g2_vs_untrained"]["lo"] < 0 < now["g2_vs_untrained"]["hi"]:
        raise SystemExit("the words of the page no longer fit the results: read #outcome-runs and #unscored again")
    facts = {
        "final": test,
        "outcome": {**now, "how_many_seeds": {1: "one of its three planned runs", 2: "two of its three planned runs", 3: "all three of its runs"}[now["seeds"]],
                    "reward_first": now["curves"]["G2"][0][1], "reward_last": now["curves"]["G2"][-1][1], "best_reward": 1.5},
        "main": {**keep, "symbols": len(film["alphabet"]), "width": film["settings"]["width"], **ends(film)},
        "memorise": {**{k: twin[k] for k in ("titles_learned",)}, "device": "processor" if twin["device"] == "cpu" else twin["device"], **ends(twin)},
        "hand": hand,
        "measured": {
            "even": math.log(len(film["alphabet"])), "counts": measured["counts"], "honest": {"share": will_t["r"] / sum(will_t.values()), "of": sum(will_t.values())},
            "walk_points": len(hand["all"]["walk"]) - 1, "head_size": film["settings"]["width"] // film["settings"]["heads"], "looks": measured["looks"], "looks_titles": 300,
            "endings": list(measured["endings"].values()), "times_bigger": qwen["c1_weights"]["all_numbers"] / film["weights"], "will_the": measured["will_the"],
            "guesses_per_pass": measured["counts"]["train_characters"] + measured["counts"]["train"], "live_copies": len(AGES), "rounded_final": measured["rounded"]["main:6000"],
            "copy_example": measured["written"]["copy_example"]},
        "qwen": {**qwen, "imitation": {**qwen["imitation"], "first": qwen["imitation"]["loss"][0][1], "last": qwen["imitation"]["loss"][-1][1]},
                 "practice": {**qwen["practice"], "reward_first": qwen["practice"]["reward"][0][1], "reward_last": qwen["practice"]["reward"][-1][1]},
                 "c1_weights": {**qwen["c1_weights"], "smallest": min(v for p in part.values() for v in p), "largest": max(v for p in part.values() for v in p)}},
    }

    def result(name: str, r: dict) -> dict:
        return {"name": name, "mean": round(r["mean"], 5), "lo": round(r["lo"], 5), "hi": round(r["hi"], 5)}
    names = {"C2": ("C2", "answers in text", "the same questions, answer written as a number"), "C3": ("C3", "more questions", "534 more, from a second market"),
             "C4": ("C4", "bigger model", "Qwen with 4 billion weights"), "C5": ("C5", "bigger, and more", "both changes together")}
    assert qwen["not_scored"]["C3"]["rows"] - qwen["not_scored"]["C2"]["rows"] == 534 and qwen["not_scored"]["C4"]["model"] == "4B"
    data = {
        "alphabet": film["alphabet"], "shape": {k: film["settings"][k] for k in ("symbols", "width", "heads", "layers", "longest")}, "watched": film["watched"], "look_at": LOOK_AT,
        "film": [{**m, "near": n} for m, n in zip(moments(film, True), measured["neighbours"]["closest"])], "twin": moments(twin, False),
        "learned": {"main": film["titles_learned"], "memorise": twin["titles_learned"]}, "neighbours": {"own_other_case": measured["neighbours"]["own_other_case"]},
        "tables": {k: round(v, 4) for k, v in measured["tables"].items()}, "honest": facts["measured"]["honest"],
        "game": [{**{k: g[k] for k in ("beginning", "answer", "options", "whole", "favourite")}, "p": {"start": g["p"]["0"], "final": g["p"]["6000"]}} for g in measured["game"]],
        "hand": {"weight": hand["weight"], "loss": hand["loss"], "curve": [round(v, 7) for _, v in hand["curve"]], "best": hand["best"], "walk": [[e, round(v, 5)] for e, v in hand["all"]["walk"][1:]]},
        "ages": [{"id": i, "label": label} for i, _, _, label in AGES], "quiz": quiz(measured, titles),
        "qwen": {"imitation": [[s, round(v, 4)] for s, v in qwen["imitation"]["loss"]], "practice": [[s, round(v, 4)] for s, v in qwen["practice"]["reward"]], "questions": qwen["three_questions"],
                 "c1": {"steps": qwen["c1"]["steps"], "each_step": qwen["c1"]["each_step"], "extra": [[s, round(v, 4)] for s, v in qwen["c1"]["extra_loss"]]},
                 "moves": {"points": qwen["c1_moves"]["points"]}, "weights": {k: [round(v, 5) for v in p] for k, p in part.items()},
                 "results": [result("1. Copy a formula", qwen["imitation"]["vs_formula"]), result("2. Practise for a reward", qwen["practice"]["vs_formula"]),
                             result("3. Learn from prices", qwen["c1_result"]["vs_reference"])],
                 "unscored": [{"id": names[c][0], "name": names[c][1], "what": names[c][2], "steps": r["steps"], "loss": [[s, round(v, 4)] for s, v in r["loss"]],
                               "gain": [round(old[c][k], 4) for k in ("mean", "lo", "hi")]} for c, r in qwen["not_scored"].items()]},
        "outcome": {"rewards": {c: [[s, round(v, 4)] for s, v in now["curves"][c]] for c in ("G1", "G2")},
                    "bars": [["The counting rule, no AI", round(b["B1"], 3), "ref"], ["Small model, untrained", round(b["U7"], 3), "before"], ["Small model, after practice", round(b["G1"], 3), "after"],
                             ["Bigger model, untrained", round(b["U3"], 3), "before"], ["Bigger model, after practice", round(now["g2_mean"], 3), "after"]]},
        "final": [["Small formula, no AI", round(test["scores"]["B2"], 3), "ref"], ["Always saying 28%", round(test["scores"]["constant"], 3), "ref"], ["Untrained, corrected", round(test["scores"]["C3"], 3), "before"],
                  ["Our model, after practice", round(test["scores"]["G2"], 3), "after"], ["Untrained", round(test["scores"]["U3"], 3), "before"], ["The counting rule, no AI", round(test["scores"]["B1"], 3), "ref"]],
    }
    facts["ladder"] = [[m["step"], m["written"][0]] for m in film["moments"] if m["step"] in LADDER]
    facts["sentences"] = measured["sentences"]
    return facts, data


def build() -> str:
    import torch
    facts, data = collect()
    page = (HERE / "page.html").read_text(encoding="utf-8")
    ladder = "\n".join(f'<div class="rung"><span class="s">{"before training" if s == 0 else f"after {s:,} steps"}</span><span class="t">{html.escape(t[:56])}{"…" if len(t) > 56 else ""}</span></div>'
                       for s, t in facts["ladder"])
    sentences = "".join(f'<tr><td class="mono">{html.escape(t)}</td><td>{c:.1f}</td></tr>' for t, c in facts["sentences"].items())
    weights = "\n".join(f'<script type="text/plain" id="w-{i}">{pack({k: v.numpy() for k, v in torch.load(LEARN / run / "weights" / f"step{step:05d}.pt", weights_only=True).items()})}</script>'
                        for i, run, step, _ in AGES)
    page = fill(page, facts)
    for name, text in formulas(facts["hand"]).items():
        page = page.replace("{{m:" + name + "}}", text)
    parts = {"css": (HERE / "page.css").read_text(encoding="utf-8"), "engine": (HERE / "engine.js").read_text(encoding="utf-8"), "js": (HERE / "page.js").read_text(encoding="utf-8"),
             "data": json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"), "weights": weights, "ladder": ladder, "sentences": sentences}
    left = set(re.findall(r"\{\{[^}]*\}\}", page)) - {"{{" + k + "}}" for k in parts}
    if left:
        raise SystemExit(f"marks that nothing fills: {left}")
    for name, text in parts.items():
        page = page.replace("{{" + name + "}}", text)
    return page


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    page = build()
    Path(a.out).write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {a.out}, {len(page.encode()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
