"""One page for Arjun: how the model did its work, the decision once it is known, and every question with its evidence. All text is escaped."""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

from . import score as S, step as X

CSS = """:root{color-scheme:light dark;--b:#fbfaf7;--t:#1d1c1a;--m:#6b6862;--l:#dcd8cf;--a:#23607a}
@media(prefers-color-scheme:dark){:root{--b:#161614;--t:#ecebe6;--m:#a3a099;--l:#37352f;--a:#8cc3da}}
body{background:var(--b);color:var(--t);font:17px/1.55 Georgia,serif;max-width:46rem;margin:0 auto;padding:2rem 1rem}h1{font-size:1.9rem;line-height:1.2}h2{margin-top:2.4rem;font-size:1.25rem}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.4rem .6rem .4rem 0;border-bottom:1px solid var(--l);vertical-align:top}td.n,th.n{text-align:right;white-space:nowrap}
details{border-bottom:1px solid var(--l);padding:.7rem 0}summary{cursor:pointer}small,.m{color:var(--m)}.told{border-left:3px solid var(--a);padding-left:.8rem}"""
ROWS = ("questions asked", "forecasts produced", "passed all checks", "of these by the model", "of these with an empty packet", "second tries", "fallbacks", "median minutes",
        "forecasts the model moved")
e = lambda x: html.escape(str(x), quote=True)


def page(folder: Path) -> str:
    folder = Path(folder)
    _, qs, packets, got = S.load(folder)
    n = S.counts(folder)
    early = json.loads((folder / "EARLY.json").read_text(encoding="utf-8")) if (folder / "EARLY.json").exists() else None
    model = json.loads((folder / "answers" / "model.json").read_text(encoding="utf-8"))
    out = ["<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>The January 30B test</title>", f"<style>{CSS}</style>",
           "<h1>Does the local model make a simple formula better by reading evidence?</h1>"]
    if model["model"] == "STAND-IN":
        out.append("<p class=told><b>Rehearsal.</b> The answers below were invented by a small program. No model was asked, and nothing here is a result.</p>")
    if early:
        c, d = early["B minus A, KL"], early["decision"]
        out.append(f"<p><b>{e(d['says'])}</b> {e(d.get('and', ''))}</p><p>Distance to the hidden market price, formula with model minus formula alone: {c['diff']:+.3f}, 95% interval "
                   f"{c['lo']:+.3f} to {c['hi']:+.3f}, {c['rows']} questions in {c['clusters']} separate groups. Below zero is closer. The bar was {-S.CLOSER:+.2f} with the whole interval below zero. "
                   "This is agreement with a price. It does not say who is right.</p>")
        split = "; ".join(f"{k}: {v['diff']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}, {v['rows']} questions)" for k, v in early["B minus A, KL, by evidence (description only)"].items() if v)
        out.append(f"<p>{e(S.BESIDE)}</p><p class=m>The same difference by evidence, as a description only: {e(split)}.</p>")
    else:
        out.append("<p>The hidden market prices are still closed. This page only says how the model did its work.</p>")
    topics = Counter(q["topic"] for q in qs)
    out.append(f"<p>{len(qs)} questions: " + ", ".join(f"{e(k)} {v} ({v / len(qs):.0%})" for k, v in topics.most_common()) + ".</p>")
    out.append("<h2>How the model did its work</h2><table><tr><th></th><th class=n>Own evidence</th><th class=n>Another question's evidence</th></tr>")
    out += [f"<tr><td>{e(k[0].upper() + k[1:])}</td><td class=n>{e(n['B'][k])}</td><td class=n>{e(n['C'][k])}</td></tr>" for k in ROWS]
    out.append("</table>")
    for arm, name in (("B", "own evidence"), ("C", "another question's evidence")):
        if n[arm]["why"]:
            out.append(f"<p>Why it fell back, {name}: " + "; ".join(f"{e(k)} ({v})" for k, v in n[arm]["why"].items()) + ".</p>")
    out.append("<p class=m>An empty packet is not a failure: no evidence was found, so the formula's number stands. The second column is a check of whether the model reads what it is given. It decides nothing.</p>"
               "<h2>Every question</h2>")
    for q in qs:
        r, p = got["B"][q["ticker"]], packets["B", q["ticker"]]
        out.append(f"<details><summary>{e(q['question'])}<br><small>{r['p']:.0%}; the formula alone says {q['formula']:.0%}</small></summary>")
        if r["told"]:
            out.append(f"<p class=told>{e(r['told'])}" + (f" <span class=m>({e(r['why'][0])})</span>" if r["why"] else "") + "</p>")
        says = {x["id"]: x for x in r["items"] or []} if r["status"] == "passed" else {}
        if p["items"]:
            out.append("<table>")
            for x in p["items"]:
                j = says.get(x["id"])
                what = f"{x['price']:.0%}: {x['text']}" if x["kind"] == "market price" else x["text"]
                j_ = "" if not j else "no effect" if j["direction"] == "no effect" else f"{j['strength']}, towards {j['direction']}"
                out.append(f"<tr><td>{e(what)}<br><small>{e(x['source'])}, {e(x['date'])}</small>" + (f"<br>{e(j['why'])}" if j else "") + f"</td><td class=n>{e(j_)}</td></tr>")
            out.append("</table>")
        out.append("</details>")
    out.append(f"<p class=m>Model: {e(model['model'])}, {e(str(model['digest'])[:12])}. Each item moves the formula by {X.PUSH['slight']}, {X.PUSH['some']} or {X.PUSH['strong']} in log-odds; "
               f"together at most {X.LIMIT}. Code does the sums.</p></html>")
    return "\n".join(out)
