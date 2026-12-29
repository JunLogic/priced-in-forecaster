"""Builds the web page from ``eval/time_machine/results.json``. Every number on the page comes from that file or from ``selection.json``.

    python -m implied.method.replay.page --out E:/priced-in-pc/DEMO/time_machine.html
"""

from __future__ import annotations

import argparse
import html
import json
import re
from datetime import date
from pathlib import Path
from statistics import mean

from ...outcomes import rules as R
from .inputs import OUT

FILES = Path(__file__).with_name("page_files")
MONTHS = "January February March April May June July August September October November December".split()
START_WEEK = 5
NUMBERS = "no one two three four five six seven eight nine ten eleven twelve".split()


def day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {MONTHS[d.month - 1]}"


def pct(p: float) -> str:
    return "under 1%" if p < 0.01 else "over 99%" if p > 0.99 else f"{int(p * 100 + 0.5)}%"


def points(x: float) -> str:
    n = int(abs(x) * 100 + 0.5)
    return f"{n} point{'' if n == 1 else 's'}"


def word(n: int) -> str:
    return NUMBERS[n] if n < len(NUMBERS) else str(n)


def cases(n: int) -> str:
    return f"{word(n)} case{'' if n == 1 else 's'}"


def share(x: float) -> str:
    return f"{int(x * 100 + (0.5 if x >= 0 else -0.5))}%"


def plain(text: str) -> str:
    """Takes the database codes of the US statistics series out of a question, for the reader only (the prompts keep them)."""
    return re.sub(r"\s*\([^()]*\b(?=[A-Z0-9]*\d)[A-Z][A-Z0-9]{9,}[^()]*\)", "", text)


def kind_of(j: dict) -> str:
    """What the test of one jump says: "did it", "part", "not", or "unclear" if the control changed at least as much."""
    a, c = j.get("without_named_share_gone"), j.get("without_control_share_gone")
    if a is None:
        return "untested"
    if a < 0.25:
        return "not"
    if c is not None and c >= a:
        return "unclear"
    return "did it" if a >= 0.5 else "part"


def jump_text(j: dict, title: str) -> str:
    s = f"We tested this jump. Our line went from {pct(j['p_before'])} to {pct(j['p'])} in a week, and the headline the AI named first was “{title}”. "
    a, c = j.get("without_named_share_gone"), j.get("without_control_share_gone")
    if a is None:
        return s.strip()
    s += f"Asked again without it, the AI said {pct(j['without_named'])}"
    s += f": {share(a)} of the jump is gone. " if a > 0.005 else ": none of the jump is gone. "
    if c is not None:
        s += f"Without a headline that it never named, it said {pct(j['without_control'])}. "
    else:
        s += "There was no unnamed headline to compare with. "
    if kind_of(j) in ("did it", "part") and c is not None and a - c < 0.25:
        return s + "The other headline removed nearly as much, so this is weak evidence that this one did it."
    return s + {"did it": "So this headline did most of the work.", "part": "So this headline did part of the work.", "not": "So this headline did not do it, whatever the AI says.",
                "unclear": "The other headline mattered as much, so we cannot say that this one did it."}[kind_of(j)]


def standing(q: dict) -> str:
    """Ahead, behind, or wrong: when did each line go to the right side of 50% and stay there?"""
    a, b, side = q["right_side_from"]["ours"], q["right_side_from"]["market"], "above" if q["outcome"] else "below"
    when = lambda k: "from the first Monday" if k == 0 else f"from {day(q['dates'][k])}"
    if a is None and b is None:
        return f"Neither line ended {side} 50%. Both were wrong."
    if a is None:
        return f"We were simply wrong: our line did not end {side} 50%. The market was {side} 50% for good {when(b)}."
    if b is None:
        return f"We were {side} 50% for good {when(a)}. The market did not end there."
    if a == b:
        return f"Both lines were {side} 50% for good {when(a)}."
    return f"We were {'ahead of' if a < b else 'behind'} the market: {side} 50% for good {when(a)}, the market {when(b)}."


def verdict(q: dict) -> tuple[str, list]:
    head = ("It happened." if q["outcome"] else "It did not happen.") if q["outcome"] is not None else "There is no official result in our data."
    if q["outcome"] is None:
        return head, []
    e, c = q["errors"], q["closer"]
    even = c["dates"] - c["ours"] - c["market"]
    count = f"The market was closer to the ending on {c['market']} of {c['dates']} Mondays, and we on {c['ours']}" + (f"; on {even} we were level." if even else ".")
    return head, [f"{count} On average our line was {points(e['ours']['distance'])} away and the market’s {points(e['market']['distance'])}.", standing(q)]


def build(r: dict, sel: dict, titles: dict) -> str:
    esc, first = html.escape, sel["tries"][0]["count"]
    get = lambda start: next(v for k, v in first.items() if k.startswith(start))
    qs, data, rows, jumps, words = r["questions"], [], [], [], []
    for q in qs:
        title, about, brief = titles[q["event_id"]]
        head, after = verdict(q)
        js = []
        for j in q["jumps"]:
            k = q["dates"].index(j["id"].rsplit(":", 1)[1])
            name = q["news"][k][j["named"] - 1]["title"]
            js.append({"k": k, "text": jump_text(j, name)})
            jumps.append((q, j, k, name, brief))
        data.append({"title": title, "about": about, "question": plain(q["question"]), "rules": plain(q["rules"]), "deadline": q["deadline"], "outcome": q["outcome"], "dates": q["dates"], "ours": q["ours"],
                     "market": q["market"], "low": q["low"], "high": q["high"], "starting_rate": q["starting_rate"], "related": [[{**x, "question": plain(x["question"])} for x in week] for week in q["related"]], "reasoning": q["reasoning"], "jumps": js,
                     "verdict": head, "after": after,
                     "news": [[{"title": x["title"], "site": x["site"], "url": x["url"] if re.match(r"https?://", x["url"]) else "#", "date": R.day_of(x["known_at"]).isoformat(), "up": x["up"], "down": x["down"]}
                               for x in week] for week in q["news"]]})
        if q["outcome"] is not None:
            e, c = q["errors"], q["closer"]
            n = lambda name: f"{e[name]['distance'] * 100:.0f}"
            rows.append(f"<tr><th scope=\"row\">{esc(brief)}</th><td>{'YES' if q['outcome'] else 'NO'}</td><td>{n('ours')}</td><td>{n('market')}</td><td class=\"hide\">{n('starting_rate')}</td>"
                        f"<td class=\"hide\">{c['ours']} of {c['dates']}</td></tr>")
            words.append(f"<li><b>{esc(brief)}.</b> {esc(standing(q))}</li>")
    a = r["average"]
    ours, market, rate = (a[k]["distance"] for k in ("ours", "market", "starting_rate"))
    rows.append(f"</tbody><tfoot><tr><th scope=\"row\">Average, one vote per question</th><td></td><td>{ours * 100:.0f}</td><td>{market * 100:.0f}</td><td class=\"hide\">{rate * 100:.0f}</td><td class=\"hide\"></td></tr></tfoot><tbody>")
    done = [q for q in qs if q["outcome"] is not None]
    won = sum(q["errors"]["ours"]["distance"] < q["errors"]["market"]["distance"] for q in done)
    lead = f"{'The market was closer.' if market < ours else 'Our line was closer.'} Over the {word(len(done))} questions, the market’s line was {points(market)} away from the ending on average, and ours {points(ours)}. "
    lead += f"We had the smaller error on {'none' if not won else word(won)} of them. "
    lead += (f"The starting rate alone, with no headline and no price, would have been {points(rate)} away, so reading the news and the other prices gained us very little." if 0.005 < rate - ours < 0.05 else
             f"The starting rate alone, with no headline and no price, would have been {points(rate)} away." )
    short = (f"<b>Who was closer?</b> {'The market' if market < ours else 'Our line'}. On average the market’s line was {points(market)} from the ending and ours {points(ours)}. "
             f"These are only {word(len(done))} questions, picked because their price moved a lot, so this says nothing about skill in general.")
    kinds = [kind_of(j) for _, j, *_ in jumps]
    tested = [j for _, j, *_ in jumps if j.get("without_named_share_gone") is not None]
    ctrl = [j["without_control_share_gone"] for j in tested if j.get("without_control_share_gone") is not None]
    jl = (f"An AI can always name a reason. So for the {word(len(tested))} biggest weekly jumps we took away the headline that it named first and asked again. In {cases(kinds.count('did it'))} at least half of the jump "
          f"disappeared" + (f", and in {word(kinds.count('part'))} more a part of it" if kinds.count("part") else "") + f". In {word(kinds.count('not'))} it made little or no difference"
          + (f", and in {word(kinds.count('unclear'))} another headline mattered as much" if kinds.count("unclear") else "") + ". ")
    if tested:
        middle = lambda xs: sorted(xs)[len(xs) // 2] if len(xs) % 2 else mean(sorted(xs)[len(xs) // 2 - 1:len(xs) // 2 + 1])
        jl += f"In the middle case {share(middle([j['without_named_share_gone'] for j in tested]))} of the jump went away" + (
            f". Taking away a headline that it had not named removed {share(middle(ctrl))}." if ctrl else ".")
    if not tested:
        jl = "The test, in which the AI answers again without the headline that it named first, has not been run yet."
    elif ctrl and middle(ctrl) >= middle([j["without_named_share_gone"] for j in tested]) - 0.1:
        jl += " Taken together, the headline it named mattered hardly more than any other, so do not trust the reasons it gives."
    named_did = [j for _, j, *_ in jumps if kind_of(j) == "did it"]
    clear = sum(j.get("without_control_share_gone") is not None and j["without_named_share_gone"] - j["without_control_share_gone"] >= 0.25 for j in named_did)
    if clear < len(named_did):
        jl += (f" Of the {cases(len(named_did))} where the jump disappeared, only {word(clear)} clearly beat the control, by a quarter of the jump or more. "
               "In the others the control removed nearly as much, or there was no other headline to try.")
    jt = "\n".join(f"<tr><th scope=\"row\"><b>{esc(brief)}, {day(q['dates'][k])}.</b> {esc(name)}</th><td>{pct(j['p_before'])} to {pct(j['p'])}</td><td>{share(j['without_named_share_gone'])}</td>"
                   f"<td>{share(j['without_control_share_gone']) if j.get('without_control_share_gone') is not None else 'no other'}</td></tr>"
                   for q, j, k, name, brief in jumps if j.get("without_named_share_gone") is not None)
    yes, noise = sum(q["outcome"] for q in done), r["run_to_run"]
    fill = {"css": (FILES / "page.css").read_text(encoding="utf-8"), "js": (FILES / "page.js").read_text(encoding="utf-8"), "samples": word(r["samples"]), "score_lead": esc(lead), "short": short,
            "questions": "\n".join(f"<label><input type=\"radio\" name=\"q\"><span>{esc(titles[q['event_id']][0])}</span><span>{len(q['dates'])} weeks from {day(q['dates'][0])}</span></label>" for q in qs),
            "table": "\n".join(rows), "verdicts": "<ul class=\"prose\">" + "".join(words) + "</ul>", "jump_lead": esc(jl), "jump_table": jt, "n_topic": f"{get('1.'):,}", "n_free": f"{get('2.'):,}", "n_long": str(get("4.")),
            "n_cand": str(sel["tries"][0]["candidates"]), "forecasts": str(r["forecasts"]),
            "yes_note": f"{word(yes).capitalize()} of these {word(len(done))} ended in YES, although most such questions end in NO. That alone makes a cautious forecaster look bad here.",
            "noise_dates": str(noise["dates"]), "noise_mean": points(noise["mean"]), "noise_max": points(noise["largest"]), "n_questions": word(len(qs)).capitalize(), "model": esc(r["model"]), "answers": f"{r['answers']:,}",
            "failed": f" {r['failed_answers']} of them could not be read and were left out." if r.get("failed_answers") else "",
            "data": json.dumps({"samples": r["samples"], "start": START_WEEK, "questions": data}, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")}
    page = (FILES / "page.html").read_text(encoding="utf-8")
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m[1]], page)
    return page


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default=str(OUT / "results.json"))
    a = ap.parse_args(argv)
    read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    page = build(read(a.results), read(OUT / "selection.json"), read(OUT / "titles.json"))
    Path(a.out).write_text(page, encoding="utf-8", newline="\n")
    print(f"{a.out}: {len(page.encode('utf-8')):,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
