"""Turns docs/WRITEUP_v2.md and docs/WRITEUP_v2_ONE_PAGE.md into two pages in the Broadsheet look. The words live in the Markdown files only.

    python scripts/writeup/build_page.py --out E:\\priced-in-pc\\DEMO

Reads the small part of Markdown that the two files use; anything else stops the build. The two drawings take their numbers from the tables of the document itself."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"
CSS = """*{box-sizing:border-box}:root{--bg:#fdfcfa;--ink:#17171c;--dim:#5d5f68;--rule:#d8d6d0;--accent:#1f5a96;--us:#a8431d;--open:#f3ecd9;color-scheme:light dark}
@media(prefers-color-scheme:dark){:root{--bg:#17181b;--ink:#ecebe6;--dim:#a6a7ad;--rule:#3a3b40;--accent:#7db2e8;--us:#e58a62;--open:#3a3220}}
body{margin:0;background:var(--bg);color:var(--ink);font:19px/1.58 Sitka Text,Charter,Georgia,serif}main{max-width:900px;margin:0 auto;padding:28px 22px 90px}
.top{border-top:6px solid var(--ink);border-bottom:1px solid var(--ink);padding:12px 0;color:var(--dim);font:14px/1.5 Segoe UI,system-ui,sans-serif;display:flex;justify-content:space-between;gap:1em}
h1{font:600 clamp(34px,6.4vw,58px)/1.08 Sitka Display,Charter,Georgia,serif;margin:.6em 0 .4em;text-wrap:balance;letter-spacing:-.01em}
h2{font:600 clamp(25px,3.8vw,33px)/1.18 Sitka Display,Charter,Georgia,serif;border-top:3px solid var(--ink);padding-top:16px;margin:2em 0 .5em;text-wrap:balance}
p,ul,ol{margin:.75em 0;max-width:37em;text-wrap:pretty}ul,ol{padding-left:1.25em}li{margin:.45em 0}em{color:var(--dim)}
.big{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0 26px;border-block:1px solid var(--ink);margin:1.8em 0 .5em;padding:14px 0 16px}
.big b{display:block;font:600 clamp(38px,8vw,68px)/1.05 Sitka Display,Charter,Georgia,serif;font-variant-numeric:lining-nums}.big span{font:15px/1.4 Segoe UI,system-ui,sans-serif;color:var(--dim)}
.scroll{overflow-x:auto;margin:1.2em 0}table{border-collapse:collapse;width:100%;font:15.5px/1.42 Segoe UI,system-ui,sans-serif}th{font-weight:400;color:var(--dim);border-bottom:1px solid var(--ink)}
td,th{text-align:left;padding:.55em .9em .55em 0;vertical-align:top}td{border-bottom:1px solid var(--rule)}.n{text-align:right;font-variant-numeric:tabular-nums}
code{font:.82em Cascadia Mono,Consolas,monospace;overflow-wrap:anywhere}.open{background:var(--open);font:600 .78em Segoe UI,system-ui,sans-serif;padding:.15em .45em;white-space:nowrap}
figure{margin:1.6em 0}figcaption{font:15px/1.45 Segoe UI,system-ui,sans-serif;color:var(--dim);max-width:46em;margin-top:.5em}
.row{display:grid;grid-template-columns:minmax(0,15em) minmax(0,1fr) 3.6em;gap:4px 14px;align-items:center;font:15.5px/1.35 Segoe UI,system-ui,sans-serif;margin:9px 0}.bar{height:13px;background:var(--ink)}.us .bar{background:var(--us)}
.ref .bar{background:none;border:2px solid var(--ink)}.row b{text-align:right;font-variant-numeric:tabular-nums}footer{border-top:1px solid var(--ink);margin-top:60px;padding-top:14px;color:var(--dim);font:14px/1.55 Segoe UI,system-ui,sans-serif}
@media(max-width:640px){body{font-size:18px}.big{gap:0 14px}.big span{font-size:13px}.row{grid-template-columns:minmax(0,1fr) 3.6em}.row .t{grid-column:1/2;grid-row:2}.row span:first-child{grid-column:1/3}}
@media print{body{font-size:11pt}main{padding:0;max-width:none}h2{break-after:avoid;margin-top:1.2em}table,figure{break-inside:avoid}}"""


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*\[OPEN\]\*\*", '<span class="open">still open</span>', s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
    s = re.sub(r"(?<![\w-])-(?=\d)", "\N{MINUS SIGN}", s)
    if "**" in s:
        raise SystemExit(f"Markdown that this script does not know: {s[:80]}")
    return s


def table(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    right = [c.endswith(":") for c in cells[1]]
    if any(len(r) != len(right) for r in cells):
        raise SystemExit(f"a table row with another number of cells near {cells[0]}")
    line = lambda r, tag: "<tr>" + "".join(f'<{tag}{" class=n" if n else ""}>{inline(c)}</{tag}>' for c, n in zip(r, right)) + "</tr>"  # noqa: E731
    return f'<div class="scroll"><table>{line(cells[0], "th")}{"".join(line(r, "td") for r in cells[2:])}</table></div>'


def body(md: str) -> str:
    out = []
    for block in re.split(r"\n\s*\n", md.strip()):
        rows = block.split("\n")
        starts = [("# ", "h1"), ("## ", "h2")]
        tag = next((t for p, t in starts if block.startswith(p)), None)
        if tag:
            out.append(f"<{tag}>{inline(' '.join(rows).lstrip('# '))}</{tag}>")
        elif block.startswith("|"):
            out.append(table(rows))
        else:
            head = []
            while rows and not re.match(r"(?:- |\d+\. )", rows[0]):
                head.append(rows.pop(0))
            if head:
                out.append(f"<p>{inline(' '.join(head))}</p>")
            if rows:
                kind, items = "ol" if rows[0][0].isdigit() else "ul", []
                for r in rows:
                    m = re.match(r"(?:- |\d+\. )(.*)", r)
                    if m:
                        items.append(m.group(1))
                    else:
                        items[-1] += " " + r.strip()
                out.append(f"<{kind}>{''.join(f'<li>{inline(i)}</li>' for i in items)}</{kind}>")
    return "\n".join(out)


def scores(md: str) -> list[tuple[str, float]]:
    """The rows of the Brier table of the document."""
    part = md[md.index("| Forecaster | Brier |"):].split("\n\n", 1)[0].split("\n")[2:]
    return [(c[0].strip(), float(c[1])) for c in (r.strip("|").split("|") for r in part)]


def drawing(md: str) -> str:
    market = float(re.search(r"The market is far ahead:\*\* (0\.\d+)", md)[1])
    got = [("The market, where there is a price", market, "ref")] + [(n, v, "" if n.startswith(("Counting", "Always", "Small formula")) else "us") for n, v in scores(md)]
    rows = "".join(f'<div class="row {c}"><span>{html.escape(n.split(":")[0].split(", the share")[0])}</span><span class="t"><span class="bar" style="display:block;width:{v / 0.27 * 100:.0f}%"></span></span><b>{v:.3f}</b></div>' for n, v, c in got)
    return (f'<figure>{rows}<figcaption>The final test: average error (Brier score), shorter is better. Orange: AI models. Always saying 50% would give 0.250. The market is scored only on the 274 questions that have a price, '
            "the others on all 460.</figcaption></figure>")


def big(md: str) -> str:
    by = scores(md)
    pick = lambda start: next(v for n, v in by if n.startswith(start))  # noqa: E731
    market = re.search(r"The market is far ahead:\*\* (0\.\d+)", md)[1]
    return (f'<div class="big"><div><b>{market}</b><span>the market’s error, where there is a price</span></div><div><b>{pick("Always"):.3f}</b><span>always saying 28%, without any AI</span></div>'
            f'<div><b>{pick("4B, after"):.3f}</b><span>our 4B model after training. Lower is better</span></div></div>')


def page(md: str, other: str, label: str) -> str:
    title = re.match(r"# (.*)", md)[1]
    b = body(md)
    if "| Forecaster | Brier |" in md:
        b = b.replace("</h1>", "</h1>" + big(md), 1)
        i = b.index("</table></div>", b.index("Forecaster</th>")) + len("</table></div>")
        b = b[:i] + drawing(md) + b[i:]
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}</style><main>'
            f'<div class="top"><span>Priced In</span><span><a href="{other}" style="color:inherit">{label}</a></span></div>\n{b}\n'
            "<footer>Made by a student with a lot of help from AI: Claude wrote the code and most of the words. Experimental; not for financial or policy decisions.</footer></main></html>")


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    out = Path(a.parse_args().out)
    for md, name, other, label in (("WRITEUP_v2.md", "writeup.html", "writeup_one_page.html", "The one-page version"), ("WRITEUP_v2_ONE_PAGE.md", "writeup_one_page.html", "writeup.html", "The full account")):
        text = (DOCS / md).read_text(encoding="utf-8")
        (out / name).write_text(page(text, other, label), encoding="utf-8", newline="\n")
        print(name, len(text.split()), "words")


if __name__ == "__main__":
    main()
