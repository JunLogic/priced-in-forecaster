"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const SYMBOLS = D.alphabet, NUMBER = Object.fromEntries([...SYMBOLS].map((s, i) => [s, i]));
const fix = (v, n) => v.toFixed(n).replace("-", "−"), pct = (p, n = 0) => fix(100 * p, n) + "%", num = n => Math.round(n).toLocaleString("en-US");
const smallPct = p => p >= .1 ? pct(p) : p >= .001 ? pct(p, 1) : "under 0.1%";
const shown = s => s === "\n" ? "the end" : s === " " ? "space" : s;
const make = (tag, props = {}, ...kids) => { const e = document.createElement(tag); for (const [k, v] of Object.entries(props)) k === "class" ? e.className = v : k.startsWith("on") ? e.addEventListener(k.slice(2), v) : k in e && k !== "style" ? e[k] = v : e.setAttribute(k, v); e.append(...kids.filter(k => k != null)); return e; };
const plain = t => [...t].filter(c => c in NUMBER && c !== "\n");

/* ---- the live networks ---- */
const nets = {};
const net = age => nets[age] ||= new TinyNet(D.shape, $("w-" + age).textContent.trim());
/* Go on from a beginning. Gives the letters, each with the probability the network had given it. */
function writeOn(age, beginning, temperature) {
  const n = net(age), state = n.start(), out = []; let s = n.read(state, 0);
  for (const c of beginning) { out.push({ c, given: true }); s = n.read(state, NUMBER[c]); }
  while (state.n < n.longest) {
    const dice = TinyNet.shares(s, temperature), honest = TinyNet.shares(s); let r = Math.random(), k = 0;
    while (k < dice.length - 1 && (r -= dice[k]) > 0) k++;
    if (k === 0) break;
    out.push({ c: SYMBOLS[k], cost: -Math.log(honest[k]) }); s = n.read(state, k);
  }
  return out;
}
/* Words stay whole at the end of a line, unless they are longer than the line. */
function inWords(parts, isSpace) { const out = []; let word = null; parts.forEach((p, i) => { if (!word) out.push(word = make("span", { class: "word" })); word.append(p); if (isSpace(i)) word = null; }); return out; }
function strip(node, letters) {
  node.replaceChildren(...inWords(letters.map(l => { const i = make("i", { class: l.given ? "given" : "" }, l.c === " " ? "\u00a0" : l.c); i.style.setProperty("--c", l.given ? 0 : Math.max(.12, l.cost)); return i; }), i => letters[i].c === " "));
}
function bars(node, list, top = 1) {
  node.replaceChildren(...list.map(([s, p]) => { const i = make("i"); i.style.width = 100 * p / top + "%"; return make("div", { class: "bar" }, make("b", { class: s === " " || s === "\n" ? "wordy" : "" }, shown(s)), i, make("span", {}, smallPct(p))); }));
}
function chips(node, name, list, chosen, change) {       // list of [value, label, class]
  for (const [value, label, cls] of list) {
    const input = make("input", { type: "radio", name, value, checked: String(value) === String(chosen), onchange: () => change(value) });
    node.append(make("label", { class: "chip" }, input, make("span", { class: cls || "" }, label)));
  }
}

/* ---- drawing: every chart is redrawn at its real width, so that its letters stay readable on a phone ---- */
const NS = "http://www.w3.org/2000/svg", drawings = [];
function chart(id, height, draw) {
  const node = typeof id === "string" ? $(id) : id;
  const go = () => {
    const W = Math.max(150, node.clientWidth), H = typeof height === "function" ? height(W) : height, svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("role", "img");
    const add = (tag, a, text) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (text != null) e.textContent = text; svg.append(e); return e; };
    const g = { W, H, add, line: (pts, cls) => add("polyline", { points: pts.map(p => p.map(v => v.toFixed(1)).join()).join(" "), class: cls }), text: (x, y, t, cls = "", anchor = "start") => add("text", { x, y, class: cls, "text-anchor": anchor }, t), title: t => svg.setAttribute("aria-label", t) };
    draw(g); node.replaceChildren(svg);
  };
  drawings.push(go); go(); return go;
}
let wide = innerWidth; addEventListener("resize", () => { if (innerWidth !== wide) { wide = innerWidth; drawings.forEach(d => d()); } });
const scale = (a, b, c, d) => v => c + (v - a) / (b - a) * (d - c);

/* ---- 1. the reader guesses ---- */
{
  let round = 0, mine = [], sure = 60, picked = null;
  const box = $("game"), costs = i => ({ me: mine[i], net: -Math.log(D.game[i].p.final), raw: -Math.log(D.game[i].p.start) });
  const ask = () => {
    const G = D.game[round]; picked = null;
    const chooser = make("fieldset", { class: "chips mono" }, make("legend", { class: "vh" }, "The next letter"));
    const button = make("button", { type: "button", disabled: true, onclick: check }, "That's my guess");
    chips(chooser, "letter", [...G.options].map(o => [o, o]), null, v => { picked = v; button.disabled = false; });
    const out = make("output", {}, sure + "%");
    const slider = make("input", { type: "range", min: 5, max: 99, value: sure, oninput: e => { sure = +e.target.value; out.textContent = sure + "%"; } });
    box.replaceChildren(make("p", { class: "meta" }, `Title ${round + 1} of ${D.game.length}`), make("p", { class: "q" }, G.beginning, make("u", {}, "\u00a0")), chooser,
      make("label", { class: "slide" }, make("span", {}, "How sure are you? ", out), slider), make("div", { class: "buttons" }, button));
  };
  const check = () => {
    const G = D.game[round], hit = picked === G.answer, p = hit ? sure / 100 : (1 - sure / 100) / (SYMBOLS.length - 1); mine.push(-Math.log(p));
    const c = costs(round), last = round === D.game.length - 1, at = G.beginning.length;
    box.replaceChildren(make("p", { class: "meta" }, `Title ${round + 1} of ${D.game.length}`),
      make("p", { class: "q" }, G.beginning, make("u", {}, G.answer), make("span", { class: "rest" }, G.whole.slice(at + 1))),
      make("p", { class: "say" }, make("span", { class: hit ? "right" : "wrong" }, hit ? "Right. " : `It was “${G.answer}”. `),
        hit ? `You gave the truth ${sure}%. ` : `You put ${sure}% on “${picked}”, and we spread the rest evenly over the other symbols, so the truth got ${smallPct(p)}. `,
        `The trained network gave it ${smallPct(G.p.final)}. ` + (G.favourite[0] === G.answer ? "" : `Its favourite was “${shown(G.favourite[0])}”.`)),
      make("p", { class: "meta" }, `Cost of this guess: you ${fix(c.me, 2)}, the network ${fix(c.net, 2)}. The next section explains the number.`),
      make("div", { class: "buttons" }, make("button", { type: "button", onclick: () => { if (last) finish(); else { round++; ask(); } } }, last ? "Show my result" : "Next title")));
    box.querySelector("button").focus({ preventScroll: true });
  };
  const finish = () => {
    const mean = k => D.game.reduce((a, _, i) => a + costs(i)[k], 0) / D.game.length, me = mean("me"), it = mean("net");
    box.replaceChildren(make("p", { class: "meta" }, "Average cost of a guess over the five titles. Lower is better."),
      make("div", { class: "tally" }, make("div", {}, make("b", {}, fix(me, 2)), "you"), make("div", {}, make("b", {}, fix(it, 2)), "the trained network"), make("div", {}, make("b", {}, fix(mean("raw"), 2)), "the same network before training")),
      make("p", { class: "say" }, me < it ? "You won, probably on the last two titles. You know what nurses do when they are unhappy, and what people bring to court. The network only knows which letters tend to follow which. Remember that for the end of this page." : "The network won this time. It is very good at spelling. But look at the last two titles: it has no idea what nurses do or what people bring to court. It only knows which letters tend to follow which. Remember that for the end of this page."),
      make("div", { class: "buttons" }, make("button", { type: "button", class: "quiet", onclick: () => { round = 0; mine = []; ask(); } }, "Play again")));
  };
  ask();
}

/* ---- 2. the cost of a guess, and why honesty pays ---- */
const plot = (g, x0, x1, y0, y1, left = 34, bottom = 26, top = 12, right = 8) => {
  const X = scale(x0, x1, left, g.W - right), Y = scale(y0, y1, g.H - bottom, top); return { X, Y, base: g.H - bottom, left };
};
{
  const pin = $("pin"), draw = chart("costchart", w => w < 500 ? 230 : 270, g => {
    const p = +pin.value / 100, { X, Y, base, left } = plot(g, 0, 1, 0, 4.8);
    for (const v of [0, 1, 2, 3, 4]) { g.line([[left, Y(v)], [g.W - 8, Y(v)]], v ? "gr" : "ax"); g.text(left - 8, Y(v) + 4, v, "", "end"); }
    for (const v of [0, .25, .5, .75, 1]) g.text(X(v), base + 19, pct(v), "", v === 1 ? "end" : "middle");
    g.line(Array.from({ length: 200 }, (_, i) => { const q = .0085 + i / 199 * .9915; return [X(q), Y(-Math.log(q))]; }), "lr");
    g.line([[X(p), base], [X(p), Y(-Math.log(p))]], "dash"); g.add("circle", { cx: X(p), cy: Y(-Math.log(p)), r: 7, class: "ring" });
    g.text(X(p) + (p > .7 ? -12 : 14), Y(-Math.log(p)) - 8, fix(-Math.log(p), 2), "r halo", p > .7 ? "end" : "start"); g.title(`Cost of a guess: ${fix(-Math.log(p), 2)} at ${pct(p)}`);
  });
  const say = () => {
    const p = +pin.value / 100, c = -Math.log(p); $("pout").textContent = pct(p); draw();
    $("costsay").textContent = `The cost is ${fix(c, 2)}. ` + (p === 1 ? "Certain and right costs nothing." : p >= .9 ? "Nearly free. But the other side of “90% sure” is that you'd pay a lot if you were wrong." : p >= .4 ? `Half as much belief would always cost ${fix(Math.LN2, 2)} more, wherever you start.` : p > .02 ? `Two guesses like this in a row have probability ${smallPct(p * p)} and cost ${fix(2 * c, 2)}, exactly twice as much.` : "As surprised as that. And at 0% the cost would be infinite: never tell a scoring rule that something is impossible.");
  };
  pin.oninput = say; say();
  const f = D.honest.share, avg = p => -f * Math.log(p) - (1 - f) * Math.log(1 - p), hin = $("hin");
  const draw2 = chart("honestchart", w => w < 500 ? 220 : 250, g => {
    const p = +hin.value / 100, { X, Y, base, left } = plot(g, 0, 1, 0, 3);
    for (const v of [0, 1, 2, 3]) { g.line([[left, Y(v)], [g.W - 8, Y(v)]], v ? "gr" : "ax"); g.text(left - 8, Y(v) + 4, v, "", "end"); }
    for (const v of [0, .25, .5, .75, 1]) g.text(X(v), base + 19, pct(v), "", v === 1 ? "end" : "middle");
    g.line(Array.from({ length: 199 }, (_, i) => (i + 1) / 200).filter(q => avg(q) < 3).map(q => [X(q), Y(avg(q))]), "lr");
    if (Math.abs(p - f) < .02) { g.line([[X(f), base], [X(f), 12]], "dash"); g.text(X(f) + 8, 24, `the truth, ${pct(f, 1)}`, "k halo"); }
    g.add("circle", { cx: X(p), cy: Math.max(12, Y(avg(p))), r: 7, class: "ring" }); g.text(X(p) + (p > .6 ? -13 : 13), Math.max(20, Y(avg(p)) - 9), fix(avg(p), 3), "r halo", p > .6 ? "end" : "start"); g.title("Average cost for each stated probability");
  });
  const say2 = () => { const p = +hin.value / 100; $("hout").textContent = pct(p); draw2(); $("honestsay").textContent = `On average you pay ${fix(avg(p), 3)} per guess. ` + (Math.abs(p - f) < .006 ? `That is the bottom: say what is true, ${pct(f, 1)}, and nothing is cheaper. It still isn't free, because you can't know which title comes next.` : p > f ? "You claim more than the truth. When it isn't “r”, that gets expensive." : "You claim less than the truth, so you pay every time it is “r”."); };
  hin.oninput = say2; say2();
}

/* ---- 3. the untrained network writes ---- */
$("babble").onclick = () => { $("babbleout").textContent = writeOn("start", "", 1).map(l => l.c).join("") || "(it stopped at once: its first throw was “the end”)"; };

/* ---- 4. one weight, one slope, one step ---- */
{
  const H = D.hand, L = H.curve, w = i => H.weight + .01 * (i - 300), seen = new Set([300]); let whole = false;
  const win = $("win"), LO = 150, HI = 450, Xr = [w(LO), w(HI)];   // the page shows the middle of the stored curve
  const axes = g => { const s = plot(g, Xr[0], Xr[1], 4.35, 4.85, 34, 28); for (const v of [4.4, 4.5, 4.6, 4.7, 4.8]) { g.line([[s.left, s.Y(v)], [g.W - 8, s.Y(v)]], "gr"); g.text(s.left - 8, s.Y(v) + 4, fix(v, 1), "", "end"); } g.line([[s.left, s.base], [g.W - 8, s.base]], "ax"); for (const v of [-1.5, -1, -.5, 0, .5, 1]) g.text(s.X(v), s.base + 19, v ? fix(v, 1) : "0", "", "middle"); return s; };
  const valley = (X, Y) => L.map((v, k) => [k, v]).filter(p => p[0] >= LO && p[0] <= HI).map(p => [X(w(p[0])), Y(p[1])]);
  const draw = chart("weightchart", w0 => w0 < 500 ? 260 : 300, g => {
    const { X, Y } = axes(g), i = +win.value;
    if (whole) g.line(valley(X, Y), "li"); else { let run = []; for (let k = 0; k <= 601; k++) if (seen.has(k)) run.push([X(w(k)), Y(L[k])]); else { if (run.length) g.line(run.length > 1 ? run : [run[0], [run[0][0] + 1, run[0][1]]], "li"); run = []; } }
    g.add("circle", { cx: X(w(i)), cy: Y(L[i]), r: 8, class: "ring" }); g.title("The loss for each value of this one weight");
    if (whole) { g.text(X(.25), Y(4.55), `lowest at ${fix(H.best[0], 2)}: ${fix(H.best[1], 4)}`, "k", "middle"); g.line([[X(H.best[0]), Y(4.54)], [X(H.best[0]), Y(H.best[1]) - 3]], "dash"); };
  });
  let before = 300;
  const table = i => {
    const rows = [[`Loss with the weight at ${fix(w(i), 4)}`, fix(L[i], 6)], [`Loss with the weight at ${fix(w(i) + .01, 4)}`, fix(L[i + 1], 6)], ["Difference, divided by 0.01: the slope", fix((L[i + 1] - L[i]) / .01, 4)]];
    $("slopetable").replaceChildren(...rows.map((r, k) => make("tr", { class: k === 2 ? "total" : "" }, make("td", {}, r[0]), make("td", {}, r[1]))));
  };
  const move = () => { const i = +win.value; for (let k = Math.min(before, i); k <= Math.max(before, i); k++) seen.add(k); before = i; $("wout").textContent = fix(w(i), 2); $("lout").textContent = fix(L[i], 4); draw(); };
  win.oninput = move; move(); table(300); $("showall").onclick = () => { whole = true; draw(); };

  let eta = 3, path = [300];
  const drawStep = chart("stepchart", w0 => w0 < 500 ? 260 : 300, g => {
    const { X, Y } = axes(g); g.line(valley(X, Y), "li thin"); const i = path[path.length - 1];
    if (i >= LO && i < HI) { const s = (L[i + 1] - L[i]) / .01, a = .4 / Math.hypot(1, s * 4); g.line([[X(w(i) - a), Y(L[i] - s * a)], [X(w(i) + a), Y(L[i] + s * a)]], "lb"); }
    path.forEach((k, n) => { if (k < LO || k > HI) return; g.add("circle", { cx: X(w(k)), cy: Y(L[k]), r: n === path.length - 1 ? 8 : 4, class: n === path.length - 1 ? "ring" : "fr" }); }); g.title("Steps down the valley. The blue line is the slope at the newest point.");
  });
  const log = [], restart = () => { path = [300]; log.length = 0; $("steplog").replaceChildren(make("li", { class: "dim" }, `Start: weight ${fix(w(300), 4)}, loss ${fix(L[300], 4)}, slope ${fix((L[301] - L[300]) / .01, 4)}`)); $("dostep").disabled = false; drawStep(); };
  chips($("etas"), "eta", [1, 3, 10, 40].map(e => [e, String(e)]), 3, v => { eta = +v; });
  $("dostep").onclick = () => {
    const i = path[path.length - 1], s = (L[i + 1] - L[i]) / .01, to = w(i) - eta * s, k = Math.round((to - H.weight) / .01) + 300, off = k < LO || k > HI;
    path.push(k); $("steplog").prepend(make("li", {}, `${fix(w(i), 3)} − ${eta} × (${fix(s, 4)}) = ${fix(to, 3)}. ` + (off ? "That is off this map: the step was far too big. Press “Start again” and choose a smaller learning rate." : `The loss is now ${fix(L[k], 4)}.` + (L[k] > L[i] + 1e-6 ? " Worse than before: it stepped over the valley." : Math.abs(s) < .004 ? " The slope is nearly zero. This is the bottom." : ""))));
    if (off) { path.pop(); $("dostep").disabled = true; } drawStep();
  };
  $("restart").onclick = restart; restart();

  const W = H.walk, ein = $("ein"), best = W.reduce((a, b) => b[1] < a[1] ? b : a), sizeName = e => e < .1 ? fix(e, 3) : e < 10 ? fix(e, 2) : fix(e, 0);
  const drawWalk = chart("walkchart", w0 => w0 < 500 ? 240 : 280, g => {
    const { X, Y, base, left } = plot(g, -2, 2, 3.5, 7, 34, 44), at = W[+ein.value];
    for (const v of [4, 5, 6, 7]) { g.line([[left, Y(v)], [g.W - 8, Y(v)]], "gr"); g.text(left - 8, Y(v) + 4, v, "", "end"); } g.line([[left, base], [g.W - 8, base]], "ax");
    for (const v of [.01, .1, 1, 10, 100]) g.text(X(Math.log10(v)), base + 19, v, "", v === 100 ? "end" : v === .01 ? "start" : "middle"); g.text(g.W - 8, base + 38, "learning rate (each mark is ten times the last)", "", "end");
    g.line([[left, Y(H.loss)], [g.W - 8, Y(H.loss)]], "dash"); g.text(left + 4, Y(H.loss) - 7, "before the step", "halo");
    g.line(W.filter(p => p[1] <= 7).map(p => [X(Math.log10(p[0])), Y(p[1])]), "li"); const y = Math.max(14, Y(at[1])), x = X(Math.log10(at[0]));
    g.add("circle", { cx: x, cy: y, r: 8, class: "ring" }); if (at[1] > 7) g.text(x - 14, 19, `up here, at ${fix(at[1], 1)}`, "r halo", "end"); g.title("Loss after one step for all weights, for each learning rate");
  });
  const walk = () => { const [e, l] = W[+ein.value]; $("eout").textContent = sizeName(e); $("aout").textContent = fix(l, 2); drawWalk(); $("walksay").textContent = l > H.loss ? "Far too big. The slopes were right where you stood, and wrong where you landed." : e === best[0] ? "The best single step of these. One step, and the network already knows that some letters are more common than others." : e < best[0] ? "Downhill, and there is more to gain with a bigger step." : "Still better than before, but it has gone past the best point."; };
  ein.oninput = walk; walk();
}

/* ---- 5. the film ---- */
{
  const M = D.film, fin = $("fin"), fin2 = $("fin2"), T = D.tables, xOf = g => scale(0, M.length - 1, 14, g.W - 14); fin.max = fin2.max = M.length - 1;
  let begin = Object.keys(M[0].next).includes("Will the Fe") ? "Will the Fe" : Object.keys(M[0].next)[0], symbol = "a", timer = null;
  const tableNames = { 0: "how common each letter is", 1: "the letter before", 2: "two letters before", 3: "three letters before", 5: "five letters before" };
  const shortNames = { 1: "1 letter back", 2: "2 back", 3: "3 back", 5: "5 back" };
  const drawFilm = chart("filmchart", w => w < 500 ? 300 : 340, g => {
    const X = xOf(g), Y = scale(0, 4.6, g.H - 30, 10), i = +fin.value;
    g.line([[14, Y(0)], [g.W - 14, Y(0)]], "ax"); for (const v of [1, 2, 3, 4]) { g.text(0, Y(v) + 4, v); }
    for (const k in tableNames) { g.line([[14, Y(T[k])], [g.W - 14, Y(T[k])]], "dash"); k === "0" ? g.text(g.W - 14, Y(T[k]) - 5, g.W < 500 ? "how common each letter is" : `a table of ${tableNames[k]}`, "halo", "end") : g.text(22, Y(T[k]) + (k === "5" ? 14 : -5), g.W < 500 ? shortNames[k] : `a table that knows ${tableNames[k]}`, "halo"); }
    g.line(M.map((m, k) => [X(k), Y(m.l)]), "li thin"); g.line(M.map((m, k) => [X(k), Y(m.h)]), "lb");
    const last = M.length - 1; g.text(X(last), Y(M[last].l) + 17, "titles it learns from", "k halo", "end"); g.text(X(last), Y(M[last].h) - (g.W < 500 ? 26 : 12), "titles it never saw", "b halo", "end");
    for (const [k, s] of M.map((m, k) => [k, m.step])) if (k === last || k < last - 1 && k % (g.W > 700 ? 3 : 5) === 0) g.text(X(k), g.H - 9, num(s), "", k === last ? "end" : k ? "middle" : "start");
    g.line([[X(i), 8], [X(i), Y(0)]], "ax"); g.add("circle", { cx: X(i), cy: Y(M[i].h), r: 7, class: "fb" }); g.add("circle", { cx: X(i), cy: Y(M[i].l), r: 5, class: "fi" }); g.title("Loss during training, on learned and on held-out titles");
  });
  const note = m => {
    const n = ["0", "1", "2", "3", "4", "5"].filter(k => m.h <= T[k]).pop();
    if (m.step === 0) return "Random numbers, random letters. Every symbol is about equally likely.";
    if (!n) return m.h > 3.9 ? "Almost nothing to see in the text. But the loss is already falling: the numbers have started to move." : "Some symbols come more often now, spaces and small letters above all. It is on its way to knowing which letters are common.";
    return { 0: "Better than a table of how common each letter is. The words are nonsense, but they begin to have the right letters and the right length.", 1: "Better than a table that knows the letter before. It writes things you can pronounce.", 2: "Better than a table that knows two letters before. Real words appear between the invented ones.", 3: "Better than a table that knows three letters before. It has the shapes of questions: who will win, how high will it be, before when.", 4: "Better than any of our tables with up to four letters. Most words are real now.", 5: "Better than every table of counts we tried. It must be using something further back than a few letters, and the next section shows how." }[n];
  };
  const drawBars = () => { const m = M[+fin.value]; $("fbegin").textContent = `“${begin}”`; bars($("fbars"), m.next[begin]); };
  const drawNear = () => {
    const i = +fin.value, list = M[i].near[symbol], other = s => s.toLowerCase() === s ? s.toUpperCase() : s.toLowerCase(), kind = s => /\d/.test(s) ? "digit" : "x";
    $("near").replaceChildren(make("span", { class: "me" }, symbol), ...list.map(([s, v]) => make("span", { class: "n" + (s !== symbol && s === other(symbol) || kind(s) === "digit" && kind(symbol) === "digit" ? " hit" : "") }, s === " " ? "␣" : s === "\n" ? "⏎" : s, make("small", {}, fix(v, 2)))));
    $("nearsay").textContent = `Step ${num(M[i].step)}. 1 would mean the same direction, 0 nothing in common. ` + `For ${D.neighbours.own_other_case[i]} of the 52 letters, the closest other letter is its own capital or small form.` + (i === M.length - 1 ? " Nobody told it that “a” and “A” belong together. It found that treating them alike is useful." : "");
  };
  const show = () => {
    const m = M[+fin.value]; fin2.value = fin.value; $("fstep").textContent = num(m.step); $("floss").textContent = fix(m.h, 2); drawFilm(); $("fsay").textContent = note(m) + (m.step ? ` ${pct(m.real)} of its longer words are real.` : "");
    $("fwritten").replaceChildren(...m.written.map(t => make("p", {}, t || " "))); strip($("fcost"), [...D.watched].map((c, k) => ({ c, cost: m.cost[k] }))); drawBars(); drawNear(); fin.setAttribute("aria-valuetext", `Step ${m.step}`);
  };
  const stop = () => { clearInterval(timer); timer = null; $("play").textContent = "Play"; };
  fin.oninput = () => { stop(); show(); }; fin2.oninput = () => { stop(); fin.value = fin2.value; show(); };
  $("play").onclick = () => { if (timer) return stop(); if (+fin.value === M.length - 1) fin.value = 0; $("play").textContent = "Pause"; show(); timer = setInterval(() => { if (+fin.value >= M.length - 1) return stop(); fin.value = +fin.value + 1; show(); }, 900); };
  chips($("begins"), "begin", Object.keys(M[0].next).map(b => [b, b || "nothing yet", b ? "mono" : ""]), begin, v => { begin = v; drawBars(); });
  chips($("symbols"), "symbol", Object.keys(M[0].near).map(s => [s, s]), symbol, v => { symbol = v; drawNear(); });
  show();

  /* talk to it */
  let age = "final"; const field = $("tbegin"), tin = $("tin");
  const expect = () => { const b = plain(field.value), n = net(age), st = n.start(); let s = n.read(st, 0); for (const c of b) s = n.read(st, NUMBER[c]); bars($("tbars"), Array.from(TinyNet.shares(s), (p, i) => [SYMBOLS[i], p]).sort((a, b) => b[1] - a[1]).slice(0, 6)); };
  const write = () => { const b = plain(field.value); $("tresult").replaceChildren(...[0, 1, 2].map(() => { const d = make("div", { class: "strip" }); strip(d, writeOn(age, b, +tin.value / 10)); return d; })); };
  chips($("ages"), "age", D.ages.map(a => [a.id, a.label]), age, v => { age = v; expect(); write(); });
  field.oninput = () => { expect(); $("tresult").replaceChildren(); }; tin.oninput = () => { $("tout").textContent = fix(+tin.value / 10, 1); }; $("go").onclick = write;
  whenNear("talk", () => { expect(); write(); });
}
/* The live networks are unpacked only when the reader comes near them. */
function whenNear(id, run) { const o = new IntersectionObserver(e => { if (e.some(x => x.isIntersecting)) { o.disconnect(); run(); } }, { rootMargin: "600px" }); o.observe($(id)); }

/* ---- 6. attention ---- */
{
  let age = "final", head = "0:0", at = null, letters = [], look = [];
  const read = () => { letters = plain($("aintext").value).slice(0, 70); const n = net(age), st = n.start(); n.read(st, 0); for (const c of letters) n.read(st, NUMBER[c]); look = st.share; if (at === null || at > letters.length) at = Math.max(0, letters.length - 1); };
  const show = focus => {
    const [l, h] = head.split(":").map(Number), row = look[at] ? look[at][l][h] : [1], top = Math.max(...row);
    const cell = (k, text, cls) => { const s = k <= at ? row[k] / Math.max(top, .25) : 0, b = make("button", { type: "button", class: `${cls} ${k === at ? "on" : ""} ${k > at ? "later" : ""} ${s > .55 ? "strong" : ""}`, title: k <= at ? pct(row[k], 0) : "not read yet", onclick: () => { at = k; show(true); } }, text); b.style.setProperty("--s", s); b.setAttribute("aria-label", `${text === "\u00a0" ? "space" : text}, ${k <= at ? pct(row[k]) + " of the attention" : "not read yet"}`); return b; };
    $("atext").replaceChildren(cell(0, "start", "mark"), ...inWords(letters.map((c, k) => cell(k + 1, c === " " ? "\u00a0" : c, "")), k => letters[k] === " ")); if (focus) $("atext").querySelectorAll("button")[at].focus({ preventScroll: true });
    const order = row.map((p, k) => [p, k]).sort((a, b) => b[0] - a[0]).slice(0, 3), name = k => k === 0 ? "the start mark" : k === at ? "the letter itself" : `“${letters[k - 1] === " " ? "␣" : letters[k - 1]}”, ${at - k} back`;
    $("asay").textContent = `Layer ${l + 1}, head ${h + 1}. Having read “${at ? letters.slice(Math.max(0, at - 12), at).join("") : "nothing"}”, it looks at ${order.map(([p, k]) => `${name(k)} (${pct(p)})`).join(", ")}.` + (age === "start" ? " Untrained, it looks everywhere about equally." : "");
  };
  const heads = $("heads"); for (let l = 0; l < 3; l++) { heads.append(make("span", {}, `Layer ${l + 1}`)); for (let h = 0; h < 4; h++) { const v = `${l}:${h}`; heads.append(make("label", { class: "chip" }, make("input", { type: "radio", name: "head", value: v, checked: v === head, onchange: () => { head = v; show(); } }), make("span", {}, String(h + 1)))); } }
  chips($("aage"), "aage", D.ages.filter(a => ["start", "s100", "final"].includes(a.id)).map(a => [a.id, a.label]), age, v => { age = v; read(); show(); });
  $("aintext").oninput = () => { at = null; read(); show(); }; whenNear("attention", () => { at = Math.min(plain($("aintext").value).length, D.look_at); read(); show(); });
}

/* ---- 7. learning or remembering ---- */
{
  let who = "main"; const twin = { main: D.film, memorise: D.twin };
  const draw = chart("twinchart", w => w < 500 ? 280 : 320, g => {
    const M = twin[who], X = scale(0, M.length - 1, 16, g.W - 14), top = Math.max(4.6, ...M.map(m => m.h)) + .5, Y = scale(0, top, g.H - 30, 10), last = M.length - 1;
    g.line([[16, Y(0)], [g.W - 14, Y(0)]], "ax"); for (const v of [1, 2, 3, 4, 5, 6, 7].filter(v => v < top)) { g.line([[16, Y(v)], [g.W - 14, Y(v)]], "gr"); g.text(0, Y(v) + 4, v); }
    M.forEach((m, k) => { if (k === last || k < last - 1 && k % (g.W > 700 ? 3 : 5) === 0) g.text(X(k), g.H - 9, num(m.step), "", k === last ? "end" : k ? "middle" : "start"); });
    g.line(M.map((m, k) => [X(k), Y(m.l)]), "li"); g.line(M.map((m, k) => [X(k), Y(m.h)]), "lb");
    const b = M.reduce((a, m, k) => m.h < M[a].h ? k : a, 0); if (who === "memorise") { g.line([[X(b), 14], [X(b), Y(0)]], "dash"); g.text(X(b) + (b > last / 2 ? -7 : 7), 24, "best moment to stop", "k halo", b > last / 2 ? "end" : "start"); }
    g.text(X(last), Y(M[last].h) - (g.W < 500 && who === "main" ? 24 : 11), "titles it never saw", "b halo", "end"); g.text(X(last), Y(M[last].l) + (who === "main" ? 20 : -9), "titles it learned from", "k halo", "end"); g.title("Loss on learned and on held-out titles");
  });
  const show = () => { const M = twin[who], m = M[M.length - 1]; draw(); $("twinsay").textContent = `At the end: loss ${fix(m.l, 2)} on its own titles, ${fix(m.h, 2)} on titles it never saw. ${m.copies} of ${m.written_count} titles it writes are copies. Its first four:`; $("twinlines").replaceChildren(...m.written.map(t => make("p", {}, t || " "))); };
  chips($("twins"), "twin", [["main", `Main network, ${num(D.learned.main)} titles`], ["memorise", `Its twin, ${num(D.learned.memorise)} titles`]], who, v => { who = v; show(); }); show();

  let right = 0, done = 0; const total = make("p", { class: "say", "aria-live": "polite" }, "Read each one, and trust your first feeling.");
  $("quiz").append(make("div", { class: "cards" }, ...D.quiz.map(q => { const card = make("div", { class: "card" }, make("p", { class: "t" }, q.title)), b = make("div", { class: "buttons" }); const answer = real => { done++; const ok = real === q.real; right += ok; b.remove(); card.append(make("p", { class: "res" }, make("span", { class: ok ? "right" : "wrong" }, ok ? "Right. " : "No. "), q.real ? "This is a real title, and it was held out." : "The network made this up. The most similar title it had learned: ", q.real ? "" : make("span", { class: "mono" }, q.nearest))); total.textContent = done < D.quiz.length ? `${right} of ${done} right so far.` : `${right} of ${done} right. ` + (right > 6 ? "You have a good eye. Real people have names, and real companies exist. The network only knows what names look like." : "Not easy, is it? The form of a question is quickly learned. Whether the person or the company exists is another matter, and the network can't check."); }; b.append(make("button", { type: "button", class: "quiet", onclick: () => answer(true) }, "Real"), make("button", { type: "button", class: "quiet", onclick: () => answer(false) }, "Made up")); card.append(b); return card; })), total);
}

/* ---- 8. the real model ---- */
{
  const Q = D.qwen, small = (id, pts, y0, y1, labels, cls, note) => chart(id, 200, g => {
    const n = pts[pts.length - 1][0], { X, Y, left } = plot(g, 0, n, y0, y1, 44, 28); for (const [v, t] of labels) { g.line([[left, Y(v)], [g.W - 8, Y(v)]], v === y0 || v === 0 ? "ax" : "gr"); g.text(left - 7, Y(v) + 4, t, "", "end"); }
    g.line(pts.map(p => [X(p[0]), Y(p[1])]), cls); g.text(g.W - 8, g.H - 8, note, "", "end"); g.title(note);
  });
  small("rewardchart", D.outcome.rewards.G2, 1.2, 1.4, [[1.2, "1.2"], [1.3, "1.3"], [1.4, "1.4"]], "li", "average reward in practice");
  const errors = (id, B, what) => chart(id, w => B.length * (w < 500 ? 50 : 38) + 30, g => {
    const narrow = g.W < 500, left = narrow ? 6 : 230, row = narrow ? 50 : 38, X = scale(0, .3, left, g.W - 52);
    g.add("line", { x1: X(.25), x2: X(.25), y1: 4, y2: g.H - 24, class: "dash" }); g.text(X(.25), g.H - 8, "always 50%", "", "middle");
    B.forEach(([name, v, kind], i) => { const y = 6 + i * row, bar = y + (narrow ? 18 : 4); g.text(narrow ? left : left - 12, narrow ? y + 12 : y + 20, name, "k", narrow ? "start" : "end");
      g.add("rect", { x: left, y: bar, width: (X(v) - left).toFixed(1), height: 22, class: kind === "before" ? "hollow" : kind === "after" ? "fi" : "fd" }); g.text(X(v) + 7, bar + 16, v.toFixed(3), "k halo"); });
    g.title(what + ": " + B.map(b => `${b[0]} ${b[1].toFixed(3)}`).join(", "));
  });
  errors("outcomechart", D.outcome.bars, "Error on later questions");
  errors("finalchart", D.final, "Error in the final test");
  small("sftchart", Q.imitation, 0, 1, [[0, "0"], [.5, "0.5"], [1, "1"]], "li", "loss in training, 200 steps");
  small("grpochart", Q.practice, -.08, .12, [[-.05, "−0.05"], [0, "0"], [.05, "0.05"], [.1, "0.10"]], "li", "average reward in training, 200 steps");

  const tidy = t => t.replace("? — ", "? ").replace(" — ", ": ");
  /* your own forecast */
  let k = 0; const box = $("forecast"), extra = (y, q) => y * Math.log(y / q) + (1 - y) * Math.log((1 - y) / (1 - q));
  const ask = () => {
    const F = Q.questions[k], start = Math.round(100 * F.reference), out = make("output", {}, start + "%"), input = make("input", { type: "range", min: 1, max: 99, value: start, oninput: e => { out.textContent = e.target.value + "%"; } });
    const result = make("div"), b = make("button", { type: "button", onclick: () => {
      b.disabled = input.disabled = true; const mine = +input.value / 100, rows = [["You", mine], ["Our model", F.model], ["The starting number", F.reference]];
      result.replaceChildren(make("p", { class: "say" }, `Seven days later the price was ${pct(F.week_later, 1)}.`), make("table", { class: "sums" }, make("tr", {}, make("td", { class: "dim" }, "Forecast"), make("td", { class: "dim" }, ""), make("td", { class: "dim" }, "extra cost")), ...rows.map(r => make("tr", {}, make("td", {}, r[0]), make("td", {}, pct(r[1], r[0] === "You" ? 0 : 1)), make("td", {}, fix(extra(F.week_later, r[1]), 3))))),
        make("div", { class: "buttons", style: "margin-top:14px" }, make("button", { type: "button", class: "quiet", onclick: () => { k = (k + 1) % Q.questions.length; ask(); } }, k < Q.questions.length - 1 ? "Next question" : "Back to the first")));
    } }, "That's my forecast");
    box.replaceChildren(make("p", { class: "meta" }, `Question ${k + 1} of ${Q.questions.length}. Asked on ${new Date(F.date + "T00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" })}. The starting number is ${pct(F.reference)}.`), make("p", { class: "ask" }, tidy(F.question)), make("ul", { class: "clues", "aria-label": "Prices of related markets" }, ...F.clues.map(c => make("li", {}, make("span", {}, tidy(c[0])), make("b", {}, pct(c[1]))))), make("label", { class: "slide" }, make("span", {}, "Its price in a week: ", out), input), make("div", { class: "buttons" }, b), result);
  };
  ask();

  chart("c1chart", w => w < 500 ? 260 : 300, g => {
    const n = Q.c1.steps, { X, Y, left, base } = plot(g, 0, n, 0, .6, 40, 28); for (const v of [0, .1, .2, .3, .4, .5, .6]) { g.line([[left, Y(v)], [g.W - 8, Y(v)]], v ? "gr" : "ax"); g.text(left - 7, Y(v) + 4, fix(v, 1), "", "end"); }
    Q.c1.each_step.forEach((v, i) => { if (v <= .6) g.add("circle", { cx: X(i + 1).toFixed(1), cy: Y(v).toFixed(1), r: 1.6, class: "fd", opacity: .5 }); }); g.line([[X(n / 2), 12], [X(n / 2), base]], "dash"); g.text(X(n / 4), 24, "first pass", "k halo", "middle"); g.text(X(3 * n / 4), 24, "second pass", "k halo", "middle");
    g.line(Q.c1.extra.map(p => [X(p[0]), Y(p[1])]), "lr"); g.text(g.W - 8, g.H - 8, `${n} steps`, "", "end"); g.title("Extra cost in training, attempt 3");
  });
  chart("movechart", w => Math.min(w, 560) * .82 + 30, g => {
    const S = Math.min(g.W, 560), X = scale(-.45, .75, 34, S - 6), Y = scale(-.45, .75, S * .82, 10); g.line([[X(-.45), Y(0)], [X(.75), Y(0)]], "ax"); g.line([[X(0), Y(-.45)], [X(0), Y(.75)]], "gr"); g.line([[X(-.45), Y(-.45)], [X(.75), Y(.75)]], "dash");
    for (const v of [-.4, -.2, .2, .4, .6]) { g.text(X(v), Y(-.45) + 16, fix(100 * v, 0), "", "middle"); g.text(28, Y(v) + 4, fix(100 * v, 0), "", "end"); }
    Q.moves.points.forEach(p => g.add("circle", { cx: X(p[0]).toFixed(1), cy: Y(p[1]).toFixed(1), r: 2.6, class: "fr", opacity: .45 })); g.text(X(.52), Y(.58), "perfect", "k halo", "end"); g.text(X(.73), Y(.09), "our model", "r halo", "end"); g.text(X(.75), Y(-.45) + 32, "how far the price really was (points)", "", "end"); g.text(X(-.43), 20, "how far the model moved", ""); g.title("Needed moves against the model's moves: the dots lie on a flat line");
  });
  chart("resultchart", 214, g => {
    const X = scale(-.24, .06, 6, g.W - 6), R = Q.results; g.line([[X(0), 22], [X(0), 184]], "ax"); g.text(X(0), 14, "0: no difference", "k", g.W < 500 ? "end" : "middle"); for (const v of [-.2, -.1, .05]) g.text(X(v), 206, fix(v, 2).replace(/^(?=\d)/, "+"), "", "middle"); g.text(6, 14, "← worse", "r"); g.text(g.W - 6, 14, "better →", "b", "end");
    R.forEach((r, i) => { const y = 62 + i * 54; g.text(6, y - 20, r.name, "k halo"); g.line([[X(r.lo), y], [X(r.hi), y]], r.hi < 0 ? "lr" : "li"); g.add("circle", { cx: X(r.mean), cy: y, r: 6, class: r.hi < 0 ? "fr" : "fi" }); g.text(X(r.lo) - 8 < 60 ? X(r.hi) + 10 : X(r.lo) - 8, y + 4, fix(r.mean, 3).replace(/^(?=\d)/, "+"), "halo", X(r.lo) - 8 < 60 ? "start" : "end"); }); g.title("Three results with 95% intervals");
  });
  chart("weightsmap", w => 7 * (w < 500 ? 20 : 24) + 26, g => {
    const parts = Q.weights, names = Object.keys(parts), n = parts[names[0]].length, left = g.W < 500 ? 74 : 150, cw = (g.W - left) / n, ch = g.W < 500 ? 20 : 24, top = Math.max(...names.flatMap(k => parts[k]));
    const plainName = { q_proj: ["questions (q)", "q"], k_proj: ["labels (k)", "k"], v_proj: ["messages (v)", "v"], o_proj: ["joining heads", "joining"], gate_proj: ["work: gate", "gate"], up_proj: ["work: widen", "widen"], down_proj: ["work: narrow", "narrow"] };
    names.forEach((k, r) => { g.text(left - 8, r * ch + ch * .68, plainName[k][g.W < 500 ? 1 : 0], "", "end"); parts[k].forEach((v, c) => { const e = g.add("rect", { x: (left + c * cw).toFixed(1), y: r * ch, width: (cw - 1).toFixed(1), height: ch - 1, class: "fb", opacity: (.06 + .94 * v / top).toFixed(3) }); const t = document.createElementNS(NS, "title"); t.textContent = `Layer ${c + 1}, ${plainName[k][0]}: moved ${pct(v, 2)}`; e.append(t); }); });
    g.text(left, 7 * ch + 18, "layer 1"); g.text(g.W, 7 * ch + 18, `layer ${n}, next to the answer`, "", "end"); g.title("How far each table of weights moved");
  });
  const sign4 = v => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(4);
  for (const u of Q.unscored) { const c = make("div", { class: "chart" }), d = make("div", {}, make("h5", {}, `${u.id}: ${u.name}`), make("p", {}, u.what), c, make("p", { class: "stamp" }, `gain ${sign4(u.gain[0])}, interval ${sign4(u.gain[1])} to ${sign4(u.gain[2])}`)); $("unscored").append(d); const ys = u.loss.map(p => p[1]), y0 = Math.min(...ys), y1 = Math.max(...ys); chart(c, 110, g => { const { X, Y, left } = plot(g, 0, u.steps, y0, y1, 34, 14, 10, 4); g.line([[left, g.H - 6], [g.W - 4, g.H - 6]], "ax"); g.text(left - 6, Y(y1) + 5, fix(y1, 2), "", "end"); g.text(left - 6, Y(y0) + 5, fix(y0, 2), "", "end"); g.line(u.loss.map(p => [X(p[0]), Y(p[1])]), "li thin"); g.title(`Training loss of ${u.id}`); }); }
}
