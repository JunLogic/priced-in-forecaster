const D = JSON.parse(document.getElementById('data').textContent), $ = id => document.getElementById(id);
const pct = p => p == null ? 'no price' : p < .01 ? 'under 1%' : p > .99 ? 'over 99%' : Math.round(p * 100) + '%';
const pts = x => { const n = Math.round(Math.abs(x) * 100); return n + (n === 1 ? ' point' : ' points'); };
const M = ['January','February','March','April','May','June','July','August','September','October','November','December'];
const day = s => { const [, m, d] = s.split('-').map(Number); return d + ' ' + M[m - 1]; };
const el = (tag, attrs = {}, ...kids) => { const e = document.createElement(tag); for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v); e.append(...kids.filter(k => k != null)); return e; };
let q = 0, w = 0, ended = false, timer = null;
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

function draw() {
  const Q = D.questions[q], n = Q.dates.length, W = Math.max(300, $('chart').clientWidth), narrow = W < 620;
  const H = narrow ? 270 : 380, L = 42, R = narrow ? 88 : 140, T = 16, B = 34, x = k => L + (W - L - R) * k / n, y = p => T + (H - T - B) * (1 - p), s = [];
  const at = ended ? n - 1 : w;
  for (const p of [0, .25, .5, .75, 1]) s.push(`<line x1="${L}" x2="${W - R}" y1="${y(p)}" y2="${y(p)}" stroke="var(--rule)" ${p === .5 ? '' : 'stroke-dasharray="2 4"'}/><text x="${L - 7}" y="${y(p) + 4}" text-anchor="end">${p * 100}%</text>`);
  let last = -99; Q.dates.forEach((d, k) => { const m = d.slice(5, 7), px = x(k); if ((k === 0 || Q.dates[k - 1].slice(5, 7) !== m) && px - last > (narrow ? 34 : 42)) { s.push(`<text x="${px}" y="${H - 10}">${M[+m - 1].slice(0, 3)}</text><line x1="${px}" x2="${px}" y1="${H - B}" y2="${H - B + 5}" stroke="var(--dim)"/>`); last = px; } });
  if (at < n - 1) { const a = x(at) + 5; s.push(`<rect x="${a}" y="${T}" width="${W - R - a}" height="${H - T - B}" fill="var(--fog)"/>`); }
  const run = (v, to) => { let o = '', pen = false; for (let k = 0; k <= to; k++) { if (v[k] == null) { pen = false; continue; } o += (pen ? 'L' : 'M') + x(k).toFixed(1) + ' ' + y(v[k]).toFixed(1); pen = true; } return o; };
  const ks = [...Array(at + 1).keys()].filter(k => Q.low[k] != null);
  if (ks.length > 1) s.push(`<path d="M${ks.map(k => x(k).toFixed(1) + ' ' + y(Q.high[k]).toFixed(1)).join('L')}L${ks.reverse().map(k => x(k).toFixed(1) + ' ' + y(Q.low[k]).toFixed(1)).join('L')}Z" fill="var(--band)"/>`);
  s.push(`<path d="${run(Q.market, at)}" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linejoin="round"/><path d="${run(Q.ours, at)}" fill="none" stroke="var(--accent)" stroke-width="3.4" stroke-linejoin="round"/>`);
  let a = Q.ours[at], b = Q.market[at], ya = a == null ? null : y(a), yb = b == null ? null : y(b);
  for (const [p, yy, c, r] of [[b, yb, 'var(--ink)', 4], [a, ya, 'var(--accent)', 5.5]]) if (p != null) s.push(`<circle cx="${x(at)}" cy="${yy}" r="${r}" fill="${c}" stroke="var(--bg)" stroke-width="1.5"/>`);
  if (ya != null && yb != null && Math.abs(ya - yb) < 20) { const m = Math.min(Math.max((ya + yb) / 2, T + 10), H - B - 10), up = ya <= yb ? -10 : 10; ya = m + up; yb = m - up; }
  const lx = x(at) + 11;
  if (a != null) s.push(`<text class="lab o" x="${lx}" y="${ya + 5}">${narrow ? '' : 'We said '}${pct(a)}</text>`);
  if (b != null) s.push(`<text class="lab m" x="${lx}" y="${yb + 5}">${narrow ? '' : 'Market '}${pct(b)}</text>`);
  for (const j of Q.jumps) if (j.k <= at) s.push(`<g class="jump"><circle cx="${x(j.k)}" cy="${y(Q.ours[j.k])}" r="8" fill="none" stroke="var(--accent)" stroke-width="1.6"/></g>`);
  if (ended && Q.outcome != null) { const yy = y(Q.outcome), xx = x(n); s.push(`<line x1="${x(n - 1)}" x2="${xx}" y1="${yy}" y2="${yy}" stroke="var(--ink)" stroke-width="1" stroke-dasharray="3 3"/><rect x="${xx - 6}" y="${yy - 6}" width="12" height="12" fill="var(--ink)"/><text class="lab m" x="${xx + 11}" y="${yy + (Q.outcome ? 26 : -14)}">${Q.outcome ? 'It happened' : 'It did not'}</text>`); }
  $('chart').innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Our line and the market's line up to ${day(Q.dates[at])}">${s.join('')}</svg>`;
}
function known() {
  const Q = D.questions[q], k = w, ul = $('news'), prev = new Set(k ? Q.news[k - 1].map(x => x.url) : []);
  $('date').textContent = day(Q.dates[k]); $('ours').textContent = pct(Q.ours[k]); $('mkt').textContent = pct(Q.market[k]);
  $('left').textContent = Math.round((Date.parse(Q.deadline) - Date.parse(Q.dates[k])) / 864e5) + ' days before the deadline';
  $('week').setAttribute('aria-valuetext', `${day(Q.dates[k])}: we said ${pct(Q.ours[k])}, the market said ${pct(Q.market[k])}`);
  ul.replaceChildren(...Q.news[k].map(x => { const c = x.up + x.down, up = x.up >= x.down;
    return el('li', {class: c ? 'used' : null}, el('a', {href: x.url, rel: 'noopener noreferrer', target: '_blank'}, x.title),
      el('small', {}, `${x.site.replace(/:\d+$/, '')}, ${day(x.date)}${k && !prev.has(x.url) ? ', first shown this week' : ''}`, c ? el('b', {}, `. ${up ? '▲ up' : '▼ down'}, said ${c} of ${D.samples} answers`) : '')); }));
  $('nonews').hidden = Q.news[k].length > 0;
  $('rate').textContent = `Of similar questions settled before this date, ${pct(Q.starting_rate[k])} ended in YES.`;
  $('related').replaceChildren(...Q.related[k].map(r => el('li', {}, `${pct(r.price)}: ${r.question}`))); $('norel').hidden = Q.related[k].length > 0;
  $('said').textContent = Q.reasoning[k] ? '“' + Q.reasoning[k] + '”' : '';
  const j = Q.jumps.find(j => j.k === k), t = $('test'); t.hidden = !j; if (j) t.textContent = j.text;
}
function show() {
  const Q = D.questions[q], n = Q.dates.length;
  $('week').max = n - 1; $('week').value = w; known(); draw();
  const atEnd = w === n - 1; $('reveal').hidden = !atEnd || ended; $('hint').hidden = atEnd || ended; $('ending').hidden = !ended;
  $('play').textContent = timer ? 'Pause' : atEnd ? 'Play again' : 'Play';
  if (ended) { $('verdict').textContent = Q.verdict; $('after').replaceChildren(...Q.after.map(t => el('p', {}, t))); }
  history.replaceState(null, '', `#${q + 1}-${w + 1}${ended ? '-end' : ''}`);
}
function stop() { clearInterval(timer); timer = null; }
function pick(i, week = 0, end = false) {
  stop(); q = i; w = week; ended = end; const Q = D.questions[q];
  $('title').textContent = Q.title; $('about').textContent = Q.about; $('exact').textContent = Q.question; $('rules').textContent = Q.rules;
  document.querySelectorAll('input[name=q]')[i].checked = true; show();
}
$('week').addEventListener('input', e => { stop(); w = +e.target.value; ended = false; show(); });
$('play').addEventListener('click', () => { const n = D.questions[q].dates.length; if (timer) { stop(); show(); return; } if (w === n - 1) { w = 0; ended = false; }
  timer = setInterval(() => { if (w >= n - 1) stop(); else w++; show(); }, calm ? 1400 : Math.max(260, Math.min(650, 14000 / n))); show(); });
$('reveal').addEventListener('click', () => { ended = true; show(); $('ending').focus({preventScroll: true}); });
document.querySelectorAll('input[name=q]').forEach((r, i) => r.addEventListener('change', () => pick(i)));
$('next').addEventListener('click', () => { pick((q + 1) % D.questions.length); $('scene').scrollIntoView({behavior: calm ? 'auto' : 'smooth'}); });
addEventListener('resize', draw);
{ const m = /^#(\d+)-(\d+)(-end)?$/.exec(location.hash), i = m ? Math.min(D.questions.length, Math.max(1, +m[1])) - 1 : 0; pick(i, m ? Math.min(D.questions[i].dates.length, Math.max(1, +m[2])) - 1 : D.start, !!(m && m[3])); }
