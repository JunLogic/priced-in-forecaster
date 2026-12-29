/* The tiny network, running inside the page. The same calculation as tiny_transformer.py, with the weights of the real run
   (each rounded to one of 255 steps so that the page stays small). Checked against the Python version by tests/test_learn_page.py. */
class TinyNet {
  constructor(shape, packed) {
    Object.assign(this, shape);            // symbols, width, heads, layers, longest
    const bytes = TinyNet.bytes(packed);
    const view = new DataView(bytes.buffer);
    let at = 0;
    const floats = n => { const a = new Float32Array(n); for (let i = 0; i < n; i++, at += 4) a[i] = view.getFloat32(at, true); return a; };
    const table = (rows, cols) => {        // one scale per row, then the rounded weights
      const scale = floats(rows), a = new Float32Array(rows * cols);
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) a[r * cols + c] = view.getInt8(at++) * scale[r];
      return a;
    };
    const d = this.width;
    this.letter = table(this.symbols, d);
    this.place = table(this.longest, d);
    this.layer = [];
    for (let l = 0; l < this.layers; l++) this.layer.push({
      norm1: [floats(d), floats(d)], q: table(d, d), k: table(d, d), v: table(d, d), join: table(d, d),
      norm2: [floats(d), floats(d)], widen: [table(4 * d, d), floats(4 * d)], narrow: [table(d, 4 * d), floats(d)]
    });
    this.norm = [floats(d), floats(d)];
    this.output = table(this.symbols, d);
  }
  static bytes(b64) {
    const s = atob(b64), a = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i);
    return a;
  }
  static times(m, x, rows, add) {          // table times column of numbers
    const cols = x.length, out = new Float32Array(rows);
    for (let r = 0, i = 0; r < rows; r++) { let s = 0; for (let c = 0; c < cols; c++) s += m[i++] * x[c]; out[r] = add ? s + add[r] : s; }
    return out;
  }
  static level(x, [size, shift]) {         // LayerNorm: mean 0, spread 1, then a learned size and shift
    const n = x.length; let m = 0, v = 0;
    for (const a of x) m += a; m /= n;
    for (const a of x) v += (a - m) * (a - m); v = Math.sqrt(v / n + 1e-5);
    return x.map((a, i) => (a - m) / v * size[i] + shift[i]);
  }
  start() { return { n: 0, seen: this.layer.map(() => ({ k: [], v: [] })), share: [] }; }
  /* Read one more symbol. Gives the score of every symbol as the next one, and notes who looked at whom. */
  read(state, symbol) {
    const d = this.width, H = this.heads, size = d / H, t = state.n++, look = [];
    let x = new Float32Array(d);
    for (let i = 0; i < d; i++) x[i] = this.letter[symbol * d + i] + this.place[t * d + i];
    this.layer.forEach((L, l) => {
      const a = TinyNet.level(x, L.norm1), past = state.seen[l];
      const q = TinyNet.times(L.q, a, d); past.k.push(TinyNet.times(L.k, a, d)); past.v.push(TinyNet.times(L.v, a, d));
      const mixed = new Float32Array(d), heads = [];
      for (let h = 0; h < H; h++) {
        const o = h * size, fit = past.k.map(k => { let s = 0; for (let i = o; i < o + size; i++) s += q[i] * k[i]; return s / Math.sqrt(size); });
        const share = TinyNet.shares(fit); heads.push(share);
        share.forEach((p, j) => { const v = past.v[j]; for (let i = o; i < o + size; i++) mixed[i] += p * v[i]; });
      }
      look.push(heads);
      const found = TinyNet.times(L.join, mixed, d); x = x.map((a, i) => a + found[i]);
      const wide = TinyNet.times(L.widen[0], TinyNet.level(x, L.norm2), 4 * d, L.widen[1]).map(a => a > 0 ? a : 0);
      const worked = TinyNet.times(L.narrow[0], wide, d, L.narrow[1]); x = x.map((a, i) => a + worked[i]);
    });
    state.share.push(look);
    return TinyNet.times(this.output, TinyNet.level(x, this.norm), this.symbols);
  }
  static shares(scores, temperature = 1) { // softmax: scores become shares that add up to 1
    let top = -Infinity; for (const s of scores) if (s > top) top = s;
    const e = Array.from(scores, s => Math.exp((s - top) / temperature)), sum = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / sum);
  }
}
if (typeof module !== "undefined") module.exports = TinyNet;
