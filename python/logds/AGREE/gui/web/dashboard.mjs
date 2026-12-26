// dashboard.mjs - the training dashboard, organised like TensorBoard: runs on the left (shown or hidden, one colour each), one card per scalar grouped by its prefix, with smoothing, a shared
// horizontal axis (step, relative time, wall time), a logarithmic scale and a hover that reads every card at the same position; histograms of the tracked tensors over the steps.
// A run is {name, points: [{wall, step, tag, value}], tensors: {name: [{step, shape, data}]}}; it is saved as CSV (run,wall_time,step,tag,value) and read back.
const NS = 'http://www.w3.org/2000/svg', SLOTS = 8;
const el = (t, a = {}, ...k) => { const e = document.createElementNS(NS, t); for (const [n, v] of Object.entries(a)) e.setAttribute(n, v); e.append(...k); return e; };
const h = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k); return e; };
export const fmt = v => v === null || v === undefined ? 'not finite' : v === 0 ? '0' : Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3 ? v.toExponential(2) : String(+v.toPrecision(4));
// exponential moving average with the start-up bias removed (TensorBoard's): weight 0 = the raw values
export function smooth(values, weight) { let last = 0, n = 0; return values.map(v => { if (v === null) return null; last = last * weight + (1 - weight) * v; n++; return weight === 0 ? v : last / (1 - weight ** n); }); }
const quote = s => /[",\n]/.test(s) ? '"' + s.replaceAll('"', '""') + '"' : s;
export function toCsv(runs) { return 'run,wall_time,step,tag,value\n' + runs.flatMap(r => r.points.map(p => [quote(r.name), p.wall.toFixed(3), p.step, quote(p.tag), p.value === null ? '' : p.value].join(','))).join('\n') + '\n'; }
export function fromCsv(text) {
  const rows = text.trim().split(/\r?\n/).map(l => [...l.matchAll(/("(?:[^"]|"")*"|[^,]*)(,|$)/g)].slice(0, 5).map(m => m[1].startsWith('"') ? m[1].slice(1, -1).replaceAll('""', '"') : m[1]));
  if (rows.shift()?.join() !== 'run,wall_time,step,tag,value') throw new Error('Not a saved run: the first line must be run,wall_time,step,tag,value'); const by = new Map();
  for (const [run, wall, step, tag, value] of rows) { if (!by.has(run)) by.set(run, { name: run, points: [], tensors: {} }); by.get(run).points.push({ wall: +wall, step: +step, tag, value: value === '' ? null : +value }); }
  return [...by.values()];
}
function ticks(lo, hi, n) { const s = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(s)), k = [1, 2, 5, 10].find(m => m * p >= s) * p, r = []; for (let v = Math.ceil(lo / k) * k; v <= hi + k * 1e-9; v += k) r.push(Math.abs(v) < k * 1e-9 ? 0 : v); return r; }

export class Dashboard {
  constructor(root, log) {
    this.root = root; this.log = log; this.runs = []; this.o = { weight: .6, axis: 'step', logy: false, find: '' }; this.closed = new Set(); this.at = null; this.table = false; this.wide = null;
    this.side = h('aside'); this.main = h('div', { className: 'cards' }); this.tip = h('div', { className: 'chart-tip', hidden: true }); root.append(this.side, this.main, this.tip); this.controls(); this.draw();
    new ResizeObserver(() => this.later()).observe(this.main);
  }
  // ---- runs
  start(name) { let n = name, k = 1; while (this.runs.some(r => r.name === n)) n = `${name} ${++k}`; const r = { name: n, points: [], tensors: {}, live: true }; this.add(r); return r; }
  add(r) { this.runs.push(r); this.show(r, true); this.later(); }
  show(r, on) { if (!on) { r.slot = null; return; } const used = new Set(this.runs.map(x => x.slot)); for (let s = 1; s <= SLOTS; s++) if (!used.has(s)) { r.slot = s; return; } r.slot = null; this.log(`${r.name} is not shown: hide another run first (${SLOTS} at a time)`); }
  step(r, e) {
    const wall = Date.now() / 1000, put = (tag, value) => r.points.push({ wall, step: e.step, tag, value });
    for (const [n, v] of Object.entries(e.values)) put('loss/' + n, v);
    e.norms.forEach((v, i) => put('gradient norm/' + (e.optimizers?.[i] ?? 'optimizer'), v));
    for (const [n, t] of Object.entries(e.tracked)) (r.tensors[n] ??= []).push({ step: e.step, shape: t.shape, data: t.data }); this.later();
  }
  later() { if (!this.queued) { this.queued = true; setTimeout(() => { this.queued = false; const t = performance.now(); this.draw(); this.pause = Math.min(1500, 4 * (performance.now() - t)); }, this.runs.some(r => r.live) ? Math.max(120, this.pause || 0) : 0); } }   // while a run is live, drawing never takes more than a fifth of the time

  // ---- controls
  controls() {
    const o = this.o, set = f => () => { f(); this.later(); };
    const w = h('input', { type: 'range', min: 0, max: .99, step: .01, value: o.weight }), wv = h('output', { textContent: o.weight.toFixed(2) }); w.oninput = set(() => { o.weight = +w.value; wv.textContent = o.weight.toFixed(2); });
    const ax = h('select', {}, ...[['step', 'Step'], ['relative', 'Relative time'], ['wall', 'Wall time']].map(([v, t]) => h('option', { value: v, textContent: t }))); ax.onchange = set(() => { o.axis = ax.value; });
    const lg = h('input', { type: 'checkbox' }); lg.onchange = set(() => { o.logy = lg.checked; }); const tb = h('input', { type: 'checkbox' }); tb.onchange = set(() => { this.table = tb.checked; });
    const find = h('input', { type: 'search', placeholder: 'Find a scalar' }); find.oninput = set(() => { o.find = find.value.toLowerCase(); });
    const file = h('input', { type: 'file', accept: '.csv', multiple: true, hidden: true }); file.onchange = async () => { for (const f of file.files) try { for (const r of fromCsv(await f.text())) { const n = this.runs.some(x => x.name === r.name) ? `${r.name} (${f.name})` : r.name; this.add({ ...r, name: n }); } } catch (e) { this.log(`${f.name}: ${e.message}`, true); } file.value = ''; };
    this.list = h('div', { className: 'runs' }); this.saveButton = h('button', { textContent: 'Save shown runs', onclick: () => { const a = h('a', { href: URL.createObjectURL(new Blob([toCsv(this.shown())], { type: 'text/csv' })), download: 'runs.csv' }); a.click(); } });
    this.side.append(find, h('label', {}, 'Smoothing ', wv, w), h('label', {}, 'Horizontal axis', ax), h('label', {}, lg, ' Logarithmic values'), h('label', {}, tb, ' Latest values as a table'), h('h3', { textContent: 'Runs' }), this.list, h('div', { className: 'row' }, this.saveButton, h('button', { textContent: 'Load runs', onclick: () => file.click() })), file);
  }
  shown() { return this.runs.filter(r => r.slot); }
  x(r, p) { return this.o.axis === 'step' ? p.step : this.o.axis === 'wall' ? p.wall : p.wall - r.points[0].wall; }
  xText(v) { return this.o.axis === 'step' ? String(Math.round(v)) : this.o.axis === 'wall' ? new Date(v * 1000).toLocaleTimeString() : `${+v.toPrecision(3)} s`; }

  // ---- drawing
  draw() {
    this.list.replaceChildren(...this.runs.map(r => { const c = h('input', { type: 'checkbox', checked: !!r.slot }); c.onchange = () => { this.show(r, c.checked); this.later(); }; const sw = h('i', { className: 'swatch' }); if (r.slot) sw.style.background = `var(--s${r.slot})`;
      return h('div', { className: 'row' }, h('label', {}, c, sw, h('span', { textContent: r.name + (r.live ? ' (running)' : '') })), h('button', { textContent: 'Remove', disabled: !!r.live, onclick: () => { this.runs = this.runs.filter(x => x !== r); this.later(); } })); }));
    this.saveButton.disabled = !this.shown().length; const runs = this.shown(), scroll = this.main.scrollTop;
    if (!this.root.offsetParent) return;
    if (!runs.length) { this.main.replaceChildren(h('p', { className: 'empty', textContent: this.runs.length ? 'Every run is hidden: tick one on the left.' : 'No runs yet. Press Run to train the model, or load saved runs.' })); return; }
    const tags = [...new Set(runs.flatMap(r => r.points.map(p => p.tag)))].filter(t => t.toLowerCase().includes(this.o.find)), groups = Map.groupBy(tags, t => t.split('/')[0]), out = []; this.charts = [];
    const group = (name, n, make) => { const open = !this.closed.has(name), b = h('button', { className: 'group', textContent: `${name} (${n})`, onclick: () => { open ? this.closed.add(name) : this.closed.delete(name); this.later(); } }); b.setAttribute('aria-expanded', open); out.push(b); if (open) { const g = h('div', { className: 'grid' }); out.push(g); g.append(...make()); } };
    if (this.table) out.push(this.latest(runs, tags));
    for (const [g, l] of groups) group(g, l.length, () => l.map(t => this.card(t, runs)));
    const hist = runs.flatMap(r => Object.keys(r.tensors).filter(n => n.toLowerCase().includes(this.o.find)).map(n => [r, n])); if (hist.length) group('histograms', hist.length, () => hist.map(([r, n]) => this.histogram(r, n)));
    this.main.replaceChildren(...out); this.main.scrollTop = scroll; if (this.at !== null) this.hover(this.at, null);
  }
  latest(runs, tags) {
    const t = h('table', { className: 'boxed' }, h('tr', {}, h('th', { textContent: 'Scalar' }), ...runs.map(r => h('th', { textContent: r.name })))); for (const g of tags) t.append(h('tr', {}, h('td', { textContent: g }), ...runs.map(r => { const p = r.points.filter(p => p.tag === g).at(-1); return h('td', { textContent: p ? `${fmt(p.value)} at step ${p.step}` : '' }); }))); return h('div', { className: 'tablewrap' }, t);
  }
  frame(title, key) {
    const wide = this.wide === key, card = h('div', { className: 'card' + (wide ? ' wide' : '') }, h('div', { className: 'row' }, h('h4', { textContent: title }), h('button', { textContent: wide ? 'Smaller' : 'Larger', onclick: () => { this.wide = wide ? null : key; this.later(); } })));
    const avail = Math.max(260, this.main.clientWidth - 32), cols = Math.max(1, Math.floor((avail + 12) / 372)); return { card, W: Math.floor(wide ? avail : (avail - 12 * (cols - 1)) / cols) - 26, H: wide ? 380 : 200 };
  }
  card(tag, runs) {
    const { card, W, H } = this.frame(tag.split('/').slice(1).join('/'), tag), L = 54, R = 10, T = 8, B = 24, log = this.o.logy;
    const series = runs.map(r => { const p = r.points.filter(p => p.tag === tag), raw = p.map(p => p.value === null || log && p.value <= 0 ? null : p.value); return { r, xs: p.map(q => this.x(r, q)), steps: p.map(q => q.step), raw, y: smooth(raw, this.o.weight) }; }).filter(s => s.xs.length);
    const ys = series.flatMap(s => s.raw).filter(v => v !== null), xs = series.flatMap(s => s.xs), svg = el('svg', { width: W, height: H, role: 'img', 'aria-label': `${tag} over the training` }); card.append(svg);
    if (!ys.length) { card.append(h('p', { className: 'empty', textContent: log ? 'No positive value to show on a logarithmic scale.' : 'No finite value.' })); return card; }
    const f = v => log ? Math.log10(v) : v; let lo = f(Math.min(...ys)), hi = f(Math.max(...ys)); if (!(hi > lo)) { const d = Math.abs(hi) * .1 || .5; lo -= d; hi += d; } const pad = (hi - lo) * .05; lo -= pad; hi += pad; let a = Math.min(...xs), b = Math.max(...xs); if (!(b > a)) b = a + 1;
    const X = v => L + (W - L - R) * (v - a) / (b - a), Y = v => T + (H - T - B) * (1 - (f(v) - lo) / (hi - lo));
    const yt = log ? (hi - lo >= 1 ? ticks(Math.ceil(lo), Math.floor(hi), 4).filter(Number.isInteger) : ticks(lo, hi, 3)) : ticks(lo, hi, 4);
    for (const v of yt) { const y = T + (H - T - B) * (1 - (v - lo) / (hi - lo)); const t = el('text', { x: L - 6, y: y + 4, 'text-anchor': 'end' }); t.textContent = fmt(log ? 10 ** v : v); svg.append(el('line', { x1: L, x2: W - R, y1: y, y2: y, class: 'gridline' }), t); }
    for (const v of ticks(a, b, Math.max(2, Math.floor(W / 110)))) { if (this.o.axis === 'step' && !Number.isInteger(v)) continue; const t = el('text', { x: X(v), y: H - 7, 'text-anchor': X(v) > W - 30 ? 'end' : 'middle' }); t.textContent = this.xText(v); svg.append(t); } svg.append(el('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, class: 'axis' }));
    const path = (s, ys) => { let d = '', on = false; const every = Math.max(1, Math.floor(ys.length / (2 * W))); ys.forEach((v, i) => { if (i % every && i + 1 !== ys.length) return; if (v === null) { on = false; return; } d += `${on ? 'L' : 'M'}${X(s.xs[i]).toFixed(1)},${Y(v).toFixed(1)}`; on = true; }); return d; };
    for (const s of series) { const c = `var(--s${s.r.slot})`; if (this.o.weight > 0) svg.append(el('path', { d: path(s, s.raw), class: 'raw', stroke: c })); svg.append(el('path', { d: path(s, s.y), class: 'curve', stroke: c })); if (s.xs.length === 1 && s.y[0] !== null) svg.append(el('circle', { cx: X(s.xs[0]), cy: Y(s.y[0]), r: 4, fill: c })); }
    const cross = el('line', { y1: T, y2: H - B, class: 'cross', visibility: 'hidden' }), dots = el('g'); svg.append(cross, dots); const ch = { tag, series, X, Y, a, b, cross, dots }; this.charts.push(ch);
    svg.onpointermove = e => { const x = e.clientX - svg.getBoundingClientRect().left; this.hover(a + (b - a) * Math.min(1, Math.max(0, (x - L) / (W - L - R))), { ch, e }); }; svg.onpointerleave = () => { this.at = null; this.tip.hidden = true; for (const c of this.charts) { c.cross.setAttribute('visibility', 'hidden'); c.dots.replaceChildren(); } }; return card;
  }
  hover(v, src) {                                                        // the same position in every card
    this.at = v;
    for (const c of this.charts) {
      c.near = c.series.map(s => { let k = 0; s.xs.forEach((x, i) => { if (Math.abs(x - v) < Math.abs(s.xs[k] - v)) k = i; }); return { s, k }; }); const best = c.near.reduce((m, n) => Math.abs(n.s.xs[n.k] - v) < Math.abs(m.s.xs[m.k] - v) ? n : m, c.near[0]); if (!best) continue; const x = c.X(best.s.xs[best.k]);
      c.cross.setAttribute('x1', x); c.cross.setAttribute('x2', x); c.cross.setAttribute('visibility', 'visible'); c.dots.replaceChildren(...c.near.filter(({ s, k }) => s.y[k] !== null).map(({ s, k }) => el('circle', { cx: c.X(s.xs[k]), cy: c.Y(s.y[k]), r: 4, fill: `var(--s${s.r.slot})`, class: 'dot' })));
    }
    if (!src) return; const { ch, e } = src;
    this.tip.replaceChildren(h('table', {}, h('tr', {}, ...['Run', 'Smoothed', 'Value', 'Step', 'Time'].map(t => h('th', { textContent: t }))), ...ch.near.map(({ s, k }) => { const i = h('i', { className: 'swatch' }); i.style.background = `var(--s${s.r.slot})`; const p = s.r.points.filter(p => p.tag === ch.tag)[k]; return h('tr', {}, h('td', {}, i, s.r.name), h('td', { textContent: fmt(s.y[k]) }), h('td', { textContent: fmt(p.value) }), h('td', { textContent: s.steps[k] }), h('td', { textContent: `${(p.wall - s.r.points[0].wall).toFixed(1)} s` })); })));
    this.tip.hidden = false; const r = this.tip.getBoundingClientRect(); this.tip.style.left = Math.max(8, Math.min(e.clientX + 16, innerWidth - r.width - 8)) + 'px'; this.tip.style.top = Math.max(8, Math.min(e.clientY + 16, innerHeight - r.height - 8)) + 'px';
  }
  histogram(r, name) {                                                   // one ridge per step, the latest in front (TensorBoard's offset view)
    const { card, W, H } = this.frame(name, `h/${r.name}/${name}`), all = r.tensors[name], n = Math.min(all.length, 16), pick = Array.from({ length: n }, (_, i) => all[Math.round(i * (all.length - 1) / Math.max(1, n - 1))]), bins = 30, svg = el('svg', { width: W, height: H, role: 'img', 'aria-label': `distribution of ${name} over the steps` });
    card.querySelector('h4').append(h('small', { textContent: ` ${r.name}` })); card.append(svg); const vals = pick.flatMap(t => t.data).filter(v => v !== null); if (!vals.length) return card; let lo = vals[0], hi = vals[0]; for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; } if (!(hi > lo)) { lo -= .5; hi += .5; }
    const L = 10, R = 46, T = 46, B = 24, count = pick.map(t => { const c = Array(bins).fill(0); for (const v of t.data) if (v !== null) c[Math.min(bins - 1, Math.floor((v - lo) / (hi - lo) * bins))]++; return c; }), top = Math.max(1, ...count.flat()), X = i => L + (W - L - R) * i / bins;
    pick.forEach((t, k) => { const y = T + (H - T - B) * (n < 2 ? 1 : k / (n - 1)); let d = `M${X(0)},${y}`; count[k].forEach((c, i) => { d += `L${X(i + .5).toFixed(1)},${(y - 40 * c / top).toFixed(1)}`; }); const p = el('path', { d: d + `L${X(bins)},${y}Z`, fill: `var(--s${r.slot})`, class: 'ridge', 'fill-opacity': .25 + .65 * (k + 1) / n }), x = el('title'); x.textContent = `step ${t.step}: ${t.data.length} cells, ${fmt(Math.min(...t.data))} to ${fmt(Math.max(...t.data))}`; p.append(x); svg.append(p); if (k === 0 || k === n - 1) { const s = el('text', { x: W - R + 6, y: y + 4 }); s.textContent = t.step; svg.append(s); } });
    for (const v of ticks(lo, hi, 4)) { const t = el('text', { x: L + (W - L - R) * (v - lo) / (hi - lo), y: H - 7, 'text-anchor': 'middle' }); t.textContent = fmt(v); svg.append(t); } return card;
  }
}
