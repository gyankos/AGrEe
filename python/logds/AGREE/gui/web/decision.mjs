// decision.mjs - the Decision model tab: gate, gateway, student and experts drawn as the owner's TikZ figure draws a network: layered left to right, tensors as icons of their rank with name and
// shape underneath, operators as green boxes with their hyperparameters, transformations as dashed blue arrows, branches in orange, annotations over the arrows. Data: export_decision.py. Under it, the training: training.py runs the project's pipeline (agree_pipeline.py) and this follows its steps and scores.
const NS = 'http://www.w3.org/2000/svg', el = (t, a = {}, text) => { const e = document.createElementNS(NS, t); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); if (text !== undefined) e.textContent = text; return e; };
const h = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k); return e; };
const U = 56;                                                             // one centimetre of the figure
function icon(rank) {                                                     // \drawscalar, \drawvector, \drawmatrix, \drawtensorthree and the block forms of higher ranks
  const g = el('g'), r = (x, y, w, hh, fill, a = {}) => el('rect', { x: x * U, y: y * U, width: w * U, height: hh * U, fill, stroke: '#111', 'stroke-width': 1.2, ...a }), line = (x1, y1, x2, y2) => el('line', { x1: x1 * U, y1: y1 * U, x2: x2 * U, y2: y2 * U, stroke: '#000', 'stroke-opacity': .3 });
  if (rank <= 2) { g.append(r(-.5, -.5, 1, 1, ['#f2f2ff', '#e6e6ff', '#d9d9ff'][rank])); if (rank >= 1) for (const x of [-.3, -.1, .1, .3]) { g.append(line(x, -.5, x, .5)); if (rank === 2) g.append(line(-.5, x, .5, x)); } return g; }
  if (rank === 3) { for (const z of [3, 2, 1, 0]) g.append(r(-.35 + z * .06, -.35 - z * .06, .7, .7, '#d9d9ff', { 'fill-opacity': .85 })); return g; }
  g.append(r(-.5, -.5, 1, 1, '#f9f9f9', { 'stroke-dasharray': '5 3' })); const cols = rank === 4 ? 4 : 3, rows = rank === 4 ? 1 : 3, fill = ['#ecccdd', '#cce6e6', '#ffe6cc', '#ffcccc'][Math.min(3, rank - 4)]; for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) for (const z of [2, 1, 0]) g.append(r(-.44 + i * (.9 / cols) + z * .02, (rows === 1 ? -.1 : -.44 + j * .3) - z * .02, .8 / cols - .06, .18, fill, { 'stroke-width': .7 })); return g;
}
const value = v => v === null || v === undefined ? 'not in the files' : Array.isArray(v) ? v.join(', ') : typeof v === 'object' ? Object.entries(v).filter(([, x]) => x !== null).map(([k, x]) => `${k} ${value(x)}`).join(', ') : typeof v === 'number' && Math.abs(v) >= 1e6 ? v.toExponential(0) : String(v);
export class Decision {
  constructor(o) {                                                          // root, ask, choose, graphviz, log, machine(): the refined machine file the runs use, or ''
    Object.assign(this, o); this.files = {}; this.pic = h('div', { className: 'tikz' }); this.side = h('aside'); this.train = h('div', { className: 'training' }); this.root.append(h('div', { className: 'dmain' }, this.pic, this.train), this.side);
    this.fitted = []; this.events = []; this.next = 0; this.state = 'idle'; this.use = ''; this.o = { source: 'small', table: '', gate: false, seed: 7 };
  }
  async open() { await this.follow(); if (!this.loaded) await this.load(); }
  async load() {
    const a = await this.ask({ cmd: 'decision', ...this.files }); this.controls(a); if (!a.ok) return; this.loaded = true; this.g = a.graph; await this.draw();
  }
  show(m) { this.shown = m.name; this.files = { student: m.env.LOGDS_STUDENT, gateway: m.env.LOGDS_GATEWAY, experts: m.env.LOGDS_EXPERTS }; return this.load(); }

  // ---- training
  async follow() {                                                          // what happened since the last look; again in a second while a training runs, also one started before the page was opened
    clearTimeout(this.timer); const a = await (await fetch('/api/train?from=' + this.next)).json(), was = this.state;
    if (a.next < this.next || a.folder !== this.folder) { this.events = []; this.next = 0; this.folder = a.folder; if (a.next) return this.follow(); }
    this.events.push(...a.events); this.next = a.next; this.state = a.state; this.error = a.error; this.fitted = a.fitted;
    if (was === 'running' && a.state !== 'running') { this.log(a.state === 'done' ? 'the decision model is trained' : `training the decision model: ${a.error || 'stopped'}`, a.state === 'failed'); if (a.state === 'done' && a.fitted[0]) { this.use = a.fitted[0].path; await this.show(a.fitted[0]); } }
    this.panel(); if (a.state === 'running') this.timer = setTimeout(() => this.follow(), 1000);
  }
  async start() {
    const table = this.o.source === 'table'; if (table && !this.o.table) { this.message = 'Choose the route table first.'; return this.panel(); }
    const a = await (await fetch('/api/train', { method: 'POST', body: JSON.stringify({ table: table ? this.o.table : '', size: table ? '' : this.o.source, gate: this.o.gate, seed: this.o.seed, machine: table ? '' : this.machine() }) })).json();
    this.message = a.ok ? '' : a.error; if (!a.ok) { this.log(a.error, true); return this.panel(); } this.events = []; this.next = 0; this.folder = null; this.log('training of the decision model started'); await this.follow();
  }
  async stop() { await fetch('/api/train/stop', { method: 'POST', body: '{}' }); await this.follow(); }
  panel() {
    const running = this.state === 'running', o = this.o, time = s => s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;
    const source = h('select', { disabled: running }, ...[['small', 'Measure here: small (about 100 small queries)'], ['medium', 'Measure here: medium (about 350 queries)'], ['full', 'Measure here: full (about 780 queries, hours)'], ['table', 'Use a route table measured earlier']].map(([value, textContent]) => h('option', { value, textContent, selected: value === o.source })));
    source.setAttribute('aria-label', 'where the times come from'); source.onchange = () => { o.source = source.value; this.panel(); };
    const gate = h('input', { type: 'checkbox', checked: o.gate, disabled: running, onchange: () => { o.gate = gate.checked; } }), row = [h('strong', { textContent: 'Train it on this computer' }), source];
    if (o.source === 'table') row.push(h('button', { textContent: o.table ? o.table.split('/').pop() : 'Choose the table…', disabled: running, onclick: () => this.choose(p => { o.table = p; this.message = ''; this.panel(); }) }));
    const gl = h('label', {}, gate, ' also the gate'); gl.title = 'Its labels are measured too, about 5000 more timings. Without it the built-in gate stays in use.';
    row.push(gl, h('span', { className: 'grow' }), h('button', { className: running ? '' : 'primary', textContent: running ? 'Stop' : 'Train', onclick: () => running ? this.stop() : this.start() }));
    const steps = new Map(); let scores = null; for (const e of this.events) { if (e.event === 'step') steps.set(e.name, { ...steps.get(e.name), ...e }); else if (e.event === 'progress') Object.assign(steps.get(e.name) || {}, { n: e.n, total: e.total, spent: e.seconds, first: steps.get(e.name)?.first ?? e.n - 1 }); else if (e.event === 'scores') scores = e; }
    const list = h('ol', { className: 'steps' }, ...[...steps.values()].map(s => {
      const live = s.state === 'running' && running, state = live ? 'running' : s.state === 'running' ? 'stopped' : s.state, left = live && s.total && s.n > s.first ? s.spent / (s.n - s.first) * (s.total - s.n) : null;
      const li = h('li', { className: state }, h('span', { textContent: s.title }), h('span', { className: 'hint', textContent: { done: time(s.seconds || 0), kept: 'kept from before', failed: 'failed', stopped: 'stopped', running: s.total ? `${s.n || 0} of ${s.total}${left !== null ? `, about ${time(left)} left` : ''}` : 'running' }[state] + (live ? ` on core ${s.core}` : '') }));
      if (live && s.total) { const p = h('progress', { max: s.total, value: s.n || 0 }); p.setAttribute('aria-label', s.title); li.append(p); } return li;
    }));
    const text = this.message || (this.state === 'failed' ? this.error : this.state === 'stopped' ? 'Stopped. What was measured is kept: the same training continues from there.' : ''); scores ??= this.fitted.find(m => m.name === this.shown)?.scores;
    this.train.replaceChildren(h('div', { className: 'row' }, ...row), ...(text ? [h('p', { className: this.state === 'failed' || this.message ? 'message' : 'hint', textContent: text })] : []), ...(steps.size ? [list] : [h('p', { className: 'hint', textContent: 'Times every applicable route on a set of queries, one at a time on the timing core, then fits cost models, experts, students and gateway to the times on another core, and scores them on queries they have not seen.' })]), ...(scores ? [this.scores(scores)] : []));
  }
  scores(m) {
    const t = h('table', {}, h('tr', {}, ...['Who chooses the route', 'Total time, best routes = 1', 'Average ratio to the best', 'Within 5% of the best'].map(x => h('th', { textContent: x })))), x2 = v => `${v.toFixed(2)}×`;
    const line = (name, r, cls = '') => r && t.append(h('tr', { className: cls }, ...[name, x2(r.picked_ms / r.oracle_ms), x2(r.mean_ratio), `${r.within5.toFixed(0)}%`].map(x => h('td', { textContent: x })))), find = (l, k) => (l || []).find(r => r.level.startsWith(k));
    for (const [k, name] of [['fwd', 'Forward'], ['bwd', 'Backward']]) { const l = m['student_' + k]; if (!l) continue; t.append(h('tr', { className: 'group' }, h('td', { colSpan: 4, textContent: `${name} (${l[0]?.n ?? 0} held-out cases)` })));
      line('Always the same route', find(l, 'constant')); line('Fitted cost models', find(l, 'L0')); line('Experts asked about every route', find(l, 'teacher')); line('Student, then experts (what runs use)', find(l, 'cascade'), 'all'); }
    const g = ['fwd', 'bwd'].filter(k => m['gateway_' + k]).map(k => `${k === 'fwd' ? 'forward' : 'backward'} ${m['gateway_' + k].geomean_ratio.toFixed(2)}× the best on ${m['gateway_' + k].n} cases`); const box = h('div', { className: 'fitrows' }, h('h3', { textContent: 'On queries it has not seen' }), t); if (g.length) box.append(h('p', { className: 'hint', textContent: `Gateway, small queries: ${g.join(', ')} (geometric mean).` })); return box;
  }
  controls(a) {
    const pick = (k, t) => h('div', { className: 'row' }, h('span', { textContent: this.files[k] ? this.files[k].split('/').pop() : t }), h('button', { textContent: 'Open…', onclick: () => this.choose(p => { this.files[k] = p; this.load(); }) })); this.about = h('div');
    const models = h('select', {}, h('option', { value: '', textContent: 'The built-in model' }), ...this.fitted.map(m => h('option', { value: m.path, textContent: m.name, selected: m.path === this.use }))); models.setAttribute('aria-label', 'decision model of the runs'); models.onchange = () => { this.use = models.value; const m = this.fitted.find(m => m.path === this.use); this.log(`runs use ${m ? 'the decision model ' + m.name : 'the built-in decision model'}`); if (m) this.show(m).then(() => this.panel()); };
    this.side.replaceChildren(h('h2', { textContent: 'Decision model' }), h('p', { className: a.ok ? 'hint' : 'message', textContent: a.ok ? (a.fixture ? 'The student shown is the small test fixture of the repository: open the trained files to see the real sizes.' : '') : a.error }), h('label', { className: 'stack' }, 'Runs use', models), h('h3', { textContent: 'Files shown' }), pick('student', 'Student file'), pick('gateway', 'Gateway file'), pick('experts', 'Experts file'), this.about);
  }
  async draw() {
    const { nodes, edges } = this.g, id = new Map(nodes.map((n, i) => [n.id, 'n' + i])), box = n => { const l = this.label(n); return { l, w: Math.max(124, 7.4 * Math.max(...l.title.map(x => x.length)) + 24, 6.8 * Math.max(0, ...l.lines.map(x => x.length)) + 24), hh: 20 + 17 * l.title.length + 14 * l.lines.length }; }, B = new Map(nodes.map(n => [n.id, n.kind === 'operator' ? box(n) : { w: 104, hh: 104 }]));
    let d = 'digraph{rankdir=LR;nodesep=.35;ranksep=.55;node[shape=box,fixedsize=true];'; for (const n of nodes) d += `${id.get(n.id)}[width=${B.get(n.id).w / 72},height=${B.get(n.id).hh / 72}];`; edges.forEach((e, i) => { d += `${id.get(e.from)}->${id.get(e.to)}[id=e${i}${e.note ? `,label=${JSON.stringify(e.note)},fontname=Courier,fontsize=11` : ''}];`; });
    const j = (await this.graphviz()).renderJSON(d + '}'), [, , W, H] = j.bb.split(',').map(Number), at = new Map(j.objects.filter(o => o.pos).map(o => { const [x, y] = o.pos.split(',').map(Number); return [o.name, [x, H - y]]; })), P = n => at.get(id.get(n));
    const svg = el('svg', { viewBox: `-10 -24 ${W + 20} ${H + 40}`, width: W + 20, height: H + 40, role: 'img', 'aria-label': 'the decision model' }), defs = el('defs'); svg.append(defs); for (const [k, c] of [['arrow', '#4d4d4d'], ['transform', '#4d4dff'], ['branch', '#cc6600']]) { const m = el('marker', { id: 'a-' + k, viewBox: '0 0 10 8', refX: 9, refY: 4, markerWidth: 9, markerHeight: 8, orient: 'auto' }); m.append(el('path', { d: 'M0,0 L10,4 L0,8 L2,4 z', fill: c })); defs.append(m); }
    const pt = t => { const [x, y] = t.split(',').map(Number); return [x, H - y]; }, drawn = j.edges || [];
    edges.forEach((e, i) => {                                             // the routes are Graphviz's: they go around the boxes
      const r = drawn.find(x => x.id === 'e' + i); if (!r?.pos) return; const k = e.kind in { transform: 1, branch: 1 } ? e.kind : 'arrow', col = { arrow: '#4d4d4d', transform: '#4d4dff', branch: '#cc6600' }[k], parts = r.pos.split(' '), tip = parts[0].startsWith('e,') ? pt(parts.shift().slice(2)) : null, p = parts.map(pt);
      let d = `M${p[0]}`; for (let q = 1; q + 2 < p.length; q += 3) d += ` C${p[q]} ${p[q + 1]} ${p[q + 2]}`; if (tip) d += ` L${tip}`;
      svg.append(el('path', { d, fill: 'none', stroke: col, 'stroke-width': 1.6, 'marker-end': `url(#a-${k})`, ...(k === 'transform' ? { 'stroke-dasharray': '6 4' } : {}) })); if (e.note && r.lp) { const [x, y] = pt(r.lp); svg.append(el('text', { x, y: y + 4, 'text-anchor': 'middle', class: 'note', fill: col }, e.note)); }
    });
    for (const n of nodes) {
      const p = P(n.id); if (!p) continue; const g = el('g', { transform: `translate(${p[0]},${p[1]})`, class: 'dnode', tabindex: 0, role: 'button', 'aria-label': n.label }), b = B.get(n.id);
      if (n.kind === 'operator') { g.append(el('rect', { x: -b.w / 2, y: -b.hh / 2, width: b.w, height: b.hh, rx: 5, fill: '#f2fff2', stroke: '#009900', 'stroke-width': 1.6 })); b.l.title.forEach((t, i) => g.append(el('text', { y: -b.hh / 2 + 21 + 17 * i, 'text-anchor': 'middle', class: 'oname' }, t))); b.l.lines.forEach((t, i) => g.append(el('text', { y: -b.hh / 2 + 21 + 17 * b.l.title.length + 14 * i, 'text-anchor': 'middle', class: 'hyper' }, t))); }
      else { const i = icon(n.rank); i.setAttribute('transform', 'translate(0,-20)'); g.append(i, el('text', { y: 24, 'text-anchor': 'middle', class: 'oname' }, n.label), el('text', { y: 38, 'text-anchor': 'middle', class: 'hyper' }, `[${n.shape.join(', ')}]`)); }
      const show = () => { this.about.replaceChildren(h('h3', { textContent: n.label }), h('p', { textContent: n.doc || n.note || '' }), ...Object.entries(n.params || {}).map(([k, v]) => v && typeof v === 'object' && !Array.isArray(v) ? h('div', {}, h('h3', { textContent: k }), ...Object.entries(v).map(([a, x]) => this.row(a, x))) : this.row(k, v)), ...(n.kind === 'tensor' ? [this.row('shape', n.shape), this.row('rank', n.rank)] : [])); }; g.onclick = show; g.onkeydown = e => { if (e.key === 'Enter') show(); }; svg.append(g);
    }
    this.pic.replaceChildren(svg);
  }
  row(k, v) { return h('div', { className: 'row' }, h('span', { textContent: k }), h('b', { textContent: value(v) })); }
  label(n) { const t = n.label.split(' '), title = []; for (const w of t) { if (title.length && (title.at(-1) + ' ' + w).length <= 22) title[title.length - 1] += ' ' + w; else title.push(w); } const lines = Object.entries(n.params || {}).filter(([, v]) => v !== null && (typeof v !== 'object') && String(v).length < 34).slice(0, 5).map(([k, v]) => `${k} = ${value(v)}`); return { title, lines }; }
}
