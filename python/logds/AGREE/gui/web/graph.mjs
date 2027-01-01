// graph.mjs - the graph editor. It draws the model (the JSON form of the YAML) and edits it: every edit makes a changed copy and hands it to `change`, which returns through show() with the checked model.
// Nodes: inputs, parameters, states and operations. Drag from a node's right-hand port onto a node to feed it (onto a state: a feedback arc); Delete removes the selection.
import { coordinates, fromCsv, slices, toCsv } from './preview.mjs';
const NS = 'http://www.w3.org/2000/svg', el = (t, a = {}, ...kids) => { const e = document.createElementNS(NS, t); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); e.append(...kids); return e; };
const h = (t, props = {}, ...kids) => { const e = Object.assign(document.createElement(t), props); e.append(...kids); return e; };
const NAME = /^[A-Za-zͰ-Ͽ][A-Za-z0-9Ͱ-Ͽ]*$/, clone = x => JSON.parse(JSON.stringify(x));
const GROUPS = [['Tensors', ['Input', 'Sequence', 'Parameter', 'Constant', 'State']], ['Algebra', ['EinsteinSum', 'Linear', 'Conv1D', 'HadamardProduct', 'CellWiseSum', 'ScalarAlgebra', 'Clip', 'Aggregate']],
  ['Functions', ['Abs', 'Square', 'Sqrt', 'Exp', 'Exp2', 'Log', 'Log2', 'Log10', 'Tanh', 'Sigmoid', 'ReLU', 'LeakyReLU', 'GELU', 'SiLU', 'Logit', 'Softmax']],
  ['Logic', ['ProductAnd', 'ProductOr', 'GoedelAnd', 'GoedelOr', 'LukasiewiczAnd', 'LukasiewiczOr', 'AlternativeFuzzy', 'FuzzyImplication', 'Logical', 'LogicalQuantifier', 'Filter', 'Where', 'OneHot']], ['Shape', []]];

export class GraphEditor {
  constructor(o) {
    Object.assign(this, o); this.model = {}; this.pos = new Map(); this.selected = null; this.bad = new Map(); this.view = { x: 0, y: 0, k: 1 };
    this.layer = el('g'); this.svg.append(el('defs', {}, el('marker', { id: 'arrow', viewBox: '0 0 8 8', refX: 8, refY: 4, markerWidth: 8, markerHeight: 8, orient: 'auto' }, el('path', { d: 'M0,0 L8,4 L0,8 z', fill: 'var(--dim)' }))), this.layer);
    this.filter.oninput = () => this.fillPalette();
    this.svg.addEventListener('pointerdown', e => this.down(e)); this.svg.addEventListener('wheel', e => { e.preventDefault(); this.zoom(Math.exp(-e.deltaY * .0015), e.offsetX, e.offsetY); }, { passive: false });
    this.svg.addEventListener('keydown', e => { if ((e.key === 'Delete' || e.key === 'Backspace') && this.selected) { e.preventDefault(); this.remove(); } if (e.key === 'Escape') this.select(null); });
  }
  // ---- model access
  nodes() {
    const m = this.model, r = [];
    for (const i of m.inputs || []) r.push({ name: i.name, kind: 'input', sub: `${i.kind === 'sequence' ? 'sequence' : 'input'} [${i.shape}]`, spec: i, list: 'inputs' });
    for (const p of m.parameters || []) r.push({ name: p.name, kind: p.requires_grad === false ? 'const' : 'param', sub: `${p.requires_grad === false ? 'constant' : 'parameter'} [${p.shape}]`, spec: p, list: 'parameters' });
    for (const s of m.states || []) r.push({ name: s.name, kind: 'state', sub: `state [${s.shape}]`, spec: s, list: 'states' });
    for (const o of m.operations || []) r.push({ name: o.name, kind: 'op', sub: this.badges(o.name), spec: o, list: 'operations' });
    return r;
  }
  optimizers(m = this.model) { return m.optimizers || (m.optimizer ? [m.optimizer] : []); }
  setOptimizers(m, l) { delete m.optimizer; delete m.optimizers; if (l.length === 1) m.optimizer = l[0]; else if (l.length) m.optimizers = l; }
  badges(n) {
    const m = this.model, b = []; for (const o of this.optimizers()) if ((o.minimize || []).includes(n)) b.push('min by ' + o.name); for (const l of m.losses || []) if (l.node === n) b.push(l.type);
    if ((m.track || []).includes(n)) b.push('tracked'); if ((m.outputs || []).includes(n)) b.push('returned'); return b.join(', ');
  }
  edit(f) { const m = clone(this.model); f(m); this.change(m); }
  unique(base) { const names = new Set(this.nodes().map(n => n.name)); if (!names.has(base)) return base; for (let k = 2; ; k++) if (!names.has(base + k)) return base + k; }

  // ---- drawing
  async show(model) { this.model = model; const missing = this.nodes().filter(n => !this.pos.has(n.name)); if (missing.length) await this.layout(missing.length === this.nodes().length); this.draw(); }
  forget() { this.pos.clear(); this.selected = null; }
  rename(map) { for (const [a, b] of Object.entries(map)) { if (this.pos.has(a)) { this.pos.set(b, this.pos.get(a)); this.pos.delete(a); } if (this.selected?.name === a) this.selected.name = b; } }
  width(n) { return Math.max(64, 18 + 7.6 * this.title(n).length, 18 + 6.2 * n.sub.length); }
  title(n) { return n.kind !== 'op' ? n.name : n.name.startsWith('_') ? n.spec.type : `${n.name} : ${n.spec.type}`; }
  async layout(all) {                                               // Graphviz places what has no place yet: everything, or the new nodes relative to it
    const viz = await this.graphviz(), ns = this.nodes(), id = new Map(ns.map((n, i) => [n.name, 'n' + i]));
    let d = 'digraph{rankdir=LR;nodesep=.3;ranksep=.6;node[shape=box,fixedsize=true];'; for (const n of ns) d += `${id.get(n.name)}[width=${this.width(n) / 72},height=${40 / 72}];`;
    for (const e of this.edges()) if (id.has(e.from) && id.has(e.to)) d += `${id.get(e.from)}->${id.get(e.to)}${e.feedback ? '[constraint=false]' : ''};`;
    const j = viz.renderJSON(d + '}'), H = +j.bb.split(',')[3], at = new Map(); for (const o of j.objects || []) { if (!o.pos) continue; const [x, y] = o.pos.split(',').map(Number); at.set(o.name, { x, y: H - y }); }
    for (const n of ns) { const p = at.get(id.get(n.name)); if (p && (all || !this.pos.has(n.name))) this.pos.set(n.name, p); }
  }
  async arrange() { this.pos.clear(); await this.layout(true); this.draw(); this.fit(); }
  edges() {
    const r = []; for (const o of this.model.operations || []) (o.inputs || []).forEach((i, k) => r.push({ from: i, to: o.name, slot: k, of: o.inputs.length }));
    for (const f of this.model.feedback || []) r.push({ from: f.producer, to: f.state, feedback: true }); return r;
  }
  draw() {
    const ns = this.nodes(), by = new Map(ns.map(n => [n.name, n])), sel = this.selected; this.layer.replaceChildren(); this.layer.setAttribute('transform', `translate(${this.view.x},${this.view.y}) scale(${this.view.k})`);
    for (const e of this.edges()) {
      const a = by.get(e.from), b = by.get(e.to), p = this.pos.get(e.from), q = this.pos.get(e.to); if (!a || !b || !p || !q) continue;
      const x1 = p.x + this.width(a) / 2, x2 = q.x - this.width(b) / 2, y2 = q.y + (e.of > 1 ? (e.slot + .5) / e.of * 28 - 14 : 0), back = e.feedback || x2 < x1, m = Math.max(24, Math.abs(x2 - x1) / 2);
      const d = back ? `M${x1},${p.y} C${x1 + 60},${Math.max(p.y, q.y) + 70} ${x2 - 60},${Math.max(p.y, q.y) + 70} ${x2},${y2}` : `M${x1},${p.y} C${x1 + m},${p.y} ${x2 - m},${y2} ${x2},${y2}`;
      const on = sel?.edge && sel.edge.from === e.from && sel.edge.to === e.to && sel.edge.slot === e.slot && !!sel.edge.feedback === !!e.feedback;
      const hit = el('path', { d, class: 'edge-hit' }); hit.onpointerdown = ev => { ev.stopPropagation(); this.svg.focus(); this.select({ edge: e }); };
      this.layer.append(el('path', { d, class: `edge${e.feedback ? ' feedback' : ''}${on ? ' selected' : ''}`, 'marker-end': 'url(#arrow)' }), hit);
    }
    for (const n of ns) {
      const p = this.pos.get(n.name); if (!p) continue; const w = this.width(n), err = this.bad.get(n.name);
      const g = el('g', { class: `node ${n.kind}${sel?.name === n.name ? ' selected' : ''}${err ? ' error' : ''}`, transform: `translate(${p.x},${p.y})`, 'data-name': n.name }, el('rect', { x: -w / 2, y: -20, width: w, height: 40, rx: n.kind === 'op' ? 4 : 14 }));
      const t = el('text', { 'text-anchor': 'middle', y: n.sub ? -3 : 5 }); t.textContent = this.title(n); g.append(t); if (n.sub) { const s = el('text', { 'text-anchor': 'middle', y: 13, class: 'sub' }); s.textContent = n.sub; g.append(s); }
      if (err) { const x = el('title'); x.textContent = err; g.append(x); }
      if (n.kind !== 'x') g.append(el('circle', { class: 'port', cx: w / 2, cy: 0, r: 5 })); this.layer.append(g);
    }
    this.inspect();
  }
  errors(list) { this.bad = new Map(list.filter(d => d.node).map(d => [d.node, d.message])); this.draw(); }
  reveal(name) { if (!this.pos.has(name)) return; this.select({ name }); const p = this.pos.get(name), r = this.svg.getBoundingClientRect(); if (r.width) { this.view.x = r.width / 2 - p.x * this.view.k; this.view.y = r.height / 2 - p.y * this.view.k; this.draw(); } }
  fit() {
    const r = this.svg.getBoundingClientRect(), ns = this.nodes().filter(n => this.pos.has(n.name)); if (!r.width || !ns.length) return;
    const x0 = Math.min(...ns.map(n => this.pos.get(n.name).x - this.width(n) / 2)) - 20, x1 = Math.max(...ns.map(n => this.pos.get(n.name).x + this.width(n) / 2)) + 20, y0 = Math.min(...ns.map(n => this.pos.get(n.name).y)) - 60, y1 = Math.max(...ns.map(n => this.pos.get(n.name).y)) + 60;
    const k = Math.min(1.4, r.width / (x1 - x0), r.height / (y1 - y0)); this.view = { k, x: (r.width - k * (x0 + x1)) / 2, y: (r.height - k * (y0 + y1)) / 2 }; this.draw();
  }
  zoom(f, x, y) { const v = this.view, k = Math.min(4, Math.max(.1, v.k * f)); v.x = x - (x - v.x) * k / v.k; v.y = y - (y - v.y) * k / v.k; v.k = k; this.draw(); }
  select(s) { this.selected = s; this.draw(); }

  // ---- pointer: drag a node, draw an edge from a port, move the view
  at(e) { const r = this.svg.getBoundingClientRect(); return { x: (e.clientX - r.left - this.view.x) / this.view.k, y: (e.clientY - r.top - this.view.y) / this.view.k }; }
  down(e) {
    this.svg.focus(); const g = e.target.closest('.node'), name = g?.dataset.name, port = e.target.classList.contains('port'), s = this.at(e), v0 = { ...this.view }, p0 = name && { ...this.pos.get(name) }; let moved = false, draft = null; this.svg.setPointerCapture(e.pointerId);
    if (port) this.layer.append(draft = el('path', { class: 'edge-draft' }));
    const move = ev => { const q = this.at(ev); if (Math.hypot(ev.clientX - e.clientX, ev.clientY - e.clientY) > 3) moved = true; if (!moved) return;
      if (draft) draft.setAttribute('d', `M${s.x},${s.y} L${q.x},${q.y}`); else if (name) { this.pos.set(name, { x: p0.x + q.x - s.x, y: p0.y + q.y - s.y }); this.draw(); } else { this.view.x = v0.x + ev.clientX - e.clientX; this.view.y = v0.y + ev.clientY - e.clientY; this.layer.setAttribute('transform', `translate(${this.view.x},${this.view.y}) scale(${this.view.k})`); } };
    const up = ev => { this.svg.removeEventListener('pointermove', move); this.svg.removeEventListener('pointerup', up); this.svg.removeEventListener('pointercancel', up); draft?.remove();
      if (port && ev.type === 'pointerup') { const t = document.elementFromPoint(ev.clientX, ev.clientY)?.closest?.('.node')?.dataset.name; if (t && (moved || t !== name)) this.connect(name, t); else this.select({ name }); } else if (!moved) this.select(name ? { name } : null); };
    this.svg.addEventListener('pointermove', move); this.svg.addEventListener('pointerup', up); this.svg.addEventListener('pointercancel', up);
  }
  connect(from, to) {
    const t = this.nodes().find(n => n.name === to), f = this.nodes().find(n => n.name === from); if (!t || !f) return;
    if (t.kind === 'op') this.edit(m => { const o = m.operations.find(o => o.name === to); (o.inputs ??= []).push(from); });
    else if (t.kind === 'state' && f.kind === 'op') this.edit(m => { m.feedback = (m.feedback || []).filter(x => x.state !== to); m.feedback.push({ state: to, producer: from, delay: m.loop?.mode === 'FixedPoint' ? 0 : 1 }); m.loop ??= { mode: 'Recurrence', steps: 1 }; });
  }
  remove() {
    const s = this.selected; this.selected = null;
    if (s.edge) this.edit(m => { if (s.edge.feedback) { m.feedback = m.feedback.filter(f => f.state !== s.edge.to); } else m.operations.find(o => o.name === s.edge.to).inputs.splice(s.edge.slot, 1); this.tidy(m); });
    else { this.pos.delete(s.name); this.edit(m => { const n = s.name; for (const l of ['inputs', 'parameters', 'states', 'operations']) if (m[l]) m[l] = m[l].filter(x => x.name !== n);
      for (const o of m.operations || []) o.inputs = (o.inputs || []).filter(i => i !== n); if (m.losses) m.losses = m.losses.filter(l => l.node !== n && l.target !== n); m.feedback = (m.feedback || []).filter(f => f.state !== n && f.producer !== n);
      for (const k of ['track', 'outputs', 'record']) if (m[k]) m[k] = m[k].filter(x => x !== n); this.setOptimizers(m, this.optimizers(m).map(o => ({ ...o, minimize: (o.minimize || []).filter(x => x !== n) })).filter(o => o.minimize.length)); if (m.data) delete m.data[n]; if (m.tensors) delete m.tensors[n]; this.tidy(m); }); }
  }
  tidy(m) { if (!m.feedback?.length) { delete m.feedback; delete m.loop; delete m.record; } }
  renameNode(a, b) {
    if (a === b) return; if (!NAME.test(b)) return 'A name has letters and digits only, and starts with a letter (variablesLikeThis).'; if (this.nodes().some(n => n.name === b)) return `'${b}' is already used.`;
    this.rename({ [a]: b }); this.selected = { name: b };
    this.edit(m => { const r = x => x === a ? b : x; for (const l of ['inputs', 'parameters', 'states', 'operations']) for (const x of m[l] || []) { x.name = r(x.name); if (l === 'operations') { x.inputs = (x.inputs || []).map(r); if (x.parents) x.parents = x.parents.map(r); } }
      for (const l of m.losses || []) { l.node = r(l.node); if (l.target) l.target = r(l.target); } for (const f of m.feedback || []) { f.state = r(f.state); f.producer = r(f.producer); } for (const k of ['track', 'outputs', 'record']) if (m[k]) m[k] = m[k].map(r);
      for (const o of this.optimizers(m)) if (o.minimize) o.minimize = o.minimize.map(r); for (const k of ['data', 'tensors']) if (m[k]?.[a]) { m[k][b] = m[k][a]; delete m[k][a]; } });
  }

  // ---- palette
  fillPalette() {
    const q = this.filter.value.toLowerCase(), ops = this.catalog().entries.filter(e => e.kind === 'operator').map(e => e.name), placed = new Set(GROUPS.flatMap(g => g[1]));
    this.palette.replaceChildren(...GROUPS.flatMap(([title, names]) => { const l = (names.length ? names : ops.filter(o => !placed.has(o))).filter(n => n.toLowerCase().includes(q)); return l.length ? [h('h3', { textContent: title }), ...l.map(n => h('button', { textContent: n, onclick: () => this.add(n) }))] : []; }));
  }
  add(type) {
    const r = this.svg.getBoundingClientRect(), c = this.at({ clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 }), from = this.selected?.name, put = n => { this.pos.set(n, { x: c.x + Math.random() * 40, y: c.y + Math.random() * 40 }); this.selected = { name: n }; };
    const base = { Input: 'x', Sequence: 'xs', Parameter: 'W', Constant: 'C', State: 'h' }[type], n = this.unique(base || type[0].toLowerCase() + type.slice(1) + 'Out');
    if (type === 'Input') { put(n); return this.edit(m => (m.inputs ??= []).push({ name: n, shape: ['b', 2] })); }
    if (type === 'Sequence') { put(n); return this.edit(m => (m.inputs ??= []).push({ name: n, shape: [2], kind: 'sequence' })); }
    if (type === 'State') { put(n); return this.edit(m => (m.states ??= []).push({ name: n, shape: [2], init: { type: 'zeros' } })); }
    if (base) { put(n); return this.edit(m => (m.parameters ??= []).push({ name: n, shape: [2, 2], init: { type: 'randn' }, ...(type === 'Constant' ? { requires_grad: false } : {}) })); }
    const e = this.catalog().entries.find(x => x.name === type), params = {}; for (const p of e.params) if (p.required) params[p.name] = p.name === 'equation' ? 'ij,jk->ik' : p.type === 'int_list' ? [] : p.type === 'text' ? '' : 0;
    if (from && this.pos.has(from)) { const p = this.pos.get(from), q = { x: p.x + 170, y: p.y }; while ([...this.pos.values()].some(o => Math.abs(o.x - q.x) < 130 && Math.abs(o.y - q.y) < 46)) q.y -= 50; this.pos.set(n, q); this.selected = { name: n }; } else put(n);      // an operator added with a node selected reads that node
    this.edit(m => (m.operations ??= []).push({ type, name: n, inputs: from ? [from] : [], ...(Object.keys(params).length ? { params } : {}) }));
  }

  // ---- inspector: the selected node, or the model
  field(label, value, set, choices) {
    const msg = h('span', { className: 'message' }), i = choices ? h('select', {}, ...choices.map(c => h('option', { value: c, textContent: c, selected: c === value }))) : h('input', { value: value ?? '' });
    i.onchange = () => { const e = set(i.value); msg.textContent = typeof e === 'string' ? e : ''; }; return h('label', {}, label, i, msg);
  }
  check(label, on, set) { const i = h('input', { type: 'checkbox', checked: on, onchange: () => set(i.checked) }); return h('label', {}, i, ' ' + label); }
  inspect() {
    if (this.inspector.contains(document.activeElement) && document.activeElement.matches('input:not([type=checkbox]),textarea') && this.shown === JSON.stringify([this.selected, this.model, this.axes(), this.unsized()])) return; this.shown = JSON.stringify([this.selected, this.model, this.axes(), this.unsized()]);
    const s = this.selected, n = s?.name && this.nodes().find(x => x.name === s.name), out = [];
    if (s?.edge) { out.push(h('h2', { textContent: `${s.edge.from} to ${s.edge.to}` }), h('button', { textContent: 'Remove the connection', onclick: () => this.remove() })); }
    else if (n) this.inspectNode(n, out); else this.inspectModel(out);
    this.inspector.replaceChildren(...out);
  }
  inspectNode(n, out) {
    const spec = m => m[n.list].find(x => x.name === n.name), err = this.bad.get(n.name), set = f => this.edit(m => f(spec(m), m));
    out.push(h('h2', { textContent: this.title(n) })); if (err) out.push(h('p', { className: 'message', textContent: err }));
    out.push(this.field('Name', n.name.startsWith('_') ? '' : n.name, v => this.renameNode(n.name, v.trim())));
    if (n.kind === 'op') {
      const e = this.catalog().entries.find(x => x.name === n.spec.type || (x.aliases || []).includes(n.spec.type)); out.push(h('h3', { textContent: 'Reads' }));
      (n.spec.inputs || []).forEach((i, k) => out.push(h('div', { className: 'row' }, h('span', { textContent: i }), h('button', { textContent: 'Up', disabled: !k, title: 'Move this operand up', onclick: () => set(o => { [o.inputs[k - 1], o.inputs[k]] = [o.inputs[k], o.inputs[k - 1]]; }) }), h('button', { textContent: 'Remove', onclick: () => set(o => { o.inputs.splice(k, 1); }) }))));
      out.push(this.field('Add an operand', '', v => { if (v) set(o => (o.inputs ??= []).push(v)); }, ['', ...this.nodes().map(x => x.name).filter(x => x !== n.name)]));
      if (e?.params.length) out.push(h('h3', { textContent: 'Parameters' }));
      for (const p of e?.params || []) {
        const v = n.spec.params?.[p.name], put = x => set(o => { (o.params ??= {})[p.name] = x; });
        if (p.type === 'bool') out.push(this.check(p.name, v ?? p.default === 'true', put));
        else out.push(this.field(p.name, Array.isArray(v) ? v.join(', ') : v ?? p.default, t => { if (p.type === 'text') return void put(t); if (p.type === 'int_list') { const l = t.split(/[,\s\[\]]+/).filter(Boolean).map(Number); return l.every(Number.isInteger) ? void put(l) : 'Whole numbers, separated by commas.'; } const x = Number(t); return t.trim() === '' || !Number.isFinite(x) || p.type === 'int' && !Number.isInteger(x) ? 'A number is needed.' : void put(x); }, p.choices.length ? [...new Set([v ?? p.default, ...p.choices])] : undefined));
      }
      out.push(h('h3', { textContent: 'Training' })); const opts = this.optimizers(), m = this.model, list = key => on => this.edit(q => { q[key] = (q[key] || []).filter(x => x !== n.name); if (on) q[key].push(n.name); if (!q[key].length) delete q[key]; });
      opts.forEach((o, k) => out.push(this.check(`Minimised by ${o.name}`, (o.minimize || []).includes(n.name), on => this.edit(q => { const l = this.optimizers(q); l[k].minimize = (l[k].minimize || []).filter(x => x !== n.name); if (on) l[k].minimize.push(n.name); this.setOptimizers(q, l); }))));
      const loss = (m.losses || []).find(l => l.node === n.name), setLoss = f => this.edit(q => { q.losses = (q.losses || []).filter(l => l.node !== n.name); const l = f(loss && clone(loss)); if (l) q.losses.push(l); if (!q.losses.length) delete q.losses; });
      out.push(this.field('Loss', loss?.type || 'none', v => setLoss(l => v === 'none' ? null : { node: n.name, target: l?.target ?? this.model.inputs?.[0]?.name, type: v }), ['none', ...this.catalog().entries.filter(x => x.kind === 'loss').map(x => x.name)]));
      if (loss) { out.push(this.field('Target', loss.target ?? '', v => setLoss(l => { if (v) l.target = v; else delete l.target; return l; }), ['', ...new Set([...(m.inputs || []).map(i => i.name), ...Object.keys(m.data || {})])]));
        for (const p of this.catalog().entries.find(x => x.kind === 'loss' && x.name === loss.type)?.params || []) out.push(this.field(p.name, loss.params?.[p.name] ?? p.default, v => Number.isFinite(+v) && v.trim() ? void setLoss(l => { (l.params ??= {})[p.name] = +v; return l; }) : 'A number is needed.')); }
      out.push(this.check('Track its values', (m.track || []).includes(n.name), list('track')), this.check('Return it', (m.outputs || []).includes(n.name), list('outputs')));
    } else {
      out.push(this.field('Shape', n.spec.shape.join(', '), v => { const l = v.split(/[,\s\[\]]+/).filter(Boolean).map(x => /^\d+$/.test(x) ? +x : x); return l.some(x => typeof x === 'string' && !NAME.test(x)) ? 'Sizes or axis names, separated by commas.' : n.kind !== 'input' && l.some(x => typeof x === 'string' && !(x in this.axes())) ? `Add the axis ${l.find(x => typeof x === 'string' && !(x in this.axes()))} and its size below first.` : void set(o => { o.shape = l; }); }));
      this.inspectAxes(out);
      if (n.kind === 'input') {
        if (n.spec.kind === 'sequence') out.push(h('p', { textContent: 'The shape is that of one step: the cells have a leading time axis.' }));
        this.inspectCells(n, out);
      } else {
        const i = n.spec.init || {}; out.push(this.field('Starts as', i.type || 'zeros', v => void set(o => { o.init = { ...o.init, type: v }; }), ['zeros', 'randn']));
        if (i.type === 'randn') out.push(this.field('Seed', i.seed ?? '', v => /^\d*$/.test(v.trim()) ? void set(o => { if (v.trim()) o.init.seed = +v; else delete o.init.seed; }) : 'A whole number.'), this.field('Scale', i.scale ?? 1, v => Number.isFinite(+v) && v.trim() ? void set(o => { o.init.scale = +v; }) : 'A number is needed.'));
        out.push(this.check(n.kind === 'state' ? 'Gradient of its first value' : 'Trained', n.kind === 'state' ? !!n.spec.requires_grad : n.spec.requires_grad !== false, on => set(o => { o.requires_grad = on; })));
        this.inspectCells(n, out);
      }
    }
    out.push(h('p', {}, h('button', { textContent: 'Delete', onclick: () => this.remove() })));
  }
  // the sizes of the named axes: as many as needed, usable in the shape of every tensor
  inspectAxes(out) {
    const axes = this.axes(), whole = v => /^[1-9]\d*$/.test(v.trim()), msg = h('p', { className: 'message' }), box = h('div', { className: 'axes' }); out.push(h('h3', { textContent: 'Axis sizes' }), box);
    for (const [n, v] of Object.entries(axes)) { const i = h('input', { value: v, inputMode: 'numeric' }); i.setAttribute('aria-label', `size of ${n}`); i.onchange = () => whole(i.value) ? this.setAxes({ ...axes, [n]: +i.value }) : (msg.textContent = 'A whole number, at least 1.'); box.append(h('div', { className: 'row' }, h('span', { textContent: n }), i, h('button', { textContent: 'Remove', onclick: () => { const r = { ...axes }; delete r[n]; this.setAxes(r); } }))); }
    for (const n of [...this.unsized(), '']) { const name = h('input', { className: 'name', value: n, placeholder: 'axis' }), i = h('input', { placeholder: n ? 'from the tensors' : 'size', inputMode: 'numeric' }); name.setAttribute('aria-label', 'axis name'); i.setAttribute('aria-label', `size of ${n || 'the new axis'}`);
      const add = () => { const k = name.value.trim(); if (!NAME.test(k) || k === 't') msg.textContent = k === 't' ? 't is the time index.' : 'A name has letters and digits only.'; else if (!whole(i.value)) msg.textContent = 'A whole number, at least 1.'; else this.setAxes({ ...axes, [k]: +i.value }); }; i.onkeydown = e => { if (e.key === 'Enter') add(); }; box.append(h('div', { className: 'row' }, name, i, h('button', { textContent: 'Add', onclick: add }))); }
    out.push(msg);
  }
  // ---- the cells of a constant (an input, a constant, or the first value of a parameter or a state), kept in the data section
  tensorOf(n) {
    const rows = this.model.data?.[n.name], flat = rows?.flat(), known = [...(n.spec.kind === 'sequence' ? ['T'] : []), ...n.spec.shape].map(d => typeof d === 'number' ? d : this.axes()[d] ?? null);
    const open = known.map((d, i) => d === null ? i : -1).filter(i => i >= 0); if (flat && open.length) { if (open.length > 1 && known[known.length - 1] === null) known[known.length - 1] = rows[0].length; const left = known.map((d, i) => d === null ? i : -1).filter(i => i >= 0), rest = known.reduce((a, d) => a * (d ?? 1), 1); left.forEach((i, k) => { known[i] = k ? 1 : flat.length / rest; }); }
    return { shape: known, data: flat };
  }
  setCells(n, shape, data) { const w = shape.length > 1 ? shape.slice(1).reduce((a, b) => a * b, 1) : Math.max(1, data.length), rows = []; for (let i = 0; i < data.length; i += w) rows.push(data.slice(i, i + w)); this.edit(m => { (m.data ??= {})[n.name] = rows; if (m.tensors) delete m.tensors[n.name]; }); }
  inspectCells(n, out) {
    const t = this.tensorOf(n), msg = h('p', { className: 'message' }), sized = () => t.shape.map(d => d ?? 4), fill = f => { const s = sized(); this.setCells(n, s, Array.from({ length: s.reduce((a, b) => a * b, 1) }, f)); };
    out.push(h('h3', { textContent: n.kind === 'input' || n.kind === 'const' ? 'Cells' : 'First values' })); const file = this.model.tensors?.[n.name]; if (file) { out.push(h('p', { textContent: `Read from ${file}. Cells given here replace the file.` })); }
    if (t.data) {
      const total = t.shape.reduce((a, b) => a * b, 1);
      if (total !== t.data.length || t.shape.some(d => !Number.isInteger(d))) out.push(h('p', { className: 'message', textContent: `${t.data.length} cells do not fill [${t.shape.map(d => Number.isInteger(d) ? d : '?').join(', ')}].` }));
      else {
        const s = slices(t.shape), R = Math.min(s.H, 40), C = Math.min(s.W, 24), box = h('div', { className: 'cells' }), k0 = Math.min(this.slice?.name === n.name ? this.slice.k : 0, s.n - 1), draw = k => {
          this.slice = { name: n.name, k }; const g = h('table', {}, h('tr', {}, h('th'), ...Array.from({ length: C }, (_, c) => h('th', { textContent: c }))));
          for (let r = 0; r < R; r++) g.append(h('tr', {}, h('th', { textContent: r }), ...Array.from({ length: C }, (_, c) => { const at = k * s.H * s.W + r * s.W + c, i = h('input', { value: t.data[at] }); i.setAttribute('aria-label', `cell ${coordinates(t.shape, at).join(', ')}`); i.onchange = () => { const v = Number(i.value); if (i.value.trim() === '' || !Number.isFinite(v)) { msg.textContent = 'A number is needed.'; return; } const d = [...t.data]; d[at] = v; this.setCells(n, t.shape, d); }; return h('td', {}, i); }))); box.replaceChildren(g); };
        if (s.n > 1) { const pick = h('select', {}, ...Array.from({ length: s.n }, (_, k) => h('option', { value: k, textContent: s.title(k), selected: k === k0 }))); pick.onchange = () => draw(+pick.value); out.push(h('label', {}, 'Shown', pick)); }
        draw(k0); out.push(box); if (R < s.H || C < s.W) out.push(h('p', { textContent: `The first ${R} by ${C} of ${s.H} by ${s.W}: use a CSV file for the rest.` }));
      }
    }
    const csv = h('input', { type: 'file', accept: '.csv,.txt', onchange: async () => { try { const r = fromCsv(await csv.files[0].text(), this.tensorOf({ ...n, name: '' }).shape); this.setCells(n, r.shape, r.data); } catch (e) { msg.textContent = e.message; } } });
    out.push(msg, h('div', { className: 'row' }, h('button', { textContent: 'Zeros', onclick: () => fill(() => 0) }), h('button', { textContent: 'Random values', onclick: () => fill(() => +(Math.random() * 2 - 1).toFixed(3)) }), ...(t.data ? [h('button', { textContent: 'Clear', onclick: () => this.edit(m => { delete m.data[n.name]; }) })] : [])), h('label', {}, 'From a CSV file, one cell per line: i,j,…,value', csv));
    if (t.data) out.push(h('button', { textContent: 'Save cells as CSV', onclick: () => { const a = h('a', { href: URL.createObjectURL(new Blob([toCsv(t)], { type: 'text/csv' })), download: n.name + '.csv' }); a.click(); } }));
  }
  inspectModel(out) {
    const m = this.model; if (!m.backend) { this.inspectAxes(out); return; } out.push(h('h2', { textContent: 'Model' }), this.field('Name', m.name || '', v => NAME.test(v) ? void this.edit(q => { q.name = v; }) : 'Letters and digits only.'));
    this.inspectAxes(out);
    const opts = this.optimizers(), entries = this.catalog().entries.filter(e => e.kind === 'optimizer'), upd = f => this.edit(q => { const l = this.optimizers(q); f(l); this.setOptimizers(q, l); });
    const type = o => o.type ?? o.name, free = (base, k) => { const used = new Set(opts.filter((_, i) => i !== k).map(o => o.name)); if (!used.has(base)) return base; for (let i = 2; ; i++) if (!used.has(base + i)) return base + i; };
    opts.forEach((o, k) => { out.push(h('h3', { textContent: `Optimizer ${o.name}` }), this.field('Name', o.name, v => { v = v.trim(); if (!NAME.test(v)) return 'A name has letters and digits only.'; if (opts.some((x, i) => i !== k && x.name === v)) return `'${v}' is already used.`; upd(l => { const t = type(l[k]); l[k] = { ...l[k], name: v, type: t }; }); }),
        this.field('Method', type(o), v => void upd(l => { l[k] = { name: type(o) === o.name ? free(v, k) : o.name, type: v, minimize: l[k].minimize }; }), entries.map(e => e.name)));
      out.push(h('p', { textContent: `Minimises ${(o.minimize || []).join(', ') || 'every loss'}` })); for (const p of entries.find(e => e.name === type(o))?.params || []) out.push(this.field(p.name, o.params?.[p.name] ?? Number(p.default), v => Number.isFinite(+v) && v.trim() ? void upd(l => { (l[k].params ??= {})[p.name] = +v; }) : 'A number is needed.')); out.push(h('button', { textContent: `Remove ${o.name}`, onclick: () => upd(l => { l.splice(k, 1); }) })); });
    const last = (m.operations || []).at(-1)?.name; out.push(h('p', {}, h('button', { textContent: 'Add an optimizer', disabled: !last, onclick: () => upd(l => { l.push({ name: free('AdamW', -1), type: 'AdamW', minimize: [last] }); }) })));
    const t = m.training || {}; out.push(h('h3', { textContent: 'Training' })); for (const [k, label, whole] of [['steps', 'Steps', 1], ['log_every', 'Log every (steps)', 1], ['max_norm', 'Largest gradient norm', 0]]) out.push(this.field(label, t[k] ?? 0, v => v.trim() && +v >= 0 && (!whole || Number.isInteger(+v)) ? void this.edit(q => { (q.training ??= {})[k] = +v; }) : 'A positive number.'));
    if (m.loop) { out.push(h('h3', { textContent: 'Loop' }), this.field('Kind', m.loop.mode, v => void this.edit(q => { q.loop = v === 'FixedPoint' ? { mode: v } : { mode: v, steps: 1 }; for (const f of q.feedback) { f.delay = v === 'FixedPoint' ? 0 : 1; delete f.steps; delete f.tol; delete f.max_iter; } }), ['Recurrence', 'FixedPoint'])); if (m.loop.mode === 'Recurrence') out.push(this.field('Steps (0: the length of the sequences)', m.feedback?.[0]?.steps ?? m.loop.steps ?? 1, v => /^\d+$/.test(v) ? void this.edit(q => { q.loop.steps = +v; for (const f of q.feedback) delete f.steps; }) : 'A whole number.')); }
  }
}
