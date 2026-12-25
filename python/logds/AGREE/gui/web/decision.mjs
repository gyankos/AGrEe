// decision.mjs - the Decision model tab: gate, gateway, student and experts drawn as the owner's TikZ figure draws a network: layered left to right, tensors as icons of their rank with name and
// shape underneath, operators as green boxes with their hyperparameters, transformations as dashed blue arrows, branches in orange, annotations over the arrows. Data: export_decision.py.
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
  constructor(o) { Object.assign(this, o); this.files = {}; this.pic = h('div', { className: 'tikz' }); this.side = h('aside'); this.root.append(this.pic, this.side); }
  async open() { if (!this.loaded) await this.load(); }
  async load() {
    const a = await this.ask({ cmd: 'decision', ...this.files }); this.controls(a); if (!a.ok) return; this.loaded = true; this.g = a.graph; await this.draw();
  }
  controls(a) {
    const pick = (k, t) => h('div', { className: 'row' }, h('span', { textContent: this.files[k] ? this.files[k].split('/').pop() : t }), h('button', { textContent: 'Open…', onclick: () => this.choose(p => { this.files[k] = p; this.load(); }) })); this.about = h('div');
    this.side.replaceChildren(h('h2', { textContent: 'Decision model' }), h('p', { className: a.ok ? 'hint' : 'message', textContent: a.ok ? (a.fixture ? 'The student shown is the small test fixture of the repository: open the trained files to see the real sizes.' : '') : a.error }), pick('student', 'Student file'), pick('gateway', 'Gateway file'), pick('experts', 'Experts file'), this.about);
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
