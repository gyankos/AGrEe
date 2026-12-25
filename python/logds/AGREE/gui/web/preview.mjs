// preview.mjs - the values of a tensor, drawn as ParaMoNeuR's SparseTensor does (types/SparseTensor.cpp):
//   heatmaps  save_tensor_heatmaps_to_file: one Matplot++ heatmap per 2-D slice of the last two axes, on a grid of ceil(sqrt(slices)) columns, titled "Slice (s, :, :)", row 0 at the top, Blues palette,
//             black cell lines, coordinate tick labels, no numbers in the cells, one colour box per slice
//   table     terminal_plot_mytensor: a boxed table, one column per dimension and the cell value, of the cells whose magnitude exceeds a threshold
//   CSV       the file its constructor reads: one line per cell, `i,j,...,value`, no header, absent cells zero
const BLUES = [[.968627, .984314, 1], [.870588, .921569, .968627], [.776471, .858824, .937255], [.619608, .792157, .882353], [.419608, .682353, .839216], [.258824, .572549, .776471], [.129412, .443137, .709804], [.0313726, .270588, .580392]];
const blue = t => { const x = Math.min(1, Math.max(0, t)) * (BLUES.length - 1), i = Math.min(BLUES.length - 2, Math.floor(x)); return `rgb(${BLUES[i].map((c, k) => Math.round(255 * (c + (BLUES[i + 1][k] - c) * (x - i)))).join()})`; };
const h = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k); return e; };
const num = v => v === null ? 'not finite' : v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5) ? v.toExponential(1) : String(+v.toPrecision(3)), MAX_SLICES = 16;

export function slices(shape) {
  const r = shape.length, H = r > 1 ? shape[r - 2] : 1, W = r ? shape[r - 1] : 1, n = shape.slice(0, Math.max(0, r - 2)).reduce((a, b) => a * b, 1);
  const index = s => { const o = []; for (let d = r - 3; d >= 0; d--) { o.unshift(s % shape[d]); s = Math.floor(s / shape[d]); } return o; };
  return { n, H, W, index, title: s => r > 2 ? `Slice (${index(s).join(', ')}, :, :)` : r === 2 ? '(:, :)' : '(:)' };
}
export function coordinates(shape, k) { const c = []; for (let d = shape.length - 1; d >= 0; d--) { c.unshift(k % shape[d]); k = Math.floor(k / shape[d]); } return c; }
export function cells(t, threshold = 0) { const r = []; t.data.forEach((v, k) => { if (v === null || Math.abs(v) > threshold) r.push([...coordinates(t.shape, k), v]); }); return r; }
export const toCsv = t => cells(t).map(c => c.join(',')).join('\n') + '\n';
// `shape` gives the declared sizes (null = to be read from the file); returns {shape, data} or throws a message for the person
export function fromCsv(text, declared) {
  const rows = text.trim().split(/\r?\n/).filter(l => l.trim()).map(l => l.split(',').map(x => Number(x.trim()))), r = declared.length;
  if (!rows.length) throw new Error('The file is empty.'); rows.forEach((c, i) => { if (c.length !== r + 1 || c.some(x => Number.isNaN(x)) || c.slice(0, r).some(x => !Number.isInteger(x) || x < 0)) throw new Error(`Line ${i + 1}: expected ${r} coordinates and a value (${Array.from({ length: r }, (_, d) => 'ijklmn'[d]).join(',')},value).`); });
  const shape = declared.map((n, d) => n ?? Math.max(...rows.map(c => c[d])) + 1), data = Array(shape.reduce((a, b) => a * b, 1)).fill(0);
  for (const [i, c] of rows.entries()) { if (c.slice(0, r).some((x, d) => x >= shape[d])) throw new Error(`Line ${i + 1}: cell (${c.slice(0, r).join(', ')}) is outside [${shape.join(', ')}].`); data[c.slice(0, r).reduce((k, x, d) => k * shape[d] + x, 0)] = c[r]; } return { shape, data };
}

export function heatmaps(t, room = 340) {
  const s = slices(t.shape), have = Math.max(1, Math.min(s.n, MAX_SLICES, Math.ceil(t.data.length / Math.max(1, s.H * s.W)))), cols = Math.ceil(Math.sqrt(have)), rows = Math.ceil(have / cols), side = Math.max(130, Math.floor(room / cols)), r = globalThis.devicePixelRatio || 1;
  const single = s.H === 1 && have === 1, tall = single ? 90 : side, c = h('canvas', { width: side * cols * r, height: tall * rows * r }); c.style.width = side * cols + 'px'; c.style.height = tall * rows + 'px'; c.setAttribute('role', 'img'); c.setAttribute('aria-label', `heatmap of ${t.shape.join(' by ') || 'one value'}`);
  const g = c.getContext('2d'); g.scale(r, r); g.fillStyle = '#fff'; g.fillRect(0, 0, side * cols, tall * rows); g.font = '10px Helvetica, Arial, sans-serif';
  for (let k = 0; k < have; k++) {
    const ox = side * (k % cols), oy = tall * Math.floor(k / cols), L = 26, T = 22, R = 46, B = 18, w = side - L - R, hh = tall - T - B, cw = w / s.W, ch = hh / s.H, d = t.data.slice(k * s.H * s.W, (k + 1) * s.H * s.W), fin = d.filter(v => v !== null);
    let lo = Infinity, hi = -Infinity; for (const v of fin) { if (v < lo) lo = v; if (v > hi) hi = v; } if (!fin.length) lo = hi = 0; const span = hi > lo ? hi - lo : 1;
    d.forEach((v, i) => { g.fillStyle = v === null ? '#d33' : blue((v - lo) / span); g.fillRect(ox + L + (i % s.W) * cw, oy + T + Math.floor(i / s.W) * ch, cw + .5, ch + .5); });
    g.strokeStyle = '#000'; g.lineWidth = .7; if (cw >= 4) for (let i = 1; i < s.W; i++) { g.beginPath(); g.moveTo(ox + L + i * cw, oy + T); g.lineTo(ox + L + i * cw, oy + T + hh); g.stroke(); } if (ch >= 4) for (let i = 1; i < s.H; i++) { g.beginPath(); g.moveTo(ox + L, oy + T + i * ch); g.lineTo(ox + L + w, oy + T + i * ch); g.stroke(); }
    g.lineWidth = 1; g.strokeRect(ox + L, oy + T, w, hh); g.fillStyle = '#000'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.font = '11px Helvetica, Arial, sans-serif'; g.fillText(s.title(k), ox + L + w / 2, oy + T / 2); g.font = '10px Helvetica, Arial, sans-serif';
    const ex = Math.max(1, Math.ceil(16 / cw)), ey = Math.max(1, Math.ceil(11 / ch)); for (let i = 0; i < s.W; i += ex) g.fillText(i, ox + L + (i + .5) * cw, oy + T + hh + 9); g.textAlign = 'right'; for (let i = 0; i < s.H; i += ey) g.fillText(i, ox + L - 4, oy + T + (i + .5) * ch);
    const bx = ox + L + w + 6; for (let i = 0; i < hh; i++) { g.fillStyle = blue(1 - i / hh); g.fillRect(bx, oy + T + i, 9, 1.5); } g.strokeRect(bx, oy + T, 9, hh); g.fillStyle = '#000'; g.textAlign = 'left'; const marks = hi > lo ? (hh > 60 ? [0, .5, 1] : [0, 1]) : [.5]; for (const m of marks) g.fillText(num(hi > lo ? lo + span * m : lo), bx + 12, oy + T + hh * (1 - m));
  }
  const out = h('div', {}, c); if (s.n > have) out.append(h('div', { textContent: `the first ${have} of ${s.n} slices` })); return out;
}
export function table(t, threshold = 0, decimals = 1, limit = 200) {
  const all = cells(t, threshold), r = t.shape.length, e = h('table', { className: 'boxed' }, h('thead', {}, h('tr', {}, ...Array.from({ length: r }, (_, d) => h('th', { textContent: `Dimension ${d}` })), h('th', { textContent: 'Cell value' }))));
  const b = h('tbody'); for (const c of all.slice(0, limit)) b.append(h('tr', {}, ...c.map((v, i) => h('td', { textContent: i < r ? v : v === null ? 'not finite' : v.toFixed(decimals) })))); if (!all.length) b.append(h('tr', {}, h('td', { colSpan: r + 1, textContent: 'No cell above the threshold.' }))); e.append(b);
  const out = h('div', {}, e); if (all.length > limit) out.append(h('div', { textContent: `${limit} of ${all.length} cells` })); return out;
}

const place = (box, at) => { const r = box.getBoundingClientRect(); box.style.left = Math.max(8, Math.min(at.clientX + 16, innerWidth - r.width - 8)) + 'px'; box.style.top = Math.max(8, Math.min(at.clientY + 16, innerHeight - r.height - 8)) + 'px'; };
const heading = (name, v, t) => h('div', {}, h('strong', { textContent: name }), ` [${t.shape.join(', ')}] ${v.constant ? 'constant' : 'step ' + t.step}${t.cut ? ` (first ${t.data.length} cells)` : ''}`);
// v: {constant: tensor} or {steps: [tensor with step]}
export function showPreview(box, name, v, at) {                       // while the pointer is on a node
  if (box.classList.contains('pinned')) return; const t = v.constant || v.steps.at(-1); box.replaceChildren(heading(name, v, t), heatmaps(t), h('div', { className: 'hint', textContent: v.steps?.length > 1 ? 'Click to keep it open: steps, cell table, CSV' : 'Click to keep it open: cell table, CSV' })); box.hidden = false; place(box, at);
}
export function hidePreview(box, force) { if (force || !box.classList.contains('pinned')) { box.hidden = true; box.classList.remove('pinned'); } }
export function pinPreview(box, name, v, at) {
  const o = { k: v.steps ? v.steps.length - 1 : 0, threshold: 0, decimals: 1 }, view = h('div'), head = h('div'), T = () => v.constant || v.steps[Math.min(o.k, v.steps.length - 1)];
  const draw = () => { const t = T(); head.replaceChildren(heading(name, v, t)); view.replaceChildren(heatmaps(t, 420), table(t, o.threshold, o.decimals)); };
  const bar = h('div', { className: 'row' }), num = (label, key, min, step) => { const i = h('input', { type: 'number', min, step, value: o[key] }); i.oninput = () => { if (i.value !== '' && +i.value >= min) { o[key] = key === 'decimals' ? Math.min(12, Math.floor(+i.value)) : +i.value; draw(); } }; return h('label', {}, label, i); };
  bar.append(num('Threshold', 'threshold', 0, 'any'), num('Decimals', 'decimals', 0, 1), h('button', { textContent: 'Save CSV', onclick: () => { const t = T(), a = h('a', { href: URL.createObjectURL(new Blob([toCsv(t)], { type: 'text/csv' })), download: `${name}${v.constant ? '' : '_step' + t.step}.csv` }); a.click(); } }), h('button', { textContent: 'Close', onclick: () => hidePreview(box, true) }));
  const parts = [head, bar]; if (v.steps?.length > 1) { const s = h('input', { type: 'range', min: 0, max: v.steps.length - 1, value: o.k }); s.setAttribute('aria-label', 'step'); s.oninput = () => { o.k = +s.value; draw(); }; parts.push(h('label', { className: 'steps' }, 'Step', s)); }
  box.classList.add('pinned'); box.replaceChildren(...parts, view); draw(); box.hidden = false; place(box, at);
}
