// machine.mjs - the Hardware tab: the HardwarePlatform visualizer (boxes, colours and packets of the owner's design) bound to the real simulator: every label is a parameter of hw.py, set by the
// probes, and every step is one access of hw.py's memory subsystem (machine_service.py). The calibration can be replayed constant by constant, or followed while the probes run.
const NS = 'http://www.w3.org/2000/svg';
const h = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k); return e; };
const el = (t, a = {}, text) => { const e = document.createElementNS(NS, t); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); if (text !== undefined) e.textContent = text; return e; };
const C = { core: '#818cf8', mmu: '#c084fc', pwc: '#a855f7', l1: '#34d399', l2: '#2dd4bf', llc: '#60a5fa', ms: '#fbbf24', pf: '#a3e635', d: '#fb7185', os: '#94a3b8', st: '#f0abfc', mem: '#94a3b8', hw: '#94a3b8' };
const size = v => v >= 1 << 20 ? `${+(v / (1 << 20)).toFixed(1)} MiB` : v >= 1024 ? `${+(v / 1024).toFixed(1)} KiB` : `${v} B`, n1 = v => typeof v === 'number' ? String(+v.toFixed(1)) : String(v);
// a box: [component, x, y, width, height, colour, lines]; a line: [y, the parameters it shows, text(...values)]
const BOXES = [
  ['CorePipeline', 30, 60, 160, 150, 'core', [[45, ['core.rob_entries'], v => `ROB: ${v}`], [63, ['core.clock_ghz'], v => `${v.toFixed(2)} GHz`], [81, ['core.fma_units', 'core.fma_latency_cycles'], (u, l) => `${u} FMA, ${n1(l)} cyc`]]],
  ['VirtualMemoryMMU', 260, 60, 180, 120, 'mmu', []],
  ['PageWalkCache', 260, 230, 180, 65, 'pwc', [[42, ['mem.mmu.pwc.walkers', 'mem.mmu.pwc.entries'], (w, e) => `${w} Walkers | ${e} ent`], [56, ['mem.mmu.virtualization'], v => v]]],
  ['L1 Data', 480, 100, 140, 110, 'l1', [[42, ['mem.l1_data.size_bytes', 'mem.l1_data.associativity'], (s, w) => `${size(s)} ${w}w`], [60, ['mem.l1_data.latency_cycles', 'mem.l1_data.is_vipt'], (l, v) => `${n1(l)} cyc | ${v ? 'VIPT' : 'PIPT'}`]]],
  ['L2 Unified', 650, 100, 120, 110, 'l2', [[42, ['mem.l2_unified.size_bytes', 'mem.l2_unified.associativity'], (s, w) => `${size(s)} ${w}w`], [60, ['mem.l2_unified.latency_cycles'], l => `${n1(l)} cyc`]]],
  ['LLC', 795, 100, 95, 110, 'llc', [[42, ['mem.llc.size_bytes'], size], [60, ['mem.llc.latency_cycles'], l => `${n1(l)} cyc`]]],
  ['MSHRFile', 480, 270, 160, 65, 'ms', [[36, ['mem.mshrs.max_entries', 'mem.mshrs.allocate_before_walk'], (n, e) => `${n} | Early:${e ? 'ON' : 'OFF'}`]]],
  ['Prefetcher', 650, 270, 120, 65, 'pf', [[38, ['mem.prefetcher.stream_enabled', 'mem.prefetcher.stride_enabled'], (a, b) => [a && 'Stream', b && 'Stride'].filter(Boolean).join('+') || 'OFF']]],
  ['DRAM', 780, 270, 110, 125, 'd', [[42, ['mem.dram.base_latency_ns'], v => `${n1(v)} ns`], [58, ['mem.dram.base_latency_ns', 'core.clock_ghz'], (l, c) => `${Math.round(l * c)} cyc`], [76, ['mem.dram.peak_bandwidth_gbps'], v => `${n1(v)} GB/s`], [94, ['mem.dram.channel_queue'], v => `Queue: ${v ? 'ON' : 'OFF'}`]]]];
const TLB = [['dTLB L1', 12, 'mem.mmu.dtlb_l1', ['mem.mmu.page_size'], size], ['dTLB L2', 94, 'mem.mmu.dtlb_l2', ['mem.mmu.dtlb_l2.index'], v => v]];
const WORK = [['seq', 'Sequential (64 B)'], ['stride', 'Strided (512 B)'], ['alias', '4K aliasing (one page)'], ['random', 'Random pages'], ['nt', 'Streaming store']];

export class Machine {
  constructor(o) {                                                       // root, ask(request) -> answer, choose(done): the file selector, log
    Object.assign(this, o); this.values = {}; this.info = {}; this.picked = 'L1 Data'; this.frames = []; this.at = 0; this.auto = 0; this.reset(); const q = (t, p, ...k) => h(t, p, ...k);
    this.work = q('select', {}, ...WORK.map(([v, t]) => q('option', { value: v, textContent: t }))); this.work.setAttribute('aria-label', 'access pattern');
    this.runButton = q('button', { textContent: 'Auto', onclick: () => this.toggle() }); this.source = q('span', { className: 'hint' }); this.slider = q('input', { type: 'range', min: 0, max: 0, value: 0 }); this.slider.setAttribute('aria-label', 'constants applied'); this.slider.oninput = () => { this.apply(+this.slider.value); }; this.when = q('div', { className: 'when' });
    this.play = q('button', { textContent: 'Replay the calibration', onclick: () => this.replay() }); this.liveButton = q('button', { textContent: 'Run the probes', onclick: () => this.probes() }); this.quick = q('input', { type: 'checkbox', checked: true });
    this.cards = q('div', { className: 'mcards' }); this.svg = el('svg', { viewBox: '0 0 900 420', preserveAspectRatio: 'xMidYMid meet', role: 'img', 'aria-label': 'the probed machine' }); this.trace = q('div', { className: 'trace' }); this.fitBox = q('div', { className: 'fit' }); this.pairBox = q('div', { className: 'fit kernels' }); this.paired = this.adapted = null; this.saveButton = q('button', { textContent: 'Save constants', onclick: () => this.download('/api/constants') }); this.rows = this.before = null; this.report = null; this.side = q('aside');
    this.root.append(q('div', { className: 'mwork' }, q('div', { className: 'row' }, this.work, q('button', { className: 'primary', textContent: 'Step', onclick: () => this.step(1) }), this.runButton, q('button', { textContent: 'Flush', onclick: () => this.flush() }), q('span', { className: 'grow' }), this.source, this.saveButton, q('button', { textContent: 'Open constants…', onclick: () => this.choose(p => this.load(p)) })),
      q('div', { className: 'row' }, this.play, this.slider, this.liveButton, q('label', {}, this.quick, ' quick')), this.when, this.cards, q('div', { className: 'mcanvas' }, this.svg), this.fitBox, this.pairBox, this.trace), this.side); this.build();
  }
  reset() { this.s = { it: 0, cyc: 0, L1: 0, L2: 0, LLC: 0, DRAM: 0, walk: 0, hit: 0, pf: 0, miss: 0 }; this.occ = [0, 0, 0]; }
  async open() { if (!this.loaded) await this.load('example'); }
  async load(path) {
    const a = await this.ask({ cmd: 'load', constants: path }); if (!a.ok) { this.source.textContent = a.error; return; } this.loaded = true; this.from = path; this.rows = this.before = this.report = null; this.take(a); this.kernels();
  }
  take(a) {
    this.set(a.graph); this.constants = a.constants; this.addable = a.addable; this.frames = a.frames; this.slider.max = a.frames.length; this.slider.value = a.frames.length; this.reset(); this.trace.replaceChildren(); this.fit();
    this.source.textContent = a.example ? 'Example constants (a development VM), not this computer' : `${a.path}${a.cpu ? ', ' + a.cpu : ''}`; this.apply(a.frames.length, true);
  }
  set(graph) { this.info = Object.fromEntries(graph.parameters.map(p => [p.key, p])); this.values = Object.fromEntries(graph.parameters.map(p => [p.key, p.value])); }
  // the parameters after the first k constants: the defaults of hw.py, then what every probe changed
  apply(k, quiet) {
    this.at = k; const v = {}, by = {}; for (const [key, p] of Object.entries(this.info)) v[key] = p.default; let last = null; for (const f of this.frames.slice(0, k)) { last = f; for (const c of f.changed || []) { v[c.key] = c.new; by[c.key] = f; } } this.values = v; this.by = by; this.slider.value = k;
    this.when.replaceChildren(...(k && last ? [h('strong', { textContent: last.constant }), ` = ${last.value} (${last.provenance}), probe: ${last.probe}. `, last.changed?.length ? `Sets ${last.changed.map(c => `${c.key} ${n1(c.old)} → ${n1(c.new)}`).join(', ')}.` : 'No parameter changes: the value equals the default, or the simulated machine has no such parameter.'] : ['No probe has run: every value is a generic default.']));
    this.draw(quiet ? [] : (last?.changed || []).map(c => c.component));
  }
  replay() { if (this.playing) { clearInterval(this.playing); this.playing = 0; this.play.textContent = 'Replay the calibration'; return; } let k = 0; this.play.textContent = 'Stop'; this.apply(0); this.playing = setInterval(() => { if (k >= this.frames.length || !this.root.offsetParent) { this.replay(); return; } this.apply(++k); }, 700); }

  // ---- the drawing
  build() {
    const s = this.svg, wires = el('g', { stroke: '#293856', 'stroke-width': 2, fill: 'none' }); for (const [x1, y1, x2, y2, d] of [[190, 115, 260, 115], [350, 180, 350, 230], [190, 155, 480, 155], [620, 155, 650, 155], [770, 155, 795, 155], [840, 210, 840, 270], [550, 210, 550, 270, 1], [710, 210, 710, 270, 1]]) wires.append(el('line', { x1, y1, x2, y2, ...(d ? { 'stroke-dasharray': '4 4' } : {}) }));
    wires.append(el('path', { d: 'M110 210V380H780V335', stroke: '#6b4a63', 'stroke-dasharray': '5 5' })); s.append(wires); this.lines = []; this.rects = {};
    const text = (g, x, y, cls, fill, keys, f) => { const t = el('text', { x, y, class: cls, fill }); g.append(t); if (keys) this.lines.push([t, keys, f]); return t; };
    for (const [id, x, y, w, hh, col, lines] of BOXES) {
      const g = el('g', { transform: `translate(${x},${y})`, class: 'mbox', tabindex: 0, role: 'button', 'aria-label': id }), r = el('rect', { width: w, height: hh, rx: 8, fill: '#161f33', stroke: C[col], 'stroke-width': 1.5 }); g.append(r); text(g, 10, 22, 'mt', C[col]).textContent = id; for (const [ly, keys, f] of lines) text(g, 10, ly, 'mv', '#e2e8f0', keys, f);
      const pick = () => { this.picked = id; this.panel(); this.mark(); }; g.onclick = pick; g.onkeydown = e => { if (e.key === 'Enter') pick(); }; this.rects[id] = r; s.append(g);
      if (id === 'CorePipeline') { this.va = text(g, 10, 112, 'mv', '#38bdf8'); this.pa = text(g, 10, 130, 'mv', '#94a3b8'); this.va.textContent = 'VA: none yet'; }
      if (id === 'VirtualMemoryMMU') for (const [name, tx, key, extra, f] of TLB) { const b = el('g', { class: 'mbox' }), rr = el('rect', { x: tx, y: 34, width: 74, height: 72, rx: 4, fill: '#0f172a', stroke: '#475569' }); b.append(rr); text(b, tx + 6, 50, 'mt2', '#e2e8f0').textContent = name; text(b, tx + 6, 68, 'mv2', C.mmu, [key + '.entries'], v => `${v} ent`); text(b, tx + 6, 86, 'mv2', '#94a3b8', extra, f); b.onclick = e => { e.stopPropagation(); this.picked = name; this.panel(); this.mark(); }; this.rects[name] = rr; g.append(b); }
      const bar = { 'L1 Data': [0, '#064e3b', 'l1', 120], 'L2 Unified': [1, '#134e4a', 'l2', 100], LLC: [2, '#1e3a8a', 'llc', 75] }[id]; if (bar) { const full = el('rect', { x: 10, y: 82, width: 0, height: 10, rx: 3, fill: C[bar[2]] }); g.append(el('rect', { x: 10, y: 82, width: bar[3], height: 10, rx: 3, fill: bar[1] }), full); (this.bars ??= [])[bar[0]] = [full, bar[3]]; }
      if (id === 'MSHRFile') { this.slots = el('g', { transform: 'translate(10,44)' }); g.append(this.slots); } if (id === 'Prefetcher') this.pf = text(g, 10, 54, 'mv2', C.pf);
    }
    this.packets = el('g'); s.append(this.packets);
  }
  draw(flash = []) {
    for (const [t, keys, f] of this.lines) { const v = keys.map(k => this.values[k]); t.textContent = v.some(x => x === undefined || x === null) ? '' : f(...v); t.classList.toggle('default', !keys.some(k => this.by?.[k])); }
    const m = this.values['mem.mshrs.max_entries'] || 1, w = Math.max(2, Math.floor(140 / m) - 1); this.slots.replaceChildren(...Array.from({ length: Math.min(m, 70) }, (_, i) => el('rect', { x: i * (w + 1), width: w, height: 12, rx: 1, fill: i < this.s.miss ? '#fbbf24' : '#78350f' }))); this.bars.forEach(([r, W], i) => r.setAttribute('width', Math.round(W * Math.min(1, this.occ[i] || 0)))); this.pf.textContent = `issued: ${this.s.pf}`;
    const s = this.s, t = Math.max(1, s.it), pc = x => Math.round(x / t * 100) + '%', card = (a, b, c) => h('div', {}, h('span', { textContent: a }), h('b', { textContent: b }), h('small', { textContent: c })), avg = s.it ? s.cyc / s.it : 0, clk = this.values['core.clock_ghz'] || 1;
    this.cards.replaceChildren(card('Cycles per access, alone', avg.toFixed(1), `${(avg / clk).toFixed(2)} ns`), card('L1 / L2 / LLC', `${pc(s.L1)} / ${pc(s.L2)} / ${pc(s.LLC)}`, `DRAM: ${s.DRAM}`), card('Page walks', String(s.walk), `dTLB hit: ${pc(s.it - s.walk)}`), card(`Misses in the last ${m} accesses`, `${s.miss} / ${m}`, `prefetched: ${s.pf} lines`));
    for (const id of flash) if (this.rects[id]) { const r = this.rects[id]; r.classList.remove('flash'); r.getBBox(); r.classList.add('flash'); } this.panel(); this.mark();
  }
  mark() { for (const [id, r] of Object.entries(this.rects)) r.classList.toggle('picked', id === this.picked); }
  panel() {
    const rows = Object.values(this.info).filter(p => p.component === this.picked), others = [...new Set(Object.values(this.info).map(p => p.component))].filter(c => !this.rects[c]);
    this.side.replaceChildren(h('h2', { textContent: this.picked }), ...rows.map(p => { const f = this.by?.[p.key], short = p.key.replace(/^(core|fabric|mem\.(mmu\.(dtlb_l[12]|pwc|os_mm)|l1_data|l2_unified|llc|mshrs|prefetcher|dram|stores|mmu)|mem)\./, ''); const v = this.values[p.key];
      const d = h('div', { className: 'mparam' + (f ? ' set' : '') }, h('div', { className: 'row' }, h('code', { textContent: short }), h('b', { textContent: typeof v === 'number' ? String(+v.toPrecision(6)) : String(v) })), h('small', { textContent: f ? `${f.provenance}: ${f.probe} (default ${typeof p.default === 'number' ? +p.default.toPrecision(6) : p.default})` : 'generic default, no probe' })); if (f) d.title = f.method; return d; }),
      h('h3', { textContent: 'Not drawn' }), h('div', { className: 'row wrap' }, ...others.map(c => h('button', { textContent: c, onclick: () => { this.picked = c; this.panel(); this.mark(); } }))));
  }

  download(href) { const a = h('a', { href, download: '' }); a.click(); }
  // ---- does the model fit: the times of access patterns on this computer against the simulator (validate_machine.py); a constant can then be refined and compared with the same times
  fit() {
    const pc = v => `${(100 * v).toFixed(1)}%`, med = l => { const s = [...l].sort((a, b) => a - b); return s.length ? (s[Math.floor((s.length - 1) / 2)] + s[Math.floor(s.length / 2)]) / 2 : null; }, err = (rows, f) => med((rows || []).filter(f).map(r => Math.abs(r.err))), out = [], names = Object.keys(this.constants || {}).filter(n => typeof this.constants[n].value === 'number' || typeof this.constants[n].value === 'string');
    const busy = !!this.fitting; out.push(h('div', { className: 'row' }, h('strong', { textContent: 'Does the model fit this computer?' }), h('span', { className: 'grow' }), h('button', { textContent: busy ? 'Stop' : 'Measure the fit', onclick: () => busy ? this.fitting.abort() : this.measure(null) }), h('button', { textContent: 'Open measurements…', disabled: busy, onclick: () => this.choose(p => this.measure(p)) }), h('button', { textContent: 'Save measurements', disabled: !this.report?.endsWith('measured.json'), onclick: () => this.download('/api/measured?report=' + encodeURIComponent(this.report)) })));
    out.push(this.progress = h('div', { className: 'hint', textContent: busy ? 'Working…' : this.rows ? '' : 'Times access patterns the probes did not use, runs the same patterns through the simulator and compares the two.' }));
    if (this.rows) {
      const fams = [...new Set(this.rows.map(r => r.role + '|' + r.family))].sort((a, b) => b.localeCompare(a)), t = h('table', {}, h('tr', {}, ...['Pattern', 'Used by the probes', 'Cases', 'Median error', ...(this.before ? ['Before the change'] : []), 'Simulator is'].map(x => h('th', { textContent: x }))));
      const line = (name, role, f, bold) => { const e = err(this.rows, f), b = this.before && err(this.before, f), rs = this.rows.filter(f), signed = med(rs.map(r => r.err)), row = h('tr', { className: bold ? 'all' : '' }, h('td', { textContent: name }), h('td', { textContent: role }), h('td', { textContent: rs.length }), h('td', { textContent: pc(e) }), ...(this.before ? [h('td', { className: b === null ? '' : e < b - 5e-4 ? 'better' : e > b + 5e-4 ? 'worse' : '', textContent: b === null ? '' : `${pc(b)} ${e < b - 5e-4 ? '(better now)' : e > b + 5e-4 ? '(worse now)' : '(same)'}` })] : []), h('td', { textContent: Math.abs(signed) < .005 ? 'on time' : signed > 0 ? `${pc(signed)} slower` : `${pc(-signed)} faster` })); if (!bold) row.title = rs.map(r => `${r.label}: measured ${r.real_ns.toPrecision(4)} ns, simulated ${r.sim_ns.toPrecision(4)} ns`).join('\n'); t.append(row); };
      if (this.rows.some(r => r.role === 'heldout')) line('All patterns not used by the probes', 'no', r => r.role === 'heldout', true); for (const x of fams) { const [role, fam] = x.split('|'); line(fam, role === 'heldout' ? 'no' : 'yes', r => r.role === role && r.family === fam); } out.push(h('div', { className: 'fitrows' }, t));
    }
    const pick = h('select', {}, ...names.map(n => h('option', { value: n, textContent: n + (this.constants[n].refined ? ' (refined)' : '') })), ...(this.addable || []).map(a => h('option', { value: a.name, textContent: `${a.name} (no probe)` }))); pick.setAttribute('aria-label', 'constant'); if (this.editing && [...pick.options].some(o => o.value === this.editing)) pick.value = this.editing; const val = h('input', {}), was = h('span', { className: 'hint' }); val.setAttribute('aria-label', 'value of the constant');
    const show = () => { const c = this.constants?.[pick.value]; this.editing = pick.value; val.value = c ? c.value : this.addable.find(a => a.name === pick.value)?.default ?? ''; was.textContent = c?.refined ? (c.probed === null ? 'no probe sets it' : `the probe gave ${c.probed}`) : c ? `${c.prov}` : 'the default'; back.disabled = !c?.refined; }, back = h('button', { textContent: 'Back to the probe', onclick: () => this.refine(pick.value, null) }); pick.onchange = show;
    const go = () => { const n = Number(val.value), c = this.constants[pick.value]; if (val.value.trim() === '' || (typeof (c?.value ?? 0) === 'number' && !Number.isFinite(n) && typeof this.addable.find(a => a.name === pick.value)?.default !== 'string')) { was.textContent = 'A number is needed.'; return; } this.refine(pick.value, Number.isFinite(n) ? n : val.value.trim()); }; val.onkeydown = e => { if (e.key === 'Enter') go(); };
    if (names.length) { out.push(h('div', { className: 'row' }, h('span', { textContent: 'Refine' }), pick, val, h('button', { textContent: this.report ? 'Try it' : 'Set', disabled: busy, onclick: go }), back, was)); show(); } out.push(this.routeBox = h('div')); this.fitBox.replaceChildren(...out); if (this.constants) this.route();
  }
  // ---- every probed kernel: its measured time against the prediction on the simulated machine and by the pricer (pair_hw.py); the export is what the model is improved from
  kernels(status) {
    const busy = !!this.pairing, x = v => v === null || v === undefined ? '' : `${v.toFixed(2)}×`, ns = v => v ? Number(v.toPrecision(4)).toLocaleString('en') : '';
    const save = (label, file) => h('button', { textContent: label, disabled: busy || !this.paired, onclick: () => this.download('/api/pairing?file=' + file) });
    const out = [h('div', { className: 'row' }, h('strong', { textContent: 'Kernels: predicted against measured' }), h('span', { className: 'grow' }),
      h('button', { textContent: busy ? 'Stop' : 'Time the kernels', onclick: () => busy ? this.pairing.abort() : this.pair(null) }),
      h('button', { textContent: 'Predict again', title: 'the same measured times, the constants as they are now', disabled: busy || !this.paired, onclick: () => this.pair(this.paired.report) }),
      h('button', { textContent: 'Open timings…', disabled: busy, onclick: () => this.choose(p => this.pair(p)) }), h('button', { textContent: 'Adapt until converged', title: 'adapt the probe extraction and the simulator to traces of the kernels (needs valgrind)', disabled: busy, onclick: () => this.adapt() }), save('Save log', 'pairing.log'), save('Save JSON', 'pairing.json'), save('Save CSV', 'pairing.csv'))];
    out.push(this.pairStatus = h('div', { className: 'hint', textContent: status ?? (busy ? 'Working…' : this.paired ? 'Predicted time ÷ measured time: 1.00× is exact. Nothing is fitted to these timings.' : 'Times the ForeSum kernels of probe_kernel_cost, derives a probe program of each from its source, and prices it on the constants shown above.') }));
    if (this.from === 'example') out.push(h('div', { className: 'hint warn', textContent: 'The constants shown are the example’s, of another computer: run the probes (or open this computer’s constants) before comparing times taken here.' }));
    if (this.paired) {
      const t = h('table', { className: 'pairs' }, h('tr', {}, ...['Kernel', 'Cases', 'Simulator: median error', 'predicted ÷ measured', 'Pricer: median error', 'predicted ÷ measured'].map(v => h('th', { textContent: v }))));
      for (const [name, s] of Object.entries(this.paired.summary).sort(([a], [b]) => (b === 'all') - (a === 'all') || a.localeCompare(b))) {
        const pct = m => m.n ? `${(100 * m.median_abs_err).toFixed(1)}%` : '', row = h('tr', { className: name === 'all' ? 'all' : 'pick' }, h('td', { textContent: name === 'all' ? 'All kernels' : name }), h('td', { textContent: s.hw_ns.n }), h('td', { textContent: pct(s.hw_ns) }), h('td', { textContent: x(s.hw_ns.median_ratio) }), h('td', { textContent: pct(s.pricer_ns) }), h('td', { textContent: x(s.pricer_ns.median_ratio) }));
        if (name !== 'all') row.onclick = () => { this.kernel = this.kernel === name ? null : name; this.kernels(); };
        t.append(row);
      }
      out.push(h('div', { className: 'fitrows' }, t));
      const shown = this.paired.cases.filter(c => c.kernel === this.kernel);
      if (shown.length) {
        const c = h('table', { className: 'cases' }, h('tr', {}, ...[`${this.kernel}: arguments`, 'Data in', 'Measured ns', 'Simulator ns', '÷ measured', 'Pricer ns', '÷ measured'].map(v => h('th', { textContent: v }))));
        for (const r of shown) c.append(h('tr', {}, h('td', { textContent: r.args.join(' ') }), h('td', { textContent: r.level ?? '' }), h('td', { textContent: ns(r.measured_ns) }), h('td', { textContent: r.error ?? ns(r.hw_ns) }), h('td', { textContent: r.hw_ns ? x(r.hw_ns / r.measured_ns) : '' }), h('td', { textContent: ns(r.pricer_ns) }), h('td', { textContent: r.pricer_ns ? x(r.pricer_ns / r.measured_ns) : '' })));
        out.push(h('div', { className: 'fitrows' }, c), h('p', { className: 'hint', textContent: 'What this kernel’s probe program leaves out: ' + ([...new Set(shown.flatMap(r => r.notes || []))].join('; ') || 'nothing recorded') + '.' }));
      }
    }
    if (this.adapted) {
      const a = this.adapted, two = (b, n) => `${b.toFixed(2)}× → ${n.toFixed(2)}×`, pc = v => `${(100 * v).toFixed(0)}%`, on = Object.keys(a.rules).filter(r => a.rules[r]);
      const t = h('table', {}, h('tr', {}, ...['Kernel', 'Cases', 'Machine: replayed trace ÷ measured', 'Extraction: program ÷ replayed trace', 'Program: median error'].map(v => h('th', { textContent: v }))));
      for (const [name, s] of Object.entries(a.table).sort(([x], [y]) => (y === 'all') - (x === 'all') || x.localeCompare(y))) t.append(h('tr', { className: name === 'all' ? 'all' : '' }, h('td', { textContent: name === 'all' ? 'All kernels' : name }), h('td', { textContent: s.n }), h('td', { textContent: two(s.machine_before, s.machine) }), h('td', { textContent: two(s.extraction_before, s.extraction) }), h('td', { textContent: `${pc(s.error_before)} → ${pc(s.error)}` })));
      const moved = Object.entries(a.moved).map(([k, [was, now]]) => `${k} ${Number(was.toPrecision(4))} → ${Number(now.toPrecision(4))}`);
      out.push(h('div', { className: 'row' }, h('strong', { textContent: 'After adapting (AVX2, traced cases)' }), h('span', { className: 'grow' }), h('button', { textContent: 'Use the adapted constants', disabled: busy, onclick: () => this.load(a.constants) }),
        h('button', { textContent: 'Save adaptation log', onclick: () => this.download('/api/pairing?file=converge.log') }), h('button', { textContent: 'Save adaptation JSON', onclick: () => this.download('/api/pairing?file=converge.json') })), h('div', { className: 'fitrows' }, t),
        h('p', { className: 'hint', textContent: `Extraction rules switched on: ${on.join(', ') || 'none'}. Constants moved: ${moved.join(', ') || 'none'}. ${a.adopted ? 'Later predictions use these rules.' : 'They made the predictions worse, so they are not used.'}` }));
    }
    this.pairBox.replaceChildren(...out);
  }
  async adapt() {
    const done = await this.stream('/api/converge', { quick: this.quick.checked }, 'kernels: adapting extraction and simulator');
    if (done?.ok) this.adapted = done; this.kernels(done ? (done.ok ? undefined : done.error) : 'Stopped.');
  }
  async stream(url, body, what) {                                        // a timed job of the kernels box: its lines, then its result (null: stopped)
    this.stop(); this.pairing = new AbortController(); this.kernels(); let done = null; this.log(what);
    try {
      const r = await fetch(url, { method: 'POST', body: JSON.stringify(body), signal: this.pairing.signal }), reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let rest = '';
      for (;;) { const { done: end, value } = await reader.read(); if (end) break; rest += value; const l = rest.split('\n'); rest = l.pop(); for (const v of l) { const e = JSON.parse(v); if (e.event === 'done') done = e; else if (e.event === 'line') { this.pairStatus.textContent = e.text; this.log(e.text, / FAILED /.test(e.text)); } else if (e.text) this.log(e.text); } }
    } catch (e) { if (e.name !== 'AbortError') done = { ok: false, error: String(e) }; }
    this.pairing = null; if (done && !done.ok) this.log(done.error, true); return done;
  }
  async pair(report) {                                                   // report: reuse its measured times
    const done = await this.stream('/api/pair', { report, quick: this.quick.checked }, report ? `kernels: predicting again for the timings of ${report}` : 'kernels: timing');
    if (done?.ok) this.paired = done; this.kernels(done ? (done.ok ? undefined : done.error) : 'Stopped.');
  }

  // ---- the same constants in the route decision: a copy of its machine file, used by the runs when asked (route_machine.py)
  async route() {
    const box = this.routeBox, a = await this.ask({ cmd: 'route_machine' }); if (!a.ok || box !== this.routeBox) return; const read = a.rows.filter(r => r.use), rest = a.rows.filter(r => !r.use), big = v => v === null ? 'absent' : Number(v.toPrecision(6)).toLocaleString('en');
    this.params ??= new Set(); const now = read.filter(r => r.refined); if (this.params0 !== JSON.stringify(now)) { this.params0 = JSON.stringify(now); this.params = new Set(now.map(r => r.param)); }
    const use = h('input', { type: 'checkbox', checked: !!this.routeFile, onchange: () => this.useInRuns(use.checked) }), t = h('table', {}, h('tr', {}, ...['Take it', 'Parameter of the decision', 'Now', 'This machine', 'What it decides'].map(x => h('th', { textContent: x }))));
    for (const r of read) { const c = h('input', { type: 'checkbox', checked: this.params.has(r.param), onchange: () => { c.checked ? this.params.add(r.param) : this.params.delete(r.param); if (this.routeFile) this.useInRuns(true); } }); c.setAttribute('aria-label', r.param); t.append(h('tr', {}, h('td', {}, c), h('td', { textContent: r.param }), h('td', { textContent: big(r.old) }), h('td', { textContent: `${big(r.new)} (${r.constant}${r.refined ? ', refined' : ''})` }), h('td', { textContent: r.use }))); }
    box.replaceChildren(h('div', { className: 'row' }, h('strong', { textContent: 'In the route decision' }), h('span', { className: 'grow' }), h('label', {}, use, ' Runs use these values')), ...(read.length ? [h('div', { className: 'fitrows' }, t)] : [h('p', { className: 'hint', textContent: 'The decision already has the values it reads.' })]),
      h('p', { className: 'hint', textContent: `The shipped models were fitted with the values under “Now”: with other ones, train the decision model again (Decision model tab). ${rest.length ? `${rest.length} further values are copied for completeness; no route depends on them.` : ''} ${a.base} is not changed.` }));
  }
  async useInRuns(on) {
    if (!on) { this.routeFile = ''; this.log('runs use the machine file of the project'); return; }
    const a = await (await fetch('/api/route_machine', { method: 'POST', body: JSON.stringify({ params: [...this.params, ...(await this.ask({ cmd: 'route_machine' })).rows.filter(r => !r.use).map(r => r.param)] }) })).json();
    if (a.ok) { this.routeFile = a.path; this.log(`runs use ${a.path}: ${[...this.params].join(', ') || 'no value that changes a route'}`); } else this.log(a.error, true);
  }
  async refine(name, value) {
    const a = await this.ask({ cmd: 'edit', name, value }); if (!a.ok) { this.progress.textContent = a.error; return; } const rows = this.rows; this.take(a); this.log(value === null ? `${name}: back to the probe's value` : `${name} refined to ${value}`); if (this.report) { this.before = rows; await this.measure(this.report, true); }
  }
  async measure(report, again = false) {                                 // report: compare with times measured earlier (only the simulator runs)
    this.stop(); this.fitting = new AbortController(); if (!again) { this.rows = this.before = null; } this.fit(); let done = null, n = 0;
    try {
      const r = await fetch('/api/fit', { method: 'POST', body: JSON.stringify({ report, quick: this.quick.checked }), signal: this.fitting.signal }), reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let rest = '';
      for (;;) { const { done: end, value } = await reader.read(); if (end) break; rest += value; const l = rest.split('\n'); rest = l.pop(); for (const x of l) { const e = JSON.parse(x); if (e.event === 'done') done = e; else if (/ real /.test(e.text)) this.progress.textContent = `${++n}: ${e.text.replace(/\s+/g, ' ')}`; } }
    } catch (e) { if (e.name !== 'AbortError') done = { ok: false, error: String(e) }; }
    this.fitting = null; if (done?.ok) { this.rows = done.rows; this.report = done.report; } this.fit(); if (done && !done.ok) this.progress.textContent = done.error; else if (!done) this.progress.textContent = 'Stopped.'; else this.log(`fit: ${done.rows.length} patterns compared`);
  }

  // ---- accesses
  packet(pts, col) { if (matchMedia('(prefers-reduced-motion: reduce)').matches) return; const c = el('circle', { r: 5.5, fill: col }); this.packets.append(c); let k = 0, t = 0; const f = () => { if (k >= pts.length - 1) { c.remove(); return; } const [x1, y1] = pts[k], [x2, y2] = pts[k + 1]; c.setAttribute('cx', x1 + (x2 - x1) * t); c.setAttribute('cy', y1 + (y2 - y1) * t); if ((t += .08) >= 1) { t = 0; k++; } requestAnimationFrame(f); }; f(); }
  async step(n) {
    if (this.busy) return; if (this.at !== this.frames.length) this.apply(this.frames.length, true); this.busy = true; const a = await this.ask({ cmd: 'step', workload: this.work.value, n }); this.busy = false; if (!a.ok) { this.source.textContent = a.error; this.stop(); return; }
    for (const r of a.records) { const s = this.s; s.it++; s.cyc += r.cycles; s[r.level]++; if (r.walk > 0) s.walk++; const x = v => '0x' + v.toString(16), tag = (t, c) => { const e = h('span', { className: 'tag', textContent: t }); e.style.color = c; return e; }, col = { L1: C.l1, L2: C.l2, LLC: C.llc, DRAM: C.d }[r.level];
      this.va.textContent = `VA: ${x(r.va)}`; this.pa.textContent = `PA: ${x(r.pa)}`; this.packet([[190, 115], [260, 115]], r.walk > 0 ? C.d : C.mmu); if (r.walk > 0) this.packet([[350, 180], [350, 230]], C.mmu);
      if (r.nt) this.packet([[110, 210], [110, 380], [780, 380], [780, 335]], C.d); else { const p = [[190, 155], [480, 155]]; if (r.level !== 'L1') p.push([650, 155]); if (r.level === 'LLC' || r.level === 'DRAM') p.push([795, 155]); if (r.level === 'DRAM') p.push([840, 210], [840, 270]); this.packet(p, col); if (r.prefetched) this.packet([[710, 270], [710, 210]], C.pf); }
      this.trace.prepend(h('div', {}, `#${s.it} ${r.nt ? 'stream ' : r.store ? 'store ' : 'load '}${x(r.va)} `, tag(r.level, col), r.walk > 0 ? tag(` walk +${Math.round(r.walk)}c`, C.mmu) : '', r.prefetched ? tag(` +${r.prefetched} prefetched`, C.pf) : '', ` ${r.cycles.toFixed(1)}c`)); while (this.trace.children.length > 40) this.trace.lastChild.remove(); }
    this.occ = a.occupancy; this.s.miss = a.misses; this.s.pf = a.prefetched; this.draw();
  }
  toggle() { if (this.auto) return this.stop(); this.runButton.textContent = 'Pause'; this.auto = setInterval(() => this.root.offsetParent ? this.step(1) : this.stop(), 260); }
  stop() { clearInterval(this.auto); this.auto = 0; this.runButton.textContent = 'Auto'; }
  async flush() { await this.ask({ cmd: 'flush' }); this.reset(); this.trace.replaceChildren(h('i', { textContent: 'caches and TLBs are cold' })); this.draw(); }

  // ---- the calibration, live: one frame for every constant a probe stores
  async probes() {
    if (this.live) { this.live.abort(); return; } this.stop(); if (this.playing) this.replay(); this.live = new AbortController(); this.liveButton.textContent = 'Stop the probes'; this.source.textContent = 'The probes are running: leave the computer idle'; this.log('hardware probes started');
    try {
      const r = await fetch('/api/probes', { method: 'POST', body: JSON.stringify({ quick: this.quick.checked }), signal: this.live.signal }), reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let rest = '', done = null; this.frames = []; this.slider.max = 0;
      for (;;) { const { done: end, value } = await reader.read(); if (end) break; rest += value; const l = rest.split('\n'); rest = l.pop(); for (const x of l) { const e = JSON.parse(x); if (e.event === 'begin') { this.set(e.graph); this.apply(0); } else if (e.event === 'frame') { this.frames.push(e); this.slider.max = this.frames.length; this.apply(this.frames.length); this.log(`probe: ${e.constant} = ${e.value} (${e.probe})`); } else done = e; } }
      if (done?.ok) { this.log(`hardware probes finished: ${done.constants}`); await this.load(done.constants); } else { this.source.textContent = done?.error || 'The probes stopped.'; this.log(`hardware probes: ${done?.error || 'stopped'}`, true); }
    } catch (e) { this.source.textContent = e.name === 'AbortError' ? 'The probes were stopped: the values measured so far are shown.' : String(e); }
    this.live = null; this.liveButton.textContent = 'Run the probes';
  }
}
