// tensors.mjs - the tab shown before a run: where every tensor the model takes from outside comes from (a .npy or CSV file, or cells typed in the graph editor), and the tensors a run returns.
import { pinPreview } from './preview.mjs';
const h = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k); return e; };

export class Tensors {
  // edit(f): change the model; ask(request): the service; cells(name): select the tensor in the graph editor; results(): the tensors the last run returned; files: the <dialog>
  constructor(o) { Object.assign(this, o); this.found = new Map(); this.folder = ''; this.trained = { start: 'auto', file: '', more: true }; this.files.querySelector('#files-close').onclick = () => this.files.close(); this.files.querySelector('#files-go').onclick = () => this.browse(this.files.querySelector('#files-in').value); this.files.querySelector('#files-in').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); this.browse(e.target.value); } }; }
  wanted(m) {                                                            // [{name, what, shape, needed}]
    const size = d => typeof d === 'number' ? d : m.axes?.[d] ?? d, r = (m.inputs || []).map(i => ({ name: i.name, what: i.kind === 'sequence' ? 'sequence' : 'input', shape: [...(i.kind === 'sequence' ? ['T'] : []), ...i.shape.map(size)], needed: true }));
    for (const l of m.losses || []) if (l.target && !r.some(x => x.name === l.target)) r.push({ name: l.target, what: 'target', shape: ['rows', 'columns'], needed: true });
    for (const p of m.parameters || []) r.push({ name: p.name, what: p.requires_grad === false ? 'constant' : 'parameter', shape: p.shape.map(size), start: p.init?.type === 'randn' ? 'random' : 'zeros' }); for (const s of m.states || []) r.push({ name: s.name, what: 'state', shape: s.shape.map(size), start: s.init?.type === 'randn' ? 'random' : 'zeros' }); return r;
  }
  missing(m, train = true) {                                               // a test needs the inputs its outputs come from; a loss written as an expression is left out with its target (drop_unavailable in the engine)
    const ops = new Map((m.operations || []).map(o => [o.name, o])), read = new Set(), todo = m.outputs?.length ? [...m.outputs] : [...ops.keys()], source = new Map((m.feedback || []).map(f => [f.state, f.producer ?? f.from])); if (m.feedback?.length) todo.push(...ops.keys());
    while (todo.length) { const n = todo.pop(); if (read.has(n)) continue; read.add(n); todo.push(...(ops.get(n)?.inputs || []), ...(source.has(n) ? [source.get(n)] : [])); }
    return this.wanted(m).filter(w => w.needed && (train || read.has(w.name)) && !m.tensors?.[w.name] && !m.data?.[w.name]).map(w => w.name);
  }
  async check(w, path) { const key = JSON.stringify([w.shape, path]); if (!this.found.has(key)) { this.found.set(key, null); this.found.set(key, await this.ask({ cmd: 'tensor', path, shape: w.shape }, true)); this.draw(); } return this.found.get(key); }
  again() { this.found.clear(); this.draw(); }
  setPath(name, path) { path = path.trim(); this.found.clear(); this.edit(m => { m.tensors ??= {}; if (path) m.tensors[name] = path; else delete m.tensors[name]; if (!Object.keys(m.tensors).length) delete m.tensors; }); }
  row(w, m) {
    const path = m.tensors?.[w.name] || '', i = h('input', { value: path, placeholder: w.needed ? 'path of a .npy or .csv file' : `starts as ${w.start}`, spellcheck: false }); i.setAttribute('aria-label', `file of ${w.name}`); i.onchange = () => this.setPath(w.name, i.value);
    const seen = path ? this.found.get(JSON.stringify([w.shape, path])) : null, state = h('span', { className: 'state' }); if (path && seen === undefined) this.check(w, path);
    if (path) { if (!seen) state.textContent = 'Reading\u2026'; else if (seen.ok) state.textContent = `[${seen.shape.join(', ')}]${seen.sparse ? `, ${seen.nonzeros} cells` : ''}`; else { state.textContent = seen.error; state.classList.add('message'); } }
    else if (m.data?.[w.name]) state.textContent = 'cells written in the model'; else if (w.needed) { state.textContent = 'no values yet'; state.classList.add('message'); }
    const look = h('button', { textContent: 'View', disabled: !seen?.ok, onclick: e => pinPreview(this.preview, w.name, { constant: seen }, e) });
    return h('tr', {}, h('th', { scope: 'row', textContent: w.name }), h('td', { textContent: `${w.what} [${w.shape.join(', ')}]` }), h('td', { className: 'path' }, i), h('td', {}, h('button', { textContent: 'Choose\u2026', onclick: () => { this.choose(p => this.setPath(w.name, p), path); } }), look, h('button', { textContent: 'Edit cells', onclick: () => this.cells(w.name) })), h('td', {}, state));
  }
  draw() {
    const m = this.model(); if (!m || !this.root.offsetParent) return; if (this.root.contains(document.activeElement) && document.activeElement.matches('input')) { document.activeElement.addEventListener('blur', () => setTimeout(() => this.draw()), { once: true }); return; }
    const all = this.wanted(m), need = all.filter(w => w.needed), rest = all.filter(w => !w.needed), body = h('div'), section = (t, l) => { if (l.length) body.append(h('h2', { textContent: t }), h('table', {}, ...l.map(w => this.row(w, m)))); };
    section('Inputs', need); if (!need.length) body.append(h('h2', { textContent: 'Inputs' }), h('p', { textContent: 'This model takes no input.' })); section('First values', rest);
    // the model: what a training run leaves, and where the next run takes its parameters from
    const t = this.trained, start = h('select', {}, h('option', { value: 'auto', textContent: 'first values to train, the trained model to test' }), h('option', { value: '', textContent: 'their first values' }), h('option', { value: 'last', textContent: t.step === undefined ? 'the last training run (none yet)' : `the last training run (step ${t.step})`, disabled: t.step === undefined }), h('option', { value: 'file', textContent: t.file ? t.file.split(/[/\\\\]/).pop() : 'a saved model\u2026' })); start.value = t.start === t.file && t.file ? 'file' : t.start; start.setAttribute('aria-label', 'parameters start from');
    start.onchange = () => { if (start.value === 'file') { start.value = 'auto'; this.choose(p => { t.file = t.start = p; this.draw(); }, t.file, true); } else { t.start = start.value; this.draw(); } };
    const more = h('input', { type: 'checkbox', checked: t.more, disabled: !t.start || t.start === 'auto' }); more.onchange = () => { t.more = more.checked; }; body.append(h('h2', { textContent: 'Trained model' }), h('p', {}, h('label', {}, 'The parameters start from ', start)), h('p', {}, h('label', {}, more, ' When training from a saved model, run all the steps again (otherwise only up to the total number of steps)')), h('p', {}, h('button', { textContent: 'Save the trained model\u2026', disabled: t.step === undefined, onclick: () => { const a = h('a', { href: '/api/trained', download: `${m.name || 'model'}.model.yaml` }); a.click(); } })));
    body.append(h('h2', { textContent: 'Returned' })); const out = m.outputs || [], res = this.results(), ops = [...(m.operations || []), ...(m.parameters || []), ...(m.states || [])].map(o => o.name).filter(n => !out.includes(n) && !n.startsWith('_'));
    const set = f => this.edit(q => { q.outputs = f(q.outputs || []); if (!q.outputs.length) delete q.outputs; });
    if (out.length) body.append(h('table', {}, ...out.map(n => h('tr', {}, h('th', { scope: 'row', textContent: n }), h('td', {}, h('button', { textContent: 'View', disabled: !res[n], onclick: e => pinPreview(this.preview, n, { constant: { ...res[n] } }, e) }), h('button', { textContent: 'Do not return', onclick: () => set(l => l.filter(x => x !== n)) })), h('td', { textContent: res[n] ? `[${res[n].shape.join(', ')}] from the last run` : 'not computed yet' })))));
    const pick = h('select', {}, h('option', { value: '', textContent: 'Return another tensor\u2026' }), ...ops.map(n => h('option', { value: n, textContent: n }))); pick.setAttribute('aria-label', 'return a tensor'); pick.onchange = () => { if (pick.value) set(l => [...l, pick.value]); };
    const dir = h('input', { value: m.outputs_dir || '', placeholder: 'not written to files', spellcheck: false }); dir.onchange = () => this.edit(q => { if (dir.value.trim()) q.outputs_dir = dir.value.trim(); else delete q.outputs_dir; });
    body.append(h('p', {}, pick), h('label', { className: 'dir' }, 'Folder for the returned tensors (.npy)', dir)); this.root.replaceChildren(body);
  }
  choose(done, path = '', every = false) { this.done = done; this.every = every; this.browse(path ? path.replace(/[^/\\]*$/, '') : this.folder); this.files.showModal(); }
  async browse(where) {
    const r = await (await fetch('/api/files?in=' + encodeURIComponent(where || '') + (this.every ? '&all=1' : ''))).json(), list = this.files.querySelector('#files-list'); if (r.error) { list.replaceChildren(h('li', { className: 'message', textContent: r.error })); return; }
    this.folder = r.folder; this.files.querySelector('#files-in').value = r.folder; const go = (t, p) => h('li', {}, h('button', { textContent: t, onclick: () => this.browse(p) })), kinds = { dense: 'dense, .npy', sparse: 'sparse, .npy files', cells: 'one cell per line' };
    list.replaceChildren(...(r.parent !== r.folder ? [go('Parent folder', r.parent)] : []), ...r.folders.map(f => go(f + '/', r.folder.replace(/[/\\]$/, '') + '/' + f)), ...r.files.map(f => h('li', {}, h('button', { className: 'file', onclick: () => { this.files.close(); this.done(f.path); } }, f.name, h('small', { textContent: ' ' + (kinds[f.kind] || '') })))));
    if (!r.files.length) list.append(h('li', { className: 'hint', textContent: this.every ? 'No file in this folder.' : 'No .npy or .csv file in this folder.' }));
  }
}
