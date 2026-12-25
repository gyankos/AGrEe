// app.mjs - the AGrEe editor. ONE model (the JSON form of the YAML description) and two ways to edit it: the program text and the graph. An edit of either goes to agree_service, which returns the
// model, the other form and the diagnostics; both editors are then updated from that answer, and every error is shown in both (the line of the statement, the node of the graph).
import { EditorView, basicSetup } from 'codemirror';
import { EditorState, StateField, StateEffect, RangeSetBuilder } from '@codemirror/state';
import { Decoration, ViewPlugin, WidgetType } from '@codemirror/view';
import { autocompletion } from '@codemirror/autocomplete';
import { setDiagnostics } from '@codemirror/lint';
import { instance as graphviz } from '@viz-js/viz';
import { complete } from './completion.mjs';
import { GraphEditor } from './graph.mjs';
import { Tensors } from './tensors.mjs';
import { Machine } from './machine.mjs';
import { Decision } from './decision.mjs';
import { Dashboard } from './dashboard.mjs';
import { showPreview, hidePreview, pinPreview } from './preview.mjs';

const $ = id => document.getElementById(id);
const START = `program demo:
in: static X [b,2] static target [b,1];
par: rand with seed 1 scale 0.5 W [2,4]
     zero B [1,4]
     rand with seed 2 scale 0.5 V [4,1];
hidden := tanh(X W + B)
y := σ(hidden V)
loss := Σ (y - target)²
out: AdamW(loss){lr=0.05}
training with 200 steps logging every 10 steps
track: hidden, y
`;
const state = { model: null, yaml: '', diagnostics: [], lines: {}, catalog: { entries: [] }, compiledFor: null, history: {}, constants: {}, running: null, axes: {}, unsized: [], returned: {} };   // axes: sizes of the named axes (part of the model; kept here too because a program may need them before it compiles)

// ---- the service
async function ask(request, quiet = false) {
  const r = await fetch('/api', { method: 'POST', body: JSON.stringify(request) });
  const a = await r.json(); if (a.error && !quiet) log(a.error, true); return a;
}
function log(text, bad = false) { const li = document.createElement('li'); li.textContent = `${new Date().toLocaleTimeString()}  ${text}`; if (bad) li.className = 'bad'; $('log').append(li); while ($('log').children.length > 3000) $('log').firstChild.remove(); if ($('log').offsetParent) li.scrollIntoView({ block: 'nearest' }); }

// ---- program editor: highlighting, LaTeX spellings, sub/superscripts drawn in place (the source shows while the cursor is on them), suggestions
const SPELLINGS = { sum: 'Σ', prod: 'Π', forall: '∀', exists: '∃', wedge: '∧', vee: '∨', neg: '¬', lnot: '¬', implies: '⇒', Rightarrow: '⇒', otimes: '⊗', oplus: '⊕', odot: '⊙', cdot: '·', sqrt: '√', ge: '≥', le: '≤', ne: '≠', alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', lambda: 'λ', mu: 'μ', sigma: 'σ', theta: 'θ', eta: 'η', phi: 'φ', psi: 'ψ', omega: 'ω' };
const WORDS = /^(static|sequence|grad|zero|rand|with|seed|scale|gradless|warm-start|tol|for|steps|do|throw|logging|every|max norm|clip|contribution|node|off|if|then|else|dense|coo|stream)\b/;
class Hidden extends WidgetType { toDOM() { const e = document.createElement('span'); return e; } eq() { return true; } }
const TOKEN = /("[^"]*")|((?:#|\/\/|%).*)|\b\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|(?:program|in|par|states|out|track):?(?=[\s:])|\b(?:training with|end loop|fixpoint|recurrent|loop)\b|\b(?:static|sequence|grad|zero|rand|with seed|scale|gradless|warm-start|tol|for steps|do steps|steps|throw @not converged|logging every|max norm|clip|contribution|node|off|if|then|else|dense|coo|stream)\b|(?:\bmax|\bmin|\bln|log₂|log₁₀|\btanh)(?![A-Za-z0-9])|:=|[ΣΠ∀∃∧∨¬⇒⊗⊕⊙·√≥≤≠²+\-*/<>=]\u0303?|\\[A-Za-z]+|[A-Za-zͰ-Ͽ][A-Za-z0-9Ͱ-Ͽ]*(?=\()/g;
const cls = t => t[0] === '"' ? 'tok-str' : /^(#|\/\/|%)/.test(t) ? 'tok-com' : /^\d/.test(t) ? 'tok-num' : /^(program|in|par|states|out|track|training with|end loop|fixpoint|recurrent|loop):?$/.test(t) ? 'tok-section'
  : /^(max|min|ln|log[₂₁]|tanh|:=|\\|[^A-Za-zͰ-Ͽ])/.test(t) && !/^max norm$/.test(t) || /^[ΣΠ]/.test(t) ? 'tok-sym' : WORDS.test(t) ? 'tok-word' : 'tok-call';
function decorate(view) {                                                   // colours and in-place math of the visible lines
  const b = new RangeSetBuilder(), sel = view.state.selection.main;
  for (const { from, to } of view.visibleRanges)
    for (let pos = from; pos <= to;) {
      const line = view.state.doc.lineAt(pos), all = []; let m;
      TOKEN.lastIndex = 0; while ((m = TOKEN.exec(line.text))) all.push([m.index, m.index + m[0].length, Decoration.mark({ class: cls(m[0]) }), 0]);
      const comment = line.text.search(/#|\/\/|%/);
      const script = /(?<=[ΣΠ∀∃∧∨⇒⊕<>=\u0303]|\bmax|\bmin|\]|\^\{[^}]*\})_(\{[^}]*\}|[A-Za-z0-9Ͱ-Ͽ]+)|\^(\{[^}]*\}|\d+|[A-Za-z][A-Za-z0-9]*)/g;
      while ((m = script.exec(line.text))) {
        const s = line.from + m.index, e = s + m[0].length; if (comment >= 0 && m.index > comment || view.hasFocus && sel.from <= e && sel.to >= s) continue;
        const braces = m[0][1] === '{', i = m.index;
        all.push([i, i + (braces ? 2 : 1), Decoration.replace({ widget: new Hidden() }), 1]);
        all.push([i + (braces ? 2 : 1), i + m[0].length - (braces ? 1 : 0), Decoration.mark({ class: m[0][0] === '_' ? 'm-sub' : 'm-sup' }), 2]);
        if (braces) all.push([i + m[0].length - 1, i + m[0].length, Decoration.replace({ widget: new Hidden() }), 1]);
      }
      all.sort((x, y) => x[0] - y[0] || x[2].startSide - y[2].startSide); for (const [f, t, d] of all) if (t > f) b.add(line.from + f, line.from + t, d);
      pos = line.to + 1;
    }
  return b.finish();
}
const maths = ViewPlugin.fromClass(class { constructor(v) { this.decorations = decorate(v); } update(u) { if (u.docChanged || u.viewportChanged || u.selectionSet || u.focusChanged) this.decorations = decorate(u.view); } }, { decorations: p => p.decorations });
const setBadLines = StateEffect.define();
const badLines = StateField.define({
  create: () => Decoration.none,
  update(v, tr) { v = v.map(tr.changes); for (const e of tr.effects) if (e.is(setBadLines)) v = Decoration.set(e.value.map(l => Decoration.line({ class: 'line-error' }).range(tr.state.doc.line(l).from))); return v; },
  provide: f => EditorView.decorations.from(f),
});
let fromModel = false, timer = 0;                                            // fromModel: the text is being replaced by the graph's version, not typed
const spell = EditorView.inputHandler.of((view, from, to, text) => {         // `\sum` becomes Σ as soon as the word ends
  if (/^[A-Za-z]$/.test(text)) return false;
  const line = view.state.doc.lineAt(from), m = /\\([A-Za-z]+)$/.exec(line.text.slice(0, from - line.from)); if (!m || !SPELLINGS[m[1]]) return false;
  const keep = text, start = from - m[0].length; view.dispatch({ changes: { from: start, to, insert: SPELLINGS[m[1]] + keep }, selection: { anchor: start + 1 + keep.length } }); return true;
});
const editor = new EditorView({
  parent: $('editor'),
  state: EditorState.create({ doc: '', extensions: [basicSetup, maths, badLines, spell, EditorView.lineWrapping,
    autocompletion({ override: [ctx => { const r = complete(state.catalog, ctx.state.doc.toString(), ctx.pos); return r && (ctx.explicit || r.from < ctx.pos || ctx.matchBefore(/[(;=,\[]\s*$/)) ? { from: r.from, options: r.options, filter: false } : null; }] }),
    EditorView.updateListener.of(u => { if (u.docChanged && !fromModel) { clearTimeout(timer); timer = setTimeout(programChanged, 180); } })] }),
});
function setProgram(text) {
  if (text === editor.state.doc.toString()) return;
  fromModel = true; editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: text }, selection: { anchor: Math.min(editor.state.selection.main.head, text.length) } }); fromModel = false;
}

// ---- synchronisation: the newest request wins
let serial = 0;
const beyondText = m => m && { backend: m.backend, axes: state.axes, data: m.data, tensors: m.tensors, outputs_dir: m.outputs_dir, checkpoint: m.checkpoint, dot: m.dot, training: m.training, inputs: (m.inputs || []).map(i => ({ name: i.name, shape: [] })) };   // what of the model a program does not say
function setAxes(axes) { state.axes = axes; state.unsized = state.unsized.filter(n => !(n in axes)); return programChanged(); }
async function programChanged() {
  const mine = ++serial, a = await ask({ cmd: 'program', text: editor.state.doc.toString(), base: beyondText(state.model), dims: state.axes }); if (mine !== serial) return;
  state.unsized = [...new Set((a.diagnostics || []).map(d => /size of the axis '([^']+)'/.exec(d.message)?.[1]).filter(Boolean))];
  if (a.model) { state.model = a.model; state.axes = { ...state.axes, ...a.model.axes }; state.yaml = a.yaml; state.lines = a.lines; await graph.show(state.model); }
  problems(a.diagnostics || [], a.error); stale(!a.model);
}
async function modelChanged(model, opened = false) {
  const mine = ++serial, a = await ask(typeof model === 'string' ? { cmd: 'yaml', text: model } : { cmd: 'model', model }); if (mine !== serial) return;
  if (a.model) {
    if (opened) for (const [k, v] of Object.entries(a.renamed || {})) log(`renamed ${k} to ${v} (program names have no underscore)`);
    if (opened && Object.keys(a.folded || {}).length) log(`${Object.keys(a.folded).length} tensors that are read once are written inside the expression that reads them: ${Object.keys(a.folded).join(', ')}`);
    graph.rename(a.renamed || {}); state.model = a.model; state.axes = { ...a.model.axes }; state.unsized = []; state.yaml = a.yaml; state.lines = a.lines; setProgram(a.program); await graph.show(state.model);
    for (const w of a.warnings || []) log(w, true);
  }
  problems(a.diagnostics || [], a.error); stale(false);
}
function stale(is) { $('pane-graph').classList.toggle('stale', is); }
const graph = new GraphEditor({ svg: $('graph'), inspector: $('inspector'), palette: $('operators'), filter: $('filter'), catalog: () => state.catalog, axes: () => state.axes, unsized: () => state.unsized, setAxes, change: m => modelChanged(m), graphviz });

const tensors = new Tensors({ root: $('pane-tensors'), files: $('files'), preview: $('preview'), model: () => state.model, results: () => state.returned, ask, edit: f => { const m = structuredClone(state.model); f(m); modelChanged(m); }, cells: n => { tab('graph'); graph.reveal(n); } });
const dashboard = new Dashboard($('pane-dashboard'), log);

const about = async r => (await fetch('/api/machine', { method: 'POST', body: JSON.stringify(r) })).json(), choose = done => tensors.choose(done, '', true);
const machine = new Machine({ root: $('pane-hardware'), ask: about, choose, log }), decision = new Decision({ root: $('pane-decision'), ask: about, choose, graphviz });

// ---- problems: in the program, in the graph, in the bar under both, in the log
let logged = '';
function problems(list, error) {
  if (error) list = [...list, { line: 0, column: 0, message: error, node: '' }];
  state.diagnostics = list; const doc = editor.state.doc, at = d => Math.min(Math.max(d.line || state.lines[d.node] || 0, 0), doc.lines);
  const marks = list.filter(at).map(d => { const l = doc.line(at(d)), from = Math.min(l.from + (d.line ? d.column : 0), l.to); return { from, to: Math.max(from, l.to), severity: 'error', message: d.message }; });
  editor.dispatch(setDiagnostics(editor.state, marks)); editor.dispatch({ effects: setBadLines.of([...new Set(list.map(at).filter(Boolean))].sort((a, b) => a - b)) });
  graph.errors(list);
  $('problems').replaceChildren(...list.map(d => { const b = document.createElement('button'), l = at(d); b.textContent = `${l ? 'line ' + l + ': ' : ''}${d.node && !d.node.startsWith('_') && !d.message.includes(d.node) ? d.node + ': ' : ''}${d.message}`;
    b.onclick = () => { if (l) { editor.dispatch({ selection: { anchor: doc.line(l).from + (d.line ? Math.min(d.column, doc.line(l).length) : 0) }, scrollIntoView: true }); if (document.body.dataset.tab !== 'graph') editor.focus(); } if (d.node) graph.reveal(d.node); }; return b; }));
  const s = $('status'); s.textContent = list.length ? `${list.length} error${list.length > 1 ? 's' : ''}` : 'No errors'; s.className = list.length ? 'bad' : '';
  $('run').disabled = !state.running && (list.length > 0 || !state.model); $('save-yaml').disabled = list.length > 0;
  const key = list.map(d => d.message).join('\n'); if (key !== logged && key) for (const d of list) log(`${at(d) ? 'line ' + at(d) + ': ' : ''}${d.message}`, true); logged = key;
  $('title').textContent = state.model?.name || 'AGrEe'; if (document.body.dataset.tab === 'compiled') compiled(); tensors.draw();
}

// ---- compiled graph: Graphviz of what the JIT built; hovering a constant or a tracked tensor shows its values
async function compiled() {
  const box = $('compiled'), key = state.yaml;
  if (state.diagnostics.length) { box.textContent = 'The model has errors: correct them in the program or in the graph to see the compiled version.'; state.compiledFor = null; $('report').replaceChildren(); return; }
  if (state.compiledFor === key || !state.model) return; state.compiledFor = key;
  const a = await ask({ cmd: 'compile', model: state.model }); if (!a.ok) { box.textContent = a.error || 'Not compiled.'; return; }
  state.constants = a.constants; box.replaceChildren((await graphviz()).renderSVGElement(a.dot));
  const h = document.createElement('h3'); h.textContent = a.report.length ? 'What the JIT merged' : 'The JIT merged nothing'; const ul = document.createElement('ul'); for (const l of a.report) { const li = document.createElement('li'); li.textContent = l; ul.append(li); }
  $('report').replaceChildren(h, ul); markValues(); log(`compiled: ${a.report.length} fusions`);
}
const valuesOf = n => state.history[n] ? { steps: state.history[n] } : state.returned[n] ? { constant: state.returned[n] } : state.constants[n] ? { constant: state.constants[n] } : null;
function markValues() {
  for (const g of $('compiled').querySelectorAll('g.node')) {
    const name = g.querySelector('title')?.textContent; g.querySelector('title')?.remove(); if (name) g.dataset.name = name;
    g.classList.toggle('has-values', !!valuesOf(g.dataset.name)); g.onpointerenter = e => { const v = valuesOf(g.dataset.name); if (v) showPreview($('preview'), g.dataset.name, v, e); }; g.onpointerleave = () => hidePreview($('preview')); g.onclick = e => { const v = valuesOf(g.dataset.name); if (v) pinPreview($('preview'), g.dataset.name, v, e); };
  }
}

// ---- run
async function run() {
  if (state.running) { $('run').disabled = true; $('run').textContent = 'Stopping'; await fetch('/api/stop', { method: 'POST', body: '{}' }); return; }   // the run ends after its current step, with its model and outputs
  const train = $('train').checked, missing = tensors.missing(state.model, train); if (missing.length) { log(`no values for ${missing.join(', ')}: choose a file for each`, true); tab('tensors'); $('status').textContent = `${missing.join(', ')}: no values yet`; $('status').className = 'bad'; return; }
  const stop = state.running = new AbortController(); $('run').textContent = 'Stop'; state.history = {}; state.returned = {}; const t = tensors.trained, from = { ...t, start: t.start !== 'auto' ? t.start : !train && t.step !== undefined ? 'last' : '' }; log(train ? 'training started' : `testing started: forward pass only, ${from.start ? 'with a saved model' : 'with the first values of the parameters'}`); const live = train ? dashboard.start(state.model.name || 'model') : null; if (train) tab('dashboard');
  try {
    const r = await fetch('/api/run', { method: 'POST', body: JSON.stringify({ model: state.model, id: 1, train, start: from.start, more: from.more }), signal: stop.signal }); const reader = r.body.pipeThrough(new TextDecoderStream()).getReader(); let rest = '';
    for (;;) {
      const { done, value } = await reader.read(); if (done) break; rest += value; const lines = rest.split('\n'); rest = lines.pop();
      for (const l of lines) {
        const e = JSON.parse(l);
        if (e.event === 'step') {
          if (live) dashboard.step(live, e); for (const [n, t] of Object.entries(e.tracked)) (state.history[n] ??= []).push({ step: e.step, ...t });
          const vals = Object.entries(e.values).map(([n, v]) => `${n} ${v === null ? 'not finite' : v.toPrecision(5)}`).join('  '); log(train ? `step ${e.step}  ${vals}  gradient norm ${e.norms.map(x => x.toPrecision(4)).join(' / ')}` : `forward pass  ${vals}`); $('status').textContent = train ? `step ${e.step}  ${vals}` : `test  ${vals}`; $('status').className = '';
        } else { state.returned = e.outputs || {}; for (const [n, t] of Object.entries(state.returned)) log(`returned ${n} [${t.shape.join(', ')}]${state.model.outputs_dir ? ' in ' + state.model.outputs_dir : ''}`); if (e.saved_step !== undefined) { tensors.trained.step = e.saved_step; } log(e.ok ? (e.stopped ? 'run stopped, its model is kept' : 'run finished') : e.error, !e.ok); if (e.ok && !train) tab('tensors'); if (!e.ok) { $('status').textContent = e.error; $('status').className = 'bad'; } }
      }
    }
  } catch (e) { log(e.name === 'AbortError' ? 'run stopped' : String(e), e.name !== 'AbortError'); }
  if (live) live.live = false; dashboard.later(); state.running = null; $('run').textContent = 'Run'; $('run').disabled = false; tensors.draw(); markValues();
}

// ---- files and tabs
function save(name, text) { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); }
async function open(name, text) { log(`opened ${name}`); graph.forget(); state.model = null; state.axes = {}; state.returned = {}; tensors.trained = { start: 'auto', file: '', more: true }; state.history = {}; if (name.endsWith('.agree')) { setProgram(text); await programChanged(); } else await modelChanged(text, true); graph.fit(); }
function tab(name) { document.body.dataset.tab = name; for (const b of $('tabs').children) b.setAttribute('aria-selected', b.dataset.tab === name); hidePreview($('preview'), true); if (name === 'compiled') compiled(); if (name === 'dashboard') dashboard.later(); if (name === 'tensors') tensors.again(); if (name === 'hardware') machine.open(); if (name === 'decision') decision.open(); if (name === 'both' || name === 'graph') graph.fit(); editor.requestMeasure(); }
$('tabs').onclick = e => { if (e.target.dataset.tab) tab(e.target.dataset.tab); };
$('open').onclick = () => $('file').click(); $('file').onchange = async e => { const f = e.target.files[0]; if (f) await open(f.name, await f.text()); e.target.value = ''; };
$('save-program').onclick = () => save((state.model?.name || 'model') + '.agree', editor.state.doc.toString()); $('save-yaml').onclick = () => save((state.model?.name || 'model') + '.yaml', state.yaml);
$('run').onclick = run; $('arrange').onclick = () => graph.arrange(); $('fit').onclick = () => graph.fit();
Object.assign(window, { agree: { state, editor, graph, dashboard, tensors, machine, decision, open } });          // for the tests and the console

tab('both'); state.catalog = await ask({ cmd: 'catalog' }); graph.fillPalette();
const file = await (await fetch('/api/opened')).json(); tensors.folder = file.folder || ''; await open(file.name || 'demo.agree', file.text || START);
