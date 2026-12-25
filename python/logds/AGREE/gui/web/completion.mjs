// completion.mjs - drop-down suggestions for the AGrEe program language while typing.
//
//   import { complete } from './completion.mjs';
//   const r = complete(catalog, text, cursor);          // -> { from, to, options: [{label, type, detail, apply?, boost}] } | null
//
// The result has the shape of a CodeMirror 6 CompletionResult (`from`, `options`), so the editor uses it as `autocompletion({override: [ctx => complete(catalog, doc, pos)]})`.
// `catalog` is the output of `dump_catalog` (operators / losses / optimizers with parameters, defaults and closed choices): the suggestions come from the engine's own declarations.
// Tolerant, line-oriented scan of the text BEFORE the cursor (an unfinished program is the normal case while typing); when the ANTLR grammar exists, the section/scope facts below are read from its
// parse tree instead and only the ranking stays here. Syntax (language/AGrEe.g4, language/NOTATION.md): `name := expression` assigns, `=` compares; operators are mathematical
// notation (Σ_j, ⊙, ∧_P, …) or, where the notation is the API, `Name(T1,…,Tn; param=value, …)`; an optimizer / loss is `Name(tensors){param=value, …}`; time indices are `h[t]`, `h[t-1]`.
export const KEYWORDS = {
  header: ['program'],
  sections: ['in:', 'par:', 'states:'],
  inDecl: ['static', 'grad sequence'],
  parDecl: ['zero', 'rand', 'rand with seed', 'scale', 'gradless'],
  body: ['fixpoint loop', 'recurrent loop', 'end loop', 'out:', 'track:'],
  loop: ['warm-start', 'tol', 'for steps', 'do steps', 'throw @not converged'],
  training: ['training with', 'steps', 'logging every', 'max norm', 'grad clip', 'contribution', 'node', 'off', 'inf'],
  lossInput: ['dense', 'coo', 'stream'],
};
export const STYLE = { assign: ':=', paramSep: '=' };
// notation suggestions in expression position: [what is typed, label shown, node it becomes]
export const SYMBOLS = [['Σ_', 'Σ_j  sum over j', 'Aggregate SUM / EinsteinSum'], ['Π_', 'Π_j  product', 'Aggregate PRODUCT'], ['max_', 'max_j', 'Aggregate MAX'], ['min_', 'min_j', 'Aggregate MIN'],
  ['⊙', '⊙  Hadamard', 'HadamardProduct'], ['∧_P', '∧_P  product AND', 'ProductAnd'], ['∨_P', '∨_P  product OR', 'ProductOr'], ['∧_G', '∧_G  Gödel AND', 'GoedelAnd'], ['∨_G', '∨_G  Gödel OR', 'GoedelOr'],
  ['⊗', '⊗  Łukasiewicz AND', 'LukasiewiczAnd'], ['⊕_', '⊕_ε  Łukasiewicz OR', 'LukasiewiczOr'], ['⇒_L', '⇒_L  implication', 'FuzzyImplication'], ['⇒_G', '⇒_G  implication', 'FuzzyImplication'],
  ['¬', '¬  not', 'Logical not'], ['∀_', '∀_i  for all', 'LogicalQuantifier AllCount'], ['∃_', '∃_i  exists', 'LogicalQuantifier AllExist'], ['√', '√  square root', 'Sqrt'], ['²', '²  square', 'Square'],
  ['ln ', 'ln  natural log', 'Log'], ['log₂ ', 'log₂', 'Log2'], ['log₁₀ ', 'log₁₀', 'Log10'], ['tanh ', 'tanh', 'Tanh'], ['σ(', 'σ(  sigmoid', 'Sigmoid'], ['if ', 'if … then … else …', 'Where']];

const WORD = /[\p{L}\p{Sm}_@][\p{L}\p{N}\p{Sm}_.\-]*$/u;   // names and math symbols (Σ, √, ⊙) are words
const IDENT = /[A-Za-z_]\w*/g;

function analyse(before) {
  const lines = before.split('\n'); const st = { section: 'start', names: new Map(), loopDepth: 0, inLoop: false, program: false };
  for (let i = 0; i < lines.length - 1; i++) {                       // complete lines only: the current line is handled by the cursor logic
    const l = lines[i].trim(); if (!l) continue;
    let m;
    if (/^program\b/.test(l)) { st.program = true; st.section = 'head'; continue; }
    if ((m = /^(in|par|states|out|track):/.exec(l))) { st.section = m[1]; }
    if (/^training with\b/.test(l)) { st.section = 'training'; }
    if (/^(fixpoint|recurrent)\b.*\bloop\b/.test(l)) { st.loopDepth++; st.inLoop = true; st.section = 'body'; continue; }
    if (/^end loop\b/.test(l)) { st.loopDepth = Math.max(0, st.loopDepth - 1); st.inLoop = st.loopDepth > 0; continue; }
    const body = l.replace(/^(in|par|states|out|track):/, '').trim();
    if (st.section === 'in' || st.section === 'par' || st.section === 'states') {
      for (const d of body.split(';')) {                               // `static x [i,j]`, `rand with seed 3 scale 0.1 gradless w [n,m]`
        const t = /([A-Za-z_]\w*)\s*(\[[^\]]*\]|int|float)?\s*$/.exec(d.trim());
        if (t && !KEYWORDS.inDecl.concat(KEYWORDS.parDecl).includes(t[1])) st.names.set(t[1], { kind: st.section, shape: t[2] || '' });
      }
    } else if ((m = /^([A-Za-z_]\w*)\s*(\[[^\]]*\])?\s*:=/.exec(l))) st.names.set(m[1], { kind: 'node', shape: '' });
  }
  return st;
}

// the innermost unclosed call at the end of `line`: { name, argIndex, used:Set(param names), afterEquals:{param, prefix}|null }
function callContext(line) {
  const stack = []; let inStr = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (c === '"') inStr = !inStr;
    if (inStr) continue;
    if (c === '(') { const m = /([A-Za-z_]\w*)\s*$/.exec(line.slice(0, i)); stack.push({ name: m ? m[1] : null, start: i + 1 }); }
    else if (c === ')') stack.pop();
  }
  if (!stack.length) return null;
  const top = stack[stack.length - 1]; const args = line.slice(top.start);
  const used = new Set([...args.matchAll(/([A-Za-z_]\w*)\s*=(?!=)/g)].map(x => x[1]));
  const tail = args.slice(Math.max(args.lastIndexOf(','), args.lastIndexOf(';')) + 1);
  const eq = /^\s*([A-Za-z_]\w*)\s*=\s*"?([^",]*)$/.exec(tail);
  return { name: top.name, used, afterEquals: eq ? { param: eq[1], prefix: eq[2] } : null, inParams: args.includes(';') };
}

const kw = (list, type = 'keyword') => list.map(k => ({ label: k, type, boost: 0 }));
const info = (e) => e.params.map(p => `${p.name}${p.required ? '' : '?'}: ${p.type}${p.choices?.length ? ' ' + p.choices.join('|') : ''}${p.default && !p.required ? ' = ' + p.default : ''}`).join('\n');

export function complete(catalog, text, cursor, opts = {}) {
  const before = text.slice(0, cursor); const curLine = before.slice(before.lastIndexOf('\n') + 1);
  const st = analyse(before); const entries = catalog.entries; const style = { ...STYLE, ...opts.style };
  const byName = new Map(); for (const e of entries) { byName.set(e.name, e); for (const a of e.aliases || []) byName.set(a, e); }
  const word = (WORD.exec(curLine) || [''])[0].replace(/^[ΣΠ√¬](?=[^_])/u, ''); const from = cursor - word.length;
  let options = []; let fromPos = from;
  const tensors = [...st.names].map(([n, v]) => ({ label: n, type: 'variable', detail: `${v.kind}${v.shape ? ' ' + v.shape : ''}`, boost: 2 }));
  const notated = new Set(SYMBOLS.flatMap(x => x[2].split(' / ')).flatMap(x => x.split(' ')));   // nodes that have a notation: their call form ranks below it
  const opers = [...entries.filter(e => e.kind === 'operator').map(e => ({ label: e.name, type: 'function', detail: 'operator', info: info(e), apply: e.name + '(', boost: notated.has(e.name) ? -1 : 1 })),
    ...SYMBOLS.map(([ins, lab, node]) => ({ label: lab, type: 'text', detail: node, apply: ins, boost: 5 }))];

  const call = callContext(curLine);
  if (st.inLoop && /\[[^\]]*$/.test(curLine) && !/\[[^\]]*\]\s*$/.test(curLine)) {                // time index (also inside a call): h[t], h[t-1]
    options = ['t', 't-1', 't-2'].map(l => ({ label: l, type: 'variable', detail: 'time index', boost: 3 }));
  } else if (call && call.afterEquals) {                                        // value of a parameter: its closed choices, else booleans
    const e = byName.get(call.name); const p = e && e.params.find(x => x.name === call.afterEquals.param);
    const vals = p ? (p.choices?.length ? p.choices : p.type === 'bool' ? ['true', 'false'] : []) : [];
    const pre = call.afterEquals.prefix; fromPos = cursor - pre.length;
    options = vals.map(v => ({ label: v, type: 'enum', detail: `${call.name}.${p.name}`, boost: 3 }));
  } else if (call) {                                                     // inside a call: parameters not given yet, tensors, nested operators
    const e = byName.get(call.name);
    if (e && call.inParams) options.push(...e.params.filter(p => !call.used.has(p.name)).map(p => ({ label: p.name, type: 'property', detail: `${p.type}${p.required ? ' (required)' : ' = ' + p.default}`, apply: p.name + style.paramSep, boost: p.required ? 4 : 3 })));
    if (!call.inParams) { options.push(...tensors, ...opers); if (e) options.push({ label: ';  parameters', type: 'keyword', detail: e.name, apply: '; ', boost: -1 }); }
  } else if (/^\s*$/.test(curLine) || WORD.test(curLine) && /^\s*[\p{L}\p{Sm}_@][\p{L}\p{N}\p{Sm}_.\-]*$/u.test(curLine)) {   // start of a statement
    if (!st.program) options = kw(KEYWORDS.header);
    else switch (st.section) {
      case 'head': options = kw(KEYWORDS.sections); break;
      case 'in': options = [...kw(KEYWORDS.inDecl), ...kw(KEYWORDS.sections.concat(['out:']))]; break;
      case 'par': case 'states': options = [...kw(KEYWORDS.parDecl), ...kw(KEYWORDS.sections)]; break;
      case 'out': options = [...kw(KEYWORDS.lossInput), ...entries.filter(e => e.kind !== 'operator').map(e => ({ label: e.name, type: e.kind === 'loss' ? 'class' : 'interface', detail: e.kind, info: info(e), apply: e.name + '(', boost: 2 })), ...tensors, ...kw(KEYWORDS.body.slice(3)), ...kw(KEYWORDS.training)]; break;
      case 'training': options = kw(KEYWORDS.training); break;
      default: options = [...kw(KEYWORDS.body), ...(st.inLoop ? kw(KEYWORDS.loop) : []), ...tensors, ...opers, ...kw(KEYWORDS.sections)];
    }
  } else if (/:=\s*[\p{L}\p{Sm}_]*$/u.test(curLine) || /[+\-*\/,⊙·∧∨⊗⊕⇒]\s*[\p{L}\p{Sm}_]*$/u.test(curLine)) {            // right-hand side
    options = [...tensors, ...opers];
  } else if (word && ['head', 'body', 'in', 'par', 'states'].includes(st.section) && /:=/.test(curLine)) options = [...tensors, ...opers];      // a further factor or a reducer's operand: `Σ A`, `W h`
  const q = (fromPos === from ? word : '').toLowerCase();
  const rank = o => { const l = o.label.toLowerCase(); return (l.startsWith(q) ? 0 : l.includes(q) ? 1 : 9) - (o.boost || 0) * 0.01; };
  options = options.filter(o => !q || o.label.toLowerCase().includes(q)).sort((a, b) => rank(a) - rank(b) || a.label.localeCompare(b.label));
  return options.length ? { from: fromPos, to: cursor, options, filter: false } : null;
}
