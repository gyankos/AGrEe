// maths.mjs - what the program editor draws in place of the text of a line: colours, sub- and superscripts, fractions and matrices. Pure functions of one line (no editor, no DOM), so that they are
// tested in Node (test_maths.mjs); app.mjs turns the result into CodeMirror decorations.
export const WORDS = /^(static|sequence|grad|zero|rand|with|seed|scale|gradless|warm-start|tol|for|steps|do|throw|logging|every|max norm|clip|contribution|node|off|if|then|else|dense|coo|stream)\b/;
export const TOKEN = /("[^"]*")|((?:#|\/\/|%).*)|\b\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|(?:program|in|par|states|out|track):?(?=[\s:])|\b(?:training with|end loop|fixpoint|recurrent|loop)\b|\b(?:static|sequence|grad|zero|rand|with seed|scale|gradless|warm-start|tol|for steps|do steps|steps|throw @not converged|logging every|max norm|clip|contribution|node|off|if|then|else|dense|coo|stream)\b|(?:\bmax|\bmin|\bln|log₂|log₁₀|\btanh)(?![A-Za-z0-9])|:=|[ΣΠ∀∃∧∨¬⇒⊗⊕⊙·√≥≤≠²+\-*/<>=]\u0303?|\\[A-Za-z]+|[A-Za-zͰ-Ͽ][A-Za-z0-9Ͱ-Ͽ]*(?=\()/g;
export const cls = t => t[0] === '"' ? 'tok-str' : /^(#|\/\/|%)/.test(t) ? 'tok-com' : /^\d/.test(t) ? 'tok-num' : /^(program|in|par|states|out|track|training with|end loop|fixpoint|recurrent|loop):?$/.test(t) ? 'tok-section'
  : /^(max|min|ln|log[₂₁]|tanh|:=|\\|[^A-Za-zͰ-Ͽ])/.test(t) && !/^max norm$/.test(t) || /^[ΣΠ]/.test(t) ? 'tok-sym' : WORDS.test(t) ? 'tok-word' : 'tok-call';
export const SCRIPT = /(?<=[ΣΠ∀∃∧∨⇒⊕<>=\u0303]|\bmax|\bmin|\]|\^\{[^}]*\})_(\{[^}]*\}|[A-Za-z0-9Ͱ-Ͽ]+)|\^(\{[^}]*\}|\d+|[A-Za-z][A-Za-z0-9]*)/g;
export const commentAt = line => { let q = false; for (let i = 0; i < line.length; i++) { if (line[i] === '"') q = !q; else if (!q && (line[i] === '#' || line[i] === '%' || line[i] === '/' && line[i + 1] === '/')) return i; } return line.length; };

const OPEN = '([{', CLOSE = ')]}';
// how deep every character is in brackets, strings and |absolute values| (a bar closes the last one opened at its level)
function levels(s, end) {
  const deep = [], stack = []; let q = false;
  for (let i = 0; i < end; i++) {
    const c = s[i];
    if (q) { deep[i] = Infinity; if (c === '"') q = false; continue; } if (c === '"') { q = true; deep[i] = Infinity; continue; }
    const closes = CLOSE.includes(c) || c === '|' && stack.at(-1) === '|'; if (closes) { stack.pop(); deep[i] = stack.length; continue; }
    deep[i] = stack.length; if (OPEN.includes(c) || c === '|') stack.push(c);
  }
  return deep;
}
// The two sides of every `/` of a line, as the grammar reads it: a product on the right, everything multiplied or divided so far on the left. Returns [{from, bar, to}], the enclosing ones first.
const ENDS = /[+\-,;:=<>≥≤≠≔!∧∨⇒⊗⊕]/, WORD = /^(if|then|else)$/;
export function fractions(line) {
  const end = commentAt(line), deep = levels(line, end), out = [];
  const stops = (i, right) => {                                              // the character ends the operand
    const c = line[i]; if (right && (c === '/' || c === '⊙' || c === '·' || c === '*')) return true;
    if ((c === '-' || c === '+') && /[0-9.][eE]$/.test(line.slice(0, i)) && /[0-9]/.test(line[i + 1] || '')) return false;       // 1e-3
    return ENDS.test(c);
  };
  for (let i = 0; i < end; i++) {
    if (line[i] !== '/' || deep[i] === Infinity) continue; const d = deep[i]; let a = i, b = i + 1;
    const word = k => { let x = k, y = k; while (/[A-Za-z]/.test(line[x - 1] || '')) x--; while (/[A-Za-z]/.test(line[y + 1] || '')) y++; return WORD.test(line.slice(x, y + 1)); };
    while (a > 0 && deep[a - 1] >= d && !(deep[a - 1] === d && (stops(a - 1, false) || word(a - 1)))) a--;
    const lead = /^\u0303?_(\{[^}]*\}|[A-Za-z0-9.]+)(?=\s)/.exec(line.slice(a, i)); if (lead && a > 0) a += lead[0].length;         // the subscript of the operator before: x ∧_P a / b
    while (b < end && deep[b] >= d && !(deep[b] === d && (stops(b, true) && line.slice(i + 1, b).trim() !== '' || word(b)))) b++;
    while (/\s/.test(line[a] || '')) a++; while (b > i && /\s/.test(line[b - 1])) b--;
    if (line.slice(a, i).trim() && line.slice(i + 1, b).trim()) out.push({ from: a, bar: i, to: b });
  }
  return out.sort((x, y) => (y.to - y.from) - (x.to - x.from) || x.from - y.from);
}
export const outermost = l => l.filter(f => !l.some(g => g !== f && g.from <= f.from && g.to >= f.to));
// (a + b) alone above or below the bar needs no parentheses
export function bare(s) {
  s = s.trim(); while (s[0] === '(' && s.at(-1) === ')') { let n = 0, whole = true; for (let i = 0; i < s.length - 1; i++) { if (s[i] === '(') n++; else if (s[i] === ')' && --n === 0) whole = false; } if (!whole) break; s = s.slice(1, -1).trim(); } return s;
}
// the numbers given to a parameter: C [1,h] := [0, 2.5, 0; 1, 2, 3]
export function matrix(line) {
  const n = '\\s*-?\\s*(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?\\s*', m = new RegExp(`(?<=(?::=|≔)\\s*)\\[(${n}(?:[,;]${n})*)\\]`).exec(line.slice(0, commentAt(line))); if (!m) return null;
  const rows = m[1].split(';').map(r => r.split(',').map(x => x.replace(/\s/g, ''))); return rows.every(r => r.length === rows[0].length) ? { from: m.index, to: m.index + m[0].length, rows } : null;
}
// A piece of a line as a small tree: {text, cls} | {sub} | {sup} | {num, den}, each of the last four a list of the same
export function pieces(s) {
  const out = [], top = outermost(fractions(s)).sort((x, y) => x.from - y.from); let at = 0;
  const plain = t => {
    const marks = []; let m; TOKEN.lastIndex = 0; while ((m = TOKEN.exec(t))) if (m[0]) marks.push([m.index, m.index + m[0].length, cls(m[0])]); const scripts = []; SCRIPT.lastIndex = 0; while ((m = SCRIPT.exec(t))) scripts.push([m.index, m.index + m[0].length, m[0][0] === '_' ? 'sub' : 'sup', m[0].replace(/^[_^]\{?|\}$/g, '')]);
    let i = 0; while (i < t.length) {
      const sc = scripts.find(x => x[0] === i); if (sc) { out.push({ [sc[2]]: pieces(sc[3]) }); i = sc[1]; continue; }
      const mk = marks.find(x => x[0] <= i && i < x[1]), next = Math.min(t.length, ...scripts.map(x => x[0]).filter(x => x > i), mk ? mk[1] : Math.min(t.length, ...marks.map(x => x[0]).filter(x => x > i))); out.push({ text: t.slice(i, next), cls: mk?.[2] || '' }); i = next;
    }
  };
  for (const f of top) { plain(s.slice(at, f.from)); out.push({ num: pieces(bare(s.slice(f.from, f.bar))), den: pieces(bare(s.slice(f.bar + 1, f.to))) }); at = f.to; } plain(s.slice(at)); return out;
}
// LaTeX typed or pasted -> the notation of the language: \frac{a}{b}, \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}. Returns the changes {from, to, insert}.
export function latex(doc) {
  const out = []; const group = i => { while (/\s/.test(doc[i] || '')) i++; if (doc[i] !== '{') return null; let n = 0; for (let k = i; k < doc.length; k++) { if (doc[k] === '{') n++; else if (doc[k] === '}' && --n === 0) return [i + 1, k]; else if (doc[k] === '\n') return null; } return null; };
  const again = s => { for (const c of latex(s).reverse()) s = s.slice(0, c.from) + c.insert + s.slice(c.to); return s; }, one = s => /^[\wͰ-Ͽ.]+(\[[^\]]*\]|\([^()]*\))*$/.test(s) || bare(s) !== s, wrap = (s, product) => one(s) || product && !/[+\-<>=∧∨⇒⊗⊕;]/.test(s) ? s : `(${s})`;
  for (let i = doc.indexOf('\\frac'); i >= 0; i = doc.indexOf('\\frac', i + 1)) { if (out.some(c => c.from <= i && i < c.to)) continue; const a = group(i + 5), b = a && group(a[1] + 1); if (!b) continue; const num = again(doc.slice(...a)).trim(), den = again(doc.slice(...b)).trim(); if (num && den) out.push({ from: i, to: b[1] + 1, insert: `${wrap(num, true)} / ${wrap(den)}` }); }
  const env = /\\begin\{([bpvB]?matrix)\}([\s\S]*?)\\end\{\1\}/g; let m; while ((m = env.exec(doc))) out.push({ from: m.index, to: m.index + m[0].length, insert: '[' + m[2].split('\\\\').map(r => r.split('&').map(x => x.trim()).join(', ')).filter(r => r).join('; ') + ']' });
  return out.sort((x, y) => x.from - y.from);
}
