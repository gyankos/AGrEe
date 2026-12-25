// the grammar accepts the example programs, rejects broken ones, and builds the expected tree (precedence, juxtaposition, index lists). Run through build_ts.sh.
import { CharStream, CommonTokenStream, BaseErrorListener } from 'antlr4ng'; import { readFileSync, readdirSync } from 'node:fs'; import assert from 'node:assert/strict';
import { AGrEeLexer } from './gen/AGrEeLexer.ts'; import { AGrEeParser } from './gen/AGrEeParser.ts';
export function parse(text) {
  const errs = []; const L = new BaseErrorListener(); L.syntaxError = (r, o, line, col, msg) => errs.push(`${line}:${col} ${msg}`);
  const lx = new AGrEeLexer(CharStream.fromString(text)); lx.removeErrorListeners(); lx.addErrorListener(L);
  const ps = new AGrEeParser(new CommonTokenStream(lx)); ps.removeErrorListeners(); ps.addErrorListener(L);
  const tree = ps.program(); return { errs, tree, ps };
}
const dir = new URL('./examples/', import.meta.url).pathname.replace('/test_grammar.bundle.mjs', ''); let n = 0;
const ok = (name, f) => { f(); n++; console.log('ok', name); };
const examples = process.argv[2] || '/home/claude/agree/python/logds/AGREE/gui/language/examples';
for (const f of readdirSync(examples).filter(f => f.endsWith('.agree'))) ok('parses ' + f, () => assert.deepEqual(parse(readFileSync(examples + '/' + f, 'utf8')).errs, []));
const tree = (src) => { const r = parse('program p:\n' + src + '\n'); assert.deepEqual(r.errs, []); return r.tree.toStringTree(r.ps); };
ok('Σ body is the product, + stays outside', () => { const t = tree('Y := Σ_j A[i,j] B[j,k] + C'); assert.match(t, /\(addExpr \(mulExpr \(prodExpr \(unaryExpr \(reducer Σ\)[^]*\) \+ \(mulExpr/); });
ok('∧ binds tighter than ∨', () => { const t = tree('Y := a ∧_P b ∨_G c'); assert.match(t, /\(orExpr \(andExpr [^]*∨ \(sub _ \(ident G\)\) \(andExpr/); });
ok('time index with offset', () => assert.match(tree('h[t] := W h[t-1]'), /\(indexItem \(ident t\) - 1\)/));
ok('both spellings', () => { assert.deepEqual(parse('program p:\nY := \\sum_j A[i,j] \\odot B[j,k]\n').errs, []); assert.deepEqual(parse('program p:\nY := Σ_j A[i,j] ⊙ B[j,k]\n').errs, []); });
ok('a name has no underscore; `_` starts a subscript', () => { assert.ok(parse('program p:\nw_1 := x\n').errs.length > 0); assert.deepEqual(parse('program p:\nm := max_i A[i,j]\n').errs, []); });
ok('the names of the engine keep theirs', () => assert.deepEqual(parse('program p:\ny := Clip(x; min_val=-1)\nout: slow := AdamW(y){weight_decay=0.1}\n     cross_entropy(y, t1)\n').errs, []));
ok('a minus between two terms is a subtraction', () => assert.match(tree('Y := a - b'), /\(addExpr \(mulExpr [^]*\) - \(mulExpr/));
ok('tensors written out, values as indices, a closing `;`', () => assert.deepEqual(parse('program p:\nA := [1,2,3; 4,5,6];\nv := [h,0]; w := [A[v], A[v+1]]\nr := A[1,0]\nq := Reshape(A; new_shape=[n, 2])\nc := A = 1\n').errs, []));
for (const bad of ['program b:\nloss := (x +\n', 'program b:\nloss := x ++ y\n', 'prog b:\n', 'program b:\nin: static x [n]\n']) ok('rejects ' + JSON.stringify(bad.slice(9, 30)), () => assert.ok(parse(bad).errs.length > 0));
console.log(n, 'checks passed');
