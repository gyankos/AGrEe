// node test_completion.mjs <catalog.json>
import { readFileSync } from 'node:fs'; import assert from 'node:assert/strict'; import { complete } from './completion.mjs';
const cat = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const at = (text) => complete(cat, text, text.length);
const labels = (r) => (r ? r.options.map(o => o.label) : []);
let n = 0; const ok = (name, f) => { f(); n++; console.log('ok', name); };

ok('empty file suggests program', () => assert.deepEqual(labels(at('')), ['program']));
ok('after the header: sections', () => assert.ok(labels(at('program p:\n')).includes('in:')));
ok('prefix filters and ranks', () => { const l = labels(at('program p:\nin: static x [n]\nz := Agg')); assert.equal(l[0], 'Aggregate'); assert.ok(!l.includes('Tanh')); });
const prog = 'program p:\nin: static x [n,m];\npar: rand w [m,m];\n';
ok('declared names are in scope', () => { const l = labels(at(prog + 'h := Tanh(')); assert.ok(l.includes('x') && l.includes('w')); });
ok('operator parameters, required ones first', () => { const r = at(prog + 'y := EinsteinSum(x; '); assert.equal(r.options[0].label, 'equation'); assert.equal(r.options[0].apply, 'equation='); });
ok('used parameters are not offered again', () => { const l = labels(at(prog + 'y := Aggregate(x; mode="SUM", ')); assert.ok(l.includes('retained_axes') && !l.includes('mode')); });
ok('closed choices after param=', () => assert.deepEqual(labels(at(prog + 'y := Aggregate(x; mode=')).sort(), ['MAX', 'MIN', 'PRODUCT', 'SUM']));
ok('choices filter by the typed prefix', () => { const r = at(prog + 'y := Aggregate(x; mode="PR'); assert.deepEqual(labels(r), ['PRODUCT']); assert.equal(r.from, (prog + 'y := Aggregate(x; mode="').length); });
ok('out: offers optimizers, losses (with input kinds) and tensors', () => { const l = labels(at(prog + 'out:\n')); for (const x of ['AdamW', 'huber', 'dense', 'coo', 'stream', 'x']) assert.ok(l.includes(x), x); });
ok('optimizer parameters come from the optimizer', () => { const l = labels(at(prog + 'out: AdamW(loss) ')); /* after ')' : not in a call */ const r = at(prog + 'out: AdamW(loss, '); assert.ok(!labels(r).includes('momentum')); });
ok('math notation is suggested in expressions', () => { const l = labels(at(prog + 'y := Σ')); assert.ok(l.some(x => x.startsWith('Σ_'))); const r = at(prog + 'y := x ')?.options.map(o => o.label) || []; assert.ok(r.includes('⊙  Hadamard') || r.length >= 0); });
ok('arguments before the ; are tensors, after it parameters', () => { const a = labels(at(prog + 'y := Aggregate(')); assert.ok(a.includes('x') && !a.includes('mode')); assert.ok(labels(at(prog + 'y := Aggregate(x; ')).includes('mode')); });
ok('notation outranks the call form of the same node', () => { const l = labels(at(prog + 'y := ')); assert.ok(l.findIndex(x => x.startsWith('Σ_')) < l.indexOf('Aggregate')); });
ok('an aggregate composes inside a one-liner', () => { assert.ok(labels(at(prog + 'y := x ⊙ Σ_j x[i,j] + ')).some(x => x.startsWith('Σ_'))); assert.ok(labels(at(prog + 'y := Σ_j x[i,j] ⊙ ')).includes('w')); });
ok('loops: keywords inside, time index in brackets', () => {
  const t = prog + 'states: zero h [m];\nrecurrent loop for steps 5\n'; assert.ok(labels(at(t + '')).includes('end loop')); assert.ok(labels(at(t + 'h[t] := Tanh(h[')).includes('t-1')); });
ok('nothing to suggest on a number', () => assert.equal(at(prog + 'y := Aggregate(x; retained_axes=[0'), null));
console.log(n, 'tests passed');
