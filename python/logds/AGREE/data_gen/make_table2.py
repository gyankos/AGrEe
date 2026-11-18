#!/usr/bin/env python3
"""make_table2.py - table.csv (tune_routes) + manifest2.csv (gen_workloads.py) -> table2.csv: one numeric row per (case, route, delivery), ready for a model (CART, experts, symbolic regression).

    make_table2.py <table.csv> <manifest2.csv> <table2.csv> [--inner] [--schema table2.schema.json]

What it does (the pipeline of the hand-written test.py, as a tool):
  * joins the table with the manifest on the BASE case (the table's case without the `@binding` and `:bwdK` suffixes): the operand roles and the per-operand / output extents come with every row;
    cases without a manifest row (the `cover` witness cases) are kept with the manifest columns 0 and has_manifest = 0 (--inner drops them as test.py did)
  * strings become numbers: roles "SDD" -> SND_1..SND_k (-1 sparse, 1 dense, 0 no operand); the case binding "SD.fresh" -> one-hot binding columns + caching_aka_pinning; want "dense|coo|any" -> consumer_required_output_type_*,
    consumer_requires_postprocessing (a "want#T" suffix = consumer_requires_multithreaded); the route name -> algo (family.strategy without the delivery suffix), legacy (0/1), operator_output_* (dense / sparse / stream);
    status -> `ok` (1/0) (the other outcomes are the complementary 0)
  * drops what a decision cannot use: the .avail/.required bookkeeping columns, the predictions of the cost models, the plain post-run columns whose exact `.real` value is kept, identifiers
  * keeps every row: `ok` is learned from all of them; the time targets are empty (NaN) where ok = 0 and are masked in the loss
  * derives the targets: algo_ms = ms - out_conv_ms (the kernel), out_conv_ms (the conversion to the requested format), bind_ms (the per-call bind), total_ms = ms + bind_ms
  * writes <schema>: which columns are model variables (alg.id, bwd), inputs (discrete / continuous), intermediates to predict (inputs that need a pass, outputs known only after the run) and targets
"""
import argparse, json, re, sys
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('table'); ap.add_argument('manifest'); ap.add_argument('out')
ap.add_argument('--inner', action='store_true', help='drop cases without a manifest row (default: keep them, manifest columns 0, has_manifest 0)')
ap.add_argument('--schema', default=None)
a = ap.parse_args()

MODEL_VARIABLES = ['alg.id', 'bwd']
INPUT_DISCRETE = ['pin', 'input_sparse_set_as_output_sparse', 'thr']
INPUT_CONTINUOUS = ['q.nops', 'q.nlabels', 'q.ncontr', 'q.out_rank', 'q.nbatch', 'q.nrep', 'thr', 'inv_thr', 'cA', 'cB', 'nsp', 'nde', 'anumel', 'dflops', 'N',
                    'k.real', 'nsh.real', 'tcells.real', 'red.real', 'ws_cells.real', 'live.real', 'liveN.real', 'rowsNZ.real', 'P4.real', 'H2.real', 'pat_nnz', 'pat_work', 'pat_work.real']
INTERMEDIATE_INPUT = ['nnzN', 'nA', 'nB']                                                  # avail 2/3: counted from the operands (a pass for a dense operand)
INTERMEDIATE_OUTPUT = ['out_cells', 'out_nnz.real', 'out_rows.real', 'out_stored.real', 'rows_ne.real', 'out_far']   # known after the run (out_cells / out_far are exact before it)
TARGETS = ['algo_ms', 'out_conv_ms', 'bind_ms']
DISCARD = ['flops', 'out_nnz', 'out_stored', 'out_rows', 'rows_ne', 'r.family', 'r.native', 'r.auto', 'r.parallel', 'r.pattern', 'r.phase', 'group', 'q.id', 'est_ms', 'err', 'out_conv_est_ms',
           'live', 'liveN', 'ndv_est', 'ndv_dense', 'case.touch', 'case.ndv_est', 'case.ndv_dense', 'touch', 'work', 'rowsNZ', 'rowsZ', 'ws_cells', 'k', 'nsh', 'tcells', 'red', 'H2', 'P4',
           'pat_tcells', 'pat_tflops', 'strm', 'nnz']

tb = pd.read_csv(a.table)
tb.drop(columns=[c for c in tb.columns if c.endswith('.avail') or c.endswith('.required')], inplace=True)
tb.drop(columns=[c for c in DISCARD if c in tb.columns], inplace=True)

# ---- targets
tb['algo_ms'] = tb.ms - tb.out_conv_ms
tb['total_ms'] = tb.ms + tb.bind_ms

# ---- the delivery the consumer asked for (+ thread request "want#T")
w = tb.want.astype(str).str.split('#', expand=True).reindex(columns=range(2))
tb['consumer_requires_multithreaded'] = pd.to_numeric(w[1], errors='coerce').fillna(0).astype(int)
tb['consumer_required_output_type'] = pd.Categorical(w[0], categories=['any', 'dense', 'coo'])
tb['consumer_requires_postprocessing'] = (w[0] != 'any').astype(int)
tb.drop(columns=['want'], inplace=True)
tb = pd.concat([tb, pd.get_dummies(tb.pop('consumer_required_output_type'), prefix='consumer_required_output_type_').astype(int)], axis=1)
want_cols = [c for c in tb.columns if c.startswith('consumer_required_output_type_')]

# ---- outcome: ok / not ok
tb['ok'] = (tb.status == 'ok').astype(int)
tb.drop(columns=['status'], inplace=True)

# ---- the case: base name, binding, pinned or fresh
tb['case_legacy'] = tb['case']
base = tb['case'].str.split(':', expand=True)[0]
binding = base.str.split('@', expand=True).reindex(columns=range(2))
tb['case'] = binding[0]
bind = binding[1].fillna('native').str.split('.', expand=True).reindex(columns=range(2))
tb['case_binding'] = bind[0].fillna('native')
tb['caching_aka_pinning'] = (bind[1].fillna('pinned') == 'pinned').astype(int)

# ---- the route: output pipeline, plan / legacy / specialised, the algorithm without its delivery suffix
def route_info(x):
    out = 'stream' if x == 'stream.auto' else 'dense' if (x.endswith('.dense') or x == 'ndvec.einsum') else 'sparse' if (x.endswith('.coo') or x == 'spgemm.twophase') else 'native'
    parts = x.split('.')
    if x.startswith('legacy.') and len(parts) == 3: return out, 1, parts[1]
    if x.startswith('plan.') and len(parts) == 4: return out, 0, parts[1] + '.' + parts[2]
    return out, 0, x
info = {r: route_info(r) for r in set(tb.route)}
tb['operator_output'] = tb.route.map(lambda r: info[r][0]); tb['legacy'] = tb.route.map(lambda r: info[r][1]); tb['algo'] = tb.route.map(lambda r: info[r][2])
tb.rename(columns={'opat': 'input_sparse_set_as_output_sparse'}, inplace=True)

# ---- the manifest: roles -> SND_k, extents, size
md = pd.read_csv(a.manifest)
roles = md.roles.astype(str).apply(lambda s: list(s))
nop = int(roles.map(len).max())
snd = pd.DataFrame({f'SND_{i + 1}': roles.map(lambda r, i=i: {'S': -1, 'D': 1}.get(r[i], 0) if i < len(r) else 0) for i in range(nop)})
md = pd.concat([md.drop(columns=['roles']), snd], axis=1)
md['has_manifest'] = 1
manifest_cols = [c for c in md.columns if c not in ('case', 'family', 'eq', 'delivery', 'nnz', 'has_manifest')]   # numeric description of the case; nnz is the table's own
md = md[['case', 'has_manifest'] + manifest_cols]
tab = tb.merge(md, how='inner' if a.inner else 'left', on='case')
tab['has_manifest'] = tab['has_manifest'].fillna(0).astype(int)
tab.loc[tab.ok == 0, 'total_ms'] = float('nan')

# ---- categorical -> numeric
tab = pd.concat([tab, pd.get_dummies(tab.pop('case_binding'), prefix='case_binding_').astype(int), pd.get_dummies(tab.pop('operator_output'), prefix='operator_output_').astype(int)], axis=1)
bind_cols = [c for c in tab.columns if c.startswith('case_binding_')]; out_cols = [c for c in tab.columns if c.startswith('operator_output_')]
tab.drop(columns=['route'], inplace=True)
# EVERY row stays: `ok` is learned from all of them (the model has to learn when a route fails, timeouts, runs out of memory or declines, so that it can avoid it). The times exist only where the route ran
# correctly: they are left EMPTY (NaN) elsewhere, and a loss on them is masked by `ok` (never read as a time of 0). A negative kernel time on an ok row is noise between the separately timed run and its conversion.
for c in TARGETS: tab.loc[tab.ok == 0, c] = float('nan')
print(f"  ok rows with ms - out_conv_ms < 0 (clipped to 0): {int(((tab.ok == 1) & (tab.algo_ms < 0)).sum())}")
tab['algo_ms'] = tab.algo_ms.clip(lower=0)                                                     # algo + alg.id + legacy identify it; the full name stays in case_legacy's partner below
tab[[c for c in tab.columns if c not in TARGETS and c != 'total_ms']] = tab[[c for c in tab.columns if c not in TARGETS and c != 'total_ms']].fillna(0)   # inputs: a missing value is 0; the targets stay empty where the route did not run correctly

disc = sorted(set(INPUT_DISCRETE + want_cols + bind_cols + out_cols + ['consumer_requires_multithreaded', 'caching_aka_pinning', 'consumer_requires_postprocessing', 'legacy']) & set(tab.columns))
cont = sorted((set(INPUT_CONTINUOUS) | set(manifest_cols) | {c for c in tab.columns if c.startswith('SND_')}) & set(tab.columns) - set(disc))
schema = {
    'model_variables': [c for c in MODEL_VARIABLES if c in tab.columns],
    'inputs_discrete': disc, 'inputs_continuous': cont,
    'intermediate_inputs': [c for c in INTERMEDIATE_INPUT if c in tab.columns],
    'intermediate_outputs': [c for c in INTERMEDIATE_OUTPUT if c in tab.columns],
    'targets': [c for c in TARGETS if c in tab.columns], 'outcome': ['ok'], 'other': ['total_ms', 'algo', 'case', 'case_legacy', 'ms', 'has_manifest'],
}
tab.to_csv(a.out, index=False)
sp = a.schema or re.sub(r'\.csv$', '', a.out) + '.schema.json'
json.dump(schema, open(sp, 'w'), indent=1)
print(f'{len(tab)} rows, {len(tab.columns)} columns -> {a.out}; schema -> {sp}')
print(f'  cases without a manifest row: {int((tab.has_manifest == 0).sum())} rows ({"dropped" if a.inner else "kept"})')
for k, v in schema.items(): print(f'  {k}: {len(v)}')
