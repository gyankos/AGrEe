#!/usr/bin/env python3
"""make_raw_archive.py - packs the RAW data of the experiments into a few .tar.gz parts + manifest.csv (every file: part, path, bytes, sha256, status, description) + README.txt,
for a manual upload (e.g. to osf.io) and for an independent check of the results. Nothing is measured or modified; files are read and checksummed while they are streamed into the archive.

  make_raw_archive.py --exp /home/claude/exp --repo /home/claude/agree --out /home/claude/raw_archive [--tensors-manifest]
status column: clean | earlier (older run kept for completeness) | contaminated (measured while a stray measurement loop shared the machine; kept for transparency, DO NOT use as labels) | superseded (older version of a table/model).
Large regenerable inputs (the experiment tensors, 1.7 GB) are NOT copied: tensors_sha256.csv lists the sha256 of every .npy, and python/logds/AGREE/data_gen/gen_experiments.py regenerates them deterministically."""
import argparse, csv, fnmatch, hashlib, io, os, sys, tarfile

# (part, relative path or directory under --exp, status, description)
EXP_SPEC = [
    ('1_tables', 'table_thin_v9.csv', 'clean', 'Route time table v9 (training table of the deployed models): one row per (case, route, delivered format, phase) with the structural features, ms, est_ms, status. Includes the clean star rows.'),
    ('1_tables', 'table_thin_v9.csv.params', 'clean', 'Parameters (machine, models) the v9 table was measured with.'),
    ('1_tables', 'table_thin_v8.csv', 'superseded', 'Route time table v8 (no star (S,8,16) shapes).'),
    ('1_tables', 'table_thin_v8_pre_star.csv', 'superseded', 'v8 before the star rows were appended (same content).'),
    ('1_tables', 'table_thin_v7.csv', 'superseded', 'Route time table v7.'),
    ('1_tables', 'starfill', 'clean', 'Star-shape fill measurements (clean redo; subdir contaminated/ is the first, contaminated run).'),
    ('1_tables', 'star_check', 'clean', 'Star spot checks.'),
    ('2_experiment_results', 'exp3q', 'clean', 'Experiment 3 / 1d, models+gate v12 (exp3q): C++ auto engine, gate on (_gate) and open (_open), 3 interleaved repetitions per case, core 0; run.sh = the exact loop.'),
    ('2_experiment_results', 'exp3p', 'clean', 'Experiment 3, star cases only, v11 gate (exp3p).'),
    ('2_experiment_results', 'exp3n', 'clean', 'Experiment 3, v10 gate (exp3n).'),
    ('2_experiment_results', 'exp3m', 'clean', 'Experiment 3, v8 models (exp3m) + its table exp3_v8m_table.csv.'),
    ('2_experiment_results', 'exp3b', 'clean', 'Experiment 3 Python variants (python.csv: torch/scipy variants, repetitions per case) used as the Python column.'),
    ('2_experiment_results', 'exp3', 'earlier', 'Earlier experiment-3 runs (kept for completeness; not the final comparison).'),
    ('2_experiment_results', 'exp2', 'earlier', 'Experiment 2 (jit_memory) runs (kept for completeness).'),
    ('2_experiment_results', 'exp2b', 'earlier', 'Experiment 2 (jit_memory) runs, second batch (kept for completeness).'),
    ('2_experiment_results', 'out1bc', 'clean', 'Experiments 1b/1c instance tables and summary.'), ('2_experiment_results', 'out1bc_B', 'clean', '1bc variant B.'),
    ('2_experiment_results', 'out1bc_C', 'clean', '1bc variant C.'), ('2_experiment_results', 'out1bc_v2', 'clean', '1bc v2.'),
    ('2_experiment_results', 'auto_final_7.csv', 'clean', 'auto engine end-to-end per case, models v7.'), ('2_experiment_results', 'auto_final_8.csv', 'clean', 'auto engine end-to-end per case, models v8.'),
    ('2_experiment_results', 'auto_final_9.csv', 'clean', 'auto engine end-to-end per case, models v9.'),
    ('2_experiment_results', 'py3_mad.csv', 'clean', 'Python route times with MAD.'), ('2_experiment_results', 'py3_thin.csv', 'clean', 'Python route times (thin).'), ('2_experiment_results', 'py_thin.csv', 'clean', 'Python route times (thin, older).'),
    ('2_experiment_results', 'picks', 'clean', 'Dot dumps of the routes the auto engine picked (bench_yaml --dot).'), ('2_experiment_results', 'per_9.csv', 'clean', 'Per-case comparison v9.'),
    ('2_experiment_results', 'ablate', 'clean', 'Models-vs-gate ablation (m9_g10, m8_g12 = models v9/v8 with gate v10/v12): csvs + run.sh.'),
    ('2_experiment_results', 'rowmeasure', 'clean', 'Re-measurement of 50 table rows, repeated passes (rep1-rep4 complete, rep5 partial, failed.log = 19 timeouts): the data for a noise analysis.'),
    ('3_models_and_labels', 'modelsAll9', 'clean', 'Deployed models v9 (clean retrain): cost models, est.csv, experts (CART forests), students fwd/bwd, gateways fwd/bwd.'),
    ('3_models_and_labels', 'modelsAll8', 'superseded', 'Models v8.'),
    ('3_models_and_labels', 'modelsAll9_contaminated', 'contaminated', 'Models trained from the contaminated star rows: do not use.'),
    ('3_models_and_labels', 'gate7j', 'clean', 'Gate labels (clean): train.csv 3216, val.csv 1810, star.csv 300 + gate_meta7j.txt (the v12 gate).'),
    ('3_models_and_labels', 'gate7h', 'contaminated', 'Gate labels with star labels measured under contamination.'), ('3_models_and_labels', 'gate7g', 'contaminated', 'Gate labels measured under contamination.'),
    ('3_models_and_labels', 'gate7i_models_contaminated', 'contaminated', 'Models of the contaminated run.'),
    ('3_models_and_labels', 'modelsAll9.sh', 'clean', 'The model pipeline script of v9.'),
    ('4_configs', 'experiments/einsum.yaml', 'clean', 'Experiment 3 (1d) config.'), ('4_configs', 'experiments/einsum_sp.yaml', 'clean', 'Experiment 3 sparse-operand config.'),
    ('4_configs', 'experiments/jit_memory.yaml', 'clean', 'Experiment 2 (jit_memory) config.'), ('4_configs', 'experiments/models', 'clean', 'Model structure files (symbolic shapes) of the experiments.'),
]
REPO_PART = ('5_repo_data', 'data', 'clean', 'The repository data/ directory (results_3exp raw runs, results_exp2/exp3 foresum, gate_refit v10/v11/v12 with README corrections, structural dataset, workloads): also on GitHub, copied here for a single download.')
SKIP = ('*.lock',)


def walk(path):
    if os.path.isfile(path): yield path; return
    for r, ds, fs in os.walk(path):
        ds.sort()
        for f in sorted(fs): yield os.path.join(r, f)


class Part:
    def __init__(self, out, name, limit): self.out, self.name, self.limit = out, name, limit; self.idx = 0; self.tar = None; self.bytes = 0; self.files = []
    def _open(self):
        if self.tar: self.tar.close()
        self.idx += 1; fn = f'agree_raw_{self.name}.{self.idx:02d}.tar.gz'; self.tar = tarfile.open(os.path.join(self.out, fn), 'w:gz', compresslevel=6); self.cur = fn; self.bytes = 0; self.files.append(fn)
    def add(self, full, arc):
        sz = os.path.getsize(full)
        if self.tar is None or (self.bytes and self.bytes + sz > self.limit): self._open()
        h = hashlib.sha256(); ti = self.tar.gettarinfo(full, arc)
        class R(io.RawIOBase):
            def __init__(s, f): s.f = f
            def readable(s): return True
            def readinto(s, b): n = s.f.readinto(b); h.update(memoryview(b)[:n]); return n
        with open(full, 'rb', buffering=0) as f: self.tar.addfile(ti, io.BufferedReader(R(f), 1 << 20))
        self.bytes += sz; return self.cur, h.hexdigest(), sz
    def close(self):
        if self.tar: self.tar.close()


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', required=True); ap.add_argument('--repo', required=True); ap.add_argument('--out', required=True); ap.add_argument('--part-mb', type=int, default=90)
    ap.add_argument('--tensors-manifest', action='store_true'); ap.add_argument('--dry-run', action='store_true'); a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True)
    jobs = [(p, os.path.join(a.exp, rel), 'exp/' + rel, st, d) for p, rel, st, d in EXP_SPEC] + [(REPO_PART[0], os.path.join(a.repo, REPO_PART[1]), 'repo/' + REPO_PART[1], REPO_PART[2], REPO_PART[3])]
    parts = {}; rows = []; total = 0
    for part, src, arc, status, desc in jobs:
        if not os.path.exists(src): print(f'  (missing, skipped) {src}', file=sys.stderr); continue
        for f in walk(src):
            if any(fnmatch.fnmatch(os.path.basename(f), s) for s in SKIP): continue
            rel = os.path.relpath(f, src); an = arc if os.path.isfile(src) else os.path.join(arc, rel); st = status
            if 'contaminated' in an.split(os.sep) and status == 'clean': st = 'contaminated'
            if a.dry_run: total += os.path.getsize(f); rows.append((part, an, os.path.getsize(f), '', st, desc)); continue
            P = parts.setdefault(part, Part(a.out, part, a.part_mb << 20)); fn, sha, sz = P.add(f, an); rows.append((fn, an, sz, sha, st, desc))
    for P in parts.values(): P.close()
    if a.tensors_manifest and not a.dry_run:
        with open(os.path.join(a.out, 'tensors_sha256.csv'), 'w', newline='') as o:
            w = csv.writer(o); w.writerow(['path', 'bytes', 'sha256'])
            for sub in ('tensors', 'tensors_sp'):
                for f in walk(os.path.join(a.exp, 'experiments', sub)):
                    h = hashlib.sha256()
                    with open(f, 'rb') as fh:
                        for blk in iter(lambda: fh.read(1 << 22), b''): h.update(blk)
                    w.writerow([os.path.relpath(f, os.path.join(a.exp, 'experiments')), os.path.getsize(f), h.hexdigest()])
    if a.dry_run: print(f'{len(rows)} files, {total / 1e6:.0f} MB uncompressed'); return rows
    with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='') as o:
        w = csv.writer(o); w.writerow(['archive_part', 'path', 'bytes', 'sha256', 'status', 'description']); w.writerows(rows)
    print(f'{len(rows)} files; parts: ' + ', '.join(f for P in parts.values() for f in P.files)); return rows


if __name__ == '__main__': main()
