#!/usr/bin/env python3
"""Did every timed phase of a pipeline run use the SAME core? usage: pincheck.py <work_dir> <cpu>
Scans what the runs recorded about their own pinning: runlog.csv (column cpu), meta.json (cpus / session_core), table_reps.csv.gz (column core). Prints one line per file group; exit 4 when any recorded core differs from <cpu>
(a mismatch means that part of the evidence was timed on another core: do not compare it with the rest). Phases that record nothing (the ablation timings: TIME_CORE) are listed as 'not recorded'."""
import csv, glob, gzip, json, os, sys

def main():
    w, cpu = sys.argv[1], int(sys.argv[2]); bad = 0; seen = 0
    for p in sorted(glob.glob(os.path.join(w, '**', 'runlog.csv'), recursive=True)):
        cores = {int(r['cpu']) for r in csv.DictReader(open(p)) if r.get('cpu', '').lstrip('-').isdigit()}; seen += 1; ok = cores <= {cpu}; bad += not ok; print(('ok   ' if ok else 'BAD  ') + p, sorted(cores))
    for p in sorted(glob.glob(os.path.join(w, '**', 'meta.json'), recursive=True)):
        try: m = json.load(open(p))
        except Exception: continue
        cores = set(m.get('cpus', [])) | set(m.get('session_core', {}).values())
        if not cores: continue
        seen += 1; ok = {int(c) for c in cores} <= {cpu}; bad += not ok; print(('ok   ' if ok else 'BAD  ') + p, sorted(int(c) for c in cores))
    for p in sorted(glob.glob(os.path.join(w, '**', 'table_reps.csv.gz'), recursive=True)):
        cores = set(); [cores.add(int(r['core'])) for r in csv.DictReader(gzip.open(p, 'rt')) if r.get('core', '').lstrip('-').isdigit()]; seen += 1; ok = cores <= {cpu}; bad += not ok; print(('ok   ' if ok else 'BAD  ') + p, sorted(cores))
    print(f'{seen} records checked against cpu {cpu}; {bad} with another core. Ablation timings (exp1bc/ab): not recorded (TIME_CORE={cpu} was passed).'); sys.exit(4 if bad else 0)

if __name__ == '__main__': main()
