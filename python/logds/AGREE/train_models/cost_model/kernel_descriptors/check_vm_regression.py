#!/usr/bin/env python3
"""Regression test of the simulated machine against the frozen VM: the platform is built from the committed constants (machine_sim/fixtures/vm_constants.json) ALONE, no probe runs, and every
row of the committed validation report (fixtures/vm_report.json: what the VM measured, and what the simulator said when the fixture was frozen) is simulated again through
`validate_machine.py --replay`. Two things are checked:
  (a) no drift: each simulated time equals the frozen one within 3% (the model did not change behind our back; a deliberate model change re-freezes the fixture);
  (b) faithfulness: per family, the median |error| against the VM's measured time stays within fixtures/vm_tolerances.json (the accepted error of that family, with a margin).
usage: check_vm_regression.py            run the checks (exit 0 / 1)
       check_vm_regression.py --freeze CONSTANTS.json REPORT.json     replace the fixture (and recompute the tolerances from the report: 1.25 x its median |error| per family, at least 5%)"""
import json, os, shutil, statistics, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); FIX = os.path.join(HERE, 'machine_sim', 'fixtures'); PORT = os.path.join(HERE, 'machine_sim', 'portable')
C, R, TOL = (os.path.join(FIX, n) for n in ('vm_constants.json', 'vm_report.json', 'vm_tolerances.json'))


def fam_errors(rows):
    out = {}
    for r in rows: out.setdefault(r['family'], []).append(abs(r['err']))
    return out


def freeze(constants, report):
    os.makedirs(FIX, exist_ok=True); shutil.copy(constants, C); rep = json.load(open(report)); json.dump(rep, open(R, 'w'), indent=1)
    tol = {f: round(max(0.05, 1.25 * statistics.median(e)), 3) for f, e in fam_errors(rep['rows']).items()}; json.dump(tol, open(TOL, 'w'), indent=1, sort_keys=True)
    print(f'frozen: {len(rep["rows"])} rows, {len(tol)} families'); return 0


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--freeze': return freeze(sys.argv[2], sys.argv[3])
    for f in (C, R, TOL):
        if not os.path.exists(f): print('no fixture:', f); return 1
    old = json.load(open(R))['rows']; tol = json.load(open(TOL)); ok = []
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'replay.json')
        r = subprocess.run([sys.executable, '-I', os.path.join(PORT, 'validate_machine.py'), '--constants', C, '--replay', R, '--out', out], capture_output=True, text=True)
        if r.returncode or not os.path.exists(out): print(r.stdout[-2000:], r.stderr[-2000:]); return 1
        new = json.load(open(out))['rows']
    by_old = {(x['family'], x['label']): x for x in old}; drift = []
    for x in new:
        o = by_old.get((x['family'], x['label']))
        if o and abs(x['sim_ns'] / o['sim_ns'] - 1) > 0.03: drift.append((x['family'], x['label'], o['sim_ns'], x['sim_ns']))
    ok.append(not drift); print(('PASS ' if not drift else 'FAIL ') + f'no drift: {len(new)} rows re-simulated from the constants alone; {len(drift)} differ from the frozen simulation by more than 3%')
    for f, l, a, b in drift[:20]: print(f'     {f} / {l}: frozen {a:.4g}, now {b:.4g}')
    fe = fam_errors(new)
    for fam in sorted(fe):
        m = statistics.median(fe[fam]); t = tol.get(fam)
        good = t is None or m <= t; ok.append(good)
        print(('PASS ' if good else 'FAIL ') + f'faithful to the VM: {fam:34s} n={len(fe[fam]):2d} median |error| {100 * m:6.1f}%  (limit {100 * t:.1f}%)' if t is not None else f'PASS {fam}: no tolerance recorded')
    print(f'\n{sum(ok)}/{len(ok)} checks passed'); return 0 if all(ok) else 1


if __name__ == '__main__': sys.exit(main())
