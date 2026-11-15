#!/usr/bin/env python3
"""profile_exp1.py - where does the time go? GEMM against everything else, for logds (bench_yaml --profile) and PyTorch eager (torch profiler), on ONE case of experiment 1.
    profile_exp1.py --build BUILD_DIR (--experiments exp1_out/experiments --case L4_H128_B8192 | --model M.yaml --tensors DIR) [--out DIR] [--cpu N] [--iters 20] [--impl std]
Run it on the machine of the experiment (same build as the timings); `--cpu N` pins both programs to core N (taskset).  Output: a table of shares (printed and written to <out>/profile_<case>.md / .csv):
  logds    nodes whose name contains `Linear` (Linear, Fused[Linear+GELU], ...: the GEMM with its epilogue) = GEMM column; MergedSumProd / FusedAffine / the rest = other
  PyTorch  aten::mm / addmm / bmm / matmul self time = GEMM; add, mul, gelu, tanh, sigmoid, copies, ... = other (self times, so wrapper ops are not counted twice)
The profilers add some overhead of their own, so compare the SHARES, and the totals only roughly (the timed medians of all.csv remain the reference)."""
import argparse, os, re, subprocess, sys, shutil, platform


def logds(a):
    cmd = [os.path.join(a.build, 'bench_yaml'), '--impl', a.impl, '--engine', 'legacy', '--variant', 'jit', '--phases', 'fwd', '--min-time', '0.2', '--profile']
    cmd += ['--config', os.path.join(a.experiments, 'jit.yaml'), '--case', a.case] if a.experiments else ['--model', a.model, '--tensors', a.tensors]
    if a.cpu is not None: cmd = ['taskset', '-c', str(a.cpu)] + cmd
    r = subprocess.run(cmd, capture_output=True, text=True)
    rows = []
    for l in (r.stdout + r.stderr).splitlines():
        m = re.match(r'^\s+(.+?)\s+fwd\s+([\d.]+) ms\s+bwd\s+([\d.]+) ms\s+\((\d+) calls\)', l)
        if m: rows.append((m[1].strip(), float(m[2]), float(m[3]), int(m[4])))
    if not rows: sys.exit('no profile lines from bench_yaml (is it built with the current sources? `--profile` prints per-node fwd/bwd times):\n' + (r.stdout + r.stderr)[-1500:])
    return rows


def torch_profile(a):
    import numpy as np, torch
    from torch.profiler import profile, ProfilerActivity
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'python', 'examples'))
    from yaml_model import Model
    import yaml
    torch.set_num_threads(1)
    if a.experiments:
        cfg = yaml.safe_load(open(os.path.join(a.experiments, 'jit.yaml'))); c = next(c for c in cfg['cases'] if c['id'] == a.case)
        mp, td = os.path.join(a.experiments, c['model']), os.path.join(a.experiments, c['tensors'])
    else: mp, td = a.model, a.tensors
    m = Model(mp, td, dtype=torch.float32); ext = m.external_grad(m.forward()); plist = list(m.params.values())
    def fwd(): m.forward()
    def fb():
        for p in plist: p.grad = None
        m.forward().backward(ext)
    out = {}
    for name, f in (('fwd', fwd), ('fwd_bwd', fb)):
        for _ in range(3): f()
        with profile(activities=[ProfilerActivity.CPU]) as p:
            for _ in range(a.iters): f()
        out[name] = {k.key: k.self_cpu_time_total / 1e3 / a.iters for k in p.key_averages() if k.self_cpu_time_total > 0}     # ms per iteration
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--build', required=True); ap.add_argument('--experiments'); ap.add_argument('--case'); ap.add_argument('--model'); ap.add_argument('--tensors')
    ap.add_argument('--out', default='.'); ap.add_argument('--cpu', type=int); ap.add_argument('--iters', type=int, default=20); ap.add_argument('--impl', default='std'); a = ap.parse_args()
    if not (a.experiments and a.case) and not (a.model and a.tensors): ap.error('give --experiments DIR --case ID, or --model and --tensors')
    case = a.case or os.path.basename(os.path.normpath(a.tensors)); os.makedirs(a.out, exist_ok=True)
    lg = logds(a); pt = torch_profile(a)
    tab = []                                    # (system, phase, total_ms, gemm_ms, other_ms)
    its = 20            # bench_yaml --profile runs 20 iterations of forward + backward
    for ph, col in (('fwd', (1,)), ('fwd_bwd', (1, 2))):
        g = sum(sum(r[c] for c in col) for r in lg if 'Linear' in r[0]) / its; o = sum(sum(r[c] for c in col) for r in lg if 'Linear' not in r[0]) / its; tab.append(('logds ' + a.impl, ph, g + o, g, o))
    isg = lambda k: k.replace('aten::', '') in ('mm', 'addmm', 'bmm', 'baddbmm', 'matmul', 'linear')
    for ph in ('fwd', 'fwd_bwd'):
        g = sum(v for k, v in pt[ph].items() if isg(k)); o = sum(v for k, v in pt[ph].items() if not isg(k)); tab.append(('PyTorch eager', ph, g + o, g, o))
    lines = [f'# Profile of {case}: GEMM against everything else', '', f'host: {platform.node()} | {platform.processor() or platform.machine()} | cpu pinned: {a.cpu}', '',
             '| system | phase | total (profiled, ms) | GEMM ms | GEMM share | other ms | other share |', '|---|---|---|---|---|---|---|']
    for s, ph, t, g, o in tab: lines.append(f'| {s} | {ph} | {t:.3f} | {g:.3f} | {100 * g / t:.0f}% | {o:.3f} | {100 * o / t:.0f}% |')
    lines += ['', '## logds nodes (ms per iteration)', '', '| node | fwd | bwd | calls |', '|---|---|---|---|'] + [f'| {nm} | {f / its:.3f} | {b / its:.3f} | {c} |' for nm, f, b, c in lg]
    lines += ['', '## PyTorch eager, fwd_bwd: top operations (self ms per iteration)', '', '| op | ms |', '|---|---|'] + [f'| {k} | {v:.3f} |' for k, v in sorted(pt['fwd_bwd'].items(), key=lambda kv: -kv[1])[:10]]
    txt = '\n'.join(lines) + '\n'; open(os.path.join(a.out, f'profile_{case}.md'), 'w').write(txt); print(txt)
    open(os.path.join(a.out, f'profile_{case}.csv'), 'w').write('system,phase,total_ms,gemm_ms,other_ms\n' + '\n'.join(f'{s},{ph},{t:.4f},{g:.4f},{o:.4f}' for s, ph, t, g, o in tab) + '\n')


if __name__ == '__main__': main()
