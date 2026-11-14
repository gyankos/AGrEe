#!/usr/bin/env python3
"""bench_cores.py - pick, isolate and pin the cores of a timing run. Standard library only (+ lscpu, taskset; `cset` and sudo for the isolation).

The experiments here are NOT multithreaded: every kernel runs on one thread. What is wanted is N independent, quiet, fast cores, each running its own pinned job (a session of the route table, an exp3 pass).

  select N [--no-measure] [--json]   rank the PHYSICAL cores and print the best N:  "<primary cpus> <all logical cpus of those cores>"  (the output format of select_cores.py)
        * one logical cpu per physical core (the lowest id); its SMT sibling(s) are returned in the second list so that they can be kept idle by the shield;
        * ranked by the speed each core ACTUALLY has right now: a short fixed spin loop pinned to it, one core at a time (a core that is clocked down, or busy with interrupts, loses); falls back to the
          current / maximum frequency of cpufreq when --no-measure; the nominal maximum alone is not used (it is the same for every core of most machines);
        * cpu 0 (kernel housekeeping, most interrupts) is left out when enough other cores exist; cores the kernel already isolates (isolcpus / a restricted PID 1) are preferred;
        * all chosen cores sit on one NUMA node (the one with the fastest cores that has enough of them).
  shield N [--governor]              select N, then `sudo cset shield -c <primary + siblings> -k on`: the kernel moves every movable task off those cpus; the siblings stay IDLE (nothing is pinned to them),
                                     so the primary thread has the physical core to itself. --governor sets the `performance` governor on them first (best effort, needs root).
  release                            `sudo cset shield -r`
  run CPU -- CMD ...                 run CMD pinned to CPU (`taskset -c CPU`; inside the shield when one exists: `sudo cset shield --exec`)
  siblings CPU[,CPU...]              the logical cpus (SMT siblings included) of the physical cores of these cpus

Typical use (what run_table.sh does):  read P S < <(bench_cores.py select 3);  bench_cores.py shield 3;  ...  taskset -c ${P%%,*} job;  bench_cores.py release
"""
import argparse, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import select_cores as sc

SPIN = ("import time,sys\nend=time.perf_counter()+float(sys.argv[1]);t=time.perf_counter();n=0;x=1\n"
        "while time.perf_counter()<end:\n    for _ in range(20000): x=(x*1103515245+12345)&0x7fffffff\n    n+=1\nprint(n/(time.perf_counter()-t))\n")

def sysfs(cpu, name):
    try: return float(open(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/{name}').read()) / 1000.0     # kHz -> MHz
    except (OSError, ValueError): return 0.0

def topology():
    out = subprocess.run(['lscpu', '-p=CPU,NODE,SOCKET,CORE,ONLINE,MAXMHZ'], capture_output=True, text=True, check=True).stdout; phys = {}
    for line in out.splitlines():
        if not line or line.startswith('#'): continue
        p = line.split(','); cpu = int(p[0]); node = int(p[1]) if p[1] else 0; sock = int(p[2]) if p[2] else 0; core = int(p[3]) if p[3] else cpu
        if len(p) > 4 and p[4].strip().upper() != 'Y': continue
        d = phys.setdefault((node, sock, core), {'cpus': [], 'node': node, 'core': core, 'max_mhz': float(p[5]) if len(p) > 5 and p[5] else 0.0}); d['cpus'].append(cpu)
    for d in phys.values(): d['cpus'].sort()
    return list(phys.values())

def siblings_of(cpus):
    """all logical cpus of the physical cores that `cpus` belong to (sysfs thread_siblings_list; the cpus themselves when it is absent)"""
    out = set()
    for c in cpus:
        try: out |= sc.parse_cpu_list(open(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read())
        except OSError: out.add(c)
    return sorted(out)

def spin_score(cpu, secs=0.35, rounds=3):
    best = 0.0
    for _ in range(rounds):
        r = subprocess.run(['taskset', '-c', str(cpu), sys.executable, '-c', SPIN, str(secs)], capture_output=True, text=True)
        try: best = max(best, float(r.stdout.strip()))
        except ValueError: pass
    return best

def rank(n, measure=True, avoid0=True, log=sys.stderr):
    cores = topology(); iso = sc.get_pre_isolated_cpus()
    for c in cores: c['isolated'] = any(x in iso for x in c['cpus'])
    cand = cores
    if sum(c['isolated'] for c in cand) >= n: cand = [c for c in cand if c['isolated']]
    elif avoid0 and len(cand) > n and sum(0 not in c['cpus'] for c in cand) >= n: cand = [c for c in cand if 0 not in c['cpus']]
    for c in cand:
        p = c['cpus'][0]; c['cur_mhz'] = sysfs(p, 'scaling_cur_freq'); c['maxf_mhz'] = sysfs(p, 'cpuinfo_max_freq') or c['max_mhz']; c['spin'] = spin_score(p) if measure else 0.0
        c['score'] = c['spin'] if measure and c['spin'] > 0 else (c['cur_mhz'] or c['maxf_mhz'])
    nodes = {}
    for c in cand: nodes.setdefault(c['node'], []).append(c)
    node = max(nodes, key=lambda k: (len(nodes[k]) >= n, sorted((c['score'] for c in nodes[k]), reverse=True)[:n][-1], -k)); pool = sorted(nodes[node], key=lambda c: (-c['score'], c['cpus'][0]))
    best = pool[0]['score'] or 1.0
    print(f"{'cpu':>4} {'siblings':>10} {'cur MHz':>8} {'max MHz':>8} {'speed':>7}  (node {node}; {'measured spin loop' if measure else 'cpufreq'}; * = chosen)", file=log)
    for c in pool: print(f"{c['cpus'][0]:>4} {','.join(map(str, c['cpus'])):>10} {c['cur_mhz']:8.0f} {c['maxf_mhz']:8.0f} {100 * c['score'] / best:6.1f}%  {'*' if c in pool[:n] else ''}{' isolated' if c['isolated'] else ''}", file=log)
    chosen = pool[:n]
    if len(chosen) < n: print(f'warning: only {len(chosen)} physical cores available for {n} requested', file=log)
    return sorted(c['cpus'][0] for c in chosen), sorted(x for c in chosen for x in c['cpus'])

def need(tool):
    if shutil.which(tool) is None: sys.exit(f'{tool} not found: install it (cpuset: `apt install cpuset`) or run without --shield')

def shield(sibs, governor=False):
    need('cset')
    if governor:
        for c in sibs:
            p = f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor'
            if os.path.exists(p) and subprocess.run(['sudo', 'tee', p], input='performance', text=True, capture_output=True).returncode != 0: print(f'warning: cannot set the governor of cpu{c}', file=sys.stderr)
    cmd = ['sudo', 'cset', 'shield', '-c', ','.join(map(str, sibs)), '-k', 'on']; r = subprocess.run(cmd)
    if r.returncode != 0:
        v2 = os.path.exists('/sys/fs/cgroup/cgroup.controllers')
        sys.exit(f"{' '.join(cmd)} failed (exit {r.returncode}).{' This machine uses cgroup v2, which the old cpuset/cset tool does not support.' if v2 else ''}\n"
                 f"Run it by hand to see why (needs sudo; -k on moves kernel threads, which some kernels refuse). Without the shield, rerun with SHIELD=0: the jobs are still pinned and the SMT siblings stay idle.")

def release():
    subprocess.run(['sudo', 'cset', 'shield', '-r'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select'); s.add_argument('n', type=int); s.add_argument('--no-measure', action='store_true'); s.add_argument('--json', action='store_true'); s.add_argument('--allow-cpu0', action='store_true')
    h = sub.add_parser('shield'); h.add_argument('n', type=int); h.add_argument('--governor', action='store_true'); h.add_argument('--no-measure', action='store_true')
    sub.add_parser('release')
    r = sub.add_parser('run'); r.add_argument('cpu', type=int); r.add_argument('--shielded', action='store_true'); r.add_argument('cmd_', nargs=argparse.REMAINDER)
    g = sub.add_parser('siblings'); g.add_argument('cpus')
    a = ap.parse_args()
    if a.cmd == 'select':
        p, sibs = rank(a.n, not a.no_measure, not a.allow_cpu0)
        print(json.dumps({'primary': p, 'siblings': sibs}) if a.json else f"{','.join(map(str, p))} {','.join(map(str, sibs))}")
    elif a.cmd == 'shield':
        p, sibs = rank(a.n, not a.no_measure); shield(sibs, a.governor); print(f"{','.join(map(str, p))} {','.join(map(str, sibs))}")
    elif a.cmd == 'release': release()
    elif a.cmd == 'run':
        cmd = [c for c in a.cmd_ if c != '--']; pre = (['sudo', 'cset', 'shield', '--exec', '--'] if a.shielded else []) + ['taskset', '-c', str(a.cpu)]
        os.execvp(pre[0], pre + cmd)
    elif a.cmd == 'siblings': print(','.join(map(str, siblings_of([int(x) for x in a.cpus.split(',')]))))

if __name__ == '__main__': main()
