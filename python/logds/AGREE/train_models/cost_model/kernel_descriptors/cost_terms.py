#!/usr/bin/env python3
"""T_compute of a kernel from its extracted FLOPs and the measured hardware (config/machine.conf): the physics baseline the learned model corrects.
  t_compute_ns(desc, roles, machine, env) = vector_flops / (2 * lanes) * op_VFmaTp     (throughput-bound: independent FMAs, every flop counted as half an FMA lane-op)
  machine = read_machine(path)   ->  {'lanes': simd_f32_lanes, 'op_VFmaTp': ..., 'lat': {log2 bytes: ns}, ...}
Latency-bound chains (a single accumulator) cost op_VFmaLat instead: pass chains=1.  Scalar flops are not in flops_expr (vector ops only), see extract.py.
usage: python cost_terms.py descriptors.json machine.conf file::function key=value ...   e.g.  ... tspmm/tspmm_simd.cpp::Axpy N=1024"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import canonical, evaluate


def read_machine(path):
    m = {}
    for line in open(path):
        p = line.split('#')[0].split()
        if len(p) == 3 and p[0] == 'param':
            try: m[p[1]] = float(p[2])
            except ValueError: pass
    m['lanes'] = m.get('simd_f32_lanes', 8.0)
    return m


def t_compute_ns(desc, roles, machine, env, chains=8):
    c = canonical(desc, roles); e = dict(env); e.setdefault('lanes', machine['lanes'])
    flops = evaluate(c['flops'], e)
    op = machine['op_VFmaTp'] if chains >= 4 else machine['op_VFmaLat']
    return flops / (2.0 * machine['lanes']) * op, flops, c['unresolved']


if __name__ == '__main__':
    desc = json.load(open(sys.argv[1])); m = read_machine(sys.argv[2]); key = sys.argv[3]
    roles = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'param_roles.json')))
    env = {k: float(v) for k, v in (a.split('=') for a in sys.argv[4:])}
    f, fn = key.split('::'); d = next(x for x in desc if x['file'] == f and x['function'] == fn)
    t, fl, unres = t_compute_ns(d, roles, m, env)
    print(f'{key}: {fl:.0f} vector flops -> T_compute {t:.1f} ns (lanes {m["lanes"]:.0f}){"  UNRESOLVED " + str(unres) if unres else ""}')
