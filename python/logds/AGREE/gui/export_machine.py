"""export_machine.py - the probed machine for the GUI "Machine" tab, built from the SAME parameters hw.py uses, and replayable while the probes run.

  snapshot   /tmp/pt_env/bin/python -I python/logds/AGREE/gui/export_machine.py snapshot --constants machine_constants.json --out machine_graph.json
  live       calibrate_machine.py ... --events events.jsonl      (every constant a probe measures is appended as one JSON line, the moment it is stored)
             /tmp/pt_env/bin/python -I python/logds/AGREE/gui/export_machine.py replay --events events.jsonl --out frames.json     (or `follow`: keeps reading the file, one frame per line, for the GUI's stream)

The constants -> parameters step is build_machine.parameters (the one calibrated machines are built with) and the machine is adapters.generic_platform(**P): every key of the export is an attribute
path of the hw.py object (core.rob_entries, mem.l1_data.size_bytes, mem.mmu.pwc.walkers, ...). A parameter no constant reaches shows the generic default of hw.py (`default`).
The probe of a parameter is read from the `method` text the calibration stored with the constant (nothing is typed in here); which constant feeds which hw.py attribute is found by building the
platform once with and once without that constant and diffing the attributes.
"""
import argparse, json, os, sys, time, re
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, PKG)    # python -I ignores PYTHONPATH and the script directory
PORTABLE = os.path.join(PKG, 'logds/AGREE/train_models/cost_model/kernel_descriptors/machine_sim/portable'); sys.path.insert(0, PORTABLE)
from enum import Enum
from logds.AGREE.train_models.cost_model.kernel_descriptors.machine_sim.adapters import generic_platform
import build_machine as bm

# the boxes: attribute-path prefix -> (component id, colour class of the visualiser, grid column, grid row); longest prefix wins
BOXES = [('core', 'CorePipeline', 'core', 0, 0), ('mem.mmu.dtlb_l1', 'dTLB L1', 'mmu', 1, 0), ('mem.mmu.dtlb_l2', 'dTLB L2', 'mmu', 1, 0), ('mem.mmu.pwc', 'PageWalkCache', 'pwc', 1, 1),
         ('mem.mmu.os_mm', 'OSPageManager', 'os', 1, 2), ('mem.mmu', 'VirtualMemoryMMU', 'mmu', 1, 0), ('mem.l1', 'L1 Data', 'l1', 2, 0), ('mem.l2', 'L2 Unified', 'l2', 3, 0),
         ('mem.llc', 'LLC', 'llc', 4, 0), ('mem.mshrs', 'MSHRFile', 'ms', 2, 1), ('mem.prefetcher', 'Prefetcher', 'pf', 3, 1), ('mem.dram', 'DRAM', 'd', 4, 1),
         ('mem.stores', 'StorePath', 'st', 2, 2), ('mem', 'MemorySubsystem', 'mem', 3, 2)]
LINKS = [('CorePipeline', 'VirtualMemoryMMU', 'translate'), ('VirtualMemoryMMU', 'PageWalkCache', 'walk-miss'), ('CorePipeline', 'L1 Data', 'load-store'), ('L1 Data', 'L2 Unified', 'miss'),
         ('L2 Unified', 'LLC', 'miss'), ('LLC', 'DRAM', 'miss'), ('MSHRFile', 'L1 Data', 'tracks-misses'), ('Prefetcher', 'L2 Unified', 'prefetch'), ('CorePipeline', 'StorePath', 'stores'),
         ('StorePath', 'DRAM', 'nt-bypass'), ('VirtualMemoryMMU', 'OSPageManager', 'page-fault')]

def box(path):
    best = None
    for pre, cid, col, c, r in BOXES:
        if (path == pre or path.startswith(pre + '.') or (pre in ('mem.l1', 'mem.l2') and path.startswith(pre))) and (best is None or len(pre) > len(best[0])): best = (pre, cid, col, c, r)
    return best or ('', 'HardwarePlatform', 'hw', 0, 3)

def flatten(o, pre, seen, out, d=0):
    if id(o) in seen or d > 6: return
    seen.add(id(o))
    for k, v in vars(o).items():
        if k.startswith('_') or callable(v): continue
        if isinstance(v, (bool, int, float, str)): out[pre + k] = v
        elif isinstance(v, Enum): out[pre + k] = v.name
        elif isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, (int, float)): out[f'{pre}{k}.{getattr(kk, "name", kk)}'] = vv
        elif hasattr(v, '__dict__'): flatten(v, pre + k + '.', seen, out, d + 1)

def platform(constants, overrides=None):
    P, src = bm.parameters({'constants': constants}); P.update(overrides or {})
    f = {}; flatten(generic_platform(**P), '', set(), f); return f, P, src

def probe_of(method):
    m = re.search(r'`([^`]+)`', method or ''); return m.group(1) if m else (method or '')[:60]

def influence(constants):
    """hw.py attribute path -> the constants that set it (found by diff: platform without / with the constant)"""
    base, _, _ = platform({}); inf = {}
    for name in constants:
        one = {name: constants[name]}
        for dep in {'l1_ns': ['clock_ghz'], 'l2_ns': ['clock_ghz'], 'llc_ns': ['clock_ghz']}.get(name, []):
            if dep in constants: one[dep] = constants[dep]
        try: f, _, _ = platform(one)
        except Exception: continue
        for k, v in f.items():
            if base.get(k) != v and (k != 'core.clock_ghz' or name == 'clock_ghz'): inf.setdefault(k, []).append(name)
    return inf

def parameters_json(constants):
    f, P, src = platform(constants); base, _, _ = platform({}); inf = influence(constants); out = []
    for k, v in f.items():
        names = inf.get(k, []); cs = [constants[n] for n in names]
        how = 'default' if not names else ('measured' if all(c['prov'] == 'measured' for c in cs) else ('fitted' if any(c['prov'] == 'fitted' for c in cs) else 'derived'))
        b = box(k)
        out.append({'key': k, 'component': b[1], 'value': v, 'default': base.get(k), 'provenance': how, 'constants': names, 'probes': sorted({probe_of(c.get('method')) for c in cs}), 'methods': [c.get('method') for c in cs]})
    return out

def graph(constants):
    params = parameters_json(constants); comps = {}
    for q in params: comps.setdefault(q['component'], []).append(q['key'])
    meta = {b[1]: b for b in BOXES}
    components = [{'id': c, 'color': meta.get(c, ('', '', 'hw', 0, 3))[2], 'col': meta.get(c, ('', '', '', 0, 3))[3], 'row': meta.get(c, ('', '', '', 0, 3))[4], 'parameters': ks} for c, ks in comps.items()]
    probes = {}
    for q in params:
        for p in q['probes']: probes.setdefault(p, []).append(q['key'])
    return {'schema': 'agree.machine/2', 'components': components, 'links': [{'from': a, 'to': b, 'kind': k} for a, b, k in LINKS if a in comps and b in comps], 'parameters': params,
            'probes': [{'probe': k, 'sets': v} for k, v in sorted(probes.items())], 'constants': constants,
            'summary': {'parameters': len(params), **{h: sum(1 for q in params if q['provenance'] == h) for h in ('measured', 'derived', 'fitted', 'default')}}}

def frames(events):
    """one frame per stored constant: which hw.py parameters changed, from what to what"""
    C = {}; prev, _, _ = platform(C); out = []
    for e in events:
        C[e['name']] = {'value': e['value'], 'prov': e['prov'], 'method': e['method']}
        try: cur, _, _ = platform(C)
        except Exception as ex: out.append({'seq': e.get('seq'), 'constant': e['name'], 'error': repr(ex)}); continue
        ch = [{'key': k, 'old': prev.get(k), 'new': v, 'component': box(k)[1]} for k, v in cur.items() if prev.get(k) != v]
        out.append({'seq': e.get('seq'), 't': e.get('t'), 'constant': e['name'], 'value': e['value'], 'provenance': e['prov'], 'probe': probe_of(e['method']), 'method': e['method'], 'changed': ch}); prev = cur
    return out

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('mode', choices=['snapshot', 'replay', 'follow']); a.add_argument('--constants'); a.add_argument('--events'); a.add_argument('--out', default='-'); a = a.parse_args()
    def emit(j): s = json.dumps(j, indent=1); print(s) if a.out == '-' else open(a.out, 'w').write(s)
    if a.mode == 'snapshot': emit(graph(json.load(open(a.constants))['constants']))
    elif a.mode == 'replay': emit(frames([json.loads(l) for l in open(a.events) if l.strip()]))
    else:     # follow: stdout gets one JSON frame per line while the calibration is still writing the events file
        C = {}; prev, _, _ = platform(C); pos = 0
        while True:
            with open(a.events) as fh:
                fh.seek(pos)
                for l in fh:
                    if not l.endswith('\n'): break
                    pos += len(l.encode()); e = json.loads(l)
                    C[e['name']] = {'value': e['value'], 'prov': e['prov'], 'method': e['method']}; cur, _, _ = platform(C)
                    print(json.dumps({'seq': e.get('seq'), 'constant': e['name'], 'value': e['value'], 'provenance': e['prov'], 'probe': probe_of(e['method']),
                                      'changed': [{'key': k, 'old': prev.get(k), 'new': v, 'component': box(k)[1]} for k, v in cur.items() if prev.get(k) != v]}), flush=True); prev = cur
            time.sleep(0.3)
