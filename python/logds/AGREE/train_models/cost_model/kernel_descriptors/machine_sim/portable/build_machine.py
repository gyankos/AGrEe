#!/usr/bin/env python3
"""Compose the simulated machine from measured constants (calibrate_machine.py output), by parameter setting and object composition only: the classes of machine_sim/hw.py are
never changed. usage: build_machine.py [--constants] machine_constants.json [--code] [--set name=value ...]
  --code   print the explicit constructor expression (HardwarePlatform(core=..., mem=MemorySubsystem(...), ...)) with the measured values, to read or edit by hand
  --set    override any parameter (names printed by --code, or component.attribute: pwc.walkers=6, pwc.pte_index=FOLDED, pwc.starts_at=L1, mmu.virtualization=NESTED, mshrs.hits_consume_entry=true): used to test a structural hypothesis
Importable: platform_from_constants(path, **overrides) -> (HardwarePlatform, parameters, provenance)."""
import json, os, sys
from enum import Enum
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from machine_sim.adapters import generic_platform
from machine_sim.hw import PageWalkCache, Prefetcher, VirtualMemoryMMU, OpClass, StorePath


def coerce(v):
    """command-line value -> int, float, bool or enumerator name (str)"""
    for f in (int, float):
        try: return f(v)
        except ValueError: pass
    return {'true': True, 'false': False}.get(v.lower(), v)


def parameters(constants):
    """measured constants -> the keyword parameters of adapters.generic_platform (cycles = ns x clock). Returns (params, provenance); anything not measured is absent (generic default)."""
    c = {k: v['value'] for k, v in constants['constants'].items() if v['value'] is not None}; pv = {k: v['prov'] for k, v in constants['constants'].items()}
    clock = c.get('clock_ghz', 1.0); P = {'clock_ghz': clock}; src = {'clock_ghz': pv.get('clock_ghz', 'default')}
    def put(name, value, how): P[name] = value; src[name] = how
    for a, b in (('line', 'line'), ('page_size', 'page_size'), ('huge_page_size', 'huge_page_size'), ('l1_size_bytes', 'l1_size_bytes'), ('l2_size_bytes', 'l2_size_bytes'), ('llc_size_bytes', 'llc_size_bytes'),
                 ('l1_assoc', 'l1_assoc'), ('l2_assoc', 'l2_assoc'), ('llc_assoc', 'llc_assoc'), ('mshr_entries', 'mshr_entries'), ('rob_entries', 'rob_entries'), ('scheduler_entries', 'scheduler_entries'), ('dtlb_l1_entries', 'dtlb_l1_entries'),
                 ('dtlb_l2_entries', 'dtlb_l2_entries'), ('dram_latency_ns', 'dram_ns'), ('dram_bandwidth_gbps', 'dram_bandwidth_gbps'), ('pwc_walkers', 'pwc_walkers'), ('pwc_starts_at', 'pwc_starts_at'), ('pwc_walk_fb', 'pwc_walk_fb'), ('l1_fills_per_set', 'l1_fills_per_set'), ('l2_fills_per_set', 'l2_fills_per_set'), ('dram_spacing_model', 'dram_spacing_model'), ('dram_spacing_curve', 'dram_spacing_curve'), ('mshr_alloc_before_walk', 'mshr_alloc_before_walk'), ('dram_channel_queue', 'dram_channel_queue'), ('dtlb_l2_index', 'dtlb_l2_index'), ('dtlb_l2_assoc', 'dtlb_l2_assoc'), ('dram_bank_masks', 'dram_bank_masks'), ('dram_row_shift', 'dram_row_shift'), ('dram_bank_busy_ns', 'dram_bank_busy_ns'), ('frame_contiguity', 'frame_contiguity')):
        if b in c: put(a, int(c[b]) if isinstance(c[b], (int,)) or a.endswith(('_bytes', '_assoc', '_entries', 'size', '_walkers')) else c[b], pv[b])
    for a, b in (('l1_cycles', 'l1_ns'), ('l2_cycles', 'l2_ns'), ('llc_cycles', 'llc_ns'), ('dtlb_l2_latency', 'dtlb_l2_latency_ns'), ('fma_latency_cycles', 'fma_lat_ns')):
        if b in c: put(a, c[b] * clock, pv[b] + ' (ns x clock)')
    for a, b in (('mispredict_penalty_cycles', 'mispredict_penalty_ns'), ('minor_fault_cycles', 'minor_fault_ns')):
        if b in c: put(a, c[b] * clock, pv[b] + ' (ns x clock)')
    for cls in ('FMA', 'FP_ADD', 'VEC_ALU', 'SHUFFLE', 'FP_DIV', 'FP_SQRT', 'INT_DIV', 'TRANSCENDENTAL', 'BIT', 'MASKED'):          # per-class throughput (operations per cycle) and latency (cycles)
        if f'op_tp_ns_{cls}' in c: P.setdefault('op_units', {})[cls] = 1.0 / (c[f'op_tp_ns_{cls}'] * clock); src['op_units'] = 'measured (1 / (ns per operation x clock))'
        if f'op_lat_ns_{cls}' in c: P.setdefault('op_latency', {})[cls] = c[f'op_lat_ns_{cls}'] * clock; src['op_latency'] = 'measured (ns x clock)'
    for a in ('l2_serve_bytes_per_cycle', 'llc_serve_bytes_per_cycle'):
        if a in c: put(a, c[a], pv[a])
    for a in ('load_ports', 'store_ports', 'issue_width'):
        if f'{a}_per_cycle' in c: put(a, c[f'{a}_per_cycle'], pv[f'{a}_per_cycle'])
        elif a == 'issue_width' and 'issue_per_cycle' in c: put(a, c['issue_per_cycle'], pv['issue_per_cycle'])
    if 'gather_l1_ns' in c: put('gather_cycles', c['gather_l1_ns'] * clock, pv['gather_l1_ns'] + ' (ns per element x clock); farther levels: the memory model')
    ports = ((constants.get('layout') or {}).get('ports') or {}).get('classes')          # which ports each class may use (layout.py, llvm-mca's table); probes keep the per-class limits
    if ports: put('port_map', {k: (tuple(v['ports']), v['uops']) for k, v in ports.items()}, 'table (llvm-mca), classes that agree with the probes')
    for a in ('store_buffer_entries', 'store_drain_in_order', 'dram_writeback', 'nt_stores_bypass_cache', 'sw_prefetch_level', 'prefetch_stores'):          # store path and software prefetch: rule flags chosen by calibration (absent = off)
        if a in c: put(a, c[a], pv[a])
    if 'fma_tp_ns' in c: put('fma_units', max(1, round(1.0 / (c['fma_tp_ns'] * clock))), 'derived (1 / (throughput ns x clock))')
    if c.get('llc_effective_bytes', 0) > P.get('llc_size_bytes', 0): put('llc_size_bytes', int(c['llc_effective_bytes']), 'measured: knee of the sequential-read bandwidth (larger than the cache the VM reports)')
    return P, src


def component(hp, name):
    return {'pwc': hp.mem.mmu.pwc, 'prefetcher': hp.mem.prefetcher, 'mmu': hp.mem.mmu, 'mshrs': hp.mem.mshrs, 'os': hp.os_mm, 'core': hp.core, 'dram': hp.mem.dram, 'stores': hp.mem.stores, 'mem': hp.mem,
            'l1': hp.mem.l1_data, 'l2': hp.mem.l2_unified, 'llc': hp.mem.llc}[name]


def platform_from_constants(path, **overrides):
    """`structure` of the constants file ({component.attribute: value}: the architectural alternatives converge.py chose on this machine) is applied first, `overrides` after it"""
    constants = json.load(open(path)); P, src = parameters(constants); overrides = {**(constants.get('structure') or {}), **overrides}; nested = {k: v for k, v in overrides.items() if '.' in k}; P.update({k: v for k, v in overrides.items() if '.' not in k})
    hp = generic_platform(**P)
    for k, v in nested.items():
        comp, attr = k.split('.', 1); obj = component(hp, comp)
        if obj is None: continue
        old = getattr(obj, attr)
        if isinstance(old, Enum) and isinstance(v, str): v = type(old)[v.upper()]
        setattr(obj, attr, v)
        if attr == 'replacement': obj.__post_init__()          # the level's (still empty) sets are made again with the policy
    return hp, {**P, **nested}, src


def emit_code(P):
    g = lambda k, d: P.get(k, d)
    return f"""hw = HardwarePlatform(
    core=CorePipeline(rob_entries={g('rob_entries', 256)}, fma_units={g('fma_units', 2)}, clock_ghz={g('clock_ghz', 3.0)}, fma_latency_cycles={g('fma_latency_cycles', 4.0):.3f}, scheduler_entries={g('scheduler_entries', None)},
                      op_units={{{', '.join(f'OpClass.{k}: {v:.4f}' for k, v in g('op_units', {}).items())}}}, op_latency={{{', '.join(f'OpClass.{k}: {v:.3f}' for k, v in g('op_latency', {}).items())}}}, load_ports={g('load_ports', 0.0)}, store_ports={g('store_ports', 0.0)}, issue_width={g('issue_width', 0.0)}, mispredict_penalty_cycles={g('mispredict_penalty_cycles', 0.0):.3f}),
    mem=MemorySubsystem(
        mmu=VirtualMemoryMMU(page_size={g('page_size', 4096)}, thp_enabled=False, huge_page_size={g('huge_page_size', 2 << 20)},
                             dtlb_l1=TLB("dTLB_L1", entries={g('dtlb_l1_entries', 64)}, associativity=4),
                             dtlb_l2=TLB("dTLB_L2", entries={g('dtlb_l2_entries', 1024)}, associativity={g('dtlb_l2_assoc', 8)}, index=IndexHash.{g('dtlb_l2_index', 'LINEAR')}, hit_latency={g('dtlb_l2_latency', 7.0):.3f}),
                             pwc=PageWalkCache(walkers={g('pwc_walkers', 4)}, starts_at=WalkStart.{g('pwc_starts_at', 'L2')}, walk_holds_fill_buffer={bool(g('pwc_walk_fb', False))})),
        l1_data=CacheLevel("L1D", {g('l1_size_bytes', 32768)}, {g('line', 64)}, {g('l1_assoc', 8)}, {g('l1_cycles', 4.0):.3f}, fills_per_set={g('l1_fills_per_set', 0)}, is_vipt=True, has_4k_aliasing=True),
        l2_unified=CacheLevel("L2", {g('l2_size_bytes', 524288)}, {g('line', 64)}, {g('l2_assoc', 8)}, {g('l2_cycles', 14.0):.3f}, fills_per_set={g('l2_fills_per_set', 0)}, serve_bytes_per_cycle={g('l2_serve_bytes_per_cycle', 0.0)}),
        llc=CacheLevel("LLC", {g('llc_size_bytes', 16777216)}, {g('line', 64)}, {g('llc_assoc', 16)}, {g('llc_cycles', 45.0):.3f}, serve_bytes_per_cycle={g('llc_serve_bytes_per_cycle', 0.0)}),
        dram=DRAMController(base_latency_ns={g('dram_latency_ns', 65.0):.2f}, peak_bandwidth_gbps={g('dram_bandwidth_gbps', 40.0):.2f}, line_size={g('line', 64)}, bank_masks={tuple(g('dram_bank_masks', ()))}, row_shift={g('dram_row_shift', 18)}, bank_busy_ns={g('dram_bank_busy_ns', 0.0)}, channel_queue={bool(g('dram_channel_queue', True))}, spacing_model=DramSpacingModel.{g('dram_spacing_model', 'NONE')}, spacing_curve={tuple(tuple(x) for x in g('dram_spacing_curve', ()))}),
        prefetcher=Prefetcher(trains_on_stores={bool(g('prefetch_stores', False))}),
        mshrs=MSHRFile(max_entries={g('mshr_entries', 16)}, allocate_before_walk={bool(g('mshr_alloc_before_walk', False))}),
        stores=StorePath(buffer_entries={g('store_buffer_entries', 0)}, drain_in_order={bool(g('store_drain_in_order', False))}, writeback={bool(g('dram_writeback', False))}, nt_bypasses_cache={bool(g('nt_stores_bypass_cache', False))}), sw_prefetch_level={g('sw_prefetch_level', None)},
    ),
    os_mm=OSPageManager(minor_fault_cycles={g('minor_fault_cycles', 1500.0):.1f}{'' if g('frame_contiguity', None) is None else f", frame_policy=FramePolicy.CONTIGUOUS_RUNS, contiguity={g('frame_contiguity', 0.0):.3f}"}),
    fabric=CoherenceFabric(),
)"""


if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    path = sys.argv[sys.argv.index('--constants') + 1] if '--constants' in sys.argv else sys.argv[1]      # `build_machine.py FILE` or `build_machine.py --constants FILE`
    ov = {}
    for i, x in enumerate(sys.argv):
        if x == '--set':
            k, v = sys.argv[i + 1].split('='); ov[k] = coerce(v)
    hp, P, src = platform_from_constants(path, **ov)
    if '--code' in sys.argv: print(emit_code(P))
    else:
        for k in sorted(P): print(f'{k:22s} {P[k]!s:>16s}   {src.get(k, "override")}')
        print('generic defaults (not measured):', 'prefetcher.*, pwc.entries, pwc.walkers, mmu.nested_factor, TLB ways, l2/llc ways when absent')
