"""Building concrete platforms from the generic classes of hw.py, by parameter setting and object composition only.
 * `generic_platform(**overrides)`: the textbook defaults of the UML (no machine in it).
 * `platform_from_profile(machine.conf, machine.fingerprint)`: the parameters a probe measured (sizes, ways of L1, latency plateaus, DRAM latency / bandwidth, fill buffers, reorder window, FMA
   latency / throughput, line / page / huge-page size, clock) are set; every other parameter keeps its generic default and is listed as DEFAULT in the provenance report (it is a
   structural unknown to be fitted or probed, never presented as a measurement). Nothing is learned from the machine's name or a built-in table of CPUs."""
import math, os, re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict
from .hw import (CacheLevel, CoherenceFabric, CorePipeline, DRAMController, HardwarePlatform, MemorySubsystem, MSHRFile, OSPageManager, PageWalkCache, Prefetcher, TLB, VirtualMemoryMMU, IndexHash, FramePolicy, WalkStart, DramSpacingModel, OpClass, StorePath)


class Prov(Enum):
    MEASURED = 0
    DERIVED = 1
    DEFAULT = 2


def generic_platform(**kw) -> HardwarePlatform:
    """UML defaults; any keyword overrides a parameter by the attribute name of the component it belongs to, e.g. l2_size_bytes=..., mshr_entries=..."""
    g = dict(gather_cycles=0.0, page_size=4096, thp_enabled=False, line=64, l1_size_bytes=32768, l1_assoc=8, l1_cycles=4.0, l2_size_bytes=512 * 1024, l2_assoc=8, l2_cycles=14.0, llc_size_bytes=16 * 1024 * 1024,
             llc_assoc=16, llc_cycles=45.0, dtlb_l1_entries=64, dtlb_l1_assoc=4, dtlb_l2_entries=1024, dtlb_l2_assoc=8, dtlb_l2_latency=7.0, mshr_entries=16, rob_entries=256, fma_units=2,
             clock_ghz=3.0, fma_latency_cycles=4.0, scheduler_entries=None, dram_latency_ns=65.0, dram_bandwidth_gbps=40.0, l1_vipt=True, l1_4k_aliasing=True, pwc_walkers=4, pwc_starts_at='L2', pwc_walk_fb=False, l1_fills_per_set=0, l2_fills_per_set=0, dram_spacing_model='NONE', dram_spacing_curve=(), mshr_alloc_before_walk=False, dram_channel_queue=True, dtlb_l2_index='LINEAR', dram_bank_masks=(), dram_row_shift=18, mispredict_penalty_cycles=0.0, op_units={}, op_latency={}, load_ports=0.0, store_ports=0.0, issue_width=0.0, port_map={}, store_buffer_entries=0, store_drain_in_order=False, dram_writeback=False, nt_stores_bypass_cache=False, sw_prefetch_level=None, l2_serve_bytes_per_cycle=0.0, llc_serve_bytes_per_cycle=0.0, minor_fault_cycles=1500.0, prefetch_stores=False, dram_bank_busy_ns=0.0, frame_contiguity=None)
    g.update(kw); ln = g['line']
    return HardwarePlatform(
        core=CorePipeline(rob_entries=g['rob_entries'], fma_units=g['fma_units'], clock_ghz=g['clock_ghz'], fma_latency_cycles=g['fma_latency_cycles'], gather_cycles=g['gather_cycles'], scheduler_entries=g['scheduler_entries'],
                          op_units={OpClass[k]: float(v) for k, v in dict(g['op_units']).items()}, op_latency={OpClass[k]: float(v) for k, v in dict(g['op_latency']).items()}, load_ports=g['load_ports'], store_ports=g['store_ports'], issue_width=g['issue_width'],
                          port_map={k: (tuple(v[0]), float(v[1])) for k, v in dict(g['port_map']).items()},
                          mispredict_penalty_cycles=g['mispredict_penalty_cycles']),
        mem=MemorySubsystem(
            mmu=VirtualMemoryMMU(page_size=g['page_size'], thp_enabled=g['thp_enabled'], dtlb_l1=TLB('dTLB_L1', g['dtlb_l1_entries'], g['dtlb_l1_assoc']),
                                 dtlb_l2=TLB('dTLB_L2', g['dtlb_l2_entries'], g['dtlb_l2_assoc'], g['dtlb_l2_latency'], IndexHash[g['dtlb_l2_index']]), pwc=PageWalkCache(walkers=g['pwc_walkers'], starts_at=WalkStart[g['pwc_starts_at']], walk_holds_fill_buffer=bool(g['pwc_walk_fb'])), **({'huge_page_size': g['huge_page_size']} if 'huge_page_size' in g else {})),
            l1_data=CacheLevel('L1D', g['l1_size_bytes'], ln, g['l1_assoc'], g['l1_cycles'], fills_per_set=g['l1_fills_per_set'], is_vipt=g['l1_vipt'], has_4k_aliasing=g['l1_4k_aliasing']),
            l2_unified=CacheLevel('L2', g['l2_size_bytes'], ln, g['l2_assoc'], g['l2_cycles'], fills_per_set=g['l2_fills_per_set'], serve_bytes_per_cycle=g['l2_serve_bytes_per_cycle']),
            llc=CacheLevel('LLC', g['llc_size_bytes'], ln, g['llc_assoc'], g['llc_cycles'], serve_bytes_per_cycle=g['llc_serve_bytes_per_cycle']),
            dram=DRAMController(g['dram_latency_ns'], g['dram_bandwidth_gbps'], ln, bank_masks=tuple(int(m, 16) if isinstance(m, str) else int(m) for m in (g['dram_bank_masks'].split(',') if isinstance(g['dram_bank_masks'], str) else g['dram_bank_masks'])), row_shift=g['dram_row_shift'], bank_busy_ns=g['dram_bank_busy_ns'], channel_queue=bool(g['dram_channel_queue']), spacing_model=DramSpacingModel[g['dram_spacing_model']], spacing_curve=tuple((int(s), float(v)) for s, v in g['dram_spacing_curve'])), prefetcher=Prefetcher(trains_on_stores=bool(g['prefetch_stores'])), mshrs=MSHRFile(max_entries=g['mshr_entries'], allocate_before_walk=bool(g['mshr_alloc_before_walk'])),
            stores=StorePath(buffer_entries=g['store_buffer_entries'], drain_in_order=bool(g['store_drain_in_order']), writeback=bool(g['dram_writeback']), nt_bypasses_cache=bool(g['nt_stores_bypass_cache'])), sw_prefetch_level=g['sw_prefetch_level']),
        os_mm=OSPageManager(minor_fault_cycles=g['minor_fault_cycles']) if g['frame_contiguity'] is None else OSPageManager(minor_fault_cycles=g['minor_fault_cycles'], frame_policy=FramePolicy.CONTIGUOUS_RUNS, contiguity=g['frame_contiguity']), fabric=CoherenceFabric())


def parse_params(path) -> Dict[str, float]:
    d = {}
    for l in open(path).read().splitlines():
        t = l.split('#')[0].split()
        if len(t) == 3 and t[0] == 'param':
            try: d[t[1]] = float(t[2])
            except ValueError: pass
    return d


def _grid(p, prefix):
    g = {}
    for k, v in p.items():
        if k.startswith(prefix + '_'):
            try: g[tuple(int(x) for x in k[len(prefix) + 1:].split('_'))] = v
            except ValueError: pass
    return g


@dataclass
class Provenance:
    items: Dict[str, Prov] = field(default_factory=dict)
    def mark(self, name, how): self.items[name] = how
    def defaults(self): return sorted(k for k, v in self.items.items() if v is Prov.DEFAULT)
    def report(self): return '\n'.join(f'{k:34s} {v.name.lower()}' for k, v in sorted(self.items.items()))


ALL_PARAMS = ['page_size', 'huge_page_size', 'line', 'l1_size_bytes', 'l1_assoc', 'l1_cycles', 'l2_size_bytes', 'l2_assoc', 'l2_cycles', 'llc_size_bytes', 'llc_assoc', 'llc_cycles', 'dtlb_l1_entries',
              'dtlb_l1_assoc', 'dtlb_l2_entries', 'dtlb_l2_assoc', 'dtlb_l2_latency', 'mshr_entries', 'rob_entries', 'fma_units', 'clock_ghz', 'fma_latency_cycles', 'dram_latency_ns',
              'dram_bandwidth_gbps', 'pwc.entries', 'pwc.walkers', 'prefetcher.distance', 'prefetcher.min_train', 'prefetcher.stride_table_size', 'mmu.nested_factor']


def platform_from_profile(conf_path, fingerprint_path=None, structural=None):
    """-> (HardwarePlatform, Provenance). `structural` sets further generic parameters (the fitted ones), e.g. {'pwc.walkers': 6, 'l2_assoc': 16}."""
    p = parse_params(conf_path); fp = {}; cpu = ''
    if fingerprint_path and os.path.exists(fingerprint_path):
        for l in open(fingerprint_path).read().splitlines():
            if l.startswith('cpu_desc'): cpu = l[len('cpu_desc'):].strip()
            t = l.split()
            if len(t) == 2 and not l.startswith('#'):
                try: fp[t[0]] = float(t[1])
                except ValueError: pass
    pv = Provenance(); kw = {}
    for n in ALL_PARAMS: pv.mark(n, Prov.DEFAULT)
    def setp(name, v, how): kw[name] = v; pv.mark(name, how)
    m = re.search(r'@\s*([0-9.]+)\s*GHz', cpu); clock = float(m.group(1)) if m else 1.0              # no clock found: cycles == ns, the simulation is unit-consistent either way
    setp('clock_ghz', clock, Prov.DERIVED if m else Prov.DEFAULT)      # nominal frequency of the fingerprint; only converts ns <-> cycles
    setp('line', int(fp.get('line') or 64), Prov.MEASURED); setp('page_size', int(fp.get('page') or os.sysconf('SC_PAGESIZE')), Prov.MEASURED)
    try: setp('huge_page_size', int(open('/sys/kernel/mm/transparent_hugepage/hpage_pmd_size').read()), Prov.MEASURED)
    except OSError: pass
    l1, l2 = p.get('l1_bytes'), p.get('l2_bytes'); knee, sat = p.get('l3_knee_bytes'), p.get('l3_sat_bytes')
    if l1: setp('l1_size_bytes', int(l1), Prov.MEASURED)
    if l2: setp('l2_size_bytes', int(l2), Prov.MEASURED)
    llc = p.get('l3_bytes') or (math.sqrt(knee * sat) if knee and sat else None)
    if llc: setp('llc_size_bytes', int(llc), Prov.MEASURED)
    if 'l1_ways' in p: setp('l1_assoc', int(p['l1_ways']), Prov.MEASURED)
    lat = {k[0]: v for k, v in _grid(p, 'lat_ns').items()}
    if lat and l1 and l2:
        def at(nbytes): k = min(lat, key=lambda x: abs(x - math.log2(max(nbytes, 2)))); return lat[k]
        setp('l1_cycles', (p.get('l1_ns') or at(l1 / 4)) * clock, Prov.MEASURED); setp('l2_cycles', at(math.sqrt(l1 * l2)) * clock, Prov.DERIVED)
        setp('llc_cycles', at(math.sqrt(l2 * (knee or llc))) * clock, Prov.DERIVED)
    if 'dram_ns' in p: setp('dram_latency_ns', p['dram_ns'], Prov.MEASURED)
    bw = {k[0]: v for k, v in _grid(p, 'bw_rd').items()}
    if bw:
        far = sorted(v for k, v in bw.items() if k >= math.log2(sat or (1 << 26)) - 1) or [bw[max(bw)]]; setp('dram_bandwidth_gbps', far[len(far) // 2], Prov.DERIVED)
    if 'mlp_chains' in p: setp('mshr_entries', int(p['mlp_chains']), Prov.MEASURED)
    if 'rob_uops' in p: setp('rob_entries', int(p['rob_uops']), Prov.MEASURED)
    if 'op_VFmaLat' in p: setp('fma_latency_cycles', p['op_VFmaLat'] * clock, Prov.MEASURED)
    if 'op_VFmaTp' in p: setp('fma_units', max(1, round(1.0 / (p['op_VFmaTp'] * clock))), Prov.DERIVED)         # vector FMAs per cycle from the measured throughput
    st = dict(structural or {}); kw.update({k: v for k, v in st.items() if '.' not in k})
    for k in st: pv.mark(k, Prov.DERIVED)
    hp = generic_platform(**kw)
    for k, v in st.items():
        if '.' in k:
            comp, attr = k.split('.', 1); obj = {'pwc': hp.mem.mmu.pwc, 'prefetcher': hp.mem.prefetcher, 'mmu': hp.mem.mmu}[comp]; setattr(obj, attr, v)
    return hp, pv
