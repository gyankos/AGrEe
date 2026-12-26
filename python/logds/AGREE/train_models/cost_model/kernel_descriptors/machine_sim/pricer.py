"""Second backend of the probe-call programs: price a program from the MEASURED probe tables alone (machine_constants.json), without simulating the hierarchy.
Per loop iteration (ns):   max(T_ops, T_mem) + T_branch + T_fault
   T_ops    busiest execution-port class (operations / measured throughput), the loop-carried chain (operations x measured latency), micro-ops / issue width, loads and stores / ports
   T_mem    per access: bytes / bandwidth of the level that holds the data (L1: the load / store ports above; L2, LLC: measured delivery bandwidth; DRAM: measured read bandwidth, store streams
            at the measured store-stream rate), or, for a distinct line per access (stride >= a line, indirect), lines x max(latency of the level / fill buffers, line / bandwidth)
   T_branch branches x misprediction rate x measured penalty
   T_fault  fresh pages per iteration x measured first-touch cost
The level that holds an access's data: the declared state (an array resident at level k), else, for a steady (repeated) loop, the smallest level that holds the program's working set, else DRAM.
It shares nothing with hw.py except the program: agreement with `simulate` on probe-shaped loops, and the gap on composed ones, is what the composition rule is judged by."""
import math, os, sys
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from machine_sim.hw import AccessKind, OpClass
from machine_sim.probecalls import Access, ArrayClass, Branch, Loop, Ops, Program, Repeat, Seq, ev


@dataclass
class PriceResult:
    ns: float
    loops: List[Tuple[str, float, float, dict]] = field(default_factory=list)      # (label, ns per iteration, trips, components)


class Pricer:
    def __init__(self, K: dict):
        self.C = {k: v['value'] for k, v in K['constants'].items() if v['value'] is not None}; self.T = K.get('tables', {}); C = self.C
        self.clock = C.get('clock_ghz', 1.0); self.vb = int(C.get('vector_bytes', 32)); self.line = int(C.get('line', 64)); self.page = int(C.get('page_size', 4096))
        self.sizes = [C.get('l1_size_bytes', 0), C.get('l2_size_bytes', 0), C.get('llc_size_bytes', 0)]
        self.lat = [C.get('l1_ns', 1.0), C.get('l2_ns', 4.0), C.get('llc_ns', 15.0), C.get('dram_ns', 80.0)]
        self.bw = [None, C.get('l2_serve_bytes_per_cycle', 0.0) * self.clock or None, C.get('llc_serve_bytes_per_cycle', 0.0) * self.clock or None, C.get('dram_bandwidth_gbps', 10.0)]      # bytes per ns
        st = self.T.get('stream') or {}; self.store_bw = (st.get('1') or st.get(1) or self.bw[3]); self.nt_bw = (st.get('2') or st.get(2) or self.bw[3])
        self.mlp = max(1, int(C.get('mshr_entries', 10)))

    def level_of(self, nbytes: float) -> int:
        for k, s in enumerate(self.sizes):
            if s and nbytes <= 0.9 * s: return k
        return 3

    def _ops_ns(self, counts: Dict[OpClass, int], chain: Dict[OpClass, int], uops: float, loads: float, stores: float) -> float:
        C = self.C; t = 0.0
        for k, n in counts.items():
            tp = C.get(f'op_tp_ns_{k.name}')
            if tp: t = max(t, n * tp)
        if chain: t = max(t, sum(n * C.get(f'op_lat_ns_{k.name}', 0.0) for k, n in chain.items()))
        if C.get('issue_per_cycle'): t = max(t, uops / (C['issue_per_cycle'] * self.clock))
        if C.get('load_ports_per_cycle') and loads: t = max(t, loads / (C['load_ports_per_cycle'] * self.clock))
        if C.get('store_ports_per_cycle') and stores: t = max(t, stores / (C['store_ports_per_cycle'] * self.clock))
        return t

    def _loop(self, lp: Loop, prog: Program, env, steady: bool) -> Tuple[float, float, dict]:
        trips = ev(lp.trips, env); acc = [b for b in lp.body if isinstance(b, Access)]; ops = [b for b in lp.body if isinstance(b, Ops)]; brs = [b for b in lp.body if isinstance(b, Branch)]
        arr_bytes = {a: ev(prog.arrays.get(a, '0'), env) for a in {b.array for b in acc}}; resident = {a: lvl for a, lvl, _ in prog.state.resident}
        ws = sum(arr_bytes.values()); steady_level = self.level_of(ws) if steady else 3
        counts: Dict[OpClass, int] = {}; chain: Dict[OpClass, int] = {}
        for o in ops:
            for k, v in o.counts.items(): counts[k] = counts.get(k, 0) + v
            for k, v in o.chain.items(): chain[k] = chain.get(k, 0) + v
        loads = sum(a.count * (a.lanes or max(1, self.vb // 4)) for a in acc if a.kind is AccessKind.LOAD); stores = sum(a.count for a in acc if a.kind in (AccessKind.STORE, AccessKind.NT_STORE))
        nb = sum(ev(b.count, env) for b in brs); t_br = sum(ev(b.count, env) * ev(b.rate, env) for b in brs) * self.C.get('mispredict_penalty_ns', 0.0)
        t_ops = self._ops_ns(counts, chain, sum(counts.values()) + loads + stores + nb + 2, loads, stores); t_mem = 0.0; fault_pages = ev(lp.first_touch_pages, env) / max(trips, 1.0)
        for a in acc:
            n_el = a.count * (a.lanes or max(1, self.vb // 4)); size = self.vb if a.vector else 4; byts = n_el * size; lvl = resident.get(a.array, steady_level)
            if a.cls is ArrayClass.INDIRECT: lvl = min(3, max(lvl, self.level_of((ev(a.extent, env) if a.extent else arr_bytes.get(a.array, 0) / 4) * 4))) if not steady or a.array not in resident else lvl
            stride_b = int(ev(a.stride, env, 1.0)) * 4 if a.cls is ArrayClass.STRIDED else size
            distinct = a.cls is ArrayClass.INDIRECT or (a.cls is ArrayClass.STRIDED and stride_b >= self.line)
            bwl = self.bw[lvl]
            if a.kind is AccessKind.NT_STORE and lvl == 3: bwl = self.nt_bw
            elif a.kind is AccessKind.STORE and lvl == 3: bwl = self.store_bw
            if distinct:
                lines = n_el; per_line = self.lat[lvl] / (1 if lp.dep_distance else self.mlp)
                if bwl: per_line = max(per_line, self.line / bwl)
                if lvl == 0: per_line = 0.0
                t_mem += lines * per_line
            elif lvl > 0 and bwl: t_mem += byts / bwl
            if lp.fresh and a.array in lp.fresh: fault_pages += byts / self.page
        t_fault = fault_pages * self.C.get('minor_fault_ns', 0.0)
        t = max(t_ops, t_mem) + t_br + t_fault
        return t, trips, dict(ops=t_ops, mem=t_mem, branch=t_br, fault=t_fault)

    def price(self, prog: Program, env, steady: bool = False) -> PriceResult:
        out: List[Tuple[str, float, float, dict]] = []
        def run(n) -> float:
            if isinstance(n, Loop):
                t, trips, comp = self._loop(n, prog, env, steady); out.append((n.label, t, trips, comp)); return t * trips
            if isinstance(n, Seq): return sum(run(c) for c in n.children)
            if isinstance(n, Repeat):
                k = int(ev(n.count, env, 1.0)); return run(n.child) if k <= 1 else run(n.child) + (k - 1) * self._after(n.child, prog, env)
            raise TypeError(n)
        return PriceResult(run(prog.root), out)

    def _after(self, n, prog, env) -> float:
        """a repeat after the first pass: the data is in the smallest level that holds the program's working set (steady)"""
        if isinstance(n, Loop): t, trips, _ = self._loop(n, prog, env, True); return t * trips
        if isinstance(n, Seq): return sum(self._after(c, prog, env) for c in n.children)
        return self._after(n.child, prog, env) * ev(n.count, env, 1.0)
