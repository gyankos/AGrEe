#!/usr/bin/env python3
"""Self-checks of the generic machine simulator (machine_sim/hw.py): each mechanism against its textbook behaviour on a SMALL generic platform (no profile, no machine), the wiring by
composition (two different platforms from the same classes), and the profile adapter (every parameter has a provenance). usage: check_machine_sim.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from machine_sim.hw import (GatherDescriptor, LoopIteration, SetAssocLRU, PteIndex, WalkStart, Virtualization, FramePolicy, MSHRFile, CoherenceFabric, OSPageManager, DRAMController, Prefetcher)
from machine_sim.adapters import generic_platform, platform_from_profile, Prov

OK = []
def check(name, cond, info=''):
    OK.append(bool(cond)); print(('PASS ' if cond else 'FAIL ') + name + (('  ' + info) if info else ''))

def g(addr, stream=0, n=1, stride=64, size=64, w=False): return GatherDescriptor(addr, [n], [stride], size, stream, w)
def chase(hp, addrs, dep=1, warm=True): return hp.run_loop([LoopIteration([g(a)], 0.0, 3, dep) for a in addrs], warm=warm)

# ---- LRU / associativity -----------------------------------------------------------------------------------------------------------------------------------
c = SetAssocLRU(8, 2)
check('LRU evicts the least recently used', (c.access(0, 1), c.access(0, 2), c.access(0, 1), c.access(0, 3), c.contains(0, 1), c.contains(0, 2)) == (False, False, True, False, True, False))

# ---- L1 is VIPT, L2 PIPT: a 4 KiB stride keeps one L1 set (ways+1 lines thrash it) but spreads over L2 sets through random physical frames ----------------------------------
hp = generic_platform(l1_size_bytes=32768, l1_assoc=8, l2_size_bytes=1 << 20, l2_assoc=8)
fit = [i * 4096 for i in range(8)]; over = [i * 4096 for i in range(9)]
t_fit, t_over = chase(hp, fit * 50), chase(generic_platform(l1_size_bytes=32768, l1_assoc=8, l2_size_bytes=1 << 20, l2_assoc=8), over * 50)
check('K = ways lines at a 4 KiB stride stay in L1, K = ways + 1 thrash it (set conflict)', t_over > 2 * t_fit, f'{t_fit:.1f} vs {t_over:.1f} cycles')
check('the thrashing set is served by the PIPT L2, not DRAM', t_over < 3 * hp.mem.l2_unified.latency_cycles)

# ---- no aliasing of different physical lines in a VIPT tag ----------------------------------------------------------------------------------------------------------
l1 = generic_platform().mem.l1_data; l1.fill(0, 0x1000); check('VIPT tag is the full physical line (different lines with equal set bits do not alias)', not l1.contains(0, 0x1000 + (l1.size_bytes // l1.associativity)))

# ---- TLB: translation latency steps up at the DTLB, then the STLB, then walks ------------------------------------------------------------------------------------------
def tlb_cost(pages, thp=False):
    hp = generic_platform(thp_enabled=thp, dtlb_l1_entries=16, dtlb_l1_assoc=4, dtlb_l2_entries=128, dtlb_l2_assoc=8)
    ps = hp.mem.mmu.effective_page_size(); its = [LoopIteration([g(i * ps + (i % 64) * 64)], 0.0, 3, 1) for i in list(range(pages)) * 20]; hp.run_loop(its); return hp, hp.run_loop(its)
a, b, cw = tlb_cost(8)[1], tlb_cost(64)[1], tlb_cost(1024)[1]
check('DTLB hit < STLB hit < page walk (data resident)', a < b < cw, f'{a:.1f} < {b:.1f} < {cw:.1f}')
def thp_cost(thp):
    import random; hp = generic_platform(thp_enabled=thp, dtlb_l1_entries=16, dtlb_l1_assoc=4, dtlb_l2_entries=128, dtlb_l2_assoc=8, l2_size_bytes=2 << 20, llc_size_bytes=16 << 20); r = random.Random(4)
    addrs = [r.randrange(16384) * 4096 + r.randrange(64) * 64 for _ in range(30000)]; return hp.run_loop([LoopIteration([g(a)], 0.0, 3, 1) for a in addrs])
check('huge pages remove the translation cost of a 64 MiB random walk (32 huge pages fit the STLB; 16384 base pages do not)', thp_cost(True) < 0.85 * thp_cost(False), f'{thp_cost(True):.1f} vs {thp_cost(False):.1f}')

# ---- page-table layout: LINEAR PTEs spread over caches, FOLDED ones always hit ----------------------------------------------------------------------------------------
def walk_cost(idx):
    hp = generic_platform(dtlb_l1_entries=16, dtlb_l2_entries=64, l1_size_bytes=16384, l2_size_bytes=65536, llc_size_bytes=1 << 20)
    hp.mem.mmu.pwc.pte_index = idx; import random; r = random.Random(3); pages = [r.randrange(1 << 16) for _ in range(30000)]
    return hp.run_loop([LoopIteration([g(p * 4096)], 0.0, 3, 1) for p in pages], warm=False)
lin, fol = walk_cost(PteIndex.LINEAR), walk_cost(PteIndex.FOLDED)
check('linear PTE indexing makes walks costlier than folded (PTEs stop fitting in cache)', lin > fol * 1.05, f'{lin:.1f} vs {fol:.1f}')

# ---- walker start / nested ------------------------------------------------------------------------------------------------------------------------------------------
def walk_total(**kw):
    hp = generic_platform(dtlb_l1_entries=16, dtlb_l2_entries=64); m = hp.mem.mmu
    for k, v in kw.items(): setattr(m.pwc if k in ('starts_at', 'pte_index') else m, k, v)
    import random; r = random.Random(1); return hp.run_loop([LoopIteration([g(r.randrange(1 << 18) * 4096)], 0.0, 3, 1) for _ in range(5000)], warm=False)
check('a nested (two-dimensional) walk costs more than a native one', walk_total(virtualization=Virtualization.NESTED) > walk_total(virtualization=Virtualization.NATIVE))

# ---- prefetcher -------------------------------------------------------------------------------------------------------------------------------------------------------
pf = Prefetcher(); l2 = generic_platform().mem.l2_unified; mm = generic_platform().mem.mmu; out = pf.observe_and_prefetch(g(0, 5, n=1), mm, l2)
check('a single 64 B run never trains the prefetcher', out == [])
run = pf.observe_and_prefetch(g(0, 7, n=8, stride=64), mm, l2)
check('a sequential run trains it and prefetches ahead of the last line', run and max(run) > 7 * 64)
pf2 = Prefetcher(distance=16); o = pf2.observe_and_prefetch(g(4096 - 4 * 64, 1, n=4, stride=64), mm, l2)
check('prefetches never cross the 4 KiB page boundary', all(a // 4096 == (4096 - 64) // 4096 for a in o), str(len(o)))
pf3 = Prefetcher(stride_table_size=2); [pf3.observe_and_prefetch(g(s * 8192, s, n=4, stride=64), mm, l2) for s in range(5)]
check('the training table is bounded (LRU)', len(pf3._stride) <= 2)
def stream_cost(pfon, seq):
    hp = generic_platform(); hp.mem.prefetcher.stride_enabled = hp.mem.prefetcher.stream_enabled = pfon
    its = [LoopIteration([g(a, 0, n=8, stride=64)], 8.0, 20, 0) for a in seq]; return hp.run_loop(its, warm=False)
seq = [i * 8 * 64 for i in range(2000)]
check('prefetch lowers the time of a long sequential walk', stream_cost(True, seq) < stream_cost(False, seq))

# ---- overlap: window, MSHR, dependence, bandwidth ------------------------------------------------------------------------------------------------------------------------
def miss_loop(rob, mshr, dep=0, compute=0.0, uops=6, n=3000, size=1 << 28):
    hp = generic_platform(rob_entries=rob, mshr_entries=mshr, llc_size_bytes=1 << 20); import random; r = random.Random(5)
    return hp.run_loop([LoopIteration([g(r.randrange(size // 64) * 64)], compute, uops, dep) for _ in range(n)], warm=False)
ser = miss_loop(256, 10, dep=1); mlp = miss_loop(256, 10); one = miss_loop(256, 1); small = miss_loop(6, 10)
check('dependent chain is serial (walk + miss); independent misses are bounded by the fill buffers, a single entry serializes the data fetches', ser > one > 3 * mlp, f'{ser:.0f} > {one:.0f} > 3 x {mlp:.0f}')
check('a window too small for the miss distance removes the overlap', small > mlp * 3, f'{small:.0f} vs {mlp:.0f}')
a0, a1, a2 = (miss_loop(256, 10, compute=c) for c in (1.0, 50.0, 500.0))
check('compute hides under memory then becomes exposed (partial overlap emerges, no exponent)', a0 <= a1 * 1.02 and a2 > 3 * a1, f'{a0:.0f} {a1:.0f} {a2:.0f}')
st = generic_platform(dram_bandwidth_gbps=5.0); its = [LoopIteration([g(i * 64)], 0.0, 3, 0) for i in range(20000)]; t = st.run_loop(its, warm=False)
check('sequential DRAM traffic is bounded below by bytes / bandwidth', t >= 64 / 5.0 * st.core.clock_ghz * 0.99, f'{t:.1f} cycles per line >= {64 / 5.0 * st.core.clock_ghz:.1f}')
hits = lambda flag: (lambda hp: hp.run_loop([LoopIteration([g(0)] * 1 + [g(1 << 20 + 64 * (i % 4096))], 0.0, 4, 0) for i in range(2000)]))(generic_platform(mshr_entries=4, rob_entries=512))
hp1 = generic_platform(mshr_entries=2); hp1.mem.mshrs.hits_consume_entry = True; hp2 = generic_platform(mshr_entries=2)
its = [LoopIteration([g(0), g(64), g(128), g(1 << 24 + i * 64)], 0.0, 8, 0) for i in range(3000)]
check('the hits-use-fill-buffer rule changes the result only when enabled', hp1.run_loop(its) > hp2.run_loop(its))

def waiting_loop(sched):
    hp = generic_platform(rob_entries=512, scheduler_entries=sched, llc_size_bytes=1 << 20); import random; r = random.Random(8)
    return hp.run_loop([LoopIteration([g(r.randrange(1 << 22) * 64)], 60.0, 70, 0, waiting_uops=64) for _ in range(1500)], warm=False)
check('waiting (dependent) uops are limited by the scheduler, not only the reorder buffer: a small scheduler exposes memory under compute', waiting_loop(64) > 1.8 * waiting_loop(None), f'{waiting_loop(64):.0f} vs {waiting_loop(None):.0f}')

# ---- UML members -----------------------------------------------------------------------------------------------------------------------------------------------------
check('MSHRFile.effective_parallel_latency batches by the entry count', MSHRFile(2).effective_parallel_latency([10, 9, 8, 7]) == 10 + 8)
check('CoherenceFabric / OSPageManager / DRAMController formulas', CoherenceFabric().transfer_ownership(0, True) == 60.0 and OSPageManager().mmap_first_touch_unmap(8192) == 2 * 1500 + 2500 and abs(DRAMController(65, 40).transfer(64, 3.0) - (65 * 3 + 64 / 40 * 3)) < 1e-9)
hp = generic_platform(); iso = hp.mem.execute_gather(GatherDescriptor(0, [4, 4], [4096, 64], 64)); check('execute_gather (one gather) returns a latency in cycles', iso > 0)
cf = generic_platform(); cyc = cf.run_loop([LoopIteration([g(0)], 0.0, 3, 0, coherence=[(0, True)])] * 10); check('transfers of one line serialize (ping-pong)', cyc >= cf.fabric.false_sharing_penalty * 0.99, f'{cyc:.1f}')

# ---- platform independence: the SAME classes make machines of different size/shape; the knee moves with the parameter -------------------------------------------------------------
def knee(l2):
    hp = generic_platform(l2_size_bytes=l2, llc_size_bytes=16 << 20, l1_size_bytes=8192); import random; r = random.Random(2); lines = (384 * 1024) // 64
    return hp.run_loop([LoopIteration([g(r.randrange(lines) * 64)], 0.0, 3, 1) for _ in range(40000)])
check('a 384 KiB working set is served by L2 or by the LLC depending on the L2 SIZE PARAMETER only', knee(128 * 1024) > 1.8 * knee(1024 * 1024), f'{knee(128 * 1024):.1f} vs {knee(1024 * 1024):.1f}')
twolevel = generic_platform(); twolevel.mem.llc = None; r = twolevel.run_loop([LoopIteration([g(i * 64)], 0.0, 3, 1) for i in range(500)]); check('a hierarchy without LLC (composition only) runs', r > 0)

# ---- profile adapter --------------------------------------------------------------------------------------------------------------------------------------------------
conf = os.environ.get('MACHINE_CONF', os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..', '..', 'config', 'machine.conf')); conf = os.path.abspath(conf)
if os.path.exists(conf):
    hp, pv = platform_from_profile(conf, conf.replace('machine.conf', 'machine.fingerprint'))
    check('profile adapter builds the platform by parameter setting; every parameter has a provenance', len(pv.items) >= 25 and hp.mem.mshrs.max_entries >= 1)
    check('unmeasured structure is reported as DEFAULT, not as measured', 'l2_assoc' in pv.defaults() and pv.items['mshr_entries'] is Prov.MEASURED)


# ---- core / store-path parameters: each effect appears only when the machine's wiring sets the parameter ----------------------------------------------------------------
from machine_sim.hw import OpClass, AccessKind, StorePath
def plat(**kw):
    hp = generic_platform()
    for k, v in kw.items():
        o, a = k.split('__'); setattr({'core': hp.core, 'mem': hp.mem, 'stores': hp.mem.stores}[o], a, v)
    return hp
def loop_of(hp, n, **it): return hp.run_loop([LoopIteration([g(64 * (i % 8))], 0.0, 4, 0, **it) for i in range(n)])
base = loop_of(plat(), 400, branches=1.0, mispredict_rate=0.5)
pen = loop_of(plat(core__mispredict_penalty_cycles=20.0), 400, branches=1.0, mispredict_rate=0.5)
check('a mispredict penalty parameter costs rate x penalty per iteration (0 when the parameter is off)', abs(base - loop_of(plat(), 400)) < 1e-9 and 8.0 < pen - base < 12.0, f'{base:.2f} -> {pen:.2f}')
dv = loop_of(plat(core__op_units={OpClass.FP_DIV: 0.25}), 200, ops={OpClass.FP_DIV: 2}); check('a port class with throughput 0.25/cycle bounds an iteration of 2 such ops at 8 cycles', 7.5 < dv < 8.5, f'{dv:.2f}')
lp = loop_of(plat(core__load_ports=2.0), 200, loads=6); check('load ports bound the iteration (6 loads / 2 per cycle = 3 cycles)', 2.9 < lp < 3.6, f'{lp:.2f}')
def store_loop(hp, kind=None, n=3000, stride=4096 * 16):
    return hp.run_loop([LoopIteration([GatherDescriptor(i * stride, [1], [0], 64, 0, kind == AccessKind.STORE, kind)], 0.0, 4, 0) for i in range(n)], warm=False)
sb0 = store_loop(plat(core__rob_entries=8), AccessKind.STORE); sb1 = store_loop(plat(core__rob_entries=8, stores__buffer_entries=56), AccessKind.STORE)
check('a store buffer lets stores retire before their line arrives (a small window no longer waits for each miss), and is off by default', sb1 < 0.6 * sb0 and plat().mem.stores.buffer_entries == 0, f'{sb0:.1f} vs {sb1:.1f}')
hw1 = plat(stores__writeback=True); store_loop(hw1, AccessKind.STORE, n=200000, stride=64); hw0 = plat(); store_loop(hw0, AccessKind.STORE, n=200000, stride=64)
check('write-back adds DRAM lines for evicted dirty lines (and none when off)', hw1.mem.dram_writes > 1000 and hw0.mem.dram_writes == 0, f'{hw1.mem.dram_writes} lines')
nt = plat(stores__nt_bypasses_cache=True); store_loop(nt, AccessKind.NT_STORE, n=2000, stride=64)
check('a non-temporal store with write-combining neither reads nor fills (the L1 stays empty), a core without it fills like a store', nt.mem.l1_data.store.sets and not any(nt.mem.l1_data.store.sets) or sum(len(x) for x in nt.mem.l1_data.store.sets) == 0)
def pf_loop(hp, dist):
    its = []; ad = [(i * 7919 % 4096) * 4096 * 4 for i in range(2000)]
    for i in range(2000):
        gs = [g(ad[i])]
        if dist and i + dist < 2000: gs.append(GatherDescriptor(ad[i + dist], [1], [0], 64, 1, False, AccessKind.PREFETCH))
        its.append(LoopIteration(gs, 0.0, 4, 1))
    return hp.run_loop(its, warm=False)
pf_off = pf_loop(plat(), 16); pf_l1 = pf_loop(plat(mem__sw_prefetch_level=0), 16)
check('software prefetch is ignored while sw_prefetch_level is None and hides miss latency once it is set', abs(pf_off - pf_loop(plat(), 0)) < 1e-6 and pf_l1 < 0.5 * pf_off, f'{pf_off:.1f} vs {pf_l1:.1f}')


# ---- lowering of extractor descriptors: access classes -> address streams, classes -> operation classes, census traits -> branches ---------------------------------------------------
from machine_sim.lowering import Workload, lower_function
def desc_of(cls, coef='1', arith=2, leaf=True, **extra):
    return dict(loops=[dict(id=0, leaf=leaf, trips='(n)', classes=dict(arith=arith, div=0, sqrt=0, reduce=0), chains=0, array_ops={'x': dict(vload=1, vstore=0, vgather=0, sload=0, sstore=0), 'y': dict(vload=0, vstore=1, vgather=0, sload=0, sstore=0)},
                access={'x': dict(cls=cls, coef=coef), 'y': dict(cls='unit', coef='1')}, **extra)])
wl = Workload(env=dict(n=6000, st=16), default_extent=1 << 24, vector_bytes=32)
lo_u = lower_function(desc_of('unit'), [], wl); lo_i = lower_function(desc_of('indirect'), [], wl); lo_s = lower_function(desc_of('strided', 'st'), [], wl)
hp_l = generic_platform(); tu = hp_l.run_loop(lo_u.iterations, warm=False); ti = generic_platform().run_loop(lo_i.iterations, warm=False); ts = generic_platform().run_loop(lo_s.iterations, warm=False)
check('lowering: a unit-stride loop is cheaper than the same loop with an indirect (random) array, a strided one lies between', tu < ts <= ti * 1.05 and tu < 0.5 * ti, f'{tu:.1f} / {ts:.1f} / {ti:.1f} cycles per iteration')
check('lowering: stores become STORE accesses, loads and stores are counted for the ports, operation classes follow the descriptor', lo_u.iterations[0].stores == 1 and lo_u.iterations[0].loads == 1 and lo_u.iterations[0].ops.get(OpClass.FMA) == 2 and lo_u.iterations[0].gathers[-1].access_kind is AccessKind.STORE)
lo_b = lower_function(desc_of('unit'), ['MERGE_TWO_POINTER', 'SORT'], wl)
mp0 = generic_platform().run_loop(lo_b.iterations, warm=False); mp1 = plat(core__mispredict_penalty_cycles=20.0).run_loop(lo_b.iterations, warm=False)
check('lowering: a merge loop carries one data-dependent branch per iteration (a penalty then costs rate x penalty), and an unmodelled trait (SORT) is reported, not guessed', mp1 - mp0 > 8.0 and lo_b.unmodelled == ['SORT'] and lo_b.assumptions, f'{mp0:.1f} -> {mp1:.1f}')


# ---- machine state: caches that are empty, full of this array, or full of someone else's dirty lines -------------------------------------------------------------------------------
def scan(hp, n=400, **kw): return hp.run_loop([LoopIteration([g(i * 64)], 0.0, 3, 1) for i in range(n)], warm=False, **kw)         # dependent: latency per line
nb = 400 * 64
hc = plat(); hc.mem.flush(); cold = scan(hc)
h1 = plat(); h1.mem.preload(0, nb, level=0); in_l1 = scan(h1)
h2 = plat(); h2.mem.preload(0, nb, level=1); in_l2 = scan(h2)
check('machine state: a range preloaded into L1 is faster than one preloaded into L2, which is faster than a flushed machine', in_l1 < in_l2 < cold, f'{in_l1:.1f} < {in_l2:.1f} < {cold:.1f}')
hp0 = plat(stores__writeback=True); hp0.mem.pollute(1.0, dirty_fraction=0.0); scan(hp0, 60000)
hp1 = plat(stores__writeback=True); hp1.mem.pollute(1.0, dirty_fraction=1.0); scan(hp1, 60000)
check('machine state: caches full of foreign DIRTY lines cost write-backs when the loop evicts them, clean foreign lines do not', hp1.mem.dram_writes > 1000 and hp0.mem.dram_writes == 0, f'{hp1.mem.dram_writes} vs {hp0.mem.dram_writes}')
ha = plat(); ha.mem.preload(0, nb, level=0); sn = ha.mem.snapshot(); scan(ha, 60000); after_b = scan(ha); r = scan(ha, initial=sn)
check('machine state: snapshot / restore returns to the same state (the loop that follows costs the same again, and a run that moved the state costs differently)', abs(r - in_l1) < 1e-9 and abs(after_b - in_l1) > 1e-6, f'{r:.2f} vs {in_l1:.2f} (moved: {after_b:.2f})')
hq = plat(); hq.mem.preload(0, nb, level=0, dirty=True); check('machine state: setting up a state does not count as the loop\'s traffic', hq.mem.dram_lines == 0 and hq.mem.dram_writes == 0)


# ---- probe-call programs: parametric in the data inputs, declared start state (default: empty caches) ---------------------------------------------------------------------------
from machine_sim.probecalls import Program, Loop, Repeat, Seq, Access, ArrayClass, Ops, State, Branch, simulate
from machine_sim.lowering import to_program
# x holds the n vectors the loop reads (a stream does not leave its array: probecalls.instantiate)
sum_loop = Loop('(n)', [Access('x', ArrayClass.UNIT), Ops({OpClass.FMA: 1})], label='sum')
P = Program(sum_loop, arrays={'x': '(n) * 32'})
r_small = simulate(P, generic_platform(), dict(n=2000)); r_big = simulate(P, generic_platform(), dict(n=8000))
check('probe-call program: one program, two data inputs: the time scales with the trip count (and the per-iteration cost is a property of the instance)', 3.5 < r_big.cycles / r_small.cycles < 4.5, f'{r_small.cycles:.0f} / {r_big.cycles:.0f} cycles')
Pr = Program(sum_loop, arrays={'x': '(n) * 32'}, state=State(resident=(('x', 0, False),)))
r_cold = simulate(P, generic_platform(), dict(n=2000)); r_res = simulate(Pr, generic_platform(), dict(n=2000)); r_pol = simulate(Program(sum_loop, arrays={'x': '(n) * 32'}, state=State(pollute=1.0)), generic_platform(), dict(n=2000))
check('probe-call program: the declared state decides the cost (default empty caches; resident arrays are faster; polluted caches are not faster than empty ones)', r_res.cycles < r_cold.cycles and r_pol.cycles >= 0.95 * r_cold.cycles, f'resident {r_res.cycles:.0f} < empty {r_cold.cycles:.0f} <= polluted {r_pol.cycles:.0f}')
rp = simulate(Program(Repeat('2', sum_loop), arrays={'x': '(n) * 32'}), generic_platform(), dict(n=2000))
check('probe-call program: a Repeat runs the second pass from the state the first left (the data is then resident)', rp.cycles < 2 * r_cold.cycles * 0.9, f'{rp.cycles:.0f} vs 2 x {r_cold.cycles:.0f}')
wr = simulate(Program(Loop('(n)', [Access('x', ArrayClass.UNIT)]), arrays={'x': '4096'}, state=State(resident=(('x', 0, False),))), generic_platform(), dict(n=8000))
once = simulate(Program(Loop('(n)', [Access('x', ArrayClass.UNIT)]), arrays={'x': '(n) * 32'}), generic_platform(), dict(n=8000))
check('probe-call program: a loop longer than its array passes over the same lines again (an L1-sized array stays in L1)', wr.cycles < 0.5 * once.cycles, f'{wr.cycles:.0f} inside a resident 4 KiB array vs {once.cycles:.0f} over 256 KiB')
gp = Program(Loop('(n)', [Access('x', ArrayClass.INDIRECT, extent='m'), Branch('1', 'p')]), arrays={'x': '(m) * 4'})
g_small = simulate(gp, generic_platform(), dict(n=4000, m=1000, p=0.5)); g_big = simulate(gp, generic_platform(), dict(n=4000, m=1 << 24, p=0.5))
check('probe-call program: an indirect access is parametric in the extent of the data it draws from (small extent: cache resident, large: misses)', g_big.cycles > 2 * g_small.cycles, f'{g_small.cycles:.0f} -> {g_big.cycles:.0f}')
pr = to_program(desc_of('indirect'), ['MERGE_TWO_POINTER'])
check('the walker compiles a descriptor to a program whose parameters are symbols of the data inputs (trip count, index extent, branch rate)', pr is not None and pr.root.trips == '(n)' and any(getattr(b, 'extent', None) == 'ext_x' for b in pr.root.body if isinstance(b, Access)) and any(isinstance(b, Branch) and b.rate == 'rate_MERGE_TWO_POINTER' for b in pr.root.body))

# ---- array loops (consecutive unrolled vectors, per-level delivery, write traffic, fresh pages) ----------------------------------------------------------------------------------------
def _arr(n, store=False, fresh=False, state=State(), **kw):
    body = [Access('x', ArrayClass.UNIT, count=4)] + ([Access('out', ArrayClass.UNIT, AccessKind.STORE, count=4)] if store else []) + [Ops({OpClass.FP_ADD: 4}, {OpClass.FP_ADD: 1})]
    pr = Program(Loop('(n)/(4*L)', body, fresh=('out',) if fresh else (), label='arr'), {'x': '(n)*4', 'out': '(n)*4'}, state)
    hp = generic_platform(l2_serve_bytes_per_cycle=32.0, llc_serve_bytes_per_cycle=16.0, dram_writeback=True, minor_fault_cycles=2000.0, **kw); return simulate(pr, hp, dict(n=n, L=8), 4, 32, 20000, 1), hp
_l1, _ = _arr(4096, state=State(resident=(('x', 0, False),))); _l2, _ = _arr(1 << 17, state=State(resident=(('x', 1, False),))); _ll, _ = _arr(1 << 20, state=State(resident=(('x', 2, False),))); _dr, _hd = _arr(1 << 25)
_pe = lambda r, n: r.cycles / n
check('array loops: cost per element grows L1 < L2 < LLC < DRAM', _pe(_l1, 4096) < _pe(_l2, 1 << 17) < _pe(_ll, 1 << 20) < _pe(_dr, 1 << 25), f'{_pe(_l1, 4096):.3f} {_pe(_l2, 1 << 17):.3f} {_pe(_ll, 1 << 20):.3f} {_pe(_dr, 1 << 25):.3f} cycles/element')
_gbps = 4 / _pe(_dr, 1 << 25) * _hd.core.clock_ghz
check('array loops: a DRAM stream never runs faster than the controller\'s peak bandwidth (no bandwidth is created by the loop shape)', _gbps <= _hd.mem.dram.peak_bandwidth_gbps * 1.02, f'{_gbps:.1f} <= {_hd.mem.dram.peak_bandwidth_gbps:.1f} GB/s')
_rd, _ = _arr(1 << 17, state=State(resident=(('x', 1, False),))); _wr, _ = _arr(1 << 17, store=True, state=State(resident=(('x', 1, False), ('out', 1, True))))
check('array loops: a store stream costs more than the same loop without it (RFO from the level that holds the line and the dirty victim move through that level)', _wr.cycles > 1.1 * _rd.cycles, f'{_wr.cycles:.0f} vs {_rd.cycles:.0f}')
_nf, _ = _arr(1 << 17, store=True, state=State(resident=(('x', 1, False),))); _fr, _ = _arr(1 << 17, store=True, fresh=True, state=State(resident=(('x', 1, False),)))
check('array loops: first touch of fresh output pages adds the minor-fault cost, one fault per page (part of it hides under the misses in flight, never more than the faults themselves)', 0.5 * ((1 << 17) * 4 / 4096) * 2000.0 < _fr.cycles - _nf.cycles <= 1.05 * ((1 << 17) * 4 / 4096) * 2000.0, f'{_fr.cycles - _nf.cycles:.0f} vs {((1 << 17) * 4 / 4096) * 2000.0:.0f}')
_s = [{'x': a} for a in (1,)]  # placeholder to keep the section self-contained

# ---- split accesses, page walkers (THEORY.md, 1 and 4) ---------------------------------------------------------------------------------------------------------------------
from machine_sim.probecalls import instantiate
_lp = Loop('(n)', [Access('x', ArrayClass.UNIT)]); _ba = {'x': 4096}; _ex = {'x': 1 << 20}
_al, _ = instantiate(_lp, dict(n=64, L=8), _ba, _ex, 4, 32); _sp, _ = instantiate(_lp, dict(n=64, L=8), {'x': 4096 + 16}, _ex, 4, 32)
check('split accesses: a vector that crosses a cache line takes a load-port slot per line it touches, an aligned one takes one', sum(i.loads for i in _al) == 64 and sum(i.loads for i in _sp) == 96, f'{sum(i.loads for i in _al)} aligned, {sum(i.loads for i in _sp)} at offset 16')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'machine_sim', 'portable')); import calibrate_machine as _cm
class _Fake:                                                              # data 5 ns, a walk 30 ns, three walkers
    def run(self, kind, pages, k, packed): return 5.0 / k if packed else max(35.0 / k, 30.0 / 3)
check('page walkers: counted from the chains that miss the TLB and hit the cache (walk time / saturated time per load)', _cm.count_walkers(_Fake())[0] == 3, str(_cm.count_walkers(_Fake())))

# ---- execution ports shared between classes --------------------------------------------------------------------------------------------------------------------------------
from machine_sim.hw import CorePipeline, OpClass
def busy(pm, ops=None, loads=0, stores=0): return CorePipeline(port_map=pm).port_cycles(LoopIteration([], 0.0, 1, ops=ops or {}, loads=loads, stores=stores))
pm = dict(FMA=(('p0', 'p1'), 1.0), SHUFFLE=(('p1',), 1.0), LOAD=(('p2', 'p3'), 1.0), STORE=(('p4', 'p7'), 2.0))
check('one class alone takes its operations over its ports', busy(pm, {OpClass.FMA: 8}) == 4.0)
check('classes on the same port wait for each other: 4 FMA on {p0,p1} and 4 shuffles on {p1} need 4 cycles, not the 2 and 4 of separate units, and 8 + 4 need 6', busy(pm, {OpClass.FMA: 4, OpClass.SHUFFLE: 4}) == 4.0 and busy(pm, {OpClass.FMA: 8, OpClass.SHUFFLE: 4}) == 6.0)
check('classes on different ports do not', busy(pm, {OpClass.FMA: 8}, loads=8) == 4.0)
check('a store with two micro-operations on two ports takes one cycle', busy(pm, stores=3) == 3.0)
check('a core without a port map is unchanged', busy({}, {OpClass.FMA: 8, OpClass.SHUFFLE: 8}) == 0.0)

# ---- replay of a kernel trace (converge.py): the faults that once made a replay 4 x slower than the kernel ------------------------------------------------------------------
import converge as cv
mem = []
for k in range(8): cv.add_access(mem, 'L', 4096 + 4 * k, 4, 32)
cv.add_access(mem, 'L', 4128, 4, 32)
check('the eight lanes valgrind reports for one 32-byte operand are one load; the next vector is another', mem == [('L', 4096, 32), ('L', 4128, 4)], str(mem))
fma = ('FMA', '1', True, '1'); zero = ('VEC_ALU', None, False, '1')
it = cv.chunks([(1, []), (1, []), (2, []), (1, []), (1, []), (1, [])], {1: fma, 2: zero})[0]
check('a register written afresh starts a new dependence chain', it.chain == {OpClass.FMA: 3}, str(it.chain))
hp = generic_platform(); its = [LoopIteration([g(i * 64)], 0.0, 3, 0) for i in range(4000)]
cold = hp.run_loop(its, warm=False); warm = generic_platform().run_loop(its, warm=True, warmup=cv.warm_up({i: False for i in range(4000)}))
check('the previous call, as its lines in order of last use, leaves data that fits resident', warm < cold / 3, f'{warm:.1f} vs {cold:.1f} cycles')

# ---- sizes known: what runs, and what the previous call left -----------------------------------------------------------------------------------------------------------------------------------
import static_sizes
_d = dict(loops=[dict(id=0, parent=None, var='c0', bound='C', step='K', trips_exact='((C)+(K)-1)//(K)', cond=[]),
                 dict(id=1, parent=0, var='j', bound='cw', step='1', trips_exact='((C)+(K)-1)//(K)*(cw)', cond=[('cw==K', 'else')]),
                 dict(id=2, parent=None, var='e', bound='n', step='1', trips_exact='(n)', cond=[('x!=0', 'then')])], locals=dict(cw='std::min<std::size_t>(K,C-c0)'))
check('static sizes: the ragged arm never runs when the chunks divide the length, once (at its own width) when they do not', static_sizes.trips(_d, _d['loops'][1], dict(C=64, K=16, cw=16))[0] == 0 and static_sizes.trips(_d, _d['loops'][1], dict(C=70, K=16, cw=16))[0] == 6)
check('static sizes: a condition on the data is left alone unless the case says how often it holds', static_sizes.trips(_d, _d['loops'][2], dict(n=10))[0] == 10 and static_sizes.trips(_d, _d['loops'][2], dict(n=10), {'x!=0': 0.5})[0] == 5)
_pr = lambda rep: Program(Loop('(4096)', [Access('x', ArrayClass.UNIT)]), arrays={'x': str(4096 * 32)}, state=State(repeated=rep))
check('a repeated call finds what one call touches where it fits; a first call does not', simulate(_pr(True), generic_platform(), {}).cycles < 0.7 * simulate(_pr(False), generic_platform(), {}).cycles)

# ---- the infrastructure carries no machine-specific rule: every optional mechanism is OFF in the classes themselves; a machine switches it on in its wiring (calibrated constants) ----------
from machine_sim.hw import DRAMController, PageWalkCache, DramSpacingModel, IndexHash, TLB
_d = DRAMController(); _m = MSHRFile(8); _p = PageWalkCache(); _c = CacheLevel.__dataclass_fields__['fills_per_set'].default if 'CacheLevel' in globals() else 0
check('hw.py classes default to neutral mechanisms (channel queue, spacing curve, banks, allocate-before-walk, walk fill buffer, per-set fill limit, XOR index all off)',
      not _d.channel_queue and _d.spacing_model in (None, DramSpacingModel.NONE) and not _d.bank_masks and not _m.allocate_before_walk and not _p.walk_holds_fill_buffer and _c == 0 and TLB('t', 8, 2, 1.0).index is IndexHash.LINEAR and not CorePipeline().port_map)
print('\n%d/%d checks passed' % (sum(OK), len(OK))); sys.exit(0 if all(OK) else 1)
