"""Generic memory-hierarchy simulator wired exactly as the UML class diagram:

    HardwarePlatform(core=CorePipeline, mem=MemorySubsystem(mmu=VirtualMemoryMMU(dtlb_l1, dtlb_l2, pwc), l1_data, l2_unified, llc, dram, prefetcher, mshrs), os_mm=OSPageManager, fabric=CoherenceFabric)

Nothing here describes one machine: every number is a constructor parameter (generic textbook defaults), and every architectural alternative is a parameter too (enums below). A concrete machine
is obtained ONLY by setting parameters and composing these objects (see adapters.py); the classes are never subclassed or restructured per machine.
Unit: CYCLES of the core clock (CorePipeline.clock_ghz converts the nanosecond quantities: DRAM latency, bandwidth)."""
import copy
import heapq
import math
import random
from collections import OrderedDict, deque
import itertools
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class PteIndex(Enum):
    LINEAR = 0        # leaf PTE address = base + vpn * pte_bytes (one slot per page)
    FOLDED = 1        # base + (vpn & 0x1FF) * pte_bytes (regions share one PTE page)


class WalkStart(Enum):
    L1 = 0            # the page-table walker reads through L1, L2, LLC
    L2 = 1            # it starts at L2


class Virtualization(Enum):
    NATIVE = 0
    NESTED = 1        # guest of a hypervisor: two-dimensional walk, cost scaled by MMU.nested_factor


class IndexHash(Enum):
    """set index of a set-associative structure: LINEAR = number mod sets (the L1 dTLB on every Intel generation measured); XOR_FOLD = low log2(sets) bits XOR the next
    log2(sets) bits (the L2 sTLB from Skylake on: XOR-7 on Skylake/Coffee Lake, XOR-8 on Broadwell Xeon; Gras et al., TLBleed, USENIX Security 2018, Table 1 and Fig. 5)"""
    LINEAR = 0
    XOR_FOLD = 1


class DramSpacingModel(Enum):
    """how the spacing of the DRAM misses in flight limits them (rule flag, chosen by the calibration's model selection)"""
    NONE = 0          # every miss can use any fill-buffer entry (the model up to run 9)
    CURVE = 1         # empirical: misses whose addresses share their low bits (spacing 2^j) get fewer entries, by the measured spacing curve (ns per access vs spacing,
                      # 24 chains, DRAM span, huge pages): entries(s) = mshr_entries x ns(64 B) / ns(s). A channel / bank-group interleaving signature, not a mechanism


class OpClass(Enum):
    """execution-port classes of a loop body (the units a core simulator gives a throughput and a latency); the machine wiring sets `CorePipeline.op_units` / `op_latency` per class"""
    FMA = 0           # vector fused multiply-add / add / mul
    VEC_ALU = 1       # vector integer / logic / compare / min / max / blend
    SHUFFLE = 2       # permutes, horizontal reductions (one port on most Intel cores)
    FP_DIV = 3        # vector or scalar floating-point divide (partly pipelined divider)
    INT_DIV = 4       # scalar integer divide / modulo
    TRANSCENDENTAL = 5    # libm call (exp, log, tanh ...): a fixed number of cycles per call
    BIT = 6           # popcount / ctz / pdep-like scalar bit operations
    MASKED = 7        # masked loads/stores, compress, compare-to-mask
    FP_SQRT = 8       # vector or scalar square root
    FP_ADD = 9        # vector floating-point add / sub (its own latency: shorter than an FMA on most cores)


class AccessKind(Enum):
    """what an access does to the hierarchy"""
    LOAD = 0
    STORE = 1         # read-for-ownership (write-allocate), the line becomes dirty
    NT_STORE = 2      # non-temporal / streaming store: write-combined, no read, no cache fill (honoured only when StorePath.nt_bypasses_cache)
    PREFETCH = 3      # software prefetch instruction: fetches into `MemorySubsystem.sw_prefetch_level` and above, never waited for (ignored when that is None)


class FramePolicy(Enum):
    RANDOM = 0        # physical frames of 4 KiB pages are scattered (a fresh process)
    SEQUENTIAL = 1    # frames handed out consecutively
    CONTIGUOUS_RUNS = 2   # first-touch allocation: page vpn gets frame(vpn - 1) + 1 with probability `contiguity` (measured from /proc/self/pagemap), else a random frame


class Replacement(Enum):
    """which line of a full set leaves"""
    LRU = 0           # the least recently used
    FIFO = 1          # the oldest resident: a hit does not renew it
    BIT_PLRU = 2      # one "recently used" bit per way (a pseudo-LRU): the first way without it leaves; when every way has it, all but the last used lose it
    SRRIP = 3         # 2-bit re-reference prediction (Jaleel et al., ISCA 2010): a new line is expected late (2), a hit line soon (0); a line predicted 3 leaves, ageing all until there is one


class Inclusion(Enum):
    """what the last cache level holds relative to the levels above it"""
    NINE = 0          # non-inclusive non-exclusive: a demand fill enters every level, an eviction stays local
    INCLUSIVE = 1     # a line leaving the last level leaves the upper levels too (back-invalidation)
    VICTIM = 2        # the last level is filled by the lines the level above evicts, not by demand fills or prefetches (the non-inclusive L3 of Intel server cores)


@dataclass(frozen=True)
class ProbeProtocol:
    """how a kernel case is TIMED: the one definition that the probe program and the simulated machine both follow (pair_hw.measure passes it to probe_kernel_cost, probecalls.simulate
    starts from the state it leaves)"""
    warmup_calls: int = 2           # identical calls before the first timed one
    trials: int = 9                 # timed trials; the fastest is reported
    min_trial_ns: float = 2e6       # a short call is repeated inside a trial until the trial lasts this long

    @property
    def env(self) -> Dict[str, str]: return dict(LOGDS_PROBE_WARMUP=str(self.warmup_calls), LOGDS_PROBE_TRIALS=str(self.trials), LOGDS_PROBE_MIN_TRIAL_NS=f'{self.min_trial_ns:.0f}')


PROBE_PROTOCOL = ProbeProtocol()


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# elementary state: set-associative
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
class SetAssocLRU:
    def __init__(self, entries: int, ways: int, index: "IndexHash" = None, policy: "Replacement" = None):
        """capacity `entries`, nominal associativity `ways`. Hardware indexes by address BITS: the number of sets is a power of two (floor of entries / ways); a capacity that is not a power of
        two (an effective LLC of 11.8 MB) is kept by adjusting the ways per set, so that regular strides alias exactly as they do with bit indexing."""
        entries = max(1, int(entries)); nominal = max(1, int(ways)); self.num_sets = 1 << max(0, (max(1, entries // nominal)).bit_length() - 1)
        self.ways = max(1, round(entries / self.num_sets)); self.sets = [OrderedDict() for _ in range(self.num_sets)]
        self.xor_fold = index is IndexHash.XOR_FOLD; self.bits = self.num_sets.bit_length() - 1
        self.policy = Replacement.LRU if policy is None else policy          # a set is an OrderedDict tag -> policy state (FIFO: unused, BIT_PLRU: the bit, SRRIP: the prediction)

    def _set(self, i: int) -> OrderedDict:
        if self.xor_fold: i ^= i >> self.bits
        return self.sets[i % self.num_sets]

    def contains(self, set_idx: int, tag: int) -> bool:
        s = self._set(set_idx)
        if tag not in s: return False
        self._touch(s, tag); return True

    def _touch(self, s: OrderedDict, tag: int) -> None:
        p = self.policy
        if p is Replacement.LRU: s.move_to_end(tag)
        elif p is Replacement.SRRIP: s[tag] = 0
        elif p is Replacement.BIT_PLRU:
            s[tag] = 1
            if len(s) >= self.ways and all(s.values()):
                for t in s: s[t] = 0
                s[tag] = 1

    def _victim(self, s: OrderedDict) -> int:
        p = self.policy
        if p is Replacement.BIT_PLRU: return next((t for t, v in s.items() if not v), next(iter(s)))
        if p is Replacement.SRRIP:
            age = 3 - max(s.values())
            if age > 0:
                for t in s: s[t] += age
            return next(t for t, v in s.items() if v >= 3)
        return next(iter(s))          # LRU: the order is the use order; FIFO: the insertion order

    def remove(self, set_idx: int, tag: int) -> None: self._set(set_idx).pop(tag, None)

    def insert(self, set_idx: int, tag: int) -> Optional[int]:
        """installs the tag; returns the tag it evicted (None: nothing)"""
        s = self._set(set_idx); victim = None
        if tag in s: self._touch(s, tag); return None
        if len(s) >= self.ways: victim = self._victim(s); del s[victim]
        if self.policy is Replacement.SRRIP: s[tag] = 2
        else: s[tag] = 1; self._touch(s, tag) if self.policy is Replacement.BIT_PLRU else None
        return victim

    def access(self, set_idx: int, tag: int) -> bool:
        hit = self.contains(set_idx, tag)
        if not hit: self.insert(set_idx, tag)
        return hit


@dataclass
class GatherDescriptor:
    base_addr: int
    extents: List[int]
    strides: List[int]
    elem_size: int
    stream: int = 0                 # instruction identity: a stride prefetcher trains per load instruction
    is_write: bool = False
    kind: Optional["AccessKind"] = None      # None: LOAD, or STORE when is_write; NT_STORE / PREFETCH explicit

    @property
    def access_kind(self) -> "AccessKind": return self.kind if self.kind is not None else (AccessKind.STORE if self.is_write else AccessKind.LOAD)
    @property
    def writes(self) -> bool: return self.access_kind in (AccessKind.STORE, AccessKind.NT_STORE)

    def addresses(self) -> List[int]:
        addrs = [self.base_addr]
        for ext, stride in zip(self.extents, self.strides): addrs = [a + i * stride for a in addrs for i in range(ext)]
        return addrs

    def lines(self, line_size: int) -> List[int]:
        """distinct cache lines touched (an element may straddle two), in first-touch order"""
        seen, out = set(), []
        for a in self.addresses():
            for l in range(a // line_size, (a + max(self.elem_size, 1) - 1) // line_size + 1):
                if l not in seen: seen.add(l); out.append(l)
        return out


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# translation
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class TLB:
    name: str
    entries: int
    associativity: int
    hit_latency: float = 0.0
    index: IndexHash = IndexHash.LINEAR
    def __post_init__(self): self.store = SetAssocLRU(self.entries, self.associativity, self.index)
    def lookup(self, vpn: int) -> bool: return self.store.access(vpn, vpn)           # True on a hit; a miss installs the translation


@dataclass
class OSPageManager:
    minor_fault_cycles: float = 1500.0
    tlb_shootdown_cycles: float = 2500.0
    frame_policy: FramePolicy = FramePolicy.RANDOM
    frame_bits: int = 28
    contiguity: float = 0.0
    seed: int = 42
    def __post_init__(self): self._rng = random.Random(self.seed); self._frames: Dict[Tuple[int, int], int] = {}; self._next = 0x1000

    def frame(self, vpn: int, page_size: int) -> int:
        k = (page_size, vpn)
        if k not in self._frames:
            prev = self._frames.get((page_size, vpn - 1))
            if self.frame_policy is FramePolicy.CONTIGUOUS_RUNS: self._frames[k] = prev + 1 if prev is not None and self._rng.random() < self.contiguity else self._rng.getrandbits(self.frame_bits)
            else: self._frames[k] = self._rng.getrandbits(self.frame_bits) if self.frame_policy is FramePolicy.RANDOM else self._next
            self._next += 1
        return self._frames[k]

    def mmap_first_touch_unmap(self, bytes_count: int, page_size: int = 4096) -> float:
        return max(1, bytes_count // page_size) * self.minor_fault_cycles + self.tlb_shootdown_cycles


@dataclass
class PageWalkCache:
    """levels = depth of the page table; the first `hit_levels` (upper) levels are cached by the walk cache (one entry per upper-level region), so a hit costs only the leaf fetch(es);
    a miss also fetches the upper levels. Every fetched page-table entry is a LOAD through the data caches (starting at `starts_at`)."""
    levels: int = 4
    hit_levels: int = 3
    entries: int = 32
    ways: int = 4
    pte_bytes: int = 8
    pte_index: PteIndex = PteIndex.LINEAR
    starts_at: WalkStart = WalkStart.L2
    serialize_with_miss: bool = True        # a cache miss of an access waits for the access's own walk
    walkers: int = 4                        # concurrent hardware walks
    walk_holds_fill_buffer: bool = False    # a walk whose page-table fetch misses L1 fills L1 like a load (an STLB miss puts the PTE line in L1: J. McCalpin, Intel forum;
                                            # walk = ~14 cycles + the latency of the level holding the PTE), so it holds a fill-buffer entry for its duration (rule flag)
    table_base: int = 1 << 46               # physical area of the page tables, outside every data frame
    def __post_init__(self): self.store = SetAssocLRU(self.entries, self.ways); self.last_missed_l1 = False

    def _pte_addr(self, level: int, leaf: int, vpn: int) -> int:
        """address of the page-table entry of `level` for page number `vpn` (of the leaf granularity: 4 KiB pages -> leaf 0, 2 MiB pages -> leaf 1)"""
        if level == leaf: idx = vpn if self.pte_index is PteIndex.LINEAR else vpn & 0x1FF
        else: idx = vpn >> (9 * (level - leaf))
        return self.table_base + (level << 40) + idx * self.pte_bytes

    def walk(self, vpn: int, mem: "MemorySubsystem", leaf: int = 0) -> float:
        """the lowest `levels - hit_levels` levels are always fetched; the cached upper levels are fetched too when the walk cache misses their region. Every fetch is a load through the caches."""
        start = 0 if self.starts_at is WalkStart.L1 else 1; fetched = max(1, self.levels - self.hit_levels); top = self.levels - 1; cycles = 0.0
        region = vpn >> (9 * fetched); self.last_missed_l1 = False
        upper_cached = self.store.access(region, region)
        for lv in range(top, leaf - 1, -1):
            if lv >= leaf + fetched and upper_cached: continue
            a = self._pte_addr(lv, leaf, vpn); lvl, c = mem.load(a, a, start=start); cycles += c; self.last_missed_l1 = self.last_missed_l1 or (start == 0 and lvl > 0)          # only a walk that reads through L1 fills it
        return cycles


@dataclass
class VirtualMemoryMMU:
    page_size: int
    thp_enabled: bool
    dtlb_l1: TLB
    dtlb_l2: TLB
    pwc: PageWalkCache
    huge_page_size: int = 2 * 1024 * 1024
    virtualization: Virtualization = Virtualization.NATIVE
    nested_factor: float = 2.0

    def attach(self, os_mm: OSPageManager, mem: "MemorySubsystem") -> None: self.os_mm, self.mem = os_mm, mem

    def effective_page_size(self) -> int:
        """single source of truth for lookup, walk and physical mapping"""
        return self.huge_page_size if self.thp_enabled else self.page_size

    def physical(self, vaddr: int) -> int:
        """physical address (OS frame mapping), no TLB side effect"""
        ps = self.effective_page_size(); return self.os_mm.frame(vaddr // ps, ps) * ps + vaddr % ps

    def translate(self, vaddr: int) -> Tuple[int, float, float]:
        """(physical address, TLB latency cycles, page-walk cycles); a walk needs a walker, a TLB hit only latency"""
        ps = self.effective_page_size(); vpn = vaddr // ps; pa = self.physical(vaddr)
        if self.dtlb_l1.lookup(vpn): return pa, self.dtlb_l1.hit_latency, 0.0
        if self.dtlb_l2.lookup(vpn): return pa, self.dtlb_l2.hit_latency, 0.0
        w = self.pwc.walk(vpn, self.mem, leaf=1 if self.thp_enabled else 0)         # a huge page is a leaf one level up: one fewer fetch
        return pa, 0.0, w * (self.nested_factor if self.virtualization is Virtualization.NESTED else 1.0)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# caches, DRAM, prefetch, fill buffers
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class CacheLevel:
    """set-associative LRU. Index: virtual line (VIPT) or physical line (PIPT); tag: always the full physical line, so different lines never alias."""
    name: str
    size_bytes: int
    line_size: int
    associativity: int
    latency_cycles: float
    serve_bytes_per_cycle: float = 0.0       # bytes per cycle this level can deliver to the levels above it, demand and prefetch lines together (0: unlimited; measured by the sequential-read probe at a span this level holds)
    fills_per_set: int = 0                   # fills in flight one set accepts (0: unlimited); measured by the set-crowding probe (misses confined to k sets)
    is_vipt: bool = False
    has_4k_aliasing: bool = False
    alias_penalty_cycles: float = 5.0
    store_window: int = 8                    # recent stores whose 4 KiB offset a younger load can falsely match
    replacement: Replacement = Replacement.LRU
    def __post_init__(self): self.store = SetAssocLRU(self.size_bytes // self.line_size, self.associativity, policy=self.replacement); self._stores = deque(maxlen=self.store_window)

    def _key(self, vaddr: int, paddr: int) -> Tuple[int, int]:
        return ((vaddr if self.is_vipt else paddr) // self.line_size) % self.store.num_sets, paddr // self.line_size

    def contains(self, vaddr: int, paddr: int) -> bool: s, t = self._key(vaddr, paddr); return self.store.contains(s, t)
    def fill(self, vaddr: int, paddr: int) -> Optional[int]: s, t = self._key(vaddr, paddr); return self.store.insert(s, t)           # the evicted physical line (None: nothing)
    def access(self, vaddr: int, paddr: int = 0) -> bool: s, t = self._key(vaddr, paddr or vaddr); return self.store.access(s, t)

    def alias_stall(self, vaddr: int, is_write: bool) -> float:
        """4 KiB aliasing: a load whose page offset equals that of a recent store to ANOTHER line is falsely ordered behind it"""
        if not self.has_4k_aliasing: return 0.0
        off, line = vaddr & 0xFFF, vaddr // self.line_size
        if is_write: self._stores.append((off, line)); return 0.0
        return self.alias_penalty_cycles if any(o == off and l != line for o, l in self._stores) else 0.0


@dataclass
class DRAMController:
    base_latency_ns: float = 65.0
    peak_bandwidth_gbps: float = 40.0
    line_size: int = 64

    def line_cycles(self, clock_ghz: float) -> float: return self.base_latency_ns * clock_ghz
    def transfer(self, bytes_count: int, clock_ghz: float = 3.0) -> float: return self.base_latency_ns * clock_ghz + bytes_count / self.peak_bandwidth_gbps * clock_ghz
    def bandwidth_floor_cycles(self, lines: float, clock_ghz: float) -> float: return lines * self.line_size / self.peak_bandwidth_gbps * clock_ghz
    channel_queue: bool = False         # (off in the infrastructure; the machine wiring switches it on from the calibrated constants)
                                        # demand lines from DRAM share one transfer channel: a line occupies it for line / bandwidth, so k misses issued together wait
                                        # (k + 1) / 2 transfers on average (Van den Steen & Eeckhout, memory-bus contention, thesis eq. 4.5); False: bandwidth floor only
    def transfer_cycles(self, clock_ghz: float) -> float: return self.line_size / self.peak_bandwidth_gbps * clock_ghz
    spacing_model: "DramSpacingModel" = None              # None / NONE: off
    spacing_curve: Tuple[Tuple[int, float], ...] = ()    # ((spacing bytes, ns per access), ...) ascending, first entry = 64 B (every line)
    def spacing_ns(self, spacing: int) -> float:
        c = self.spacing_curve; lg = math.log2(max(spacing, c[0][0]))
        if lg >= math.log2(c[-1][0]): return c[-1][1]
        for (s0, v0), (s1, v1) in zip(c, c[1:]):
            l0, l1 = math.log2(s0), math.log2(s1)
            if l0 <= lg <= l1: return v0 + (v1 - v0) * (lg - l0) / (l1 - l0)
        return c[0][1]
    bank_masks: Tuple[int, ...] = ()    # bank = parities of (paddr & mask) (XOR functions of physical-address bits; DRAMA, Pessl et al. 2016); () = no bank model
    row_shift: int = 18                 # row = paddr >> row_shift
    bank_busy_ns: float = 0.0           # a bank that opens a new row cannot start another one for this long (measured: independent flushed loads to one bank)
    def bank_row(self, paddr: int) -> Tuple[int, int]:
        b = 0
        for i, m in enumerate(self.bank_masks): b |= (bin(paddr & m).count('1') & 1) << i
        return b, paddr >> self.row_shift


@dataclass
class Prefetcher:
    """Two engines with state ACROSS calls (bounded LRU tables): a per-instruction STRIDE engine (same non-zero line stride repeated `min_train` times) and a per-page STREAM engine
    (consecutive ascending lines). Once trained they prefetch `distance` lines ahead, never across the `boundary_bytes` (physical page) edge. Prefetched lines fill L2 and below."""
    stride_table_size: int = 32
    stream_enabled: bool = True
    stride_enabled: bool = True
    min_train: int = 2
    distance: int = 4
    boundary_bytes: int = 4096
    trains_on_stores: bool = False       # the engines also train on, and prefetch for, store (read-for-ownership) streams (the L2 streamer does on Intel); False: stores are demand misses only
    adjacent_line: bool = False          # a demand access also brings the other line of its aligned 128-byte pair (the spatial prefetcher of Intel's L2)
    max_stride_bytes: Optional[int] = None      # largest stride the stride engine follows (None: unlimited; 0: stride engine off)
    def __post_init__(self): self._stride: "OrderedDict[int, list]" = OrderedDict(); self._stream: "OrderedDict[int, list]" = OrderedDict(); self.issued = 0

    def _table(self, t, key):
        e = t.get(key)
        if e is None:
            if len(t) >= self.stride_table_size: t.popitem(last=False)
            t[key] = e = [None, 0, 0]
        else: t.move_to_end(key)
        return e

    def observe_and_prefetch(self, desc: GatherDescriptor, mmu: VirtualMemoryMMU, l2: CacheLevel) -> List[int]:
        out: List[int] = []; ls = l2.line_size
        if not (self.stream_enabled or self.stride_enabled or self.adjacent_line) or (desc.writes and not self.trains_on_stores) or desc.access_kind is AccessKind.PREFETCH: return out
        for a in desc.addresses():
            line = a // ls
            if self.adjacent_line: out.append((line ^ 1) * ls)
            if self.stride_enabled:
                e = self._table(self._stride, desc.stream)
                if e[0] is not None:
                    s = line - e[0]
                    if s != 0 and s == e[1]: e[2] += 1
                    elif s != 0: e[1], e[2] = s, 0
                    if e[2] >= self.min_train and e[1] != 0 and (self.max_stride_bytes is None or abs(e[1] * ls) <= self.max_stride_bytes): out += self._ahead(a, e[1] * ls)
                e[0] = line
            if self.stream_enabled:
                e = self._table(self._stream, a // self.boundary_bytes)
                if e[0] is not None:
                    if line == e[0] + 1: e[2] += 1
                    elif line != e[0]: e[2] = 0
                    if e[2] >= self.min_train: out += self._ahead(a, ls)
                e[0] = line
        out = list(dict.fromkeys(out)); self.issued += len(out); return out

    def _ahead(self, addr: int, step: int) -> List[int]:
        res = []
        for k in range(1, self.distance + 1):
            p = addr + k * step
            if p < 0 or p // self.boundary_bytes != addr // self.boundary_bytes: break          # hard stop at the page boundary
            res.append(p)
        return res


@dataclass
class MSHRFile:
    max_entries: int = 16
    active_misses: int = 0
    hits_consume_entry: bool = False         # do L1 hits occupy fill-buffer entries?
    allocate_before_walk: bool = False       # rule flag: the access takes its fill-buffer entry at the TLB miss and holds it through the walk and the fill (the MMU reads
                                             # page-table entries through the LFB at every walk: van Schaik et al., RIDL, S&P 2019, sec. VI.E); False: after translation

    def effective_parallel_latency(self, miss_latencies: List[float]) -> float:
        if not miss_latencies: return 0.0
        s = sorted(miss_latencies, reverse=True); w = max(1, self.max_entries)
        return sum(max(s[i:i + w]) for i in range(0, len(s), w))


@dataclass
class CoherenceFabric:
    line_handoff_cycles: float = 45.0
    false_sharing_penalty: float = 60.0
    numa_remote_factor: float = 1.8
    def transfer_ownership(self, line_addr: int, is_false_sharing: bool = False, remote_numa: bool = False) -> float:
        c = self.false_sharing_penalty if is_false_sharing else self.line_handoff_cycles
        return c * (self.numa_remote_factor if remote_numa else 1.0)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# memory subsystem
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class StorePath:
    """what happens to stores. Every field is off in the infrastructure (a store is then a load that takes a fill-buffer entry, as before); a machine switches each on in its wiring."""
    drain_in_order: bool = False          # the buffer drains in program order (x86 total store order): a store leaves no earlier than the one before it, so a store that misses holds back every younger store
    buffer_entries: int = 0               # store-buffer entries (0: none, a store is waited for like a load); a store retires into the buffer and drains in the background, the loop stalls only when it is full
    writeback: bool = False               # a dirty line leaving the last cache level is written to DRAM: one more line on the channel and in the bandwidth floor
    nt_bypasses_cache: bool = False       # a non-temporal store is write-combined: no read of the line, no fill, one line written to DRAM


@dataclass
class AccessRecord:
    level: int                # index of the level that supplied the line (len(levels) = DRAM)
    data_cycles: float
    tlb_cycles: float         # TLB-hit latency (no walker)
    walk_cycles: float        # page walk (needs a walker)
    paddr: int = 0            # physical address (DRAM bank and row)
    walk_fb: bool = False     # the walk holds a fill-buffer entry (PageWalkCache.walk_holds_fill_buffer and its fetch missed L1)
    vaddr: int = 0            # virtual address (VIPT set index)
    dram_cap: int = 0         # fill-buffer entries this DRAM miss may use (DramSpacingModel.CURVE; 0 = all)
    kind: Optional["AccessKind"] = None      # None: LOAD
    wb: int = 0               # dirty lines written back to DRAM because this access's fills evicted them (StorePath.writeback)
    pf_src: Tuple[Tuple[int, int], ...] = ()      # (level that supplied them, lines): prefetches this access's streams triggered (they use the supplying level's channel)


@dataclass
class MemorySubsystem:
    mmu: VirtualMemoryMMU
    l1_data: CacheLevel
    l2_unified: Optional[CacheLevel]
    llc: Optional[CacheLevel]
    dram: DRAMController
    prefetcher: Prefetcher
    mshrs: MSHRFile
    extra_levels: List[CacheLevel] = field(default_factory=list)       # optional levels beyond the LLC (L4 / eDRAM)
    clock_ghz: float = 3.0                                              # set by HardwarePlatform from the core
    stores: StorePath = field(default_factory=StorePath)
    sw_prefetch_level: Optional[int] = None                             # first cache level a software prefetch fills (0 = L1); None: software prefetches are ignored
    llc_inclusion: Inclusion = Inclusion.NINE
    def __post_init__(self): self.dram_lines = 0; self.dram_line_cycles = 0.0; self._recent = deque(maxlen=max(2, self.mshrs.max_entries)); self._dirty: set = set(); self._wb = 0; self.dram_writes = 0; self._pf: Dict[int, int] = {}

    @property
    def levels(self) -> List[CacheLevel]: return [l for l in [self.l1_data, self.l2_unified, self.llc, *self.extra_levels] if l is not None]

    # ---- machine state: what earlier computations left in the caches, the TLBs, the page-walk cache and the prefetch tables --------------------------------------------------
    def _parts(self) -> dict:
        pf = self.prefetcher
        return dict(levels=[l.store.sets for l in self.levels], tlb1=self.mmu.dtlb_l1.store.sets, tlb2=self.mmu.dtlb_l2.store.sets, pwc=self.mmu.pwc.store.sets,
                    stride=pf._stride, stream=pf._stream, dirty=self._dirty, recent=self._recent)

    def snapshot(self) -> dict:
        """a copy of the whole state (restore() puts it back): lets a composition start every kernel from the state the previous one left, or from a fixed one"""
        return copy.deepcopy(self._parts())

    def restore(self, st: dict) -> None:
        st = copy.deepcopy(st)
        for l, sets in zip(self.levels, st['levels']): l.store.sets = sets
        self.mmu.dtlb_l1.store.sets = st['tlb1']; self.mmu.dtlb_l2.store.sets = st['tlb2']; self.mmu.pwc.store.sets = st['pwc']
        self.prefetcher._stride = st['stride']; self.prefetcher._stream = st['stream']; self._dirty = st['dirty']; self._recent = st['recent']

    def flush(self, caches: bool = True, tlb: bool = True, prefetcher: bool = True) -> None:
        """cold start: everything the selected structures held is gone (dirty lines are dropped, not written back: it models a state, not an event)"""
        if caches:
            for l in self.levels:
                for st in l.store.sets: st.clear()
            self._dirty.clear()
        if tlb:
            for t in (self.mmu.dtlb_l1.store, self.mmu.dtlb_l2.store, self.mmu.pwc.store):
                for st in t.sets: st.clear()
        if prefetcher: self.prefetcher._stride.clear(); self.prefetcher._stream.clear(); self._recent.clear()

    def _quiet(self, fn) -> None:
        """runs a state-setting action without counting its traffic"""
        c = (self.dram_lines, self.dram_writes, self._wb, dict(self._pf)); fn(); self.dram_lines, self.dram_writes, self._wb, self._pf = c

    def preload(self, base: int, nbytes: int, level: int = 0, dirty: bool = False, translations: bool = True) -> None:
        """the lines of [base, base + nbytes) are resident in cache levels `level` and below (level 0 = L1, in address order, the highest address most recent), dirty or clean, with their
        translations in the TLBs: what a previous kernel that streamed over this array leaves behind (it keeps only what fits, as the LRU decides)"""
        ls = self.l1_data.line_size
        def go():
            for line in range(base // ls, -(-(base + nbytes) // ls)):
                va = line * ls
                if translations: self.mmu.translate(va)
                pa = self.mmu.physical(va)
                for i in range(level, len(self.levels)): self._fill(i, va, pa)
                if dirty: self._dirty.add(pa // ls)
        self._quiet(go)

    def pollute(self, fraction: float, levels: Optional[List[int]] = None, dirty_fraction: float = 0.0, seed: int = 7) -> None:
        """`fraction` of the capacity of each given level (default: all) holds lines of unrelated earlier work, `dirty_fraction` of them dirty: a cache that is 'full from previous computations'.
        The lines are spread over the sets by random physical addresses in a region no array of a loop uses."""
        rng = random.Random(seed); ls = self.l1_data.line_size; lv = self.levels
        def go():
            for i in (range(len(lv)) if levels is None else levels):
                n = int(fraction * lv[i].size_bytes // ls)
                for _ in range(n):
                    pa = (1 << 45) + rng.getrandbits(34) * ls
                    self._fill(i, pa, pa)
                    if i == len(lv) - 1 and rng.random() < dirty_fraction: self._dirty.add(pa // ls)
        self._quiet(go)

    def level_cycles(self, idx: int) -> float:
        lv = self.levels; return lv[idx].latency_cycles if idx < len(lv) else self.dram.line_cycles(self.clock_ghz)

    def _fill(self, i: int, vaddr: int, paddr: int) -> None:
        """fills level i; a dirty line that leaves the last level is written back (StorePath.writeback: counted in `_wb`, charged to the next access record)"""
        lv = self.levels; v = lv[i].fill(vaddr, paddr)
        if v is not None and len(lv) > 1:
            if self.llc_inclusion is Inclusion.INCLUSIVE and i == len(lv) - 1:          # back-invalidation (the upper levels' set of a physical line: their index bits lie in the page offset)
                a = v * lv[i].line_size
                for u in lv[:i]: u.store.remove(*u._key(a, a))
            elif self.llc_inclusion is Inclusion.VICTIM and i == len(lv) - 2:          # the evicted line moves down into the last level
                a = v * lv[i].line_size; self._fill(i + 1, a, a)
        if i == len(lv) - 1 and v is not None and v in self._dirty: self._dirty.discard(v); self._wb += 1; self.dram_writes += 1; self.dram_lines += 1
        elif v is not None and v in self._dirty and self.stores.writeback: self._pf[i + 1] = self._pf.get(i + 1, 0) + 1          # a dirty victim moves down one level: it occupies that level's channel

    def load(self, vaddr: int, paddr: int, start: int = 0) -> Tuple[int, float]:
        """first level >= start that holds the line (len(levels) = DRAM) and its latency; fills the levels from `start` up to it"""
        lv = self.levels; hit = len(lv)
        for i in range(start, len(lv)):
            if lv[i].contains(vaddr, paddr): hit = i; break
        victim = self.llc_inclusion is Inclusion.VICTIM and len(lv) > 1
        if victim and start <= hit == len(lv) - 1: lv[hit].store.remove(*lv[hit]._key(vaddr, paddr))          # it moves up: one copy
        for i in range(start, min(hit, len(lv) - 1) if victim else hit): self._fill(i, vaddr, paddr)
        if hit == len(lv): self.dram_lines += 1
        return hit, self.level_cycles(hit)

    def access_gather(self, desc: GatherDescriptor) -> List[AccessRecord]:
        """functional access of one gather (state updates, no timing composition): one record per distinct line"""
        recs = []; ls = self.l1_data.line_size
        kind = desc.access_kind; wb_on = self.stores.writeback
        if kind is AccessKind.NT_STORE and not self.stores.nt_bypasses_cache: kind = AccessKind.STORE          # a core without write-combining treats it as an ordinary store
        if kind is AccessKind.PREFETCH and self.sw_prefetch_level is None: return recs
        for line in desc.lines(ls):
            va = line * ls; pa, tlb, walk = self.mmu.translate(va); pwc = self.mmu.pwc; wfb = walk > 0 and pwc.walk_holds_fill_buffer and pwc.last_missed_l1
            if kind is AccessKind.NT_STORE and self.stores.nt_bypasses_cache:                 # write-combined: no read, no fill, one line to DRAM
                self.dram_lines += 1; self.dram_writes += 1; recs.append(AccessRecord(len(self.levels), 0.0, tlb, walk, pa, wfb, va, 0, kind)); continue
            start = self.sw_prefetch_level if kind is AccessKind.PREFETCH else 0
            level, cyc = self.load(va, pa, start)
            if kind is AccessKind.STORE and wb_on: self._dirty.add(pa // ls)
            cyc += self.l1_data.alias_stall(va, desc.writes); cap = 0
            if level == len(self.levels) and self.dram.spacing_model is DramSpacingModel.CURVE and self.dram.spacing_curve:
                ln = pa // ls; x = 0                                                             # spacing of the recent DRAM misses: the lowest address bit in which they differ
                for o in self._recent: x |= o ^ ln
                self._recent.append(ln)
                sp = ls << ((x & -x).bit_length() - 1) if x else self.dram.spacing_curve[-1][0]
                cap = max(1, round(self.mshrs.max_entries * self.dram.spacing_curve[0][1] / self.dram.spacing_ns(sp)))
            recs.append(AccessRecord(level, cyc, tlb, walk, pa, wfb, va, cap, kind, self._wb)); self._wb = 0
        if self.l2_unified is not None:
            for a in self.prefetcher.observe_and_prefetch(desc, self.mmu, self.l2_unified):
                pa = self.mmu.physical(a); lv = self.levels; src = len(lv)
                for i in range(1, len(lv)):
                    if lv[i].contains(a, pa): src = i; break
                if src == len(lv): self.dram_lines += 1
                if src > 1: self._pf[src] = self._pf.get(src, 0) + 1                    # a line already in the prefetch target (L2) moves nowhere
                for i in range(1, len(self.levels) - (self.llc_inclusion is Inclusion.VICTIM)): self._fill(i, a, pa)
            if recs and self._pf: recs[-1].pf_src = tuple(self._pf.items()); self._pf = {}
        if recs and self._pf: recs[-1].pf_src = tuple(self._pf.items()) + recs[-1].pf_src; self._pf = {}          # lines moved between levels by this access's fills (prefetched lines, dirty victims)
        return recs

    def execute_gather(self, desc: GatherDescriptor) -> float:
        """latency of ONE gather in isolation: its lines overlap through the fill buffers, each preceded by its own walk"""
        recs = self.access_gather(desc)
        return self.mshrs.effective_parallel_latency([r.tlb_cycles + r.walk_cycles + r.data_cycles for r in recs])


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# core: compute + out-of-order window
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class LoopIteration:
    gathers: List[GatherDescriptor]
    compute_cycles: float = 0.0              # loop-carried compute chain of this iteration
    uops: int = 4
    dep_distance: int = 0                    # addresses depend on the result of iteration i - dep_distance (0 = independent)
    coherence: List[Tuple[int, bool]] = field(default_factory=list)      # (line, is_false_sharing) ownership transfers of this iteration
    waiting_uops: int = 0                    # uops of the iteration that wait for an operand (dependent chain): they occupy the scheduler, not only the reorder buffer
    ops: Dict[OpClass, int] = field(default_factory=dict)      # operations per execution-port class (used when the core has `op_units`)
    chain: Dict[OpClass, int] = field(default_factory=dict)    # operations of the loop-carried dependence chain per class (latency-bound; used when the core has `op_latency`)
    gathered: int = 0                        # elements loaded by gather instructions (also counted in `loads`; used when the core has `gather_cycles`)
    loads: int = 0                           # load / store micro-ops (used when the core has `load_ports` / `store_ports`)
    stores: int = 0
    branches: float = 0.0                    # conditional branches of the iteration whose outcome the front end must guess ...
    mispredict_rate: float = 0.0             # ... and the probability that a guess is wrong (the workload's data decides it; the core only knows the penalty)
    first_touch_pages: int = 0               # pages of fresh memory this iteration touches for the first time (each costs one minor fault, serial)


@dataclass
class CorePipeline:
    rob_entries: int = 256
    fma_units: int = 2
    clock_ghz: float = 3.0
    loop_overhead_cycles: float = 2.0
    fma_latency_cycles: float = 4.0
    scheduler_entries: Optional[int] = None      # reservation-station capacity for waiting uops (None: not a limit beyond the reorder buffer)
    op_units: Dict[OpClass, float] = field(default_factory=dict)       # throughput (operations per cycle) per port class; empty: the iteration's `compute_cycles` is all
    op_latency: Dict[OpClass, float] = field(default_factory=dict)     # latency (cycles) per class, for a loop-carried chain
    gather_cycles: float = 0.0                   # cycles per gathered element, data in L1 (0: a gather costs only its load ports)
    load_ports: float = 0.0                      # loads per cycle (0: not a limit)
    store_ports: float = 0.0                     # stores per cycle (0: not a limit)
    issue_width: float = 0.0                     # micro-ops per cycle the front end / allocator delivers (0: not a limit)
    mispredict_penalty_cycles: float = 0.0       # cycles from the resolution of a mispredicted branch until the front end delivers correct-path work (0: branches are free)
    port_map: Dict[str, Tuple[Tuple[str, ...], float]] = field(default_factory=dict)   # class (OpClass name, 'LOAD', 'STORE') -> (ports its operation may use, micro-ops on them). Classes naming the same port
                                                 # COMPETE for it; each class keeps its own limit above. Empty: every class has its own units (no sharing).

    def shared_port_cycles(self, it: "LoopIteration") -> float:
        """cycles the busiest GROUP of ports needs: for every union U of the port sets in use, the micro-ops that can only run inside U, divided by |U| (the exact bound of an ideal scheduler)"""
        need: Dict[frozenset, float] = {}
        for k, n in itertools.chain(((c.name, v) for c, v in it.ops.items()), (('LOAD', it.loads), ('STORE', it.stores))):
            e = self.port_map.get(k)
            if e and n: s = frozenset(e[0]); need[s] = need.get(s, 0.0) + n * e[1]
        unions = set()
        for s in need: unions |= {s | u for u in unions} | {s}
        return max((sum(v for s, v in need.items() if s <= u) / len(u) for u in unions), default=0.0)

    def port_cycles(self, it: "LoopIteration") -> float:
        """cycles the iteration needs at its busiest port / unit class, and its dependence chain at the class latencies"""
        c = it.uops / self.issue_width if self.issue_width > 0 else 0.0
        for k, n in it.ops.items():
            u = self.op_units.get(k, 0.0)
            if u > 0 and n: c = max(c, n / u)
        if self.gather_cycles > 0 and it.gathered: c = max(c, it.gathered * self.gather_cycles)
        if self.load_ports > 0 and it.loads: c = max(c, it.loads / self.load_ports)
        if self.store_ports > 0 and it.stores: c = max(c, it.stores / self.store_ports)
        if self.op_latency and it.chain: c = max(c, sum(n * self.op_latency.get(k, 0.0) for k, n in it.chain.items()))
        if self.port_map: c = max(c, self.shared_port_cycles(it))
        return c

    def execute_ops(self, fmas: int, nops: int = 0) -> float: return fmas / self.fma_units + nops / 4.0 + self.loop_overhead_cycles
    def chain_cycles(self, fmas: int) -> float: return fmas * self.fma_latency_cycles          # dependent accumulator chain

    def schedule(self, iters: List[LoopIteration], recs: List[List[AccessRecord]], mem: MemorySubsystem, fabric: CoherenceFabric, dram_lines: float = 0.0, fault_cycles: float = 0.0) -> float:
        """Overlap of compute and memory follows from the resources, not from a parameter: the reorder window and the scheduler (iteration i cannot start before i-k is done, k = min(rob_entries // uops, scheduler_entries // waiting_uops)), the
        fill-buffer pool (an L1 miss holds an entry for its latency) and the walker pool (a walk holds a walker; the miss of the same access starts after it)."""
        n = len(iters); done = [0.0] * n; issue = 0.0; pwc = mem.mmu.pwc; line_free: Dict[int, float] = {}
        wk = [0.0] * max(1, pwc.walkers); ms = [0.0] * max(1, mem.mshrs.max_entries); heapq.heapify(wk); heapq.heapify(ms)
        nlev = len(mem.levels); bus = mem.dram.channel_queue; xfer = mem.dram.transfer_cycles(self.clock_ghz); bus_free = 0.0
        levs = mem.levels; lvx = [(L.line_size / L.serve_bytes_per_cycle) if L.serve_bytes_per_cycle > 0 else 0.0 for L in levs]; lvl_free = [0.0] * (len(levs) + 1); crowd = any(L.fills_per_set for L in levs); set_q: Dict[Tuple[int, int], List[float]] = {}
        banks = bool(mem.dram.bank_masks) and mem.dram.bank_busy_ns > 0; busy = mem.dram.bank_busy_ns * self.clock_ghz; bank_free: Dict[int, float] = {}; open_row: Dict[int, int] = {}
        sbn = mem.stores.buffer_entries; sb = [0.0] * sbn; heapq.heapify(sb); sb_last = 0.0; sb_ord = mem.stores.drain_in_order; ports = bool(self.op_units or self.load_ports or self.store_ports or self.op_latency or self.issue_width or self.port_map)
        for i, (it, rs) in enumerate(zip(iters, recs)):
            k = max(1, self.rob_entries // max(1, it.uops))
            if self.scheduler_entries and it.waiting_uops: k = max(1, min(k, self.scheduler_entries // it.waiting_uops))
            s = issue
            if i - k >= 0 and done[i - k] > s: s = done[i - k]
            if it.dep_distance and i - it.dep_distance >= 0 and done[i - it.dep_distance] > s: s = done[i - it.dep_distance]
            cc = max(it.compute_cycles, self.port_cycles(it)) if ports else it.compute_cycles
            if it.first_touch_pages and fault_cycles: s += it.first_touch_pages * fault_cycles          # minor faults are serial kernel work
            fin = s + cc; resolve = fin
            for r in rs:
                kd = r.kind; is_st = sbn > 0 and kd is not None and kd in (AccessKind.STORE, AccessKind.NT_STORE); pf = kd is AccessKind.PREFETCH
                t = s + r.tlb_cycles
                if is_st: sm = heapq.heappop(sb); t = t if t > sm else sm; s_in = t                            # a store needs a store-buffer entry; it waits for one only when all are in use
                if kd is AccessKind.NT_STORE:                                                                  # write-combined line: a fill-buffer entry for the transfer, no read
                    m = heapq.heappop(ms); t = (t if t > m else m) + r.walk_cycles
                    if bus: t = max(t, bus_free) + xfer; bus_free = t
                    else: t += xfer
                    heapq.heappush(ms, t)
                    if is_st:
                        td = t if (t > sb_last or not sb_ord) else sb_last; sb_last = td; heapq.heappush(sb, td); t = s_in
                    if t > fin and not pf: fin = t
                    continue
                early = mem.mshrs.allocate_before_walk and (r.level > 0 or mem.mshrs.hits_consume_entry or r.walk_cycles > 0)
                if early:                                                                              # one entry for walk + fill, taken before the walk
                    if r.dram_cap and r.dram_cap < len(ms):
                        kth = heapq.nsmallest(len(ms) - r.dram_cap + 1, ms)[-1]; t = t if t > kth else kth
                    m = heapq.heappop(ms); t = t if t > m else m
                if r.walk_cycles > 0:
                    w = heapq.heappop(wk); t0 = t if t > w else w
                    if r.walk_fb and not early:                                                         # the PTE fill also needs a fill-buffer entry
                        mf = heapq.heappop(ms); t0 = t0 if t0 > mf else mf; heapq.heappush(ms, t0 + r.walk_cycles)
                    t = t0 + r.walk_cycles; heapq.heappush(wk, t)
                    if not pwc.serialize_with_miss: t = s
                if r.level > 0 or mem.mshrs.hits_consume_entry:
                    if early: t0 = t                                                                    # already holds its entry
                    else:
                        if r.dram_cap and r.dram_cap < len(ms):                                        # only `dram_cap` entries usable: wait for the (n - cap + 1)-th earliest release
                            kth = heapq.nsmallest(len(ms) - r.dram_cap + 1, ms)[-1]; t = t if t > kth else kth
                        m = heapq.heappop(ms); t0 = t if t > m else m                                   # a full fill-buffer pool delays the miss until an entry frees (thesis eq. 4.4)
                    slots = []
                    if crowd:                                                                           # the sets it fills (each level it missed) must have a free slot
                        for li in range(min(r.level, nlev)):
                            L = levs[li]
                            if L.fills_per_set:
                                key = (li, L._key(r.vaddr, r.paddr)[0]); q = set_q.setdefault(key, [])
                                if len(q) >= L.fills_per_set: f0 = heapq.heappop(q); t0 = t0 if t0 > f0 else f0
                                slots.append(q)
                    t = t0 + r.data_cycles
                    if r.level == nlev and banks:                                                        # bank occupancy: a new row waits for the bank (same row: one transfer)
                        b, row = mem.dram.bank_row(r.paddr); bf = bank_free.get(b, 0.0); st = t0 if t0 > bf else bf; t = st + r.data_cycles
                        bank_free[b] = st + (xfer if open_row.get(b) == row else busy); open_row[b] = row
                    if r.level == nlev and bus:
                        t = t if t > bus_free + xfer else bus_free + xfer; bus_free = t                  # the line's transfer on the channel (eq. 4.5)
                    elif 0 < r.level < nlev and lvx[r.level]:
                        t = t if t > lvl_free[r.level] + lvx[r.level] else lvl_free[r.level] + lvx[r.level]; lvl_free[r.level] = t          # the supplying level delivers one line per its transfer time
                    heapq.heappush(ms, t)
                    for q in slots: heapq.heappush(q, t)
                else:
                    t += r.data_cycles
                    if early: heapq.heappush(ms, t)                                                     # a walk that ended in an L1 hit releases its entry
                for sl, cnt in r.pf_src:                                                                       # prefetched lines occupy the channel of the level that supplied them
                    if sl == nlev and bus: bus_free = max(bus_free, t) + cnt * xfer
                    elif 0 < sl < nlev and lvx[sl]: lvl_free[sl] = max(lvl_free[sl], t) + cnt * lvx[sl]
                if r.wb and bus: bus_free = max(bus_free, t) + r.wb * xfer                               # dirty lines written back by this access's fills share the channel
                if is_st:
                    td = t if (t > sb_last or not sb_ord) else sb_last; sb_last = td; heapq.heappush(sb, td); t = s_in                  # the store retires into the buffer: the iteration waits only for the entry
                if t > fin and not pf: fin = t                                                           # a software prefetch is never waited for
            for line, fs in it.coherence:           # an ownership transfer holds a fill-buffer entry; transfers of the SAME line serialize (ping-pong), different lines overlap
                m = heapq.heappop(ms); t0 = max(s, m, line_free.get(line, 0.0)); t = t0 + fabric.transfer_ownership(line, fs); heapq.heappush(ms, t); line_free[line] = t
                if t > fin: fin = t
            done[i] = fin; issue = s + cc
            q = min(1.0, it.branches * it.mispredict_rate)
            if q > 0 and self.mispredict_penalty_cycles > 0:                                                # a wrong guess is found when the branch's inputs have arrived; the front end then needs the penalty
                issue = (1.0 - q) * issue + q * (max(fin, issue) + self.mispredict_penalty_cycles)
        total = max(done) if n else 0.0
        return max(total, mem.dram.bandwidth_floor_cycles(dram_lines, self.clock_ghz))


@dataclass
class HardwarePlatform:
    core: CorePipeline
    mem: MemorySubsystem
    os_mm: OSPageManager
    fabric: CoherenceFabric

    def __post_init__(self):
        self.mem.clock_ghz = self.core.clock_ghz; self.mem.mmu.attach(self.os_mm, self.mem)

    def run_loop(self, iterations: List[LoopIteration], warm: bool = True, warmup: Optional[List[LoopIteration]] = None, initial: Optional[dict] = None) -> float:
        """cycles per iteration in steady state: the loop (or, when given, `warmup` = a different sample of the same access pattern) is replayed once to warm every cache / TLB / page-table
        line / prefetch table, then `iterations` are timed"""
        iterations = list(iterations)
        if initial is not None: self.mem.restore(initial)          # start from a given machine state (MemorySubsystem.snapshot / flush / preload / pollute)
        if warm:
            for it in (iterations if warmup is None else warmup):
                for g in it.gathers: self.mem.access_gather(g)
        d0 = self.mem.dram_lines; recs = [[r for g in it.gathers for r in self.mem.access_gather(g)] for it in iterations]
        return self.core.schedule(iterations, recs, self.mem, self.fabric, self.mem.dram_lines - d0, self.os_mm.minor_fault_cycles) / max(1, len(iterations))

    def cycles_to_ns(self, cycles: float) -> float: return cycles / self.core.clock_ghz
