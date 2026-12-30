/* Portable micro-probes for the machine simulator (C++, SIMD with Highway: run-time dispatch to the widest vector the CPU has; built by the main CMakeLists.txt with the project's compiler: target probe_machine; Linux). One process per timed case; run pinned to one core.
 *   chase  <mode> <a> <b> <chains> <thp>   dependent pointer chase, ns per access
 *            mode 0: random lines inside a span of <a> bytes            (<b> unused)
 *            mode 1: <a> lines at a constant stride of <b> bytes, visited in random order      (cache-set conflicts)
 *            mode 2: <a> distinct pages, one line each, page size from <b> (0 = 4 KiB, else the byte size); offsets spread so the DATA stays cache resident   (TLB reach)
 *          mode 3: <a> pages, one line each, at a stride of <b> bytes (page multiple), sparse buffer: the TLB set-index probe
 *          mode 4: random lines of a span of <a> bytes restricted to k sets of a level with 2^s sets, <b> = s << 16 | k (fills in flight per set)
 *          <chains>: independent chains interleaved; <thp>: 0 MADV_NOHUGEPAGE, 1 MADV_HUGEPAGE (2 MiB aligned), 2 OS default
 *   runwalk <mode> <span> <run> <stride> <fma> <thp>    runs of <run> bytes (one native-width vector load per vector), f dependent FMAs per vector; ns per run
 *            mode 0: random run starts; mode 1: constant stride between runs; mode 2: cyclic over span/stride lines (set conflicts);
 *            mode 3: the run starts of mode 1 (multiples of <stride>) in random order: same cache sets as mode 1, no sequential order
 *   bw     <span> <thp>                    sequential read, GB/s (8 independent vector accumulators)
 *   fma    lat|tp                          ns per native-width-vector FMA (Highway), dependent chain / 8 independent chains
 *   clock                                  core clock estimate in GHz from a dependent integer-add chain (x86-64 / aarch64; else 0)
 *   rob    <nops>                          two independent random misses separated by <nops> NOPs: ns per pair (x86-64 / aarch64; else 0)
 *   rs     <n>                             the same, but the filler is <n> floating-point adds that DEPEND on the first miss (they wait in the scheduler, not just the reorder buffer)
 * vbytes                                 bytes of one Highway vector (float lanes x 4) on this CPU
 *   dram   <pool MiB> <bases> <cands>      DRAM addressing, DRAMA method (Pessl et al., USENIX Security 2016): physical addresses from /proc/self/pagemap (needs root,
 *                                          else "dram,nopfn" and exit 4); lines "p,<pa>,<pb>,<ns>": time of a flushed a/b load pair (a same-bank different-row pair is slow);
 *                                          "q,same,<ns>" / "q,rand,<ns>": ns per access for independent flushed loads to one bank / to random lines (bank occupancy);
 *                                          "f,contig,<fraction>": consecutive 4 KiB pages that got consecutive physical frames (first-touch allocation) (x86-64 only)
 *   op     <class> lat|tp                  ns per native-width-vector operation of one execution-port class: div, sqrt, shuffle, valu (integer/logic/min), masked (compare + blend); dependent chain / 8 independent chains
 *   iop    <class> lat|tp                  ns per scalar operation: idiv (64-bit divide), bit (ctz), exp (libm expf call)
 *   issue                                  micro-ops per ns the front end / allocator sustains (NOPs in a hot loop: they take an allocation slot, no execution port)
 *   ports  load|store                      scalar loads / stores per ns on an L1-resident buffer (16 unrolled, independent: the port count, not a latency)
 *   tlbchase <pages> <chains> <packed>     ns per load of <chains> pointer chains over one line per 4 KiB page (packed 1: the lines side by side): the number of page walkers
 *   branch random|sorted                   ns per element of a loop with one data-dependent branch on a 64 KiB byte array: random bits (50% mispredicted) vs sorted (predicted)
 *   stream <kind> <span> <thp>             GB/s of a streaming loop over a DRAM-sized buffer: kind 0 read, 1 store (read-for-ownership), 2 non-temporal store, 3 read-modify-write (the bytes counted are those the program moves)
 *   sbuf   <n> <span>                      one store to a random cold line of <span> bytes + <n> stores to L1-resident lines per iteration: ns per iteration (store-buffer capacity)
 *   swpf   <dist> <hint> <nops> <span>     one random load of a <span> buffer + <nops> NOPs per iteration; with <dist> > 0 the address of iteration i + dist is prefetched (hint 3 = T0 ... 0 = NTA): ns per iteration
 *   arrays <kernel> <n> <fresh> <reps>     ns per element of a for-loop kernel over float arrays of n elements (4 KiB pages): kernel 0 sum (4 accumulators), 1 dot, 2 axpy (y += a x), 3 column sum of an
 *                                          m x m matrix (n = m: vector loads <m> floats apart), 4 scale into a separate output (out = a x); fresh = 1: the output of kernel 4 is freshly mapped inside the timed call
 *                                          (page faults, the first touch of a large batch); otherwise min over <reps> steady calls
 *   fault  <MiB>                           ns per 4 KiB page of first touch of fresh anonymous memory (minor fault + zeroing), THP off
 * Output: one line "<name>,<value>". */

#include "probe_image.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <ctime>
#include <sched.h>
#include <unistd.h>
#include <sys/mman.h>

#ifndef PROBES_HELPERS
#define PROBES_HELPERS
static double now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static uint64_t rng_state = 88172645463325252ull;
/* perf stat --control fifo:CTL,ACK -D -1: the probe enables the counters around its timed loop only (setup, allocation and first touch are not counted).
   LOGDS_PERF_CTL / LOGDS_PERF_ACK name the two FIFOs; absent: nothing happens. */
static void perf_ctl(int on) {
    const char* c = getenv("LOGDS_PERF_CTL"); const char* a = getenv("LOGDS_PERF_ACK"); if (!c || !a) return;
    FILE* f = fopen(c, "w"); if (!f) return; fputs(on ? "enable\n" : "disable\n", f); fclose(f);
    FILE* g = fopen(a, "r"); if (!g) return; char buf[16]; if (!fgets(buf, sizeof buf, g)) buf[0] = 0; fclose(g);
}
static uint64_t rnd(void) { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return rng_state; }
static void* alloc_buf(size_t bytes, int thp, int touch = 1) {
    size_t pg = (size_t)sysconf(_SC_PAGESIZE), huge = 2u << 20; void* m = nullptr; size_t b = (bytes + pg - 1) / pg * pg;
    if (thp == 1) { b = (bytes + huge - 1) / huge * huge; if (posix_memalign(&m, huge, b)) return nullptr; madvise(m, b, MADV_HUGEPAGE); }
    else { if (posix_memalign(&m, pg, b)) return nullptr; if (thp == 0) madvise(m, b, MADV_NOHUGEPAGE); }
    if (touch) memset(m, 1, b);                                                       /* first touch before timing (sparse buffers: only the nodes written below become resident) */
    return m;
}
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "probes.cpp"   /* found through the include directory of this folder (CMake: target_include_directories); __FILE__ would expand to foreach_target.h */
#include "hwy/foreach_target.h"  // must precede highway.h
#include "hwy/highway.h"
#include "hwy/targets.h"

HWY_BEFORE_NAMESPACE();
namespace probes {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
using D = hn::ScalableTag<float>;

const char* TargetStr() { return hwy::TargetName(HWY_TARGET); }
size_t VecBytes() { return hn::Lanes(D()) * sizeof(float); }

/* n FMAs: one dependent chain (tp = 0) or 8 independent chains (tp = 1) of full-width vectors, accumulators in registers */
float FmaChain(size_t n, int tp) {
    const D d; auto a0 = hn::Set(d, 1.0f), a1 = hn::Set(d, 1.1f), a2 = hn::Set(d, 1.2f), a3 = hn::Set(d, 1.3f), a4 = hn::Set(d, 1.4f), a5 = hn::Set(d, 1.5f), a6 = hn::Set(d, 1.6f), a7 = hn::Set(d, 1.7f);
    const auto c = hn::Set(d, 0.9999f), e = hn::Set(d, 1e-7f);
    if (tp) for (size_t i = 0; i < n / 8; i++) { a0 = hn::MulAdd(a0, c, e); a1 = hn::MulAdd(a1, c, e); a2 = hn::MulAdd(a2, c, e); a3 = hn::MulAdd(a3, c, e); a4 = hn::MulAdd(a4, c, e); a5 = hn::MulAdd(a5, c, e); a6 = hn::MulAdd(a6, c, e); a7 = hn::MulAdd(a7, c, e); }
    else for (size_t i = 0; i < n; i++) a0 = hn::MulAdd(a0, c, e);
    return hn::GetLane(hn::Add(hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)), hn::Add(hn::Add(a4, a5), hn::Add(a6, a7))));
}

/* n operations of one execution-port class on full-width vectors: a dependent chain (tp = 0) or 8 independent chains (tp = 1); kind 0 div, 1 sqrt, 2 shuffle, 3 valu, 4 masked */
template <int K> HWY_INLINE auto OpStep(D d, decltype(hn::Zero(D())) a, decltype(hn::Zero(D())) c) {
    if constexpr (K == 0) return hn::Div(a, c);
    else if constexpr (K == 1) return hn::Sqrt(hn::Add(a, c));
    else if constexpr (K == 2) return hn::Add(hn::Reverse(d, a), c);          /* the add is not the bottleneck (two ports); the shuffle (one port) is */
    else if constexpr (K == 5) return hn::Add(a, c);
    else if constexpr (K == 3) return hn::BitCast(D(), hn::Add(hn::BitCast(hn::RebindToSigned<D>(), a), hn::BitCast(hn::RebindToSigned<D>(), c)));          /* one integer vector add */
    else return hn::IfThenElse(hn::Lt(a, c), hn::Add(a, c), a);
}
template <int K> float OpChain(size_t n, int tp) {
    const D d; auto a0 = hn::Set(d, 1.0f), a1 = hn::Set(d, 1.1f), a2 = hn::Set(d, 1.2f), a3 = hn::Set(d, 1.3f), a4 = hn::Set(d, 1.4f), a5 = hn::Set(d, 1.5f), a6 = hn::Set(d, 1.6f), a7 = hn::Set(d, 1.7f);
    const auto c = hn::Set(d, K == 0 ? 1.0000001f : 0.5f);
    if (tp) for (size_t i = 0; i < n / 8; i++) { a0 = OpStep<K>(d, a0, c); a1 = OpStep<K>(d, a1, c); a2 = OpStep<K>(d, a2, c); a3 = OpStep<K>(d, a3, c); a4 = OpStep<K>(d, a4, c); a5 = OpStep<K>(d, a5, c); a6 = OpStep<K>(d, a6, c); a7 = OpStep<K>(d, a7, c); }
    else for (size_t i = 0; i < n; i++) a0 = OpStep<K>(d, a0, c);
    return hn::GetLane(hn::Add(hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)), hn::Add(hn::Add(a4, a5), hn::Add(a6, a7))));
}
float OpProbe(int kind, size_t n, int tp) {
    switch (kind) { case 0: return OpChain<0>(n, tp); case 1: return OpChain<1>(n, tp); case 2: return OpChain<2>(n, tp); case 3: return OpChain<3>(n, tp); case 5: return OpChain<5>(n, tp); default: return OpChain<4>(n, tp); }
}

/* streaming loops over nvec vectors: kind 0 read (8 accumulators), 1 store, 2 non-temporal store, 3 read-modify-write */
float StreamLoop(char* buf, size_t nvec, int kind) {
    const D d; const size_t vb = hn::Lanes(d) * sizeof(float); auto acc = hn::Zero(d); const auto one = hn::Set(d, 1.0f);
    for (size_t i = 0; i < nvec; i++) {
        float* p = (float*)(buf + i * vb);
        if (kind == 0) acc = hn::Add(acc, hn::LoadU(d, p));
        else if (kind == 1) hn::StoreU(one, d, p);
        else if (kind == 2) hn::Stream(one, d, p);
        else hn::StoreU(hn::Add(hn::LoadU(d, p), one), d, p);
    }
    return hn::GetLane(acc);
}

/* for-loop kernels over float arrays: unrolled by 4 vectors with independent accumulators */
float ArrSum(const float* x, size_t n) {
    const D d; const size_t L = hn::Lanes(d); auto a0 = hn::Zero(d), a1 = a0, a2 = a0, a3 = a0; size_t i = 0;
    for (; i + 4 * L <= n; i += 4 * L) { a0 = hn::Add(a0, hn::LoadU(d, x + i)); a1 = hn::Add(a1, hn::LoadU(d, x + i + L)); a2 = hn::Add(a2, hn::LoadU(d, x + i + 2 * L)); a3 = hn::Add(a3, hn::LoadU(d, x + i + 3 * L)); }
    return hn::GetLane(hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
}
float ArrDot(const float* x, const float* y, size_t n) {
    const D d; const size_t L = hn::Lanes(d); auto a0 = hn::Zero(d), a1 = a0, a2 = a0, a3 = a0; size_t i = 0;
    for (; i + 4 * L <= n; i += 4 * L) { a0 = hn::MulAdd(hn::LoadU(d, x + i), hn::LoadU(d, y + i), a0); a1 = hn::MulAdd(hn::LoadU(d, x + i + L), hn::LoadU(d, y + i + L), a1); a2 = hn::MulAdd(hn::LoadU(d, x + i + 2 * L), hn::LoadU(d, y + i + 2 * L), a2); a3 = hn::MulAdd(hn::LoadU(d, x + i + 3 * L), hn::LoadU(d, y + i + 3 * L), a3); }
    return hn::GetLane(hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
}
void ArrAxpy(float a, const float* x, float* y, size_t n) {
    const D d; const size_t L = hn::Lanes(d); const auto va = hn::Set(d, a);
    for (size_t i = 0; i + 4 * L <= n; i += 4 * L) for (size_t j = 0; j < 4; j++) hn::StoreU(hn::MulAdd(va, hn::LoadU(d, x + i + j * L), hn::LoadU(d, y + i + j * L)), d, y + i + j * L);
}
void ArrScale(float a, const float* x, float* out, size_t n) {
    const D d; const size_t L = hn::Lanes(d); const auto va = hn::Set(d, a);
    for (size_t i = 0; i + 4 * L <= n; i += 4 * L) for (size_t j = 0; j < 4; j++) hn::StoreU(hn::Mul(va, hn::LoadU(d, x + i + j * L)), d, out + i + j * L);
}
float ArrColSum(const float* A, size_t m) {                       /* for c (vector columns) { for r { acc += A[r][c..] } }: the inner loop steps m floats */
    const D d; const size_t L = hn::Lanes(d); auto tot = hn::Zero(d);
    for (size_t c = 0; c + L <= m; c += L) { auto acc = hn::Zero(d); for (size_t r = 0; r < m; r++) acc = hn::Add(acc, hn::LoadU(d, A + r * m + c)); tot = hn::Add(tot, acc); }
    return hn::GetLane(tot);
}

/* sequential read of nvec vectors with 8 independent accumulators */
float ReadSeq(const char* buf, size_t nvec) {
    const D d; const size_t vb = hn::Lanes(d) * sizeof(float); auto a0 = hn::Zero(d), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (size_t i = 0; i + 8 <= nvec; i += 8) {
        const char* p = buf + i * vb;
        a0 = hn::Add(a0, hn::LoadU(d, (const float*)(p))); a1 = hn::Add(a1, hn::LoadU(d, (const float*)(p + vb))); a2 = hn::Add(a2, hn::LoadU(d, (const float*)(p + 2 * vb))); a3 = hn::Add(a3, hn::LoadU(d, (const float*)(p + 3 * vb)));
        a4 = hn::Add(a4, hn::LoadU(d, (const float*)(p + 4 * vb))); a5 = hn::Add(a5, hn::LoadU(d, (const float*)(p + 5 * vb))); a6 = hn::Add(a6, hn::LoadU(d, (const float*)(p + 6 * vb))); a7 = hn::Add(a7, hn::LoadU(d, (const float*)(p + 7 * vb)));
    }
    return hn::GetLane(hn::Add(hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)), hn::Add(hn::Add(a4, a5), hn::Add(a6, a7))));
}

/* steps x 4 independent full-width gathers from a span of (mask + 1) floats. Each lane walks the span with its own odd stride (one add and one and per index, no index array in
 * memory), so 4 x lanes streams are live at once. Accumulators are independent: this is gather THROUGHPUT at whatever level the span sits in. */
float Gather(const float* buf, size_t mask, size_t steps) {
    const D d; const hn::RebindToSigned<D> di; const size_t L = hn::Lanes(d);
    HWY_ALIGN int32_t at[4 * HWY_MAX_BYTES / 4]; HWY_ALIGN int32_t by[4 * HWY_MAX_BYTES / 4];
    uint32_t s = 2463534242u; auto next = [&s]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    for (size_t i = 0; i < 4 * L; i++) { at[i] = static_cast<int32_t>(next() & mask); by[i] = static_cast<int32_t>((next() & mask) | 1u); }
    const auto m = hn::Set(di, static_cast<int32_t>(mask));
    auto i0 = hn::Load(di, at), i1 = hn::Load(di, at + L), i2 = hn::Load(di, at + 2 * L), i3 = hn::Load(di, at + 3 * L);
    const auto s0 = hn::Load(di, by), s1 = hn::Load(di, by + L), s2 = hn::Load(di, by + 2 * L), s3 = hn::Load(di, by + 3 * L);
    auto a0 = hn::Zero(d), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i < steps; i++) {
        a0 = hn::Add(a0, hn::GatherIndex(d, buf, i0)); i0 = hn::And(hn::Add(i0, s0), m);
        a1 = hn::Add(a1, hn::GatherIndex(d, buf, i1)); i1 = hn::And(hn::Add(i1, s1), m);
        a2 = hn::Add(a2, hn::GatherIndex(d, buf, i2)); i2 = hn::And(hn::Add(i2, s2), m);
        a3 = hn::Add(a3, hn::GatherIndex(d, buf, i3)); i3 = hn::And(hn::Add(i3, s3), m);
    }
    return hn::GetLane(hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
}

/* nruns runs of nv vectors starting at buf + off[i]; per vector one FMA fed by the loaded vector, then fma-1 more dependent FMAs */
float Runs(const char* buf, const uint64_t* off, size_t nruns, size_t nv, int fma) {
    const D d; const size_t vb = hn::Lanes(d) * sizeof(float); auto acc = hn::Zero(d); const auto cc = hn::Set(d, 0.999f);
    for (size_t i = 0; i < nruns; i++) { const char* q = buf + off[i];
        for (size_t v = 0; v < nv; v++) { const auto x = hn::LoadU(d, (const float*)(q + v * vb)); acc = hn::MulAdd(x, cc, acc); for (int j = 1; j < fma; j++) acc = hn::MulAdd(acc, cc, x); } }
    return hn::GetLane(acc);
}
}  // namespace HWY_NAMESPACE
}  // namespace probes
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace probes {
HWY_EXPORT(VecBytes); HWY_EXPORT(TargetStr); HWY_EXPORT(FmaChain); HWY_EXPORT(ReadSeq); HWY_EXPORT(Runs); HWY_EXPORT(OpProbe); HWY_EXPORT(Gather); HWY_EXPORT(StreamLoop); HWY_EXPORT(ArrSum); HWY_EXPORT(ArrDot); HWY_EXPORT(ArrAxpy); HWY_EXPORT(ArrScale); HWY_EXPORT(ArrColSum);
static volatile float vsink;

static double fma_probe(int tp) {
    size_t n = 20000000; double best = 1e30;
    for (int trial = 0; trial < 5; trial++) { double t0 = now_ns(); vsink = HWY_DYNAMIC_DISPATCH(FmaChain)(n, tp); double t = (now_ns() - t0) / (double)n; if (t < best) best = t; }
    return best;
}

static double gather_probe(size_t span, int thp) {   /* ns per gathered element; span is rounded down to a power of two of floats */
    size_t n = 1; while (2 * n * sizeof(float) <= span) n *= 2;
    float* buf = (float*)alloc_buf(n * sizeof(float), thp); if (!buf) return 0;
    for (size_t i = 0; i < n; i++) buf[i] = 1.0f + (float)(i & 7);
    const size_t L = HWY_DYNAMIC_DISPATCH(VecBytes)() / sizeof(float), steps = ((size_t)1 << 22) / (4 * L); double best = 1e30;
    for (int trial = 0; trial < 6; trial++) { double t0 = now_ns(); vsink = HWY_DYNAMIC_DISPATCH(Gather)(buf, n - 1, steps); double t = (now_ns() - t0) / (double)(steps * 4 * L); if (trial && t < best) best = t; }   /* trial 0 warms the span */
    free(buf); return best;
}

static double runwalk(int mode, size_t span, size_t run, size_t stride, int fma, int thp) {
    const size_t vb = HWY_DYNAMIC_DISPATCH(VecBytes)(); run = run / vb * vb; if (run < vb) run = vb; size_t nv = run / vb; if (span < run * 2) span = run * 2;
    char* buf = (char*)alloc_buf(span + run, thp); if (!buf) return 0;
    for (size_t i = 0; i < (span + run) / sizeof(float); i++) ((float*)buf)[i] = 1.0f + (float)(i & 7);
    size_t nruns = (size_t)1 << 16, slots = span / run; if (!slots) slots = 1; uint64_t* off = (uint64_t*)malloc(nruns * sizeof *off);
    for (size_t i = 0; i < nruns; i++) {
        if (mode == 0) off[i] = (rnd() % slots) * run;
        else if (mode == 1) off[i] = (i * stride) % (slots * run);
        else if (mode == 3) { size_t k = (slots * run) / (stride ? stride : run); if (!k) k = 1; off[i] = (rnd() % k) * (stride ? stride : run); }
        else { size_t st = stride > vb ? stride : vb; size_t k = span / st; if (!k) k = 1; off[i] = (i % k) * st; }
    }
    double best = 1e30;
    for (int trial = 0; trial < 5; trial++) {
        if (mode == 0) for (size_t i = 0; i < nruns; i++) off[i] = (rnd() % slots) * run;
        if (mode == 3) { size_t k = (slots * run) / (stride ? stride : run); if (!k) k = 1; for (size_t i = 0; i < nruns; i++) off[i] = (rnd() % k) * (stride ? stride : run); }          /* fresh random run starts every trial: no replay of the previous trial's lines */
        perf_ctl(1); double t0 = now_ns(); vsink = HWY_DYNAMIC_DISPATCH(Runs)(buf, off, nruns, nv, fma);
        double t = (now_ns() - t0) / (double)nruns; perf_ctl(0); if (t < best) best = t;      /* counters (perf_check.py) cover only this loop */
    }
    free(buf); free(off); return best;
}

static double bw(size_t span, int thp) {
    char* buf = (char*)alloc_buf(span, thp); if (!buf) return 0; const size_t nv = span / HWY_DYNAMIC_DISPATCH(VecBytes)(); double best = 1e30;
    for (int trial = 0; trial < 5; trial++) { double t0 = now_ns(); vsink = HWY_DYNAMIC_DISPATCH(ReadSeq)(buf, nv); double t = now_ns() - t0; if (t < best) best = t; }
    free(buf); return (double)span / best;                                            /* bytes per ns = GB/s */
}

/* the chain pointers live in REGISTERS (compile-time chain count, fully unrolled): with a run-time count the compiler keeps them in a stack array and every hop pays a store-forward (compiler-dependent: gcc and clang gave different L1 latencies) */
static volatile uint64_t chase_sink;
template <int C> static __attribute__((noinline)) uint64_t chase_loop(const char* buf, uint64_t* pin, size_t iters) {
    uint64_t p[C]; for (int j = 0; j < C; j++) p[j] = pin[j];
    for (size_t i = 0; i < iters; i++) for (int j = 0; j < C; j++) p[j] = *(const volatile uint64_t*)(buf + p[j]);
    uint64_t s = 0; for (int j = 0; j < C; j++) { pin[j] = p[j]; s += p[j]; } return s;
}
template <int C> static uint64_t chase_dispatch(int chains, const char* buf, uint64_t* pin, size_t iters) {
    if (chains == C) return chase_loop<C>(buf, pin, iters);
    if constexpr (C > 1) return chase_dispatch<C - 1>(chains, buf, pin, iters); else return 0;
}

static double chase(int mode, size_t a, size_t b, int chains, int thp) {
    size_t n = 0, stride = 64, span = 0; uint64_t* off = nullptr;                              /* node i lives at byte offset off[i]; the chase follows a random cycle */
    if (mode == 0) { n = a / 64; if (n < 2) n = 2; off = (uint64_t*)malloc(n * sizeof *off); for (size_t i = 0; i < n; i++) off[i] = i * 64; span = n * 64; }
    else if (mode == 1) { n = a; stride = b; off = (uint64_t*)malloc(n * sizeof *off); for (size_t i = 0; i < n; i++) off[i] = i * stride; span = n * stride + 64; }
    else if (mode == 4) {                                                                    /* lines of a span of <a> bytes whose set-index bits [6, 6 + s) take only k values (b = s << 16 | k): */
        const size_t s = b >> 16, k = (b & 0xFFFF) ? (b & 0xFFFF) : 1, sets = (size_t)1 << s, step = sets / k ? sets / k : 1;     /* misses crowded into k sets of a level with 2^s sets */
        const size_t L = a / 64; n = 0; off = (uint64_t*)malloc((L / step + 1) * sizeof *off);
        for (size_t l = 0; l < L; l++) if ((l % sets) % step == 0) off[n++] = l * 64;
        span = L * 64; if (n < 2) { free(off); return 0; } }
    else if (mode == 2) { n = a; size_t ps = b ? b : (size_t)sysconf(_SC_PAGESIZE); off = (uint64_t*)malloc(n * sizeof *off); for (size_t i = 0; i < n; i++) off[i] = i * ps + ((i * 2654435761u) % (ps / 64)) * 64; span = n * ps + 64; }
    else { n = a; size_t pg = (size_t)sysconf(_SC_PAGESIZE), ps = b ? b / pg * pg : pg; if (!ps) ps = pg; off = (uint64_t*)malloc(n * sizeof *off);           /* mode 3: one node per page at a stride of b bytes (a page multiple), */
           for (size_t i = 0; i < n; i++) off[i] = i * ps + ((i * 2654435761u) % (pg / 64)) * 64;                                                          /* line offset inside the OS page: page numbers alias exactly (TLB set index) */
           span = n * ps + 64; }
    char* buf = (char*)alloc_buf(span, thp, mode != 3); if (!buf) return 0;
    for (size_t i = n - 1; i > 0; i--) { size_t j = rnd() % i; uint64_t t = off[i]; off[i] = off[j]; off[j] = t; }          /* Sattolo: one cycle through all nodes */
    for (size_t i = 0; i < n; i++) *(uint64_t*)(buf + off[i]) = off[(i + 1) % n];
    if (chains > 64) chains = 64; uint64_t p[64]; for (int j = 0; j < chains; j++) p[j] = off[(size_t)j * n / chains];
    size_t total = n * 4; if (total < 400000) total = 400000; if (total > 3000000) total = 3000000; size_t iters = total / chains + 1; double best = 1e30;
    for (int trial = 0; trial < 3; trial++) {
        double t0 = now_ns();
        chase_sink += chase_dispatch<64>(chains, buf, p, iters);
        double t = (now_ns() - t0) / ((double)iters * chains); if (t < best) best = t;
    }
    volatile uint64_t sink = p[0]; (void)sink; free(buf); free(off); return best;
}

static double clock_probe(void) {
#if defined(__x86_64__) || defined(__aarch64__)
    size_t n = 200000000; double best = 1e30;
    for (int trial = 0; trial < 5; trial++) {
        uint64_t x = 0; volatile uint64_t yv = 1; uint64_t y = yv; double t0 = now_ns();   /* register operand: an immediate add chain can be eliminated at rename */
        for (size_t i = 0; i < n / 8; i++) {
#if defined(__x86_64__)
            __asm__ volatile("add %1,%0\n add %1,%0\n add %1,%0\n add %1,%0\n add %1,%0\n add %1,%0\n add %1,%0\n add %1,%0" : "+r"(x) : "r"(y));
#else
            __asm__ volatile("add %0,%0,%1\n add %0,%0,%1\n add %0,%0,%1\n add %0,%0,%1\n add %0,%0,%1\n add %0,%0,%1\n add %0,%0,%1\n add %0,%0,%1" : "+r"(x) : "r"(y));
#endif
        }
        double t = (now_ns() - t0) / (double)n; if (t < best) best = t; if (x == 7) puts("");
    }
    return 1.0 / best;                                                                /* one dependent add per cycle: cycles per ns = GHz */
#else
    return 0;
#endif
}

#if defined(__x86_64__) || defined(__aarch64__)
#define NOPS(N) __asm__ volatile(".rept " #N "\n nop\n .endr" ::: "memory")
static double rob_probe(int nops) {
    const size_t span = (size_t)1 << 28; char* buf = (char*)alloc_buf(span, 1); if (!buf) return 0; size_t lines = span / 64; size_t iters = 400000; double best = 1e30; uint64_t a[2];
    for (int trial = 0; trial < 3; trial++) {
        double t0 = now_ns(); uint64_t s = 0;
        for (size_t i = 0; i < iters; i++) {
            a[0] = rnd() % lines * 64; a[1] = rnd() % lines * 64; s += *(volatile uint64_t*)(buf + a[0]);
            switch (nops) { case 0: break; case 16: NOPS(16); break; case 32: NOPS(32); break; case 64: NOPS(64); break; case 96: NOPS(96); break; case 128: NOPS(128); break; case 192: NOPS(192); break;
                case 256: NOPS(256); break; case 320: NOPS(320); break; case 384: NOPS(384); break; case 448: NOPS(448); break; case 512: NOPS(512); break; case 640: NOPS(640); break;
                case 768: NOPS(768); break; case 1024: NOPS(1024); break; default: break; }
            s += *(volatile uint64_t*)(buf + a[1]);
        }
        double t = (now_ns() - t0) / (double)iters; if (t < best) best = t; if (s == 3) puts("");
    }
    free(buf); return best;
}
#else
static double rob_probe(int nops) { (void)nops; return 0; }
#endif


#if (defined(__x86_64__) && defined(__AVX__)) || defined(__aarch64__)
#define HAVE_RS 1
#if defined(__x86_64__)
#define WAITN(N) __asm__ volatile(".rept " #N "\n vaddss %1,%0,%%xmm15\n .endr" : "+x"(xv) : "x"(one) : "xmm15")      /* N independent adds that all wait for xv (the first miss): scheduler entries, no chain */
#else
#define WAITN(N) __asm__ volatile(".rept " #N "\n fadd s16,%s0,%s1\n .endr" : "+w"(xv) : "w"(one) : "v16")
#endif
static double rs_probe(int n) {
    const size_t span = (size_t)1 << 28; char* buf = (char*)alloc_buf(span, 1); if (!buf) return 0; size_t lines = span / 64; size_t iters = 400000; double best = 1e30; float one = 0.0f, sink = 0;
    for (int trial = 0; trial < 3; trial++) {
        double t0 = now_ns();
        for (size_t i = 0; i < iters; i++) {
            size_t a0 = rnd() % lines * 64, a1 = rnd() % lines * 64; float xv = (float)(*(volatile uint64_t*)(buf + a0) & 1);
            switch (n) { case 0: break; case 16: WAITN(16); break; case 32: WAITN(32); break; case 48: WAITN(48); break; case 64: WAITN(64); break; case 96: WAITN(96); break; case 128: WAITN(128); break;
                case 160: WAITN(160); break; case 192: WAITN(192); break; case 256: WAITN(256); break; case 320: WAITN(320); break; case 384: WAITN(384); break; case 512: WAITN(512); break; default: break; }
            sink += xv + (float)(*(volatile uint64_t*)(buf + a1) & 1);
        }
        double t = (now_ns() - t0) / (double)iters; if (t < best) best = t;
    }
    if (sink == 3.5f) puts(""); free(buf); return best;
}
#else
static double rs_probe(int n) { (void)n; return 0; }
#endif


#if defined(__x86_64__)
#include <fcntl.h>
#include <x86intrin.h>
static uint64_t phys(int fd, const void* v) {                                   /* physical address of v (0: unknown) */
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE); uint64_t e = 0; const uint64_t va = (uint64_t)(uintptr_t)v;
    if (pread(fd, &e, 8, (off_t)(va / pg * 8)) != 8 || !(e >> 63)) return 0;
    const uint64_t pfn = e & ((1ull << 55) - 1); return pfn ? pfn * pg + va % pg : 0;
}
static double tsc_per_ns = 0;
static double pair_ns(const volatile char* a, const volatile char* b, int reps) {   /* DRAMA timing: TSC around the two loads only (flush and fence outside), median over reps:
                                                                                       the row-conflict penalty (tens of cycles) is not buried in the flush cost, and a burst of
                                                                                       interference moves the median of one pair, not the clusters */
    if (tsc_per_ns == 0) { unsigned x; double t0 = now_ns(); uint64_t c0 = __rdtscp(&x); while (now_ns() - t0 < 2e7) {} tsc_per_ns = (double)(__rdtscp(&x) - c0) / (now_ns() - t0); }
    std::vector<uint32_t> v((size_t)reps); unsigned aux;
    for (int i = 0; i < reps; i++) {
        _mm_clflush((const void*)a); _mm_clflush((const void*)b); _mm_mfence();
        const uint64_t c0 = __rdtscp(&aux); _mm_lfence(); (void)*a; (void)*b; _mm_lfence(); const uint64_t c1 = __rdtscp(&aux);
        v[(size_t)i] = (uint32_t)(c1 - c0);
    }
    std::nth_element(v.begin(), v.begin() + reps / 2, v.end()); return v[(size_t)reps / 2] / tsc_per_ns;
}
static double set_ns(char** s, int n, int reps) {                                 /* independent loads to n lines, flushed each round: ns per access */
    double best = 1e30; volatile uint64_t sink = 0;
    for (int t = 0; t < 3; t++) {
        double t0 = now_ns();
        for (int i = 0; i < reps; i++) { uint64_t x = 0; for (int j = 0; j < n; j++) x += *(volatile uint64_t*)s[j]; sink += x; for (int j = 0; j < n; j++) _mm_clflush(s[j]); _mm_mfence(); }
        double v = (now_ns() - t0) / ((double)reps * n); if (v < best) best = v;
    }
    return best;
}
static int dram_probe(size_t mib, int bases, int cands) {
    int fd = open("/proc/self/pagemap", O_RDONLY); if (fd < 0) { puts("dram,nopfn"); return 4; }
    const size_t bytes = mib << 20; char* pool = (char*)alloc_buf(bytes, 1); if (!pool) return 5;
    if (!phys(fd, pool)) { puts("dram,nopfn"); return 4; }
    const size_t lines = bytes / 64; const int reps = 400;
    std::vector<double> t0v; std::vector<char*> c0;
    for (int b = 0; b < bases; b++) {
        char* a = pool + (rnd() % lines) * 64; const uint64_t pa = phys(fd, a);
        for (int c = 0; c < cands; c++) {
            char* x = pool + (rnd() % lines) * 64; if ((uint64_t)(x - a) < 64 || (uint64_t)(a - x) < 64) continue;
            const double t = pair_ns(a, x, reps); printf("p,%llx,%llx,%.2f\n", (unsigned long long)pa, (unsigned long long)phys(fd, x), t);
            if (b == 0) { t0v.push_back(t); c0.push_back(x); }
        }
    }
    /* single-bit flips inside a huge page (physical bit k = virtual bit k below 21): a flip of a bit used by no bank function is slow for a row bit, fast for a column bit */
    /* and double flips: when the bits above the row boundary also feed bank functions (permutation interleaving), only a flip that keeps the bank shows the row bits */
    for (int b = 0; b < 6; b++) {
        char* a = pool + (rnd() % lines) * 64; const uint64_t pa = phys(fd, a);
        for (int k1 = 6; k1 < 21; k1++) for (int k2 = k1; k2 < 21; k2++) {
            const uint64_t d = (1ull << k1) | (1ull << k2); char* x = (char*)((uintptr_t)a ^ (uintptr_t)d);
            if (x < pool || x >= pool + bytes || phys(fd, x) != (pa ^ d)) continue;
            printf("p,%llx,%llx,%.2f\n", (unsigned long long)pa, (unsigned long long)(pa ^ d), pair_ns(a, x, reps));
        }
    }
    /* bank occupancy: the slow cluster of base 0 (2-means on its pair times) shares its bank */
    double lo = 1e30, hi = 0; for (double t : t0v) { lo = t < lo ? t : lo; hi = t > hi ? t : hi; }
    for (int it = 0; it < 20; it++) { double sl = 0, sh = 0; int nl = 0, nh = 0; for (double t : t0v) { if (t - lo < hi - t) { sl += t; nl++; } else { sh += t; nh++; } } if (nl) lo = sl / nl; if (nh) hi = sh / nh; }
    std::vector<char*> same, rnds;
    for (size_t i = 0; i < t0v.size() && same.size() < 16; i++) if (t0v[i] - lo > hi - t0v[i]) same.push_back(c0[i]);
    for (int i = 0; i < 16; i++) rnds.push_back(pool + (rnd() % lines) * 64);
    if (same.size() >= 4) { printf("q,n,%zu\n", same.size()); printf("q,same,%.2f\n", set_ns(same.data(), (int)same.size(), 2000)); printf("q,rand,%.2f\n", set_ns(rnds.data(), (int)same.size(), 2000)); }
    /* first-touch frames of 4 KiB pages */
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE), np = (64u << 20) / pg; char* q = (char*)alloc_buf(np * pg, 0); size_t con = 0, tot = 0; uint64_t prev = 0;
    if (q) { for (size_t i = 0; i < np; i++) { const uint64_t p = phys(fd, q + i * pg) / pg; if (i && p && prev) { tot++; con += (p == prev + 1); } prev = p; } free(q); }
    if (tot) printf("f,contig,%.4f\n", (double)con / tot);
    close(fd); free(pool); return 0;
}
#else
static int dram_probe(size_t, int, int) { puts("dram,unsupported"); return 4; }
#endif

/* ---- core-side probes (execution ports, branches), store path, software prefetch, first-touch faults --------------------------------------------------------- */
static volatile uint64_t core_sink;
static double op_probe(const char* cls, int tp) {
    int kind = !strcmp(cls, "add") ? 5 : !strcmp(cls, "div") ? 0 : !strcmp(cls, "sqrt") ? 1 : !strcmp(cls, "shuffle") ? 2 : !strcmp(cls, "valu") ? 3 : !strcmp(cls, "masked") ? 4 : -1; if (kind < 0) return 0;
    size_t n = (kind == 0 || kind == 1) ? 4000000 : 40000000; double best = 1e30;
    for (int trial = 0; trial < 5; trial++) { double t0 = now_ns(); vsink = HWY_DYNAMIC_DISPATCH(OpProbe)(kind, n, tp); double t = (now_ns() - t0) / (double)n; if (t < best) best = t; }
    return kind == 4 ? best / 2 : best;                                  /* a masked step is a compare and a blend: two operations */
}
static double iop_probe(const char* cls, int tp) {
    const size_t n = 8000000; double best = 1e30; uint64_t d = 3 + (uint64_t)(rnd() & 1);                              /* runtime divisor: the compiler cannot turn the division into a multiplication */
    for (int trial = 0; trial < 5; trial++) {
        uint64_t a[8]; for (int j = 0; j < 8; j++) a[j] = 0x9E3779B97F4A7C15ull * (j + 1); float f[8]; for (int j = 0; j < 8; j++) f[j] = 0.5f + 0.1f * j; double t0 = now_ns(); int chains = tp ? 8 : 1;
        if (!strcmp(cls, "idiv")) { for (size_t i = 0; i < n / chains; i++) for (int j = 0; j < chains; j++) { a[j] = a[j] / d + 0x9E3779B97F4A7C15ull; __asm__ volatile("" : "+r"(a[j])); } }
        else if (!strcmp(cls, "bit")) { for (size_t i = 0; i < n / chains; i++) for (int j = 0; j < chains; j++) { a[j] = (uint64_t)__builtin_ctzll(a[j] | 1) + (a[j] << 1) + 1; __asm__ volatile("" : "+r"(a[j])); } }
        else if (!strcmp(cls, "exp")) { for (size_t i = 0; i < n / 16 / chains; i++) for (int j = 0; j < chains; j++) { float x = f[j]; __asm__ volatile("" : "+x"(x)); f[j] = expf(-x) + 0.5f; } }
        else return 0;
        double t = (now_ns() - t0) / (double)(!strcmp(cls, "exp") ? n / 16 : n); if (t < best) best = t; uint64_t s = 0; for (int j = 0; j < 8; j++) s += a[j] + (uint64_t)f[j]; core_sink += s;
    }
    return best;
}
#if defined(__x86_64__) || defined(__aarch64__)
static double issue_probe() {
    const size_t iters = 400000; double best = 1e30;
    for (int trial = 0; trial < 5; trial++) { double t0 = now_ns(); for (size_t i = 0; i < iters; i++) NOPS(256); double t = (now_ns() - t0) / ((double)iters * 256); if (t < best) best = t; }
    return 1.0 / best;                                                                                                   /* micro-ops per ns */
}
#else
static double issue_probe() { return 0; }
#endif
static double ports_probe(int store) {
    const size_t bytes = 16384; char* buf = (char*)alloc_buf(bytes, 2); if (!buf) return 0; const size_t iters = 4000000; double best = 1e30; uint64_t s = 0;
    for (int trial = 0; trial < 5; trial++) {
        double t0 = now_ns();
        for (size_t i = 0; i < iters; i++) {
            volatile uint64_t* p = (volatile uint64_t*)(buf + ((i * 128) & (bytes - 1)));
            if (store) { p[0] = i; p[1] = i; p[2] = i; p[3] = i; p[4] = i; p[5] = i; p[6] = i; p[7] = i; p[8] = i; p[9] = i; p[10] = i; p[11] = i; p[12] = i; p[13] = i; p[14] = i; p[15] = i; }
            else { uint64_t x; __asm__ volatile("" :: "r"(x = p[0])); __asm__ volatile("" :: "r"(x = p[1])); __asm__ volatile("" :: "r"(x = p[2])); __asm__ volatile("" :: "r"(x = p[3])); __asm__ volatile("" :: "r"(x = p[4])); __asm__ volatile("" :: "r"(x = p[5])); __asm__ volatile("" :: "r"(x = p[6])); __asm__ volatile("" :: "r"(x = p[7]));
                   __asm__ volatile("" :: "r"(x = p[8])); __asm__ volatile("" :: "r"(x = p[9])); __asm__ volatile("" :: "r"(x = p[10])); __asm__ volatile("" :: "r"(x = p[11])); __asm__ volatile("" :: "r"(x = p[12])); __asm__ volatile("" :: "r"(x = p[13])); __asm__ volatile("" :: "r"(x = p[14])); __asm__ volatile("" :: "r"(x = p[15])); s += x; }
        }
        double t = (now_ns() - t0) / ((double)iters * 16); if (t < best) best = t;
    }
    core_sink += s; free(buf); return 1.0 / best;                                                                    /* operations per ns */
}
/* one line per 4 KiB page (spread over the cache sets), `chains` independent random pointer chains: far more pages than any TLB holds, few enough lines to stay cached, so a step
 * costs the data latency plus a page walk and only the walkers can limit how many walks overlap. packed = 1: the same number of lines side by side (no walks): the data latency. */
static double tlbchase_probe(size_t pages, int chains, int packed) {
    if (chains < 1 || chains > 32 || pages < 64 * 32) return 0; const size_t bytes = pages * (packed ? 64 : 4096); char* m = (char*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (m == MAP_FAILED) return 0; madvise(m, bytes, MADV_NOHUGEPAGE);
    auto at = [&](size_t i) { return (void**)(m + (packed ? i * 64 : i * 4096 + (i % 64) * 64)); };
    size_t* o = (size_t*)malloc(pages * sizeof(size_t)); for (size_t i = 0; i < pages; i++) o[i] = i; for (size_t i = pages - 1; i; i--) { const size_t j = rnd() % (i + 1); const size_t t = o[i]; o[i] = o[j]; o[j] = t; }
    for (size_t i = 0; i < pages; i++) *at(o[i]) = (void*)at(o[(i + 1) % pages]);
    void** p[32]; for (int c = 0; c < chains; c++) p[c] = at(o[(size_t)c * (pages / chains)]);
    const size_t steps = 2000000 / chains; double best = 1e30;
    for (int trial = 0; trial < 6; trial++) { const double t0 = now_ns(); for (size_t s = 0; s < steps; s++) for (int c = 0; c < chains; c++) p[c] = (void**)*p[c]; const double t = (now_ns() - t0) / (double)(steps * chains); if (trial && t < best) best = t; }
    for (int c = 0; c < chains; c++) core_sink += (uint64_t)p[c]; free(o); munmap(m, bytes); return best;
}
static __attribute__((noinline)) uint64_t branch_taken(uint64_t s, uint64_t i) { __asm__ volatile("" ::: "memory"); return s + i; }      /* calls the compiler cannot turn into a conditional move */
static __attribute__((noinline)) uint64_t branch_other(uint64_t s, uint64_t i) { __asm__ volatile("" ::: "memory"); return s ^ (i * 3); }
static double branch_probe(int sorted) {
    const size_t n = 1 << 16, reps = 400; uint8_t* b = (uint8_t*)malloc(n); for (size_t i = 0; i < n; i++) b[i] = rnd() & 1;
    if (sorted) std::sort(b, b + n); double best = 1e30; uint64_t s = 0;
    for (int trial = 0; trial < 5; trial++) {
        double t0 = now_ns();
        for (size_t r = 0; r < reps; r++) for (size_t i = 0; i < n; i++) { if (b[i]) s = branch_taken(s, i); else s = branch_other(s, i); }
        double t = (now_ns() - t0) / (double)(n * reps); if (t < best) best = t;
    }
    core_sink += s; free(b); return best;
}
static double stream_probe(int kind, size_t span, int thp) {
    const size_t vb = HWY_DYNAMIC_DISPATCH(VecBytes)(); char* buf = (char*)alloc_buf(span, thp); if (!buf) return 0; const size_t nv = span / vb; double best = 1e30;
    for (int trial = 0; trial < 5; trial++) { double t0 = now_ns(); vsink = HWY_DYNAMIC_DISPATCH(StreamLoop)(buf, nv, kind); double t = now_ns() - t0; if (t < best) best = t; }
    free(buf); return (double)span / best;                                                                              /* GB/s of program bytes */
}
template <int N> static __attribute__((noinline)) void sbuf_run(char* buf, const uint64_t* off, size_t iters) {
    for (size_t i = 0; i < iters; i++) { *(volatile uint64_t*)(buf + off[i]) = i; volatile uint64_t* h = (volatile uint64_t*)(buf + ((i & 7) * 64)); for (int j = 0; j < N; j++) h[(j & 7) * 8] = j + i; }          /* eight different hot lines: stores to one address would serialize at the commit port */
}
static double sbuf_probe(size_t n, size_t span) {
    char* buf = (char*)alloc_buf(span, 1); if (!buf) return 0; const size_t lines = span / 64, iters = 300000; uint64_t* off = (uint64_t*)malloc(iters * sizeof *off); for (size_t i = 0; i < iters; i++) off[i] = ((rnd() % lines) * 64 + 512) % span;
    double best = 1e30;
    for (int trial = 0; trial < 5; trial++) {
        double t0 = now_ns();
        switch (n) { case 0: sbuf_run<0>(buf, off, iters); break; case 1: sbuf_run<1>(buf, off, iters); break; case 2: sbuf_run<2>(buf, off, iters); break; case 4: sbuf_run<4>(buf, off, iters); break; case 8: sbuf_run<8>(buf, off, iters); break;
                     case 12: sbuf_run<12>(buf, off, iters); break; case 16: sbuf_run<16>(buf, off, iters); break; case 24: sbuf_run<24>(buf, off, iters); break; case 32: sbuf_run<32>(buf, off, iters); break; case 40: sbuf_run<40>(buf, off, iters); break;
                     case 48: sbuf_run<48>(buf, off, iters); break; case 56: sbuf_run<56>(buf, off, iters); break; case 64: sbuf_run<64>(buf, off, iters); break; case 80: sbuf_run<80>(buf, off, iters); break; case 96: sbuf_run<96>(buf, off, iters); break;
                     case 128: sbuf_run<128>(buf, off, iters); break; default: free(off); free(buf); return 0; }
        double t = (now_ns() - t0) / (double)iters; if (t < best) best = t;
    }
    free(off); free(buf); return best;
}
static double swpf_probe(int dist, int hint, int nops, size_t span) {
#if defined(__x86_64__) || defined(__aarch64__)
    char* buf = (char*)alloc_buf(span, 1); if (!buf) return 0; const size_t lines = span / 64, iters = 400000; uint64_t* off = (uint64_t*)malloc((iters + 256) * sizeof *off); double best = 1e30; uint64_t s = 0;
    for (size_t i = 0; i < iters + 256; i++) off[i] = (rnd() % lines) * 64;
    for (int trial = 0; trial < 3; trial++) {
        double t0 = now_ns();
        for (size_t i = 0; i < iters; i++) {
            if (dist) { const char* q = buf + off[i + dist]; switch (hint) { case 0: __builtin_prefetch(q, 0, 0); break; case 1: __builtin_prefetch(q, 0, 1); break; case 2: __builtin_prefetch(q, 0, 2); break; default: __builtin_prefetch(q, 0, 3); } }
            s += *(volatile uint64_t*)(buf + off[i]);
            switch (nops) { case 0: break; case 64: NOPS(64); break; case 128: NOPS(128); break; case 256: NOPS(256); break; case 384: NOPS(384); break; case 512: NOPS(512); break; default: break; }
        }
        double t = (now_ns() - t0) / (double)iters; if (t < best) best = t;
    }
    core_sink += s; free(off); free(buf); return best;
#else
    (void)dist; (void)hint; (void)nops; (void)span; return 0;
#endif
}
static double arrays_probe(int kernel, size_t n, int fresh, int reps) {
    const size_t L = HWY_DYNAMIC_DISPATCH(VecBytes)() / sizeof(float), q = 4 * L; size_t elems = kernel == 3 ? n * n : n; if (kernel != 3) n = elems = elems / q * q; if (elems < q) return 0;
    const size_t bytes = elems * sizeof(float), pg = (size_t)sysconf(_SC_PAGESIZE); float* x = (float*)alloc_buf(bytes, 0); float* y = (float*)alloc_buf(bytes, 0); if (!x || !y) return 0;
    for (size_t i = 0; i < elems; i++) { x[i] = 1.0f + (float)(i & 7); y[i] = 0.5f; }
    size_t inner = (fresh && kernel == 4) ? 1 : std::max<size_t>(1, 4000000 / elems); double best = 1e30; float sink = 0;
    for (int r = 0; r < std::max(2, reps); r++) {
        float* out = y; char* fm = nullptr; size_t fb = (bytes + pg - 1) / pg * pg;
        if (fresh && kernel == 4) { fm = (char*)mmap(nullptr, fb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (fm == MAP_FAILED) return 0; madvise(fm, fb, MADV_NOHUGEPAGE); out = (float*)fm; }
        double t0 = now_ns();
        for (size_t k = 0; k < inner; k++) {
            switch (kernel) { case 0: sink += HWY_DYNAMIC_DISPATCH(ArrSum)(x, elems); break; case 1: sink += HWY_DYNAMIC_DISPATCH(ArrDot)(x, y, elems); break; case 2: HWY_DYNAMIC_DISPATCH(ArrAxpy)(1.0001f, x, y, elems); break;
                              case 3: sink += HWY_DYNAMIC_DISPATCH(ArrColSum)(x, n); break; default: HWY_DYNAMIC_DISPATCH(ArrScale)(1.0001f, x, out, elems); break; }
        }
        double t = (now_ns() - t0) / ((double)inner * (double)elems); if (r > 0 || fresh) { if (t < best) best = t; }              /* the first call of a steady run warms the caches */
        if (fm) munmap(fm, fb);
    }
    vsink = sink; free(x); free(y); return best;
}
static double fault_probe(size_t mib) {
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE), bytes = mib << 20, n = bytes / pg; double best = 1e30;
    for (int trial = 0; trial < 5; trial++) {
        char* m = (char*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (m == MAP_FAILED) return 0; madvise(m, bytes, MADV_NOHUGEPAGE);
        double t0 = now_ns(); for (size_t i = 0; i < n; i++) ((volatile char*)m)[i * pg] = 1; double t = (now_ns() - t0) / (double)n; if (t < best) best = t; munmap(m, bytes);
    }
    return best;
}

}  // namespace probes

int main(int argc, char** argv) {
    if (logds_probe_image()) return 0;
    using namespace probes;
    if (argc < 2) return 2; const char* k = argv[1]; double v;
    if (getenv("LOGDS_PROBE_NO_AVX512")) {   /* trace protocol: valgrind emulates AVX2 at most; the timed run must dispatch to the same vector width as the traced one */
        int64_t t = hwy::SupportedTargets(); t &= ~(int64_t)(HWY_AVX3 | HWY_AVX3_DL | HWY_AVX3_ZEN4 | HWY_AVX3_SPR); hwy::SetSupportedTargetsForTest(t); }
    { cpu_set_t s; CPU_ZERO(&s);   /* the caller says (LOGDS_PROBE_CPU) which CPU this must run on: refuse to time anything else */
      const char* want = getenv("LOGDS_PROBE_CPU");
      if (want && (sched_getaffinity(0, sizeof s, &s) || CPU_COUNT(&s) != 1 || !CPU_ISSET(atoi(want), &s))) { fprintf(stderr, "probe not pinned to CPU %s\n", want); return 3; } }
#define A(i) ((size_t)strtoull(argv[i], NULL, 10))
    if (!strcmp(k, "dram") && argc >= 5) return dram_probe(A(2), atoi(argv[3]), atoi(argv[4]));
    if (!strcmp(k, "chase") && argc >= 7) v = chase(atoi(argv[2]), A(3), A(4), atoi(argv[5]), atoi(argv[6]));
    else if (!strcmp(k, "runwalk") && argc >= 8) v = runwalk(atoi(argv[2]), A(3), A(4), A(5), atoi(argv[6]), atoi(argv[7]));
    else if (!strcmp(k, "gather") && argc >= 4) v = gather_probe(A(2), atoi(argv[3]));
    else if (!strcmp(k, "bw") && argc >= 4) v = bw(A(2), atoi(argv[3]));
    else if (!strcmp(k, "fma") && argc >= 3) v = fma_probe(!strcmp(argv[2], "tp"));
    else if (!strcmp(k, "buildinfo")) {   /* how THIS binary was built (the compiler CMake chose): provenance for the report, nothing for Python to know */
#if defined(__INTEL_LLVM_COMPILER)
        printf("buildinfo,Intel oneAPI (icx/icpx) %d / clang %s\n", __INTEL_LLVM_COMPILER, __clang_version__);
#elif defined(__clang__)
        printf("buildinfo,clang %s\n", __clang_version__);
#elif defined(__GNUC__)
        printf("buildinfo,gcc %s\n", __VERSION__);
#else
        printf("buildinfo,unknown compiler\n");
#endif
#ifdef NDEBUG
        printf("optimized,1\n");
#else
        printf("optimized,0\n");
#endif
        printf("target,%s\n", HWY_DYNAMIC_DISPATCH(TargetStr)());
        return 0;
    }
    else if (!strcmp(k, "op") && argc >= 4) v = op_probe(argv[2], !strcmp(argv[3], "tp"));
    else if (!strcmp(k, "iop") && argc >= 4) v = iop_probe(argv[2], !strcmp(argv[3], "tp"));
    else if (!strcmp(k, "issue")) v = issue_probe();
    else if (!strcmp(k, "ports") && argc >= 3) v = ports_probe(!strcmp(argv[2], "store"));
    else if (!strcmp(k, "tlbchase") && argc >= 5) v = tlbchase_probe(A(2), atoi(argv[3]), atoi(argv[4]));
    else if (!strcmp(k, "branch") && argc >= 3) v = branch_probe(!strcmp(argv[2], "sorted"));
    else if (!strcmp(k, "stream") && argc >= 5) v = stream_probe(atoi(argv[2]), A(3), atoi(argv[4]));
    else if (!strcmp(k, "sbuf") && argc >= 4) v = sbuf_probe(A(2), A(3));
    else if (!strcmp(k, "swpf") && argc >= 6) v = swpf_probe(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), A(5));
    else if (!strcmp(k, "arrays") && argc >= 6) v = arrays_probe(atoi(argv[2]), A(3), atoi(argv[4]), atoi(argv[5]));
    else if (!strcmp(k, "fault") && argc >= 3) v = fault_probe(A(2));
    else if (!strcmp(k, "vbytes")) v = (double)HWY_DYNAMIC_DISPATCH(VecBytes)();
    else if (!strcmp(k, "clock")) v = clock_probe();
    else if (!strcmp(k, "rob") && argc >= 3) v = rob_probe(atoi(argv[2]));
    else if (!strcmp(k, "rs") && argc >= 3) v = rs_probe(atoi(argv[2]));
    else return 2;
    { int c = sched_getcpu(); if (getenv("LOGDS_PROBE_CPU") && c != atoi(getenv("LOGDS_PROBE_CPU"))) { fprintf(stderr, "ran on CPU %d, wanted %s\n", c, getenv("LOGDS_PROBE_CPU")); return 3; } printf("%s,%.6f,%d\n", k, v, c); }
    return 0;
}
#endif  // HWY_ONCE
