/* Portable micro-probes for the machine simulator (C++, SIMD with Highway: run-time dispatch to the widest vector the CPU has; built by the main CMakeLists.txt with the project's compiler: target probe_machine; Linux). One process per timed case; run pinned to one core.
 *   chase  <mode> <a> <b> <chains> <thp>   dependent pointer chase, ns per access
 *            mode 0: random lines inside a span of <a> bytes            (<b> unused)
 *            mode 1: <a> lines at a constant stride of <b> bytes, visited in random order      (cache-set conflicts)
 *            mode 2: <a> distinct pages, one line each, page size from <b> (0 = 4 KiB, else the byte size); offsets spread so the DATA stays cache resident   (TLB reach)
 *          mode 3: <a> pages, one line each, at a stride of <b> bytes (page multiple), sparse buffer: the TLB set-index probe
 *          <chains>: independent chains interleaved; <thp>: 0 MADV_NOHUGEPAGE, 1 MADV_HUGEPAGE (2 MiB aligned), 2 OS default
 *   runwalk <mode> <span> <run> <stride> <fma> <thp>    runs of <run> bytes (one native-width vector load per vector), f dependent FMAs per vector; ns per run
 *            mode 0: random run starts; mode 1: constant stride between runs; mode 2: cyclic over span/stride lines (set conflicts)
 *   bw     <span> <thp>                    sequential read, GB/s (8 independent vector accumulators)
 *   fma    lat|tp                          ns per native-width-vector FMA (Highway), dependent chain / 8 independent chains
 *   clock                                  core clock estimate in GHz from a dependent integer-add chain (x86-64 / aarch64; else 0)
 *   rob    <nops>                          two independent random misses separated by <nops> NOPs: ns per pair (x86-64 / aarch64; else 0)
 *   rs     <n>                             the same, but the filler is <n> floating-point adds that DEPEND on the first miss (they wait in the scheduler, not just the reorder buffer)
 * vbytes                                 bytes of one Highway vector (float lanes x 4) on this CPU
 * Output: one line "<name>,<value>". */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <unistd.h>
#include <sys/mman.h>

#ifndef PROBES_HELPERS
#define PROBES_HELPERS
static double now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static uint64_t rng_state = 88172645463325252ull;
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
HWY_EXPORT(VecBytes); HWY_EXPORT(TargetStr); HWY_EXPORT(FmaChain); HWY_EXPORT(ReadSeq); HWY_EXPORT(Runs);
static volatile float vsink;

static double fma_probe(int tp) {
    size_t n = 20000000; double best = 1e30;
    for (int trial = 0; trial < 5; trial++) { double t0 = now_ns(); vsink = HWY_DYNAMIC_DISPATCH(FmaChain)(n, tp); double t = (now_ns() - t0) / (double)n; if (t < best) best = t; }
    return best;
}

static double runwalk(int mode, size_t span, size_t run, size_t stride, int fma, int thp) {
    const size_t vb = HWY_DYNAMIC_DISPATCH(VecBytes)(); run = run / vb * vb; if (run < vb) run = vb; size_t nv = run / vb; if (span < run * 2) span = run * 2;
    char* buf = (char*)alloc_buf(span + run, thp); if (!buf) return 0;
    for (size_t i = 0; i < (span + run) / sizeof(float); i++) ((float*)buf)[i] = 1.0f + (float)(i & 7);
    size_t nruns = (size_t)1 << 16, slots = span / run; if (!slots) slots = 1; uint64_t* off = (uint64_t*)malloc(nruns * sizeof *off);
    for (size_t i = 0; i < nruns; i++) {
        if (mode == 0) off[i] = (rnd() % slots) * run;
        else if (mode == 1) off[i] = (i * stride) % (slots * run);
        else { size_t st = stride > vb ? stride : vb; size_t k = span / st; if (!k) k = 1; off[i] = (i % k) * st; }
    }
    double best = 1e30;
    for (int trial = 0; trial < 5; trial++) {
        if (mode == 0) for (size_t i = 0; i < nruns; i++) off[i] = (rnd() % slots) * run;          /* fresh random run starts every trial: no replay of the previous trial's lines */
        double t0 = now_ns(); vsink = HWY_DYNAMIC_DISPATCH(Runs)(buf, off, nruns, nv, fma);
        double t = (now_ns() - t0) / (double)nruns; if (t < best) best = t;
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


}  // namespace probes

int main(int argc, char** argv) {
    using namespace probes;
    if (argc < 2) return 2; const char* k = argv[1]; double v;
    { cpu_set_t s; CPU_ZERO(&s);   /* the caller says (LOGDS_PROBE_CPU) which CPU this must run on: refuse to time anything else */
      const char* want = getenv("LOGDS_PROBE_CPU");
      if (want && (sched_getaffinity(0, sizeof s, &s) || CPU_COUNT(&s) != 1 || !CPU_ISSET(atoi(want), &s))) { fprintf(stderr, "probe not pinned to CPU %s\n", want); return 3; } }
#define A(i) ((size_t)strtoull(argv[i], NULL, 10))
    if (!strcmp(k, "chase") && argc >= 7) v = chase(atoi(argv[2]), A(3), A(4), atoi(argv[5]), atoi(argv[6]));
    else if (!strcmp(k, "runwalk") && argc >= 8) v = runwalk(atoi(argv[2]), A(3), A(4), A(5), atoi(argv[6]), atoi(argv[7]));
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
    else if (!strcmp(k, "vbytes")) v = (double)HWY_DYNAMIC_DISPATCH(VecBytes)();
    else if (!strcmp(k, "clock")) v = clock_probe();
    else if (!strcmp(k, "rob") && argc >= 3) v = rob_probe(atoi(argv[2]));
    else if (!strcmp(k, "rs") && argc >= 3) v = rs_probe(atoi(argv[2]));
    else return 2;
    { int c = sched_getcpu(); if (getenv("LOGDS_PROBE_CPU") && c != atoi(getenv("LOGDS_PROBE_CPU"))) { fprintf(stderr, "ran on CPU %d, wanted %s\n", c, getenv("LOGDS_PROBE_CPU")); return 3; } printf("%s,%.6f,%d\n", k, v, c); }
    return 0;
}
#endif  // HWY_ONCE
