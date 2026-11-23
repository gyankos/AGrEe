// csf_simd.hpp - the SIMD kernels of the CSF join, written once with Google Highway (portable vector API) and dispatched AT RUN TIME to the best
// instruction set the CPU supports (x86: SSE2 / SSSE3 / SSE4 / AVX2 / AVX-512; ARM: NEON / SVE). The binary therefore never needs -march=native and never
// executes an instruction the CPU does not have (e.g. AVX-512 on Intel Core Ultra). `LOGDS_SIMD=avx2|sse4|ssse3|sse2|scalar|auto` (or set_max_target)
// caps the target, which is how the AVX2-only behaviour of a consumer CPU is reproduced on an AVX-512 machine.
//
// Numerics. The kernels apply the SAME per-element operations in the SAME order as the scalar loops (separate multiply and add, no FMA contraction),
// so a vectorised result is bit-identical to the scalar one whatever the vector width.
#pragma once
#include <cstddef>
#include <cstdint>

namespace logds::AGREE::csf::simd {

// o[v] += prod_k x_k[v] for v in [0, n), the product taken in operand order (x_0 * x_1 * x_2). Operand k is a scalar (broadcast, p[k][0]) when bit k of
// `scalar_mask` is set. n_ops in {1,2,3}; unit stride for `o` and for every vector operand.
void axpy_unit(int n_ops, unsigned scalar_mask, std::int64_t n, float* o, const float* const* p);

// o[v] = (((o[v] + a_0*r_0[v]) + a_1*r_1[v]) + ...) for g in 1..4 unit-stride rows, with ONE load and store of o[v] per group. fma = false: separate multiply and add, bit-identical to g one-entry
// axpy_unit calls; fma = true: fused multiply-add (one rounding fewer per term; faster, more accurate, NOT bit-equal to the reference order).
void axpy_group(std::int64_t n, float* o, int g, const float* a, const float* const* r, bool fma);

// Block merge of two strictly increasing int32 lists (see csf_simd.cpp): writes up to `cap` matching position pairs (pa[m], pb[m]) in ascending key order.
// ij = {i, j, done} is the in/out cursor; done = 1 when fewer than one vector of entries remains in a list (finish with a scalar merge from (i, j)).
std::size_t intersect_blocks(const std::int32_t* a, std::size_t na, const std::int32_t* b, std::size_t nb, std::size_t* ij, std::int32_t* pa, std::int32_t* pb,
                             std::size_t cap);

// Bitmap AND of two fibres with rank: for every set bit u of A & B in words [st[0], w_end) writes u[m] and the ranks ra[m], rb[m] (= position of u inside
// fibre A / fibre B, relative to the fibre start; preA/preB are the prefix popcounts). Restartable: st = {w, done}; at most `cap` matches (cap >= 64).
std::size_t bitmap_and_rank(const std::uint64_t* A, const std::uint32_t* preA, const std::uint64_t* B, const std::uint32_t* preB, std::size_t* st, std::size_t w_end,
                            std::int32_t* u, std::int32_t* ra, std::int32_t* rb, std::size_t cap);
// Array probes bitmap: for every entry a[i] (i from st[0]) whose coordinate is set in bitmap B writes qa[m] = i and rb[m] = rank in B. st = {i, done}.
std::size_t bitmap_probe(const std::int32_t* a, std::size_t na, std::size_t* st, const std::uint64_t* B, const std::uint32_t* preB, std::int32_t* qa, std::int32_t* rb,
                         std::size_t cap);

// Caps the dispatch target (call before the first kernel call). Returns false for an unknown name. "auto" lifts the cap.
bool set_max_target(const char* name);
// Name of the target the kernels run on, e.g. "AVX2", "AVX3" (AVX-512), "SSE4", "EMU128".
const char* target_name();
// Vector width of the active target, in lanes (float32 / float64): a machine feature (hw/machine.hpp) for the cost model.
std::size_t lanes_f32();
std::size_t lanes_f64();
// Cost of ONE arithmetic operation of the active target, in ns (min of 5 timed loops of `iters`): `which` is hw/machine.hpp OpKind (vector latency / throughput, scalar latency). Used by the machine calibration only.
double op_ns(int which, std::int64_t iters);
// Streaming bandwidth in GB/s over a working set of `bytes` that stays in the cache level it fits: mode 0 = read-only sum, mode 1 = y += a*x (two reads and a write per element). Calibration only.
// ns per vector gather (hn::GatherIndex, random indices) over a table of span_bytes: the cell-vectorised kernels' gather loop (T_gather for vector gathers). Calibration only.
double vgather_span_ns(std::size_t span_bytes, std::size_t window_bytes = 0, std::size_t steps = 0);   // steps > 0: strided lanes, a block of `steps` steps moves every lane by one window per step   // window_bytes: random picks fall in a window that advances through the span (0 = the whole span)
double cells_variant_ns(int variant, std::size_t nnz, std::size_t n, std::size_t W);   // diagnosis: DotCellsVec loop and one-property variants, ns per vector gather
// run-walk probe: mode 0 random runs (MLP under compute), 1 constant-stride runs (prefetch), 2 K lines at a stride (set conflicts); ns per run / per access. Calibration only.
double runwalk_ns(int mode, std::size_t span_bytes, std::size_t run_bytes, std::size_t stride_bytes, int fma);
double stream_gbs(int mode, std::size_t bytes);
double span_gbs(std::size_t touched_bytes, std::size_t span_bytes, std::size_t run_bytes);   // read GB/s of random run_bytes chunks: touched_bytes of distinct chunks (cache footprint) scattered over span_bytes (page reach), 4 KiB pages
double chunk_gbs(int mode, std::size_t span_bytes, std::size_t run_bytes);   // random contiguous chunks of run_bytes over a span_bytes buffer, 4 KiB pages: effective GB/s (mode 0 read, 1 read-modify-write)
// ns per vector of dst = k dependent FMAs(src) over two arrays of `bytes` each, k in {0,1,2,4,8,16,32,64} (k = 0: copy). Overlap-exponent calibration only.
double stream_fma_ns(int k, std::size_t bytes);

}  // namespace logds::AGREE::csf::simd
