// algorithms/outer.hpp - the algorithm(s) of the "outer" group: traits (metadata, cost-model terms, sources, witness), kernel (probe / run) and the self-registration, together.
// Scanned by python/logds/AGREE/data_gen/gen_algorithm_wiring.py into algorithms/wiring.hpp; nothing else lists these algorithms.
#pragma once
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithm.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms/support.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/outer/outer.hpp"
namespace logds::AGREE::coo::routes::algo {

struct OuterEmitTraits {   // sparse outer product: nothing to accumulate; Kronecker product of the two sorted entry lists
    static constexpr std::string_view name = "outer.emit", family = "outer", inputs = "two sparse operands, no shared and no summed label; output = A's labels then B's (or B's then A's)";
    static constexpr std::string_view summary = "emits key(i,j) = keyA[i]*numel(B)+keyB[j], value valA[i]*valB[j] in order, written once and sequentially";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"ab,cd->abcd", "S:6x6:0.3 S:6x6:0.3"};
    static constexpr Format native = Format::Coo;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"out_stored"}, Term{"nA"}, Term{"nB"}};
    static constexpr std::array cold = {Term{"1", 1e-3}, Term{"out_stored", 1.5e-6}};
    static constexpr std::array sources = {Source{SourceKind::Own, "sorted Kronecker emit", "NOT a published algorithm: the Kronecker product of two sorted entry lists is already sorted, so it is emitted in order", true}};
    static constexpr Complexity complexity = {"O(nnzA * nnzB)", "O(nnzA * nnzB) (the output)"};
};

// ---- kernels and their self-registration (priority = registration order within the registry) ----
struct OuterEmitAlg : OuterEmitTraits {   // sparse outer product: nothing to accumulate; Kronecker product of the two sorted entry lists
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_outer(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { if (!einsum_outer(E, a, o.coo)) return false; o.format = Format::Coo; o.dims = o.coo.dims; return true; }
};
inline const AutoRegisterAlgorithm<OuterEmitAlg, 170> auto_register_outer_emit{};

struct OuterDenseTraits {   // dense delivery of the outer product: write-once broadcast kernel
    static constexpr std::string_view name = "outer.dense", family = "outer", inputs = "two sparse operands, no shared and no summed label; output = A's labels then B's (or B's then A's)";
    static constexpr std::string_view summary = "operands densified, then out[i*nB+j] = a[i]*b[j] by a Highway broadcast: each output cell written once (no pre-zero, no read-modify-write)";
    static constexpr std::string_view backward_of = "";
    static constexpr Phase phase = Phase::Any;
    static constexpr Witness witness = Witness{"ab,cd->abcd", "S:6x6:0.3 S:6x6:0.3"};
    static constexpr Format native = Format::Dense;
    static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
    static constexpr std::array library = {Term{"1"}, Term{"out_cells"}, Term{"nA"}, Term{"nB"}};
    static constexpr std::array cold = {Term{"1", 1e-3}, Term{"out_cells", 1e-3}};
    static constexpr std::array sources = {Source{SourceKind::Own, "write-once dense outer product", "NOT a published algorithm: broadcast of one operand element against the other operand row, streamed to the output. What differs from the usual route (zero-fill the output, then accumulate / GER-style rank-1 update, or torch.einsum -> bmm on a K=1 contraction) is that every output cell is written exactly once: no pre-zero pass, no read-modify-write, a write-intent prefetch 512 floats ahead, and a result buffer of matching size is reused between calls (forward only; see einsum_auto_dense_reuse). The result is store-bandwidth bound, so these removed passes are the whole gain", true}, Source{SourceKind::Literature, "J. J. Dongarra, J. Du Croz, S. Hammarling, R. J. Hanson, An extended set of FORTRAN basic linear algebra subprograms, ACM TOMS 14(1), 1988 (xGER: the rank-1 update, the BLAS form of an outer product)", "context only: GER reads and writes C (C += x y^T); this kernel only writes", false}, Source{SourceKind::Literature, "J. D. McCalpin, Memory bandwidth and machine balance in current high performance computers, IEEE TCCA Newsletter, 1995 (STREAM: why store-only kernels are bound by memory bandwidth)", "context only", false}, Source{SourceKind::Library, "Google Highway (portable SIMD)", "", true}};
    static constexpr Complexity complexity = {"O(numel(A) * numel(B))", "O(numel(A) * numel(B)) (the output)"};
};
struct OuterDenseAlg : OuterDenseTraits {
    static bool probe(const Equation& E, const std::vector<Arg>& a, Feat& f) { return kernels::probe_outer(E, a, f); }
    static bool run(const Equation& E, const std::vector<Arg>& a, Output& o) { Dims od; if (!einsum_outer_dense(E, a, o.dense, od)) return false; o.format = Format::Dense; o.dims = od; return true; }
};
inline const AutoRegisterAlgorithm<OuterDenseAlg, 171> auto_register_outer_dense{};
}  // namespace logds::AGREE::coo::routes::algo
