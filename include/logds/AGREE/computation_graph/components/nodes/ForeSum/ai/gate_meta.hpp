// gate_meta.hpp - the fast meta-decision that runs BEFORE the conversion of a sparse-flagged einsum: which of three ways is cheapest?
//   Legacy : the library engine with the operand flagged sparse (it plans its own sparse/dense mixture)
//   Dense  : densified / dense route: no conversion; dense star equations run the fused kernels of dense_fused.hpp, the rest the GEMM path
//   Routes : the registry's COO routes (convert, then spmm / star / batched / ... routes)
// Inputs are known after the (cached, vectorised) non-zero count, never after a conversion. A small cost model with fitted constants predicts the three times; a regret CART (meta/cart.hpp,
// enumerated features) corrects it where the model is wrong. Constants and tree are produced by `fit_gate train` and embedded as text (gate_meta_default.inc); LOGDS_GATE_META=<file> replaces them.
// Provenance (ALGORITHMS.md): algorithm selection / cost-sensitive decision trees are established (Rice 1976; Breiman et al. 1984; Elkan 2001); its use as the pre-conversion dense-vs-sparse gate of an einsum engine is ours
// (not known from a paper or library; no exhaustive search done).
#pragma once
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/cart.hpp"

namespace logds::AGREE::gate_meta {

enum class F { Rho, RhoMax, RhoMin, LogNumel, DenseMs, SparseMs, FactMs, OutElems, ModelLegacy, ModelDense, ModelRoutes, Nops, Bwd, Bound };   // first enumerator = cell 0; add a feature = add an enumerator and fill it in features()
enum class C { Legacy, Dense, Routes };

struct Inputs { double rho = 1, rho_max = 1, rho_min = 1, numel_flag = 0, dense_ns = 0, sparse_ns = 1e300, fact_ns = 1e300, out_elems = 0, nops = 2, bwd = 0, bound = 0; bool star = false; };   // bwd: 1 = the gradient einsum of an op; bound: 1 = a flagged operand is a bound sparse input (pinned COO: no count, no conversion)
// legacy: l[0]*min_est_ms + l[1];  dense: d[0]*dense_est_ms (non-star) + d[1]*numel[M] (star: bytes streamed by the fused kernel) + d[2];  routes: r[0]*rho*dense_est_ms + r[1]*numel[M] + r[2]
struct Model { double l[2] = {1.2, 0.012}, d[3] = {1.06, 0.45, 0.0}, r[3] = {3.76, 0.64, 0.024}; };

inline double pred_legacy(const Model& m, const Inputs& x) { return m.l[0] * std::min({x.dense_ns, x.sparse_ns, x.fact_ns}) * 1e-6 + m.l[1]; }
inline double pred_dense(const Model& m, const Inputs& x) { return m.d[0] * (x.star ? 0.0 : x.dense_ns * 1e-6) + m.d[1] * (x.star ? x.numel_flag * 1e-6 : 0.0) + m.d[2]; }
inline double pred_routes(const Model& m, const Inputs& x) { return m.r[0] * x.rho * x.dense_ns * 1e-6 + m.r[1] * x.numel_flag * 1e-6 + m.r[2]; }
inline meta::Row<F> features(const Model& m, const Inputs& x) {
    meta::Row<F> r{}; auto set = [&](F f, double v) { r[meta::idx(f)] = v; };
    set(F::Rho, x.rho); set(F::RhoMax, x.rho_max); set(F::RhoMin, x.rho_min); set(F::LogNumel, std::log10(x.numel_flag + 1)); set(F::DenseMs, x.dense_ns * 1e-6);
    set(F::SparseMs, std::min(x.sparse_ns, 1e12) * 1e-6); set(F::FactMs, std::min(x.fact_ns, 1e12) * 1e-6); set(F::OutElems, x.out_elems);
    set(F::ModelLegacy, pred_legacy(m, x)); set(F::ModelDense, pred_dense(m, x)); set(F::ModelRoutes, pred_routes(m, x));
    set(F::Nops, x.nops); set(F::Bwd, x.bwd); set(F::Bound, x.bound);
    return r;
}

Model& model();                                           // process-wide constants (defaults compiled in)
bool tree_loaded();
bool load_text(const std::string& text, std::string* why = nullptr);   // "model ..." line + the serialized tree
bool load_file(const std::string& path, std::string* why = nullptr);
std::string dump_text(const Model& m, const meta::RegretTree<F, C>& t);
// the decision; `margin` (optional) is the leaf's (second best - best) / best. Without a tree: the model's argmin.
C decide(const Inputs& x, double* margin = nullptr);

}  // namespace logds::AGREE::gate_meta
