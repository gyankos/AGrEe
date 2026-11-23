// operand_cache.hpp - what a tensor remembers about its VALUES for the length of one step: its non-zero count (one Highway pass, taken the first time an einsum looks) and the COO view built from it.
// A tensor is read by several einsums per step (the forward one and the gradient ones of the backward pass); with the cache the density is counted once and the COO view built once.
// Validity is the step epoch: forward()/transform() of a tape bump it, so anything cached before is stale (an optimiser update between steps, a new batch). Gradients are never cached
// (backward may run several times after one forward). The mutex serialises einsums that share an operand (layer-parallel schedules): the COO view may be re-sorted in place by the routes.
#pragma once
#include "logds/AGREE/sync.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>
namespace logds::AGREE {
namespace coo { struct Coo; struct RowSparse; }
struct StreamSource;
inline std::atomic<std::uint64_t>& step_epoch_ref() { static std::atomic<std::uint64_t> e{1}; return e; }
inline std::uint64_t step_epoch() { return step_epoch_ref().load(std::memory_order_acquire); }
inline void bump_step_epoch() { step_epoch_ref().fetch_add(1, std::memory_order_acq_rel); }
struct OperandCache {
    logds::sync::Mutex mu;
    std::uint64_t stats_epoch = 0;     // epoch of n / nz (0 = never)
    std::size_t n = 0, nz = 0;
    std::uint64_t coo_epoch = 0;       // epoch of `coo`
    std::shared_ptr<coo::Coo> coo;
    std::uint64_t rs_epoch = 0;         // epoch of `rs`: the row sums (sum over the last axis, rs_rows rows of length rs_n) the dense star kernels share between the forward and the gradient einsums
    std::size_t rs_rows = 0, rs_n = 0;
    std::shared_ptr<std::vector<float>> rs;
    std::uint64_t fin_epoch = 0; bool fin = false;   // all elements finite (sparse_ew::dense_finite), valid for one step
    std::shared_ptr<coo::RowSparse> rows;   // the RowSparse layout of a tensor (Layout::RowSparse)
    std::shared_ptr<StreamSource> stream;   // the Stream layout of a tensor (Layout::Stream): a re-creatable cursor (stream_source.hpp)
    bool resident = false;   // the tensor holds NO dense array: its value is the sparse representation (pinned Coo; Layout Coo / Csf / RowSparse / Stream). The einsum engine then reads the Coo view and densifies only if its cost model picks a dense route
    std::shared_ptr<coo::Coo> gcoo;     // the GRADIENT of the tensor while Tensor::grad_layout == Coo (sorted unique cells, absent = 0): see tensor.hpp
    std::shared_ptr<coo::Coo> pinned;   // a SPARSE INPUT bound by the caller (GradientTape::forward(dense, sparse)): the primary representation, valid until the tensor is rebound - no scan, no conversion, any epoch
};
}  // namespace logds::AGREE
