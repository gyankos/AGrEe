#include "logds/AGREE/computation_graph/operands/tensor.hpp"

namespace logds::AGREE {

const coo::Coo* LayoutOps<NdVec>::facet(const Tensor<NdVec>& t) {
    if (t.layout == Layout::Absent || !t.cache || !t.cache->pinned) return nullptr;
    return t.cache->pinned.get();
}

void LayoutOps<NdVec>::set_coo(Tensor<NdVec>& t, std::shared_ptr<coo::Coo> c) {
    t.layout = Layout::Coo;
    t.cache->pinned = std::move(c);
}

void LayoutOps<NdVec>::densify(Tensor<NdVec>& t) {
    if (t.layout != Layout::Coo) return;
    const coo::Coo& c = *t.cache->pinned;
    IntShape shp(c.dims.begin(), c.dims.end());
    NdVec out = NdVec::uninitialised(shp);
    c.to_dense(out.values().data());   // zero-fills, then scatters the stored entries
    t.data = std::move(out);
    t.layout = Layout::Dense;          // the Coo stays in cache->pinned: it is still the sparse facet of the same value
    auto& st = layout_stats();
    st.densified.fetch_add(1, std::memory_order_relaxed);
    st.densified_elems.fetch_add(c.numel(), std::memory_order_relaxed);
}

}  // namespace logds::AGREE
