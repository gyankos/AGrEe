#include "logds/AGREE/computation_graph/operands/tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/stream_source.hpp"

namespace logds::AGREE {

const coo::Coo* LayoutOps<NdVec>::facet(const Tensor<NdVec>& t) {
    if (t.layout != Layout::Coo && t.layout != Layout::Csf && t.layout != Layout::Dense) return nullptr;
    return t.cache->pinned.get();
}

const coo::Coo* LayoutOps<NdVec>::as_coo(Tensor<NdVec>& t) {
    if (const coo::Coo* c = t.cache->pinned.get()) return c;   // Coo / Csf layout, a bound sparse input, or an earlier conversion
    auto& st = layout_stats();
    if (t.layout == Layout::RowSparse && t.cache->rows) { t.cache->pinned = std::make_shared<coo::Coo>(t.cache->rows->to_coo()); st.converted.fetch_add(1, std::memory_order_relaxed); return t.cache->pinned.get(); }
    if (t.layout == Layout::Stream && t.cache->stream) { t.cache->pinned = std::make_shared<coo::Coo>(stream_to_coo(*t.cache->stream)); st.converted.fetch_add(1, std::memory_order_relaxed); return t.cache->pinned.get(); }
    return nullptr;
}

void LayoutOps<NdVec>::set_coo(Tensor<NdVec>& t, std::shared_ptr<coo::Coo> c, Layout l) {
    t.drop_facets(); t.layout = l; t.cache->pinned = std::move(c); t.cache->resident = true;
}
void LayoutOps<NdVec>::set_rows(Tensor<NdVec>& t, std::shared_ptr<coo::RowSparse> r) {
    t.drop_facets(); t.layout = Layout::RowSparse; t.cache->rows = std::move(r); t.cache->resident = true;
}
void LayoutOps<NdVec>::set_stream(Tensor<NdVec>& t, std::shared_ptr<StreamSource> s) {
    t.drop_facets(); t.layout = Layout::Stream; t.cache->stream = std::move(s); t.cache->resident = true;
}

IntShape LayoutOps<NdVec>::shape_of(const Tensor<NdVec>& t) {
    if (t.layout == Layout::Dense) return t.data.shape();
    if (t.layout == Layout::RowSparse && t.cache->rows) return IntShape(t.cache->rows->dims.begin(), t.cache->rows->dims.end());
    if (t.layout == Layout::Stream && t.cache->stream) return IntShape(t.cache->stream->dims.begin(), t.cache->stream->dims.end());
    if (t.cache->pinned) return IntShape(t.cache->pinned->dims.begin(), t.cache->pinned->dims.end());
    return {};
}

void LayoutOps<NdVec>::densify(Tensor<NdVec>& t) {
    if (!t.is_sparse_layout()) return;
    auto& st = layout_stats();
    const IntShape shp = shape_of(t);
    NdVec out = NdVec::uninitialised(shp);
    std::uint64_t numel = 0;
    if (t.layout == Layout::RowSparse) {
        const auto& r = *t.cache->rows; r.to_dense(out.values().data());
        numel = element_count(shp);
    } else {
        const coo::Coo* c = as_coo(t);   // Coo / Csf: the facet itself; Stream: drained once (counted as a conversion), RowSparse handled above
        c->to_dense(out.values().data()); numel = c->numel();
    }
    t.data = std::move(out);
    t.cache->resident = false;
    t.layout = Layout::Dense;   // the sparse facets stay: they are still the representation of the same value
    st.densified.fetch_add(1, std::memory_order_relaxed);
    st.densified_elems.fetch_add(numel, std::memory_order_relaxed);
}

}  // namespace logds::AGREE
