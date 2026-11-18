// layout_std.hpp - the non-dense layouts of Tensor<NdVec>.
// A Coo-resident tensor (Layout::Coo) holds NO dense buffer: its values are the coo::Coo in cache->pinned (the same slot as a bound sparse input; there the dense buffer is a
// zero-copy mirror and the layout stays Dense). Any consumer that cannot read a Coo asks for the dense value (value_of / value_of_data): the Coo is scattered into a new buffer
// ONCE, the layout becomes Dense and the Coo stays as the sparse facet, so a second consumer reads the same buffer. Every such conversion is counted (layout_stats().densified).
// The other tensor types (NumCpp 2-D, torch) are dense-only: LayoutOps<A> below never reports a Coo and never converts.
#pragma once
#include <memory>
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/operands/structures/layout.hpp"

namespace logds::AGREE {

template <class A> struct Tensor;

template <class A>
struct LayoutOps {
    static constexpr bool kSparse = false;
    static const coo::Coo* facet(const Tensor<A>&) { return nullptr; }
    static void set_coo(Tensor<A>&, std::shared_ptr<coo::Coo>) {}
    static void densify(Tensor<A>&) {}
};

template <>
struct LayoutOps<NdVec> {
    static constexpr bool kSparse = true;
    // The Coo that represents the value WITHOUT any conversion: a Coo / Csf layout (Csf = the same Coo whose CSF index consumers build in the level order they need), or a bound sparse
    // input (Dense with the Coo as its twin). nullptr for a RowSparse / Stream layout or a dense-only tensor.
    static const coo::Coo* facet(const Tensor<NdVec>& t);
    // Any sparse layout as a Coo: RowSparse -> to_coo, Stream -> drain (a conversion, counted in layout_stats().converted; the result is cached as the Coo facet). nullptr: the tensor is dense.
    static const coo::Coo* as_coo(Tensor<NdVec>& t);
    static void set_coo(Tensor<NdVec>& t, std::shared_ptr<coo::Coo> c, Layout l = Layout::Coo);   // l = Coo or Csf
    static void set_rows(Tensor<NdVec>& t, std::shared_ptr<coo::RowSparse> r);
    static void set_stream(Tensor<NdVec>& t, std::shared_ptr<StreamSource> s);
    static void densify(Tensor<NdVec>& t);   // any sparse layout -> Dense (counted); the sparse facet is kept
    static IntShape shape_of(const Tensor<NdVec>& t);   // the shape of a value in any layout (from its representation)
};

}  // namespace logds::AGREE
