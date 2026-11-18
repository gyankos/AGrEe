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
    // the Coo of a tensor whose value it represents (Coo-resident, bound sparse input, or a Coo-resident value that was densified later); nullptr: dense only
    static const coo::Coo* facet(const Tensor<NdVec>& t);
    static void set_coo(Tensor<NdVec>& t, std::shared_ptr<coo::Coo> c);
    static void densify(Tensor<NdVec>& t);
};

}  // namespace logds::AGREE
