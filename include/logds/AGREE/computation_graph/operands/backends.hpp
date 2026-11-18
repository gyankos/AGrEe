// backends.hpp - compile-time list of the available backends and a dispatcher that maps a run-time
// string ("numcpp", "std", "torch") onto the matching compile-time type.
#pragma once
#include "logds/AGREE/computation_graph/operands/backends/numcpp/numcpp_backend.hpp"
#include "logds/AGREE/computation_graph/operands/backends/std/std_backend.hpp"
#include "logds/AGREE/computation_graph/operands/backends/torch/torch_backend.hpp"
#include "logds/AGREE/utilities/OrderedMap.hpp"

namespace logds::AGREE {

#ifdef MINI_WITH_TORCH
using AllBackends = TypeList<NumCppBackend, StdBackend, TorchBackend>;
#else
using AllBackends = TypeList<NumCppBackend, StdBackend>;
#endif

template <class F, class... Bs>
void for_each_backend(TypeList<Bs...>, F&& f) {
    (f.template operator()<Bs>(), ...);
}
// Tensor representation of every compiled-in backend; the auto-registrars use it to register each
// operator / optimiser / loss for every A.
template <class F>
void for_each_tensor_type(F&& f) {
    for_each_backend(AllBackends{}, [&]<class B>() { f.template operator()<typename B::tensor_type>(); });
}
// Calls f.template operator()<B>() for the backend whose kName matches; returns false if none.
template <class F>
bool dispatch_backend(std::string_view name, F&& f) {
    bool done = false;
    for_each_backend(AllBackends{}, [&]<class B>() {
        if (!done && name == B::kName) {
            f.template operator()<B>();
            done = true;
        }
    });
    return done;
}

std::string available_backends();

}  // namespace logds::AGREE
