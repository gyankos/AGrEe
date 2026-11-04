#include "logds/AGREE/backends.hpp"

namespace logds::AGREE {

std::string available_backends() {
    std::string s;
    for_each_backend(AllBackends{}, [&]<class B>() {
        s += (s.empty() ? "" : ", ");
        s += std::string(B::kName);
    });
    return s;
}

}  // namespace logds::AGREE
