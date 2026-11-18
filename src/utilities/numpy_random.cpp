#include "logds/AGREE/utilities/numpy_random.hpp"

#include <cmath>

namespace logds::AGREE {

void NumpyLegacyRandn::seed(std::uint32_t s) {
    gen_.seed(s);
    has_gauss_ = false;
}

double NumpyLegacyRandn::next() {
    if (has_gauss_) {
        has_gauss_ = false;
        return gauss_;
    }
    double x1, x2, r2;
    do {
        x1 = 2.0 * random_double() - 1.0;
        x2 = 2.0 * random_double() - 1.0;
        r2 = x1 * x1 + x2 * x2;
    } while (r2 >= 1.0 || r2 == 0.0);
    const double f = std::sqrt(-2.0 * std::log(r2) / r2);
    gauss_ = f * x1;
    has_gauss_ = true;
    return f * x2;
}

double NumpyLegacyRandn::random_double() {
    const std::uint32_t a = gen_() >> 5, b = gen_() >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
}

}  // namespace logds::AGREE
