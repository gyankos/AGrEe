// numpy_random.hpp - bit-compatible re-implementation of numpy's legacy np.random.seed()/randn()
// (MT19937 + polar Box-Muller), so every backend starts from the same weights as the Python code.
#pragma once
#include <cstdint>
#include <random>

namespace logds::AGREE {

class NumpyLegacyRandn {
public:
    void seed(std::uint32_t s);
    double next();                 // np.random.randn()
    double uniform() { return random_double(); }  // np.random.rand() (53-bit double in [0,1))

private:
    double random_double();
    std::mt19937 gen_{5489u};
    bool has_gauss_ = false;
    double gauss_ = 0.0;
};

}  // namespace logds::AGREE
