// activations.hpp - the scalar formulas of the fused activations (Backend::act_*), shared by the std / NumCpp backends and by
// the JIT pointwise kernel so that every path executes the SAME float operations in the same order (bitwise equal results;
// the build uses -ffp-contract=off so that the compiler cannot merge a multiply and an add into an FMA).
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"

namespace logds::AGREE::act {

inline float clipf(float a, float lo, float hi) { return std::min(std::max(a, lo), hi); }
// Fused multiply-add with a SINGLE rounding, whatever the instruction set: hardware vfmadd where available (the AVX2 / AVX-512 clones of simd_kernels.cpp,
// -march=native builds), the correctly rounded libm fmaf elsewhere. Used by the Horner chains of fast_exp / fast_log so that every path of the library
// (kernels, scalar fallbacks, fused and un-fused graphs) computes bit-identical results while the vector loops keep half the instructions (2.2x measured).
inline float fma_(float a, float b, float c) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_fmaf(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}
inline constexpr float kSqrt2OverPiF = static_cast<float>(0.7978845608028654);
inline constexpr float kGeluCubic = static_cast<float>(0.044715);
inline constexpr float kGeluCubic3 = static_cast<float>(3.0 * 0.044715);

// Branch-free exp(x) (Cephes expf: Cody-Waite range reduction + degree-6 polynomial, <= 2-3 ulp). Unlike libm's expf it has no calls and no
// branches, so the compiler vectorises the surrounding loops (SSE2 .. AVX-512): libm's scalar expf costs ~15 ns, this ~1-2 ns per element.
// Rounding to nearest is done with the 1.5*2^23 trick (valid for |x * log2(e)| < 2^22, guaranteed by the clamp).
inline float fast_exp(float x) {
    x = clipf(x, -88.3762626647949f, 88.3762626647949f);
    const float t = x * 1.44269504088896341f;
    const float n = (t + 12582912.f) - 12582912.f;
    float r = x - n * 0.693359375f;
    r = r - n * -2.12194440e-4f;
    float y = 1.9875691500E-4f;
    y = fma_(y, r, 1.3981999507E-3f);
    y = fma_(y, r, 8.3334519073E-3f);
    y = fma_(y, r, 4.1665795894E-2f);
    y = fma_(y, r, 1.6666665459E-1f);
    y = fma_(y, r, 5.0000001201E-1f);
    y = fma_(y * r, r, r) + 1.f;
    const std::int32_t e = static_cast<std::int32_t>(n) + 127;
    return y * std::bit_cast<float>(e << 23);
}

// Branch-free natural logarithm (Cephes logf: frexp by bit manipulation + degree-8 polynomial, error ~1-2 ulp). Zero, negative, NaN, infinity and
// denormals are handled with selects, so the loop vectorises. Used by Backend::log of the std / NumCpp backends.
inline float fast_log(float x) {
    const bool denormal = x < 1.17549435e-38f;                        // includes 0 and negatives (fixed up below)
    const float xs = denormal ? x * 8388608.f : x;                       // * 2^23
    const std::int32_t ix = std::bit_cast<std::int32_t>(xs);
    float e = static_cast<float>((ix >> 23) - 126);
    float m = std::bit_cast<float>((ix & 0x007FFFFF) | 0x3F000000);      // [0.5, 1)
    const bool small = m < 0.707106781186547524f;
    e = small ? e - 1.f : e;
    m = small ? (m + m) - 1.f : m - 1.f;
    const float z = m * m;
    float y = 7.0376836292E-2f;
    y = fma_(y, m, -1.1514610310E-1f);
    y = fma_(y, m, 1.1676998740E-1f);
    y = fma_(y, m, -1.2420140846E-1f);
    y = fma_(y, m, 1.4249322787E-1f);
    y = fma_(y, m, -1.6668057665E-1f);
    y = fma_(y, m, 2.0000714765E-1f);
    y = fma_(y, m, -2.4999993993E-1f);
    y = fma_(y, m, 3.3333331174E-1f);
    y = (y * m) * z;
    y = y + e * -2.12194440e-4f;
    y = y - 0.5f * z;
    float r = m + y;
    r = r + e * 0.693359375f;
    if (denormal) r = r - 15.9423851528787f;                              // 23 ln 2
    // special values
    r = (x == std::numeric_limits<float>::infinity()) ? x : r;
    r = (x < 0.f || x != x) ? std::numeric_limits<float>::quiet_NaN() : r;
    r = (x == 0.f) ? -std::numeric_limits<float>::infinity() : r;
    return r;
}

inline float sigmoid(float x) { return 1.f / (fast_exp(-clipf(x, -15.f, 15.f)) + 1.f); }  // KEPT: anti-NaN clip of the exponent
inline float sigmoid_grad(float y, float up) { return up * (y * (1.f - y)); }
inline float tanh_safe(float x) {
    const float e = fast_exp(clipf(x * 2.f, -15.f, 15.f));
    return (e + -1.f) / (e + 1.f);
}
inline float tanh_grad(float y, float up) { return up * (1.f - y * y); }
inline float gelu_tanh(float x) {
    const float x3 = (x * x) * x;
    const float arg = (x + x3 * kGeluCubic) * kSqrt2OverPiF;
    // tanh(a) = (e-1)/(e+1), e = exp(2a), vectorisable. The exponent is clipped at +-20 (not the +-15 of the Tanh operator): beyond |a| = 10 the quotient
    // rounds to exactly +-1 in float32, as libm's tanh does, so GELU's gradient is exactly 0 / 1 in saturation (no leak of ~1e-6 * x^2).
    const float e = fast_exp(clipf(arg * 2.f, -20.f, 20.f));
    return (e + -1.f) / (e + 1.f);
}
inline float gelu_value(float x, float t) { return (x * (t + 1.f)) * 0.5f; }
inline float gelu_local(float x, float t) {
    const float sech2 = 1.f - t * t;
    const float d_tanh = (sech2 * (((x * x) * kGeluCubic3) + 1.f)) * kSqrt2OverPiF;
    return ((t + 1.f) * 0.5f) + ((x * d_tanh) * 0.5f);
}

// ---- whole-buffer forms: run-time dispatched SIMD clones (simd_kernels.cpp), OpenMP above the threshold ----
}  // namespace logds::AGREE::act
#include "logds/AGREE/computation_graph/components/nodes/maths/simd_kernels.hpp"
namespace logds::AGREE::act {
inline void sigmoid(const float* x, float* y, std::size_t n) { simd::sigmoid(x, y, n); }
inline void sigmoid_grad(const float* y, const float* up, float* o, std::size_t n) { simd::sigmoid_grad(y, up, o, n); }
inline void tanh_safe(const float* x, float* y, std::size_t n) { simd::tanh(x, y, n); }
inline void tanh_grad(const float* y, const float* up, float* o, std::size_t n) { simd::tanh_grad(y, up, o, n); }
inline void gelu(const float* x, float* out, float* t, std::size_t n) { simd::gelu(x, out, t, n); }
inline void gelu_grad(const float* x, const float* t, const float* up, float* o, std::size_t n) { simd::gelu_grad(x, t, up, o, n); }

}  // namespace logds::AGREE::act
