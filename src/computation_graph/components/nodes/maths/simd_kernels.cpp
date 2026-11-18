// simd_kernels.cpp - run-time dispatched whole-buffer kernels (see simd_kernels.hpp).
#include "logds/AGREE/utilities/simd_pragma.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/simd_kernels.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "logds/AGREE/computation_graph/components/nodes/maths/activations.hpp"

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && !defined(__AVX512F__)
#define LOGDS_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define LOGDS_CLONES  // already compiled for the best ISA (-march=native) or not x86 / GCC: a single version
#endif


namespace logds::AGREE::simd {

LOGDS_CLONES void sigmoid_range(const float* x, float* y, std::size_t n) {
LOGDS_OMP_SIMD()
    for (std::size_t i = 0; i < n; ++i) y[i] = act::sigmoid(x[i]);
}
LOGDS_CLONES void sigmoid_grad_range(const float* y, const float* up, float* o, std::size_t n) {
LOGDS_OMP_SIMD()
    for (std::size_t i = 0; i < n; ++i) o[i] = act::sigmoid_grad(y[i], up[i]);
}
LOGDS_CLONES void tanh_range(const float* x, float* y, std::size_t n) {
LOGDS_OMP_SIMD()
    for (std::size_t i = 0; i < n; ++i) y[i] = act::tanh_safe(x[i]);
}
LOGDS_CLONES void tanh_grad_range(const float* y, const float* up, float* o, std::size_t n) {
LOGDS_OMP_SIMD()
    for (std::size_t i = 0; i < n; ++i) o[i] = act::tanh_grad(y[i], up[i]);
}
LOGDS_CLONES void gelu_range(const float* x, float* out, float* t, std::size_t n) {
LOGDS_OMP_SIMD()
    for (std::size_t i = 0; i < n; ++i) {
        const float ti = act::gelu_tanh(x[i]);
        t[i] = ti;
        out[i] = act::gelu_value(x[i], ti);
    }
}
LOGDS_CLONES void gelu_grad_range(const float* x, const float* t, const float* up, float* o, std::size_t n) {
LOGDS_OMP_SIMD()
    for (std::size_t i = 0; i < n; ++i) o[i] = up[i] * act::gelu_local(x[i], t[i]);
}
LOGDS_CLONES void sigmoid_grad_acc_range(const float* y, const float* up, float* grad, std::size_t n, float c, bool clip, bool ow) {
    // ow: the buffer is stale (logically zero): its old content is never read
    if (ow) {
        if (clip) {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) grad[i] = 0.f + act::clipf(act::sigmoid_grad(y[i], up[i]), -c, c);
        } else {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) grad[i] = 0.f + act::sigmoid_grad(y[i], up[i]);
        }
        return;
    }
    if (clip) {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) grad[i] = grad[i] + act::clipf(act::sigmoid_grad(y[i], up[i]), -c, c);
    } else {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) grad[i] = grad[i] + act::sigmoid_grad(y[i], up[i]);
    }
}
LOGDS_CLONES void tanh_grad_acc_range(const float* y, const float* up, float* grad, std::size_t n, float c, bool clip, bool ow) {
    // ow: the buffer is stale (logically zero): its old content is never read
    if (ow) {
        if (clip) {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) grad[i] = 0.f + act::clipf(act::tanh_grad(y[i], up[i]), -c, c);
        } else {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) grad[i] = 0.f + act::tanh_grad(y[i], up[i]);
        }
        return;
    }
    if (clip) {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) grad[i] = grad[i] + act::clipf(act::tanh_grad(y[i], up[i]), -c, c);
    } else {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) grad[i] = grad[i] + act::tanh_grad(y[i], up[i]);
    }
}
LOGDS_CLONES void gelu_grad_acc_range(const float* x, const float* t, const float* up, float* grad, std::size_t n, float c, bool clip, bool ow) {
    // ow: the buffer is stale (logically zero): its old content is never read
    if (ow) {
        if (clip) {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) grad[i] = 0.f + act::clipf(up[i] * act::gelu_local(x[i], t[i]), -c, c);
        } else {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) grad[i] = 0.f + up[i] * act::gelu_local(x[i], t[i]);
        }
        return;
    }
    if (clip) {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) grad[i] = grad[i] + act::clipf(up[i] * act::gelu_local(x[i], t[i]), -c, c);
    } else {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) grad[i] = grad[i] + up[i] * act::gelu_local(x[i], t[i]);
    }
}
LOGDS_CLONES void copy_clipped_range(const float* src, float* dst, std::size_t n, float c, bool clip) {
    if (clip) {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) dst[i] = 0.f + act::clipf(src[i], -c, c);
    } else {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) dst[i] = 0.f + src[i];
    }
}
LOGDS_CLONES void exp_range(const float* x, float* y, std::size_t n) {
LOGDS_OMP_SIMD()
    for (std::size_t i = 0; i < n; ++i) y[i] = act::fast_exp(x[i]);
}
LOGDS_CLONES void log_range(const float* x, float* y, std::size_t n) {
LOGDS_OMP_SIMD()
    for (std::size_t i = 0; i < n; ++i) y[i] = act::fast_log(x[i]);
}
namespace {
constexpr std::size_t kBlk = 1024;  // floats per block: partial results stay in L1
}
LOGDS_CLONES void nary_sum_range(const float* const* in, int k, float* out, std::size_t n) {
    for (std::size_t b0 = 0; b0 < n; b0 += kBlk) {
        const std::size_t m = std::min(kBlk, n - b0);
        float* o = out + b0;
        const float* a = in[0] + b0;
        const float* c = in[1] + b0;
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < m; ++i) o[i] = a[i] + c[i];
        for (int t = 2; t < k; ++t) {
            const float* d = in[t] + b0;
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < m; ++i) o[i] = o[i] + d[i];
        }
    }
}
LOGDS_CLONES void nary_prod_range(const float* const* in, int k, float* out, std::size_t n) {
    for (std::size_t b0 = 0; b0 < n; b0 += kBlk) {
        const std::size_t m = std::min(kBlk, n - b0);
        float* o = out + b0;
        const float* a = in[0] + b0;
        const float* c = in[1] + b0;
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < m; ++i) o[i] = a[i] * c[i];
        for (int t = 2; t < k; ++t) {
            const float* d = in[t] + b0;
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < m; ++i) o[i] = o[i] * d[i];
        }
    }
}
LOGDS_CLONES void sum_prod_range(const float* x, const float* const* in, int k, float* out, std::size_t n) {
    for (std::size_t b0 = 0; b0 < n; b0 += kBlk) {
        const std::size_t m = std::min(kBlk, n - b0);
        float tmp[kBlk];
        const float* a = in[0] + b0;
        const float* c = in[1] + b0;
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < m; ++i) tmp[i] = a[i] * c[i];
        for (int t = 2; t < k; ++t) {
            const float* d = in[t] + b0;
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < m; ++i) tmp[i] = tmp[i] * d[i];
        }
        const float* xs = x + b0;
        float* o = out + b0;
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < m; ++i) o[i] = xs[i] + tmp[i];
    }
}
LOGDS_CLONES void prod_grad_acc_range(const float* up, const float* const* in, int k, int idx, float* grad, std::size_t n, float c, bool clip) {
    float tmp[kBlk];
    for (std::size_t b0 = 0; b0 < n; b0 += kBlk) {
        const std::size_t m = std::min(kBlk, n - b0);
        bool first = true;
        for (int j = 0; j < k; ++j) {
            if (j == idx) continue;
            const float* f = in[j] + b0;
            if (first) {
LOGDS_OMP_SIMD()
                for (std::size_t i = 0; i < m; ++i) tmp[i] = f[i];
                first = false;
            } else {
LOGDS_OMP_SIMD()
                for (std::size_t i = 0; i < m; ++i) tmp[i] = tmp[i] * f[i];
            }
        }
        const float* u = up + b0;
        float* g = grad + b0;
        if (clip) {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < m; ++i) g[i] = g[i] + act::clipf(tmp[i] * u[i], -c, c);
        } else {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < m; ++i) g[i] = g[i] + tmp[i] * u[i];
        }
    }
}
LOGDS_CLONES void prod_grad_acc_all_range(const float* up, const float* const* in, int k, float* const* grads, const bool* ow, std::size_t n, float c, bool clip) {
    float tmp[kBlk];
    for (std::size_t b0 = 0; b0 < n; b0 += kBlk) {
        const std::size_t m = std::min(kBlk, n - b0);
        const float* u = up + b0;
        for (int idx = 0; idx < k; ++idx) {
            if (!grads[idx]) continue;
            bool first = true;
            for (int j = 0; j < k; ++j) {
                if (j == idx) continue;
                const float* f = in[j] + b0;
                if (first) {
LOGDS_OMP_SIMD()
                    for (std::size_t i = 0; i < m; ++i) tmp[i] = f[i];
                    first = false;
                } else {
LOGDS_OMP_SIMD()
                    for (std::size_t i = 0; i < m; ++i) tmp[i] = tmp[i] * f[i];
                }
            }
            float* g = grads[idx] + b0;
            if (ow[idx]) {  // stale buffer: first contribution of this backward pass overwrites it (never read)
                if (clip) {
LOGDS_OMP_SIMD()
                    for (std::size_t i = 0; i < m; ++i) g[i] = 0.f + act::clipf(tmp[i] * u[i], -c, c);
                } else {
LOGDS_OMP_SIMD()
                    for (std::size_t i = 0; i < m; ++i) g[i] = 0.f + tmp[i] * u[i];
                }
            } else if (clip) {
LOGDS_OMP_SIMD()
                for (std::size_t i = 0; i < m; ++i) g[i] = g[i] + act::clipf(tmp[i] * u[i], -c, c);
            } else {
LOGDS_OMP_SIMD()
                for (std::size_t i = 0; i < m; ++i) g[i] = g[i] + tmp[i] * u[i];
            }
        }
    }
}
LOGDS_CLONES void unary_range(int kind, const float* x, float* y, float* aux, std::size_t n, float alpha) {
    switch (kind) {
        case kRelu:
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) y[i] = x[i] > 0.f ? x[i] : 0.f;
            break;
        case kLeakyRelu:
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) y[i] = x[i] > 0.f ? x[i] : x[i] * alpha;
            break;
        case kSquare:
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) y[i] = x[i] * x[i];
            break;
        case kExpClipped:
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) y[i] = act::fast_exp(act::clipf(x[i], -15.f, 15.f));
            break;
        case kSilu:
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) {
                const float s = act::sigmoid(x[i]);
                aux[i] = s;
                y[i] = x[i] * s;
            }
            break;
        default: break;
    }
}
namespace {
template <class F>
[[gnu::always_inline]] inline void acc_loop(float* grad, std::size_t n, float c, bool clip, bool ow, F&& contrib) {
    if (ow) {
        if (clip) {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) grad[i] = 0.f + act::clipf(contrib(i), -c, c);
        } else {
LOGDS_OMP_SIMD()
            for (std::size_t i = 0; i < n; ++i) grad[i] = 0.f + contrib(i);
        }
        return;
    }
    if (clip) {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) grad[i] = grad[i] + act::clipf(contrib(i), -c, c);
    } else {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) grad[i] = grad[i] + contrib(i);
    }
}
}  // namespace
LOGDS_CLONES void unary_grad_acc_range(int kind, const float* x, const float* y, const float* aux, const float* up, float* grad, std::size_t n, float alpha, float c, bool clip, bool ow) {
    switch (kind) {
        case kRelu: acc_loop(grad, n, c, clip, ow, [&](std::size_t i) { return up[i] * (x[i] > 0.f ? 1.f : 0.f); }); break;
        case kLeakyRelu: acc_loop(grad, n, c, clip, ow, [&](std::size_t i) { return up[i] * (x[i] > 0.f ? 1.f : alpha); }); break;
        case kSquare: acc_loop(grad, n, c, clip, ow, [&](std::size_t i) { return up[i] * (x[i] * 2.f); }); break;
        case kExpClipped: acc_loop(grad, n, c, clip, ow, [&](std::size_t i) { return up[i] * y[i]; }); break;
        case kScale: acc_loop(grad, n, c, clip, ow, [&](std::size_t i) { return up[i] * alpha; }); break;
        case kSilu: acc_loop(grad, n, c, clip, ow, [&](std::size_t i) { return up[i] * (aux[i] * ((x[i] * (1.f - aux[i])) + 1.f)); }); break;
        default: break;
    }
}
LOGDS_CLONES void affine_range(const float* x, float* y, std::size_t n, float m, float c, bool use_m, bool use_c) {
    if (use_m && use_c) {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) y[i] = (x[i] * m) + c;
    } else if (use_m) {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) y[i] = x[i] * m;
    } else if (use_c) {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) y[i] = x[i] + c;
    } else {
LOGDS_OMP_SIMD()
        for (std::size_t i = 0; i < n; ++i) y[i] = x[i];
    }
}
LOGDS_CLONES void sigmoid_bias_range(const float* pre, const float* bias, float* y, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* p = pre + r * cols;
        float* o = y + r * cols;
LOGDS_OMP_SIMD()
        for (std::size_t j = 0; j < cols; ++j) o[j] = act::sigmoid(p[j] + bias[j]);
    }
}
LOGDS_CLONES void tanh_bias_range(const float* pre, const float* bias, float* y, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* p = pre + r * cols;
        float* o = y + r * cols;
LOGDS_OMP_SIMD()
        for (std::size_t j = 0; j < cols; ++j) o[j] = act::tanh_safe(p[j] + bias[j]);
    }
}
LOGDS_CLONES void gelu_bias_range(float* pre, const float* bias, float* y, float* t, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        float* p = pre + r * cols;
        float* o = y + r * cols;
        float* tt = t + r * cols;
LOGDS_OMP_SIMD()
        for (std::size_t j = 0; j < cols; ++j) {
            const float z = p[j] + bias[j];
            p[j] = z;
            const float ti = act::gelu_tanh(z);
            tt[j] = ti;
            o[j] = act::gelu_value(z, ti);
        }
    }
}
LOGDS_CLONES void col_sum_range(const float* x, float* out, std::size_t rows, std::size_t cols, std::size_t c0, std::size_t c1) {
    for (std::size_t j = c0; j < c1; ++j) out[j] = 0.f;
    for (std::size_t i = 0; i < rows; ++i) {
        const float* row = x + i * cols;
LOGDS_OMP_SIMD()
        for (std::size_t j = c0; j < c1; ++j) out[j] += row[j];
    }
}

}  // namespace logds::AGREE::simd
