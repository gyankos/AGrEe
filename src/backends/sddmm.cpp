// sddmm.cpp - einsum restricted to a sparse pattern (see sddmm.hpp). Per stored cell the output coordinates fix a base offset in every operand; the contracted labels are walked
// with per-operand strides. The common shape, two operands that share ONE contracted label which is contiguous in both (g[i,n] D[k,n]), goes to a Highway dot-product kernel.
#include "logds/AGREE/backends/sddmm.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include "logds/AGREE/backends/sddmm_simd.hpp"
namespace logds::AGREE::coo {
namespace {
struct Parsed { std::vector<std::string> in; std::string out; };
Parsed parse(std::string_view eq) {
    Parsed p; const auto arrow = eq.find("->");
    if (arrow == std::string_view::npos) throw std::invalid_argument("einsum_at_pattern: an explicit '->' output is required");
    p.out = std::string(eq.substr(arrow + 2)); std::string cur;
    for (char c : eq.substr(0, arrow)) { if (c == ',') { p.in.push_back(cur); cur.clear(); } else if (c != ' ') cur += c; }
    p.in.push_back(cur);
    return p;
}
}  // namespace

NdVec einsum_at_pattern(std::string_view equation, const std::vector<NdVec>& ops, const Coo& pattern) {
    const Parsed P = parse(equation);
    if (P.in.size() != ops.size()) throw std::invalid_argument("einsum_at_pattern: operand count does not match the equation");
    const std::size_t K = ops.size(), R = P.out.size();
    if (K >= 3) {   // decompose: contract the dense operands into one dense intermediate T first, then one binary pattern product (SDDMM) with the remaining "carrier" operand
        std::size_t best = 0; double best_cost = 1e300; std::string best_t;
        for (std::size_t c = 0; c < K; ++c) {
            std::string tl;                                       // labels of T: carried by the others and needed later (output or carrier)
            for (std::size_t k = 0; k < K; ++k) if (k != c) for (char ch : P.in[k]) if (tl.find(ch) == std::string::npos && (P.out.find(ch) != std::string::npos || P.in[c].find(ch) != std::string::npos)) tl += ch;
            // contracted label (carrier and T, not output) goes LAST in T so the binary stage reads it contiguously; output labels keep their output order
            std::string ord; for (char ch : P.out) if (tl.find(ch) != std::string::npos) ord += ch;
            for (char ch : tl) if (ord.find(ch) == std::string::npos) ord += ch;
            double sz = 1; std::vector<std::int64_t> e;
            for (char ch : ord) for (std::size_t k = 0; k < K; ++k) { const auto pos = P.in[k].find(ch); if (k != c && pos != std::string::npos) { sz *= static_cast<double>(ops[k].shape()[pos]); break; } }
            if (sz < best_cost) { best_cost = sz; best = c; best_t = ord; }
        }
        std::string eq_t; std::vector<NdVec> others;
        for (std::size_t k = 0; k < K; ++k) if (k != best) { if (!others.empty()) eq_t += ','; eq_t += P.in[k]; others.push_back(ops[k]); }
        const NdVec T = NdVec::einsum(eq_t + "->" + best_t, others);
        return einsum_at_pattern(P.in[best] + "," + best_t + "->" + P.out, {ops[best], T}, pattern);
    }
    if (pattern.dims.size() != R) throw std::invalid_argument("einsum_at_pattern: pattern rank does not match the output labels");
    std::string labels = P.out;                                  // output labels first, then the contracted ones
    std::vector<std::int64_t> ext(R); for (std::size_t a = 0; a < R; ++a) ext[a] = pattern.dims[a];
    for (std::size_t k = 0; k < K; ++k) {
        if (P.in[k].size() != ops[k].shape().size()) throw std::invalid_argument("einsum_at_pattern: operand rank does not match its labels");
        for (std::size_t a = 0; a < P.in[k].size(); ++a) {
            const char c = P.in[k][a]; const std::int64_t e = ops[k].shape()[a];
            if (P.in[k].find(c) != a) throw std::invalid_argument("einsum_at_pattern: repeated labels inside one operand are not supported");
            const auto pos = labels.find(c);
            if (pos == std::string::npos) { labels += c; ext.push_back(e); }
            else if (ext[pos] != e) throw std::invalid_argument(std::string("einsum_at_pattern: extent mismatch on label ") + c);
        }
    }
    const std::size_t Lb = labels.size(), C = Lb - R;            // C contracted labels
    std::vector<std::vector<std::uint64_t>> stride(K, std::vector<std::uint64_t>(Lb, 0));   // 0 = the operand does not carry the label
    std::vector<std::vector<bool>> has(K, std::vector<bool>(Lb, false));
    for (std::size_t k = 0; k < K; ++k) {
        std::uint64_t s = 1;
        for (std::size_t a = P.in[k].size(); a-- > 0;) { const auto pos = labels.find(P.in[k][a]); stride[k][pos] = s; has[k][pos] = true; s *= static_cast<std::uint64_t>(ops[k].shape()[a]); }
    }
    IntShape oshape(pattern.dims.begin(), pattern.dims.end());
    NdVec result(oshape, 0.f);
    float* out = result.values().data();
    const std::size_t nnz = pattern.nnz();
    if (nnz == 0) return result;
    std::vector<const float*> base(K); for (std::size_t k = 0; k < K; ++k) base[k] = ops[k].values().data();
    // offsets of every stored cell in every operand (output-label part) and the flat output index
    std::vector<std::vector<std::uint64_t>> off(K, std::vector<std::uint64_t>(nnz));
    std::vector<std::uint64_t> flat(nnz);
    for (std::size_t e = 0; e < nnz; ++e) {
        std::uint64_t key = pattern.original_key(e); flat[e] = key;
        std::vector<std::uint64_t> o(K, 0);
        for (std::size_t a = R; a-- > 0;) {
            const std::uint64_t c = key % static_cast<std::uint64_t>(ext[a]); key /= static_cast<std::uint64_t>(ext[a]);
            for (std::size_t k = 0; k < K; ++k) o[k] += c * stride[k][a];
        }
        for (std::size_t k = 0; k < K; ++k) off[k][e] = o[k];
    }
    if (C == 0) {                                                // pure scatter of a product of elements
        for (std::size_t e = 0; e < nnz; ++e) { float v = 1.f; for (std::size_t k = 0; k < K; ++k) v *= base[k][off[k][e]]; out[flat[e]] = v; }
        return result;
    }
    if (K == 2 && C == 1 && stride[0][R] == 1 && stride[1][R] == 1) {   // g[.., n] D[.., n]: a dot product per stored cell
        std::vector<float> vals(nnz);
        sddmm_simd::dot_rows(off[0].data(), off[1].data(), nnz, base[0], base[1], static_cast<std::size_t>(ext[R]), vals.data());
        for (std::size_t e = 0; e < nnz; ++e) out[flat[e]] = vals[e];
        return result;
    }
    // general case: walk the contracted labels with an odometer; the innermost one is the label with most unit strides
    std::size_t inner = R; int best = -1;
    for (std::size_t l = R; l < Lb; ++l) { int u = 0; for (std::size_t k = 0; k < K; ++k) u += (stride[k][l] == 1); if (u > best) { best = u; inner = l; } }
    std::vector<std::size_t> outer; for (std::size_t l = R; l < Lb; ++l) if (l != inner) outer.push_back(l);
    const std::int64_t nin = ext[inner];
    std::vector<std::int64_t> idx(outer.size());
    for (std::size_t e = 0; e < nnz; ++e) {
        std::fill(idx.begin(), idx.end(), 0);
        std::vector<std::uint64_t> o(K); for (std::size_t k = 0; k < K; ++k) o[k] = off[k][e];
        float acc = 0.f;
        for (;;) {
            for (std::int64_t t = 0; t < nin; ++t) { float v = 1.f; for (std::size_t k = 0; k < K; ++k) v *= base[k][o[k] + static_cast<std::uint64_t>(t) * stride[k][inner]]; acc += v; }
            std::size_t j = outer.size();
            while (j-- > 0) {                                    // advance the odometer
                ++idx[j]; for (std::size_t k = 0; k < K; ++k) o[k] += stride[k][outer[j]];
                if (idx[j] < ext[outer[j]]) break;
                for (std::size_t k = 0; k < K; ++k) o[k] -= static_cast<std::uint64_t>(ext[outer[j]]) * stride[k][outer[j]];
                idx[j] = 0;
            }
            if (j == static_cast<std::size_t>(-1) || outer.empty()) break;
        }
        out[flat[e]] = acc;
    }
    return result;
}
}  // namespace logds::AGREE::coo
