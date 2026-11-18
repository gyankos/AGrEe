#pragma once
// equation.hpp - an einsum equation compiled ONCE into integers: label ids (0..nlab-1, first appearance), per-operand axis -> id tables, and 64-bit label masks. Nothing on the warm path
// touches a std::string: "is label c in operand k" is a bit test, the batch / M / K / N classification of a pair is three mask operations, and the planner caches are keyed by `id`.
//   * constexpr:  static_assert(parse_equation("ab,bc->ac").valid) and  constexpr auto kChain = "ab,by,yz->az"_eq;   - fixed equations are compiled at build time, the groundwork for a JIT
//                 that hardcodes a model's equations.
//   * runtime:    compile_equation(text) interns the equation (stable address, never freed) and returns it; a hit costs one FNV hash and one memcmp of <= 47 bytes, no allocation.
//   * semantics are those of the string planner: ASCII letters are labels (case sensitive), blanks are ignored, an implicit output is the labels that occur once, in ASCII order.
//     An equation the compiler cannot represent (non-letter, > 8 operands, rank > 16, > 52 labels, an output label no input has, text > 47 bytes) is `valid == false` and
//     compile_equation returns nullptr: the caller keeps the string path, which reports the error exactly as before.
#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace logds::AGREE::coo {

inline constexpr int kEqMaxOps = 8, kEqMaxRank = 16, kEqMaxLabels = 52, kEqMaxText = 47;

struct Equation {
    bool valid = false;
    bool has_repeat = false;                   // a label occurs twice inside one operand or inside the output (diagonals): pair classification refuses these
    std::uint8_t nin = 0, nlab = 0, nout = 0;
    std::array<std::uint8_t, kEqMaxOps> rank{};
    std::array<std::array<std::uint8_t, kEqMaxRank>, kEqMaxOps> lab{};   // lab[k][a] = id of the label on axis a of operand k
    std::array<std::uint8_t, kEqMaxRank> out{};
    std::array<std::uint64_t, kEqMaxOps> in_mask{};
    std::uint64_t out_mask = 0;
    std::array<char, kEqMaxLabels> chr{};      // id -> the letter
    std::uint32_t id = 0;                      // interned id (0 = not interned, e.g. a constexpr value)
    std::uint8_t text_len = 0;
    std::array<char, kEqMaxText + 1> text{};   // the equation as given (interning compares against it)
    constexpr bool in(int k, int l) const { return (in_mask[static_cast<std::size_t>(k)] >> l) & 1u; }
    constexpr bool kept(int l) const { return (out_mask >> l) & 1u; }
};

constexpr Equation parse_equation(std::string_view s) {
    Equation E;
    if (s.size() > static_cast<std::size_t>(kEqMaxText)) return E;
    for (std::size_t i = 0; i < s.size(); ++i) E.text[i] = s[i];
    E.text_len = static_cast<std::uint8_t>(s.size());
    std::array<std::uint8_t, 128> id_of{};
    for (auto& v : id_of) v = 255;
    std::array<int, kEqMaxLabels> count{};
    auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    int k = 0;
    bool in_out = false, seen_arrow = false;
    std::array<bool, kEqMaxLabels> out_seen{};
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == ' ') continue;
        if (c == '-') { if (in_out || i + 1 >= s.size() || s[i + 1] != '>') return E; seen_arrow = in_out = true; ++i; continue; }
        if (c == ',') { if (in_out || k + 1 >= kEqMaxOps) return E; ++k; continue; }
        if (!letter(c)) return E;
        const auto u = static_cast<unsigned char>(c);
        if (id_of[u] == 255) {
            if (in_out || E.nlab >= kEqMaxLabels) return E;   // an output label that no input has
            id_of[u] = E.nlab; E.chr[E.nlab] = c; ++E.nlab;
        }
        const int l = id_of[u];
        if (in_out) {
            if (E.nout >= kEqMaxRank) return E;
            if (out_seen[static_cast<std::size_t>(l)]) E.has_repeat = true;
            out_seen[static_cast<std::size_t>(l)] = true;
            E.out[E.nout++] = static_cast<std::uint8_t>(l); E.out_mask |= std::uint64_t{1} << l;
        } else {
            auto ks = static_cast<std::size_t>(k);
            if (E.rank[ks] >= kEqMaxRank) return E;
            if ((E.in_mask[ks] >> l) & 1u) E.has_repeat = true;
            E.lab[ks][E.rank[ks]++] = static_cast<std::uint8_t>(l); E.in_mask[ks] |= std::uint64_t{1} << l;
            ++count[static_cast<std::size_t>(l)];
        }
    }
    E.nin = static_cast<std::uint8_t>(k + 1);
    if (!seen_arrow) {   // implicit output: the labels that occur once, in ASCII order
        for (int pass = 0; pass < 128; ++pass) {
            const unsigned char ch = static_cast<unsigned char>(pass);
            if (id_of[ch] != 255 && count[id_of[ch]] == 1) { E.out[E.nout++] = id_of[ch]; E.out_mask |= std::uint64_t{1} << id_of[ch]; }
        }
    }
    E.valid = true;
    return E;
}
constexpr Equation operator""_eq(const char* p, std::size_t n) { return parse_equation(std::string_view(p, n)); }

// The interned equation for `text`, or nullptr when it cannot be compiled (the caller then keeps the string path).
const Equation* compile_equation(std::string_view text);

// ---- a pair of operands as a (batched) matrix product S[B,M,K] * D[B,K,N] -------------------------------------------------------------------------
// Classes of a label of the pair (s, d) with an optional third operand t (or -1):  batch = in both and needed afterwards (output or t);  K = in both and summed;
// M = only in S and needed;  N = only in D and needed.  A label nobody needs after the pair (a private sum of one operand) makes the pair unclassifiable.
// The axes must come in the order batch | M | K in S and batch | K | N in D (so the blocks are contiguous), with the same batch / K order in both.
struct PairCls {
    std::int64_t Bt = 1, M = 1, K = 1, N = 1;
    std::array<std::uint8_t, kEqMaxRank> b{}, m{}, k{}, n{};   // label ids per class, in axis order
    std::uint8_t nb = 0, nm = 0, nk = 0, nn = 0;
};
inline bool classify_pair(const Equation& E, int s, int d, int t, std::span<const std::int64_t> ds, std::span<const std::int64_t> dd, PairCls& R) {
    if (E.has_repeat) return false;
    const std::uint64_t ms = E.in_mask[static_cast<std::size_t>(s)], md = E.in_mask[static_cast<std::size_t>(d)];
    const std::uint64_t need = E.out_mask | (t >= 0 ? E.in_mask[static_cast<std::size_t>(t)] : 0);
    const int rs = E.rank[static_cast<std::size_t>(s)], rd = E.rank[static_cast<std::size_t>(d)];
    if (static_cast<int>(ds.size()) != rs || static_cast<int>(dd.size()) != rd) return false;
    R = PairCls{};
    int last = -1;   // S order: batch(0) < M(1) < K(2)
    for (int a = 0; a < rs; ++a) {
        const int l = E.lab[static_cast<std::size_t>(s)][static_cast<std::size_t>(a)];
        const bool both = (md >> l) & 1u, needed = (need >> l) & 1u;
        int c;
        if (both) c = needed ? 0 : 2; else if (needed) c = 1; else return false;
        if (c < last) return false;
        last = c;
        if (c == 0) { R.b[R.nb++] = static_cast<std::uint8_t>(l); R.Bt *= ds[static_cast<std::size_t>(a)]; }
        else if (c == 1) { R.m[R.nm++] = static_cast<std::uint8_t>(l); R.M *= ds[static_cast<std::size_t>(a)]; }
        else { R.k[R.nk++] = static_cast<std::uint8_t>(l); R.K *= ds[static_cast<std::size_t>(a)]; }
    }
    if (R.nk == 0) return false;
    last = -1;       // D order: batch(0) < K(1) < N(2)
    int ib = 0, ik = 0;
    for (int a = 0; a < rd; ++a) {
        const int l = E.lab[static_cast<std::size_t>(d)][static_cast<std::size_t>(a)];
        const bool both = (ms >> l) & 1u, needed = (need >> l) & 1u;
        int c;
        if (both) c = needed ? 0 : 1; else if (needed) c = 2; else return false;
        if (c < last) return false;
        last = c;
        if (c == 0) { if (ib >= R.nb || R.b[static_cast<std::size_t>(ib)] != l) return false; ++ib; }
        else if (c == 1) { if (ik >= R.nk || R.k[static_cast<std::size_t>(ik)] != l) return false; ++ik; }
        else { R.n[R.nn++] = static_cast<std::uint8_t>(l); R.N *= dd[static_cast<std::size_t>(a)]; }
    }
    if (ib != R.nb || ik != R.nk) return false;
    // equal extents of the batch and K labels in S and D
    for (int a = 0; a < rs; ++a) {
        const int l = E.lab[static_cast<std::size_t>(s)][static_cast<std::size_t>(a)];
        if (!((md >> l) & 1u)) continue;
        for (int e = 0; e < rd; ++e) if (E.lab[static_cast<std::size_t>(d)][static_cast<std::size_t>(e)] == l && dd[static_cast<std::size_t>(e)] != ds[static_cast<std::size_t>(a)]) return false;
    }
    return R.Bt > 0 && R.M > 0 && R.K > 0 && R.N > 0;
}
// the output of a TWO-operand pair must be batch | M | N, in this axis order
inline bool pair_out_matches(const Equation& E, const PairCls& R) {
    int a = 0;
    if (E.nout != R.nb + R.nm + R.nn) return false;
    for (int i = 0; i < R.nb; ++i) if (E.out[static_cast<std::size_t>(a++)] != R.b[static_cast<std::size_t>(i)]) return false;
    for (int i = 0; i < R.nm; ++i) if (E.out[static_cast<std::size_t>(a++)] != R.m[static_cast<std::size_t>(i)]) return false;
    for (int i = 0; i < R.nn; ++i) if (E.out[static_cast<std::size_t>(a++)] != R.n[static_cast<std::size_t>(i)]) return false;
    return true;
}

}  // namespace logds::AGREE::coo
