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

inline constexpr int kEqMaxOps = 8, kEqMaxRank = 16, kEqMaxLabels = 52, kEqMaxText = 191;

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
    std::uint32_t id = 0;                      // interned id of the TEXT (0 = not interned, e.g. a constexpr value); two spellings of one structure have different ids
    std::uint32_t cid = 0;                     // interned id of the CANONICAL form (0 = not interned): the same for every renaming of the letters, see same_structure
    std::uint64_t skey = 0;                    // structure_hash(*this), set when the equation is compiled (constexpr): name-free, positional
    std::uint8_t text_len = 0;
    std::array<char, kEqMaxText + 1> text{};   // the equation as given (interning compares against it)
    constexpr bool in(int k, int l) const { return (in_mask[static_cast<std::size_t>(k)] >> l) & 1u; }
    constexpr bool kept(int l) const { return (out_mask >> l) & 1u; }
};

// ---- the canonical (name-free, positional) form -----------------------------------------------------------------------------------------------------------------------------------------
// An equation is canonical once its letters are forgotten: label ids are numbered by first appearance, so the structure is (nin, ranks, label ids per axis, output label ids) - `chr` and `text` are only the
// spelling. `ab,bc->ac` and `ij,jk->ik` are the same structure; an IMPLICIT output is resolved to label ids at parse time (ASCII order of the letters), so it is part of the structure, not of the spelling.
// structure_hash is a 64-bit key of that form; same_structure is the exact test (the hash alone is never trusted as identity).
constexpr std::uint64_t structure_hash(const Equation& E) {
    std::uint64_t h = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t x) { h = (h ^ x) * 0x100000001B3ull; };
    mix(E.nin); for (std::size_t k = 0; k < E.nin; ++k) { mix(E.rank[k]); for (int a = 0; a < E.rank[k]; ++a) mix(E.lab[k][static_cast<std::size_t>(a)]); }
    mix(E.nout); for (int a = 0; a < E.nout; ++a) mix(E.out[static_cast<std::size_t>(a)]);
    return h;
}
constexpr bool same_structure(const Equation& A, const Equation& B) {
    if (A.nin != B.nin || A.nout != B.nout) return false;
    for (std::size_t k = 0; k < A.nin; ++k) { if (A.rank[k] != B.rank[k]) return false; for (int a = 0; a < A.rank[k]; ++a) if (A.lab[k][static_cast<std::size_t>(a)] != B.lab[k][static_cast<std::size_t>(a)]) return false; }
    for (int a = 0; a < A.nout; ++a) if (A.out[static_cast<std::size_t>(a)] != B.out[static_cast<std::size_t>(a)]) return false;
    return true;
}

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
    E.valid = true; E.skey = structure_hash(E);
    return E;
}
constexpr Equation operator""_eq(const char* p, std::size_t n) { return parse_equation(std::string_view(p, n)); }

// A sub-contraction synthesised by a kernel from label IDS of a parent equation (no text is parsed or compared): operand label lists + output labels -> a new, non-interned Equation whose
// letters are the parent's (text is rendered into the Equation's own buffer, no allocation; it is what the dense einsum engine keys its programs on). false: not representable.
struct LabelList { const std::uint8_t* v = nullptr; int n = 0; };
inline bool derive_equation(const Equation& parent, std::span<const LabelList> ins, LabelList out, Equation& R) {
    R = Equation{};
    if (ins.size() > static_cast<std::size_t>(kEqMaxOps) || ins.empty()) return false;
    std::array<std::uint8_t, kEqMaxLabels> nid{}; for (auto& x : nid) x = 255;
    std::size_t t = 0;
    const auto put = [&](char c) { if (t >= static_cast<std::size_t>(kEqMaxText)) return false; R.text[t++] = c; return true; };
    for (std::size_t k = 0; k < ins.size(); ++k) {
        if (k && !put(',')) return false;
        if (ins[k].n > kEqMaxRank) return false;
        for (int a = 0; a < ins[k].n; ++a) {
            const int pl = ins[k].v[a];
            if (nid[static_cast<std::size_t>(pl)] == 255) { nid[static_cast<std::size_t>(pl)] = R.nlab; R.chr[R.nlab] = parent.chr[static_cast<std::size_t>(pl)]; ++R.nlab; }
            const int l = nid[static_cast<std::size_t>(pl)];
            if (!put(R.chr[static_cast<std::size_t>(l)])) return false;
            if ((R.in_mask[k] >> l) & 1u) R.has_repeat = true;
            R.lab[k][R.rank[k]++] = static_cast<std::uint8_t>(l); R.in_mask[k] |= std::uint64_t{1} << l;
        }
    }
    if (!put('-') || !put('>') || out.n > kEqMaxRank) return false;
    for (int a = 0; a < out.n; ++a) {
        const int l = nid[out.v[a]]; if (l == 255) return false;   // an output label no input has
        if (!put(R.chr[static_cast<std::size_t>(l)])) return false;
        if ((R.out_mask >> l) & 1u) R.has_repeat = true;
        R.out[R.nout++] = static_cast<std::uint8_t>(l); R.out_mask |= std::uint64_t{1} << l;
    }
    R.nin = static_cast<std::uint8_t>(ins.size()); R.text_len = static_cast<std::uint8_t>(t); R.valid = true; R.skey = structure_hash(R);
    return true;
}
// an ordered label list (ids of a compiled equation) with its mask: kernels build intermediate label orders with it instead of strings
struct LabSeq {
    std::array<std::uint8_t, kEqMaxLabels> v{}; int n = 0; std::uint64_t mask = 0;
    void add(int l) { v[static_cast<std::size_t>(n++)] = static_cast<std::uint8_t>(l); mask |= std::uint64_t{1} << l; }
    bool has(int l) const { return (mask >> l) & 1u; }
    int find(int l) const { for (int i = 0; i < n; ++i) if (v[static_cast<std::size_t>(i)] == l) return i; return -1; }
    LabelList list() const { return {v.data(), n}; }
};
inline LabSeq labels_of_operand(const Equation& E, std::size_t k) { LabSeq L; for (int a = 0; a < E.rank[k]; ++a) L.add(E.lab[k][static_cast<std::size_t>(a)]); return L; }
inline LabSeq labels_of_output(const Equation& E) { LabSeq L; for (int a = 0; a < E.nout; ++a) L.add(E.out[static_cast<std::size_t>(a)]); return L; }
// intern a derived Equation (the text it carries is the key): the interned copy has a stable address, an id (of the text) and a cid (of the canonical form: every spelling of one structure shares it), and is what routes / caches hold
const Equation* compile_equation(std::string_view text);
inline const Equation* intern_equation(const Equation& R) { return compile_equation(std::string_view(R.text.data(), R.text_len)); }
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
