// case_features.cpp - see case_features.hpp. The definitions moved here from tune.cpp (they were computed inline while writing the table); the table and the decision now share this one function.
#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/case_features.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <set>
#include <unordered_map>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/dense/dense_simd.hpp"
#include "logds/AGREE/hw/machine.hpp"
namespace logds::AGREE::coo::routes {
namespace {
// live-row counts are a pass with a sort over the sparse operand: kept per tensor pattern (the O(1) fingerprint of Coo::pattern_hash, nnz, dims, kept axes), so a repeated query (a training loop) pays it once
struct LiveCache { logds::sync::Mutex mu; std::unordered_map<std::string, double> m; };
struct LiveCacheN { logds::sync::Mutex mu; std::unordered_map<std::uint64_t, double> m; };   // the same, keyed by a number (the decision path builds no string)
LiveCacheN& live_cache_n() { static LiveCacheN c; return c; }
constexpr const char* kCFNames[kCFCount] = {"nnz", "nA", "nB", "cA", "cB", "N", "nnzN", "out_cells", "out_far", "dflops", "anumel", "bwd", "nsp", "nde", "opat", "pat_nnz", "pat_work.real", "q.nops", "q.nlabels", "q.ncontr", "q.out_rank", "q.nbatch", "q.nrep", "q.id", "k.real", "nsh.real", "tcells.real", "red.real", "ws_cells.real", "live.real", "liveN.real", "rowsNZ.real", "P4.real", "H2.real", "pat_ratio", "pat_rows",
    "q.s0", "q.z0", "q.nc0", "q.cl0", "q.ct0", "q.in0", "q.ord0", "q.s1", "q.z1", "q.nc1", "q.cl1", "q.ct1", "q.in1", "q.ord1", "q.s2", "q.z2", "q.nc2", "q.cl2", "q.ct2", "q.in2", "q.ord2", "q.c2", "q.big"};
inline void fnv(std::uint64_t& h, std::uint64_t x) { h ^= x; h *= 1099511628211ull; }
LiveCache& live_cache() { static LiveCache c; return c; }
}  // namespace

CaseFeatures case_features(const Equation& E, const std::vector<Arg>& args, bool statistics) {
    CaseFeatures R;
    auto put = [&](const std::string& k, double v, int avail) { R[k] = CaseFeat{v, avail}; };
    const std::string t(E.text.data(), E.text_len);
    const auto arrow = t.find("->");
    const std::string outl = arrow == std::string::npos ? "" : t.substr(arrow + 2);
    std::vector<std::string> labs;
    { std::size_t pp = 0; const std::string in = t.substr(0, arrow == std::string::npos ? t.size() : arrow);
      while (pp <= in.size()) { const auto q = in.find(',', pp); labs.push_back(in.substr(pp, q == std::string::npos ? q : q - pp)); if (q == std::string::npos) break; pp = q + 1; } }
    auto dimsof = [&](std::size_t q) -> const Dims& { return args[q].sparse ? args[q].sparse->dims : args[q].dense_dims; };
    std::map<char, double> ext;
    for (std::size_t q = 0; q < labs.size() && q < args.size(); ++q) { const Dims& d = dimsof(q); for (std::size_t i = 0; i < labs[q].size() && i < d.size(); ++i) ext[labs[q][i]] = std::max(ext[labs[q][i]], static_cast<double>(d[i])); }
    auto in_str = [](const std::string& s, char c) { return s.find(c) != std::string::npos; };

    // ---- operands: the TRUE number of non-zeros (nA, nB; a dense operand is scanned: avail 2) and the cell counts (cA, cB)
    // nnz: the entries of the operands stored sparse; when none is stored sparse, the true non-zeros of the first operand (the one a sparse algorithm would read as its sparse input): one column, one meaning.
    double nnz_all = 0, nA = 0, nB = 0, cA = 0, cB = 0; bool any_sp = false, nA_sparse = true, nB_sparse = true, nA_ok = true, nB_ok = true, nnz_ok = true;
    for (std::size_t q = 0; q < args.size(); ++q) {
        const Arg& x = args[q]; double nz = 0, ce = 1; bool ok = true;
        if (x.sparse) { nz = static_cast<double>(x.sparse->nnz()); nnz_all += nz; any_sp = true; for (auto d : x.sparse->dims) ce *= static_cast<double>(d); }
        else {
            for (auto d : x.dense_dims) ce *= static_cast<double>(d);
            if (x.dense && statistics) nz = static_cast<double>(dense_simd::count_nonzero(x.dense, static_cast<std::size_t>(ce))); else ok = false;   // Highway count
        }
        if (q == 0) { nA = nz; cA = ce; nA_sparse = x.sparse != nullptr; nA_ok = ok; }
        if (q == 1) { nB = nz; cB = ce; nB_sparse = x.sparse != nullptr; nB_ok = ok; }
    }
    if (!any_sp) { nnz_all = nA; nnz_ok = nA_ok; }
    std::size_t sp = 0; for (std::size_t q = 0; q < args.size(); ++q) if (args[q].sparse) { sp = q; break; }   // the first operand stored sparse, else the first operand
    double out_cells = 1; for (char c : outl) if (ext.count(c)) out_cells *= ext[c];
    double Nw = std::max(1.0, out_cells);
    if (sp < labs.size()) { Nw = 1; for (char c : outl) if (!in_str(labs[sp], c) && ext.count(c)) Nw *= ext[c]; }   // the free width the dense side adds to each sparse entry
    if (nnz_ok) put("nnz", nnz_all, any_sp ? 3 : 2);
    if (nA_ok) put("nA", nA, nA_sparse ? 3 : 2);
    if (nB_ok && args.size() > 1) put("nB", nB, nB_sparse ? 3 : 2);
    put("cA", cA, 3); put("cB", cB, 3); put("N", Nw, 3);
    if (nnz_ok) put("nnzN", nnz_all * Nw, any_sp ? 3 : 2);

    // ---- the output (fixed by the equation and the operand shapes)
    put("out_cells", out_cells, 3);
    put("out_far", std::max(0.0, out_cells - param("llc_cells")), 3);
    { Feat h; header_features(E, args, h); put("dflops", h.v[feature_id("dflops")], 3); put("anumel", h.v[feature_id("anumel")], 3);
      put("bwd", h.v[feature_id("bwd")], 3); put("nsp", h.v[feature_id("nsp")], 3); put("nde", h.v[feature_id("nde")], 3); put("opat", h.v[feature_id("opat")], 3); }
    { const Coo* pat = request_pattern(); double contracted = 1; for (auto& [c, e] : ext) if (!in_str(outl, c)) contracted *= e;
      put("pat_nnz", pat ? static_cast<double>(pat->nnz()) : 0.0, 3); put("pat_work.real", pat ? static_cast<double>(pat->nnz()) * contracted : 0.0, 3);
      put("pat_ratio", pat && out_cells > 0 ? static_cast<double>(pat->nnz()) / out_cells : 0.0, 3); put("pat_rows", pat && !pat->dims.empty() && pat->dims[0] > 0 ? static_cast<double>(pat->nnz()) / static_cast<double>(pat->dims[0]) : 0.0, 3); }   // exact work of the pattern-restricted contraction; the plain pat_work is the sddmm probe's own (its decomposition)

    // ---- the equation itself (route-independent): q.nops, q.nlabels, q.ncontr, q.out_rank, q.nbatch, q.nrep, q.id (hash of the equation with its labels renamed by first appearance)
    {   std::set<char> distinct; int nrep = 0, nbatch = 0, ncontr = 0;
        for (auto& l : labs) { std::set<char> own; for (char c : l) { if (!own.insert(c).second) ++nrep; distinct.insert(c); } }
        for (char c : distinct) { int n = 0; for (auto& l : labs) if (in_str(l, c)) ++n; if (!in_str(outl, c)) ++ncontr; else if (n >= 2) ++nbatch; }
        std::map<char, char> ren; auto rn = [&](char c) { auto it = ren.find(c); if (it == ren.end()) it = ren.emplace(c, static_cast<char>('a' + ren.size())).first; return it->second; };
        std::string canon_eq; for (auto& l : labs) { for (char c : l) canon_eq += rn(c); canon_eq += ','; } canon_eq += "->"; for (char c : outl) canon_eq += rn(c);
        std::uint64_t h = 1469598103934665603ull; for (char c : canon_eq) { h ^= static_cast<unsigned char>(c); h *= 1099511628211ull; }
        put("q.nops", static_cast<double>(labs.size()), 3); put("q.nlabels", static_cast<double>(distinct.size()), 3); put("q.ncontr", ncontr, 3);
        put("q.out_rank", static_cast<double>(outl.size()), 3); put("q.nbatch", nbatch, 3); put("q.nrep", nrep, 3); put("q.id", static_cast<double>(h & ((1ull << 52) - 1)), 3);
    }
    // ---- the layout of the first three operands (see case_features.hpp): what the aggregated counts above cannot tell apart, e.g. the two gradients of ab,cd->abcd (abcd,cd->ab contracts the trailing axes
    // of the upstream gradient, abcd,ab->cd its leading ones: same counts, different routes win)
    {   double cbig = -1, c2 = 0; int big = 0;
        for (std::size_t k = 0; k < 3; ++k) {
            double s = 0, z = 0, nc = 0, cl = 0, ct = 0, inr = 0, ord = 0;
            if (k < args.size() && k < labs.size()) {
                const Dims& d = dimsof(k); const std::string& l = labs[k]; const std::size_t r = std::min(l.size(), d.size());
                double ce = 1; for (auto e : d) ce *= static_cast<double>(e);
                s = args[k].sparse ? 1.0 : 0.0; z = args[k].sparse ? static_cast<double>(args[k].sparse->nnz()) : ce; inr = 1; ord = 1;
                for (std::size_t a = 0; a < r; ++a) if (!in_str(outl, l[a])) nc += 1;
                for (std::size_t a = 0; a < r && !in_str(outl, l[a]); ++a) cl += 1;
                for (std::size_t a = r; a > 0 && !in_str(outl, l[a - 1]); --a) { ct += 1; inr *= static_cast<double>(d[a - 1]); }
                std::size_t last = 0; bool first = true;
                for (std::size_t a = 0; a < r; ++a) { const auto pos = outl.find(l[a]); if (pos == std::string::npos) continue; if (!first && pos <= last) ord = 0; last = pos; first = false; }
                if (ce > cbig) { cbig = ce; big = static_cast<int>(k); }
                if (k == 2) c2 = ce;
            }
            const std::string x = std::to_string(k);
            put("q.s" + x, s, 3); put("q.z" + x, z, 3); put("q.nc" + x, nc, 3); put("q.cl" + x, cl, 3); put("q.ct" + x, ct, 3); put("q.in" + x, inr, 3); put("q.ord" + x, ord, 3);
        }
        put("q.c2", c2, 3); put("q.big", big, 3);
    }
    // ---- star-shaped statistics from the equation and the operands
    {   double nsh = 1, tcells = 0, red = 0; std::set<char> sh_l;
        for (std::size_t q = 0; q < labs.size(); ++q) for (char c : labs[q]) { int n = 0; for (auto& l : labs) if (in_str(l, c)) ++n; if (n > 1) sh_l.insert(c); }
        for (char c : sh_l) nsh *= ext[c];
        for (std::size_t q = 0; q < args.size(); ++q) if (args[q].sparse) { tcells += static_cast<double>(args[q].sparse->numel()); red += nsh * (1.0 - std::exp(-static_cast<double>(args[q].sparse->nnz()) / nsh)); }
        put("k.real", static_cast<double>(args.size()), 3); put("nsh.real", nsh, 3); put("tcells.real", tcells, 3); put("red.real", red, 3);
    }
    // ---- statistics of the first sparse (else first) operand against the output labels: live rows, page counts, workspace
    if (sp < labs.size() && labs.size() == args.size()) {
        const std::string& ls = labs[sp]; const Dims& dm = dimsof(sp);
        double Zn = 1, Nc = 1, Cw = 1; std::set<char> seen;
        for (char c : outl) if (!in_str(ls, c) && ext.count(c)) Zn *= ext[c];
        for (std::size_t q = 0; q < labs.size(); ++q) for (char c : labs[q]) if (seen.insert(c).second && !in_str(outl, c) && !in_str(ls, c)) Nc *= ext[c];
        for (char c : ls) if (in_str(outl, c)) { bool other = false; for (std::size_t q = 0; q < labs.size(); ++q) if (q != sp && in_str(labs[q], c)) other = true; if (!other) Cw *= ext[c]; }
        put("ws_cells.real", Cw * Zn, 3);
        if (statistics) {
            double live = 1; bool live_ok = true;
            std::vector<std::size_t> keep; for (std::size_t q = 0; q < ls.size() && q < dm.size(); ++q) if (in_str(outl, ls[q])) keep.push_back(q);
            if (args[sp].sparse) {
                const Coo& S = *args[sp].sparse;
                if (S.nnz() > 60000000ull) live_ok = false;
                else {   // distinct projections of the sparse operand's entries on its axes that appear in the output
                    std::string ck = std::to_string(S.pattern_hash()) + ':' + std::to_string(S.nnz()); for (auto d : dm) ck += ',' + std::to_string(d); ck += '|'; for (std::size_t q : keep) ck += std::to_string(q) + ',';
                    bool hit = false;
                    { LiveCache& lc = live_cache(); logds::sync::Guard<logds::sync::Mutex> lk(lc.mu); const auto it = lc.m.find(ck); if (it != lc.m.end()) { live = it->second; hit = true; } }
                    if (!hit) {
                    std::vector<std::uint64_t> stride(dm.size(), 1); for (std::size_t q = dm.size(); q-- > 1;) stride[q - 1] = stride[q] * static_cast<std::uint64_t>(dm[q]);
                    std::vector<std::uint64_t> pk; pk.reserve(S.nnz());
                    for (std::size_t i = 0; i < S.nnz(); ++i) { const std::uint64_t k = S.original_key(i); std::uint64_t pr = 0; for (std::size_t q : keep) pr = pr * static_cast<std::uint64_t>(dm[q]) + (k / stride[q]) % static_cast<std::uint64_t>(dm[q]); pk.push_back(pr); }
                    std::sort(pk.begin(), pk.end()); live = static_cast<double>(std::unique(pk.begin(), pk.end()) - pk.begin());
                    LiveCache& lc = live_cache(); logds::sync::Guard<logds::sync::Mutex> lk(lc.mu); if (lc.m.size() > 256) lc.m.clear(); lc.m[ck] = live;
                    }
                }
            } else { for (std::size_t q : keep) live *= static_cast<double>(dm[q]); }
            if (live_ok) {
                const double P = std::max(1.0, out_cells * 4.0 / 4096.0), H = std::max(1.0, P / 512.0), P4 = P * (1.0 - std::exp(-live / P)), H2 = H * (1.0 - std::exp(-live / H));
                put("live.real", live, 2); put("liveN.real", live * Zn, 2); put("rowsNZ.real", live * Nc * Zn, 2); put("P4.real", P4, 2); put("H2.real", H2, 2);
                std::map<std::string, double> fm = {{"P4", P4}, {"H2", H2}}; derive(fm); put("case.touch", fm["touch"], 6);
            }
        }
    }
    return R;
}

const std::vector<std::string>& tree_feature_names() {
    static const std::vector<std::string> v = {"nnz", "nA", "nB", "cA", "cB", "out_cells", "out_far", "dflops", "anumel", "pat_nnz", "pat_work.real", "bwd", "nsp", "nde", "opat",
        "q.nops", "q.nlabels", "q.ncontr", "q.out_rank", "q.nbatch", "q.nrep", "k.real", "nsh.real", "tcells.real", "red.real", "ws_cells.real",
        "live.real", "liveN.real", "rowsNZ.real", "P4.real", "H2.real"};
    return v;
}

}  // namespace logds::AGREE::coo::routes

namespace logds::AGREE::coo::routes {
const char* case_feature_name(int id) noexcept { return id >= 0 && id < kCFCount ? kCFNames[id] : ""; }
int case_feature_id(const std::string& name) noexcept { for (int i = 0; i < kCFCount; ++i) if (name == kCFNames[i]) return i; return -1; }
CaseFeatures to_map(const CaseFeatArr& a) { CaseFeatures m; for (int i = 0; i < kCFCount; ++i) if (a.has(i)) m[kCFNames[i]] = CaseFeat{a.v[i], a.avail[i]}; return m; }

// The numeric twin of case_features(): the same values from the equation's label ids and masks (Equation::lab / in_mask / out_mask), fixed arrays, no string, no map, no allocation (the data pass for the live rows is
// cached under a numeric key). The map form stays the complete reference; the two are compared by `tune_routes features-check` and the tests.
bool case_features_fast(const Equation& E, const std::vector<Arg>& args, bool statistics, CaseFeatArr& R) {
    if (!E.valid) return false;
    R.present = 0;
    auto put = [&](int id, double v, int av) { R.v[id] = v; R.avail[id] = static_cast<unsigned char>(av); R.present |= 1ull << id; };
    const std::size_t nin = E.nin;
    auto dimsof = [&](std::size_t q) -> const Dims& { return args[q].sparse ? args[q].sparse->dims : args[q].dense_dims; };
    double ext[kEqMaxLabels]; bool has_ext[kEqMaxLabels];
    for (int l = 0; l < kEqMaxLabels; ++l) { ext[l] = 0; has_ext[l] = false; }
    for (std::size_t q = 0; q < nin && q < args.size(); ++q) { const Dims& d = dimsof(q); for (std::size_t a = 0; a < E.rank[q] && a < d.size(); ++a) { const int l = E.lab[q][a]; ext[l] = std::max(ext[l], static_cast<double>(d[a])); has_ext[l] = true; } }
    double nnz_all = 0, nA = 0, nB = 0, cA = 0, cB = 0; bool any_sp = false, nA_sparse = true, nB_sparse = true, nA_ok = true, nB_ok = true, nnz_ok = true;
    for (std::size_t q = 0; q < args.size(); ++q) {
        const Arg& x = args[q]; double nz = 0, ce = 1; bool ok = true;
        if (x.sparse) { nz = static_cast<double>(x.sparse->nnz()); nnz_all += nz; any_sp = true; for (auto d : x.sparse->dims) ce *= static_cast<double>(d); }
        else {
            for (auto d : x.dense_dims) ce *= static_cast<double>(d);
            if (x.dense && statistics) nz = static_cast<double>(dense_simd::count_nonzero(x.dense, static_cast<std::size_t>(ce))); else ok = false;
        }
        if (q == 0) { nA = nz; cA = ce; nA_sparse = x.sparse != nullptr; nA_ok = ok; }
        if (q == 1) { nB = nz; cB = ce; nB_sparse = x.sparse != nullptr; nB_ok = ok; }
    }
    if (!any_sp) { nnz_all = nA; nnz_ok = nA_ok; }
    std::size_t sp = 0; for (std::size_t q = 0; q < args.size(); ++q) if (args[q].sparse) { sp = q; break; }
    double out_cells = 1; for (int i = 0; i < E.nout; ++i) if (has_ext[E.out[i]]) out_cells *= ext[E.out[i]];
    double Nw = std::max(1.0, out_cells);
    if (sp < nin) { Nw = 1; for (int i = 0; i < E.nout; ++i) { const int l = E.out[i]; if (!E.in(static_cast<int>(sp), l) && has_ext[l]) Nw *= ext[l]; } }
    if (nnz_ok) put(kNnz, nnz_all, any_sp ? 3 : 2);
    if (nA_ok) put(kNA, nA, nA_sparse ? 3 : 2);
    if (nB_ok && args.size() > 1) put(kNB, nB, nB_sparse ? 3 : 2);
    put(kCA, cA, 3); put(kCB, cB, 3); put(kN, Nw, 3);
    if (nnz_ok) put(kNnzN, nnz_all * Nw, any_sp ? 3 : 2);
    put(kOutCells, out_cells, 3);
    put(kOutFar, std::max(0.0, out_cells - llc_cells_cached()), 3);
    { static const int i_df = feature_id("dflops"), i_an = feature_id("anumel"), i_bw = feature_id("bwd"), i_ns = feature_id("nsp"), i_nd = feature_id("nde"), i_op = feature_id("opat");
      Feat h; header_features(E, args, h);
      put(kDflops, h.v[i_df], 3); put(kAnumel, h.v[i_an], 3); put(kBwd, h.v[i_bw], 3); put(kNsp, h.v[i_ns], 3); put(kNde, h.v[i_nd], 3); put(kOpat, h.v[i_op], 3); }
    { const Coo* pat = request_pattern(); double contracted = 1; for (int l = 0; l < E.nlab; ++l) if (has_ext[l] && !E.kept(l)) contracted *= ext[l];
      put(kPatNnz, pat ? static_cast<double>(pat->nnz()) : 0.0, 3); put(kPatWorkReal, pat ? static_cast<double>(pat->nnz()) * contracted : 0.0, 3);
      put(kPatRatio, pat && out_cells > 0 ? static_cast<double>(pat->nnz()) / out_cells : 0.0, 3); put(kPatRows, pat && !pat->dims.empty() && pat->dims[0] > 0 ? static_cast<double>(pat->nnz()) / static_cast<double>(pat->dims[0]) : 0.0, 3); }
    {   std::uint64_t distinct = 0; for (std::size_t q = 0; q < nin; ++q) distinct |= E.in_mask[q];
        int nrep = 0, nbatch = 0, ncontr = 0;
        for (std::size_t q = 0; q < nin; ++q) { std::uint64_t own = 0; for (int a = 0; a < E.rank[q]; ++a) { const std::uint64_t b = 1ull << E.lab[q][a]; if (own & b) ++nrep; own |= b; } }
        int nd = 0; for (int l = 0; l < kEqMaxLabels; ++l) if ((distinct >> l) & 1u) { ++nd; int n = 0; for (std::size_t q = 0; q < nin; ++q) if (E.in(static_cast<int>(q), l)) ++n; if (!E.kept(l)) ++ncontr; else if (n >= 2) ++nbatch; }
        int ren[kEqMaxLabels]; for (int& r : ren) r = -1; int nren = 0; std::uint64_t h = 1469598103934665603ull;
        auto rn = [&](int l) { if (ren[l] < 0) ren[l] = nren++; return 'a' + ren[l]; };
        for (std::size_t q = 0; q < nin; ++q) { for (int a = 0; a < E.rank[q]; ++a) fnv(h, static_cast<unsigned char>(rn(E.lab[q][a]))); fnv(h, static_cast<unsigned char>(',')); }
        fnv(h, static_cast<unsigned char>('-')); fnv(h, static_cast<unsigned char>('>')); for (int i = 0; i < E.nout; ++i) fnv(h, static_cast<unsigned char>(rn(E.out[i])));
        put(kQNops, static_cast<double>(nin), 3); put(kQNlabels, nd, 3); put(kQNcontr, ncontr, 3); put(kQOutRank, E.nout, 3); put(kQNbatch, nbatch, 3); put(kQNrep, nrep, 3); put(kQId, static_cast<double>(h & ((1ull << 52) - 1)), 3);
    }
    {   double cbig = -1, c2 = 0; int big = 0;
        auto out_pos = [&](int l) { for (int i = 0; i < E.nout; ++i) if (E.out[i] == l) return i; return -1; };
        for (std::size_t k = 0; k < 3; ++k) {
            double s = 0, z = 0, nc = 0, cl = 0, ct = 0, inr = 0, ord = 0;
            if (k < args.size() && k < nin) {
                const Dims& d = dimsof(k); const std::size_t r = std::min(static_cast<std::size_t>(E.rank[k]), d.size());
                double ce = 1; for (auto e : d) ce *= static_cast<double>(e);
                s = args[k].sparse ? 1.0 : 0.0; z = args[k].sparse ? static_cast<double>(args[k].sparse->nnz()) : ce; inr = 1; ord = 1;
                for (std::size_t a = 0; a < r; ++a) if (!E.kept(E.lab[k][a])) nc += 1;
                for (std::size_t a = 0; a < r && !E.kept(E.lab[k][a]); ++a) cl += 1;
                for (std::size_t a = r; a > 0 && !E.kept(E.lab[k][a - 1]); --a) { ct += 1; inr *= static_cast<double>(d[a - 1]); }
                int last = 0; bool first = true;
                for (std::size_t a = 0; a < r; ++a) { const int pos = out_pos(E.lab[k][a]); if (pos < 0) continue; if (!first && pos <= last) ord = 0; last = pos; first = false; }
                if (ce > cbig) { cbig = ce; big = static_cast<int>(k); }
                if (k == 2) c2 = ce;
            }
            const int b = kQS0 + static_cast<int>(k) * (kQS1 - kQS0);
            put(b, s, 3); put(b + 1, z, 3); put(b + 2, nc, 3); put(b + 3, cl, 3); put(b + 4, ct, 3); put(b + 5, inr, 3); put(b + 6, ord, 3);
        }
        put(kQC2, c2, 3); put(kQBig, big, 3);
    }
    {   double nsh = 1, tcells = 0, red = 0;
        for (int l = 0; l < kEqMaxLabels; ++l) { int n = 0; for (std::size_t q = 0; q < nin; ++q) if (E.in(static_cast<int>(q), l)) ++n; if (n > 1) nsh *= ext[l]; }
        for (std::size_t q = 0; q < args.size(); ++q) if (args[q].sparse) { tcells += static_cast<double>(args[q].sparse->numel()); red += nsh * (1.0 - std::exp(-static_cast<double>(args[q].sparse->nnz()) / nsh)); }
        put(kKReal, static_cast<double>(args.size()), 3); put(kNshReal, nsh, 3); put(kTcellsReal, tcells, 3); put(kRedReal, red, 3);
    }
    if (sp < nin && nin == args.size()) {
        const int isp = static_cast<int>(sp); const Dims& dm = dimsof(sp);
        double Zn = 1, Nc = 1, Cw = 1;
        for (int i = 0; i < E.nout; ++i) { const int l = E.out[i]; if (!E.in(isp, l) && has_ext[l]) Zn *= ext[l]; }
        for (int l = 0; l < kEqMaxLabels; ++l) { bool any = false; for (std::size_t q = 0; q < nin; ++q) if (E.in(static_cast<int>(q), l)) any = true; if (any && !E.kept(l) && !E.in(isp, l)) Nc *= ext[l]; }
        for (int a = 0; a < E.rank[sp]; ++a) { const int l = E.lab[sp][a]; if (E.kept(l)) { bool other = false; for (std::size_t q = 0; q < nin; ++q) if (q != sp && E.in(static_cast<int>(q), l)) other = true; if (!other) Cw *= ext[l]; } }
        put(kWsCellsReal, Cw * Zn, 3);
        if (statistics) {
            double live = 1; bool live_ok = true;
            int keep[kEqMaxRank]; int nk = 0; for (int q = 0; q < E.rank[sp] && static_cast<std::size_t>(q) < dm.size(); ++q) if (E.kept(E.lab[sp][q])) keep[nk++] = q;
            if (args[sp].sparse) {
                const Coo& S = *args[sp].sparse;
                if (S.nnz() > 60000000ull) live_ok = false;
                else {
                    std::uint64_t ck = 1469598103934665603ull; fnv(ck, S.pattern_hash()); fnv(ck, S.nnz()); for (auto d : dm) fnv(ck, static_cast<std::uint64_t>(d)); fnv(ck, 0xFFFF); for (int i = 0; i < nk; ++i) fnv(ck, static_cast<std::uint64_t>(keep[i]));
                    bool hit = false;
                    { LiveCacheN& lc = live_cache_n(); logds::sync::Guard<logds::sync::Mutex> lk(lc.mu); const auto it = lc.m.find(ck); if (it != lc.m.end()) { live = it->second; hit = true; } }
                    if (!hit) {
                        std::vector<std::uint64_t> stride(dm.size(), 1); for (std::size_t q = dm.size(); q-- > 1;) stride[q - 1] = stride[q] * static_cast<std::uint64_t>(dm[q]);
                        std::vector<std::uint64_t> pk; pk.reserve(S.nnz());
                        for (std::size_t i = 0; i < S.nnz(); ++i) { const std::uint64_t k = S.original_key(i); std::uint64_t pr = 0; for (int j = 0; j < nk; ++j) { const std::size_t q = static_cast<std::size_t>(keep[j]); pr = pr * static_cast<std::uint64_t>(dm[q]) + (k / stride[q]) % static_cast<std::uint64_t>(dm[q]); } pk.push_back(pr); }
                        std::sort(pk.begin(), pk.end()); live = static_cast<double>(std::unique(pk.begin(), pk.end()) - pk.begin());
                        LiveCacheN& lc = live_cache_n(); logds::sync::Guard<logds::sync::Mutex> lk(lc.mu); if (lc.m.size() > 256) lc.m.clear(); lc.m[ck] = live;
                    }
                }
            } else { for (int i = 0; i < nk; ++i) live *= static_cast<double>(dm[static_cast<std::size_t>(keep[i])]); }
            if (live_ok) {
                const double P = std::max(1.0, out_cells * 4.0 / 4096.0), H = std::max(1.0, P / 512.0), P4 = P * (1.0 - std::exp(-live / P)), H2 = H * (1.0 - std::exp(-live / H));
                put(kLiveReal, live, 2); put(kLiveNReal, live * Zn, 2); put(kRowsNZReal, live * Nc * Zn, 2); put(kP4Real, P4, 2); put(kH2Real, H2, 2);
            }
        }
    }
    return true;
}
}  // namespace logds::AGREE::coo::routes
