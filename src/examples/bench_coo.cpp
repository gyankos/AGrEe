// bench_coo.cpp - einsum on COO inputs (std storage and NumCpp-only storage) against the DENSE einsum, same workloads as bench_einsum.
//
//   bench_coo --threads 1 --min-time 0.15 --csv coo_benchmark.csv [--scale 1] [--only matmul,star] [--densities 0.1,0.01]
//
// Sparse operands (roles D and S) arrive as COO and are NEVER densified; dense parameters (role P) stay dense. Phases, one CSV row each:
//   ingest   triplets (unsorted coordinates + values) -> sorted unique packed-key COO (once per tensor, outside the call; radix / argsort / numcpp)
//   convert  COO -> CSF views for the call. Identity axis order: the index is built IN PLACE in storage the COO reserved, once, and cached (warm = ~0);
//            another order: re-pack + sort into a separate tree every call. convert_cold / total_cold drop the cache before every call.
//   join     the multiway join emitting sorted unique COO output
//   finish   output ordering / densify
//   total    convert + join + finish  (what one einsum call costs when the operands already ARE COO)
// Baselines on the same data: dense_own = NdVec::einsum in dense mode (GEMM plans), densify = COO->dense scatter + dense_own (what a pipeline without
// sparse support must do). torch.einsum on sparse COO / CSR inputs is `unsupported` in PyTorch (measured in python/logds/AGREE/experiments/benchmarks/bench_coo.py).
// check_err = max |result - dense reference| / max(1, max|reference|) over the whole output; the run aborts when it exceeds 1e-3 (float sums of up to 3e6 terms in different orders differ by ~1e-4; the unit tests check 1e-5 on small shapes and against a double-precision brute force).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>

#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
#include "logds/AGREE/computation_graph/operands/intermediate/sparse_coo.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/kernels/sparse_coo_kernels.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;

namespace {
struct Workload {
    std::string name, eq;
    std::vector<std::string> labels;
    std::string roles;  // D/S = sparse COO input, P = dense parameter
    std::map<char, std::int64_t> size;
};
std::vector<Workload> workloads(double scale) {
    auto sc = [&](std::int64_t v) { return std::max<std::int64_t>(2, static_cast<std::int64_t>(std::llround(static_cast<double>(v) * scale))); };
    return {
        {"matmul", "bi,ij->bj", {"bi", "ij"}, "DP", {{'b', sc(2048)}, {'i', sc(512)}, {'j', sc(256)}}},
        {"batched", "bij,bjk->bik", {"bij", "bjk"}, "DP", {{'b', sc(32)}, {'i', 64}, {'j', 64}, {'k', 64}}},
        {"chain3", "bi,ia,ac->bc", {"bi", "ia", "ac"}, "DPP", {{'b', sc(1024)}, {'i', sc(512)}, {'a', 64}, {'c', 64}}},
        {"star", "sa,sb,sc->s", {"sa", "sb", "sc"}, "DSS", {{'s', sc(4096)}, {'a', 64}, {'b', 64}, {'c', 64}}},
        {"triangle", "ij,jk,ki->", {"ij", "jk", "ki"}, "SSS", {{'i', sc(500)}, {'j', sc(500)}, {'k', sc(500)}}},
        {"mttkrp", "ijk,jr,kr->ir", {"ijk", "jr", "kr"}, "DPP", {{'i', sc(128)}, {'j', sc(128)}, {'k', sc(128)}, {'r', 32}}},
        {"ttm", "abc,cd->abd", {"abc", "cd"}, "DP", {{'a', sc(96)}, {'b', sc(96)}, {'c', sc(96)}, {'d', 32}}},
        {"outer2", "ab,cd->abcd", {"ab", "cd"}, "SS", {{'a', sc(48)}, {'b', sc(48)}, {'c', sc(48)}, {'d', sc(48)}}},
    };
}
struct Timing { double median = 0, min = 0; int reps = 0; };
template <class F>
Timing measure(F&& f, double min_time) {
    f();
    f();
    std::vector<double> t;
    const auto start = clk::now();
    while (t.size() < 5 || std::chrono::duration<double>(clk::now() - start).count() < min_time) {
        const auto a = clk::now();
        f();
        t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count());
        if (t.size() >= 300) break;
    }
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], t.front(), static_cast<int>(t.size())};
}
double median_of(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// ---- exact reference in double: pairwise contraction (private labels summed first, then the pair with the smallest joint extent) -------------------------
// Used only to measure the numerical error of every variant: err_u = max |got - exact| / (u * sum|terms|), u = 2^-24, where sum|terms| is the same
// einsum evaluated on |x|. Products of floats are exact in double and the sums carry ~1e-16 relative error, i.e. 1e8x below u.
struct DT {
    std::string lab;
    std::vector<std::int64_t> dim;
    std::vector<double> v;
};
std::int64_t dim_of(const DT& t, char ch) { return t.dim[t.lab.find(ch)]; }
DT contract(const DT& a, const DT* b, const std::string& keep) {
    std::string U = a.lab;
    if (b) for (char ch : b->lab) if (U.find(ch) == std::string::npos) U += ch;
    std::vector<std::int64_t> ext(U.size()), sa(U.size(), 0), sb(U.size(), 0), so(U.size(), 0);
    DT o;
    o.lab = keep;
    std::int64_t on = 1;
    for (std::size_t q = 0; q < keep.size(); ++q) { o.dim.push_back(U.find(keep[q]) < a.lab.size() ? dim_of(a, keep[q]) : dim_of(*b, keep[q])); on *= o.dim.back(); }
    o.v.assign(static_cast<std::size_t>(on), 0.0);
    for (std::size_t q = 0; q < U.size(); ++q) ext[q] = q < a.lab.size() ? a.dim[q] : dim_of(*b, U[q]);
    auto strides = [&](const DT& t, std::vector<std::int64_t>& s) {
        std::int64_t st = 1;
        for (std::size_t q = t.lab.size(); q-- > 0;) { s[U.find(t.lab[q])] += st; st *= t.dim[q]; }
    };
    strides(a, sa);
    if (b) strides(*b, sb);
    strides(o, so);
    std::int64_t total = 1;
    for (auto e : ext) total *= e;
    std::vector<std::int64_t> idx(U.size(), 0);
    std::int64_t oa = 0, ob = 0, oo = 0;
    for (std::int64_t t = 0; t < total; ++t) {
        o.v[static_cast<std::size_t>(oo)] += a.v[static_cast<std::size_t>(oa)] * (b ? b->v[static_cast<std::size_t>(ob)] : 1.0);
        for (std::size_t k = U.size(); k-- > 0;) {
            ++idx[k]; oa += sa[k]; ob += sb[k]; oo += so[k];
            if (idx[k] < ext[k]) break;
            oa -= sa[k] * ext[k]; ob -= sb[k] * ext[k]; oo -= so[k] * ext[k]; idx[k] = 0;
        }
    }
    return o;
}
std::vector<double> exact_einsum(const std::string& eq, const std::vector<coo::Dims>& dims, const std::vector<std::vector<float>>& x, bool absval) {
    const auto arrow = eq.find("->");
    std::vector<DT> ops;
    for (std::size_t p = 0, k = 0;; ++k) {
        const auto q = eq.find(',', p);
        DT t;
        t.lab = eq.substr(p, (q == std::string::npos || q > arrow ? arrow : q) - p);
        t.dim.assign(dims[k].begin(), dims[k].end());
        t.v.resize(x[k].size());
        for (std::size_t i = 0; i < x[k].size(); ++i) t.v[i] = absval ? std::abs(static_cast<double>(x[k][i])) : static_cast<double>(x[k][i]);
        ops.push_back(std::move(t));
        if (q == std::string::npos || q > arrow) break;
        p = q + 1;
    }
    const std::string out = eq.substr(arrow + 2);
    auto needed = [&](const DT& t, std::size_t self) {  // labels of t that are in the output or in another operand
        std::string keep;
        for (char ch : t.lab) {
            bool used = out.find(ch) != std::string::npos;
            for (std::size_t j = 0; j < ops.size() && !used; ++j) if (j != self && ops[j].lab.find(ch) != std::string::npos) used = true;
            if (used) keep += ch;
        }
        return keep;
    };
    for (std::size_t i = 0; i < ops.size(); ++i) { const std::string kp = needed(ops[i], i); if (kp.size() != ops[i].lab.size()) ops[i] = contract(ops[i], nullptr, kp); }
    while (ops.size() > 1) {
        std::size_t bi = 0, bj = 1;
        double best = 1e300;
        for (std::size_t i = 0; i < ops.size(); ++i)
            for (std::size_t j = i + 1; j < ops.size(); ++j) {
                std::string U = ops[i].lab;
                for (char ch : ops[j].lab) if (U.find(ch) == std::string::npos) U += ch;
                double cost = 1;
                for (char ch : U) cost *= static_cast<double>(dim_of(ops[i].lab.find(ch) != std::string::npos ? ops[i] : ops[j], ch));
                if (cost < best) { best = cost; bi = i; bj = j; }
            }
        DT merged;
        {
            std::string keep, U = ops[bi].lab;
            for (char ch : ops[bj].lab) if (U.find(ch) == std::string::npos) U += ch;
            for (char ch : U) {
                bool used = out.find(ch) != std::string::npos;
                for (std::size_t j = 0; j < ops.size() && !used; ++j) if (j != bi && j != bj && ops[j].lab.find(ch) != std::string::npos) used = true;
                if (used) keep += ch;
            }
            merged = contract(ops[bi], &ops[bj], keep);
        }
        ops.erase(ops.begin() + static_cast<std::ptrdiff_t>(bj));
        ops[bi] = std::move(merged);
    }
    DT r = contract(ops[0], nullptr, out);  // sums leftovers and permutes to the output label order
    return r.v;
}
// worst |got - exact| / (u * asum) over the output; an element with asum == 0 must be exactly 0
double err_in_u(const float* got, const std::vector<double>& ex, const std::vector<double>& asum) {
    const double u = 5.9604644775390625e-8;
    double worst = 0;
    for (std::size_t i = 0; i < ex.size(); ++i) {
        const double e = std::abs(static_cast<double>(got[i]) - ex[i]);
        if (asum[i] > 0) worst = std::max(worst, e / (u * asum[i]));
        else if (e != 0) worst = std::max(worst, 1e30);
    }
    return worst;
}
}  // namespace

int main(int argc, char** argv) {
    int threads = 1;
    double min_time = 0.15, scale = 1.0;
    std::string only, csv = "coo_benchmark.csv";
    std::vector<double> dens = {1.0, 0.3, 0.1, 0.03, 0.01, 0.003};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return std::string(argv[++i]); };
        if (a == "--threads") threads = std::stoi(next());
        else if (a == "--min-time") min_time = std::stod(next());
        else if (a == "--scale") scale = std::stod(next());
        else if (a == "--only") only = next();
        else if (a == "--csv") csv = next();
        else if (a == "--densities") { dens.clear(); std::string s = next(); for (size_t p = 0;;) { auto q = s.find(',', p); dens.push_back(std::stod(s.substr(p, q == std::string::npos ? q : q - p))); if (q == std::string::npos) break; p = q + 1; } }
    }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    std::ofstream out(csv);
    out << "workload,eq,density,engine,variant,phase,threads,reps,median_ms,min_ms,out_nnz,check_err,err_u\n";
    auto row = [&](const Workload& w, double d, const std::string& eng, const std::string& var, const std::string& ph, const Timing& t, long nnz, double err, double err_u = -1) {
        out << w.name << ",\"" << w.eq << "\"," << d << ',' << eng << ',' << var << ',' << ph << ',' << threads << ',' << t.reps << ',' << t.median << ',' << t.min << ',' << nnz << ',' << err << ',';
        if (err_u >= 0) out << err_u;
        out << '\n';
        out.flush();
    };
    for (const auto& w : workloads(scale)) {
        if (!only.empty() && ("," + only + ",").find("," + w.name + ",") == std::string::npos) continue;
        for (double d : dens) {
            const std::size_t nops = w.labels.size();
            std::vector<coo::Dims> dims(nops);
            std::vector<std::size_t> numel(nops, 1);
            for (std::size_t k = 0; k < nops; ++k)
                for (char c : w.labels[k]) { dims[k].push_back(w.size.at(c)); numel[k] *= static_cast<std::size_t>(w.size.at(c)); }
            // triplets for sparse operands (unsorted, as a data loader would deliver them), dense arrays for parameters
            std::vector<std::vector<std::uint64_t>> tkeys(nops);
            std::vector<std::vector<float>> tvals(nops), dense(nops);
            for (std::size_t k = 0; k < nops; ++k) {
                std::mt19937 g(1000 + static_cast<std::uint32_t>(k) * 31);
                std::uniform_real_distribution<float> val(-1.f, 1.f), u(0.f, 1.f);
                const bool sparse = w.roles[k] != 'P';
                dense[k].assign(numel[k], 0.f);
                for (std::size_t i = 0; i < numel[k]; ++i) {
                    const float x = val(g);
                    if (sparse ? (u(g) < d && x != 0.f) : true) { dense[k][i] = x; if (sparse) { tkeys[k].push_back(i); tvals[k].push_back(x); } }
                }
                if (sparse) {  // shuffle: the triplets are NOT sorted
                    std::vector<std::size_t> p(tkeys[k].size());
                    std::iota(p.begin(), p.end(), 0);
                    std::shuffle(p.begin(), p.end(), g);
                    std::vector<std::uint64_t> k2(p.size());
                    std::vector<float> v2(p.size());
                    for (std::size_t i = 0; i < p.size(); ++i) { k2[i] = tkeys[k][p[i]]; v2[i] = tvals[k][p[i]]; }
                    tkeys[k] = std::move(k2);
                    tvals[k] = std::move(v2);
                }
            }
            // ingest (once per tensor)
            std::vector<coo::Coo> cs(nops), ca(nops);
            std::vector<coo::NcCoo> cn(nops);
            std::size_t total_nnz = 0;
            for (std::size_t k = 0; k < nops; ++k) {
                if (w.roles[k] == 'P') continue;
                total_nnz += tkeys[k].size();
            }
            for (const char* var : {"radix", "inplace", "argsort", "numcpp"}) {
                auto t = measure([&] {
                    for (std::size_t k = 0; k < nops; ++k) {
                        if (w.roles[k] == 'P') continue;
                        if (std::string(var) == "radix") cs[k] = coo::Coo::from_keys(dims[k], tkeys[k], tvals[k], coo::SortAlgo::Radix);
                        else if (std::string(var) == "inplace") cs[k] = coo::Coo::from_keys(dims[k], tkeys[k], tvals[k], coo::SortAlgo::InPlace);
                        else if (std::string(var) == "argsort") ca[k] = coo::Coo::from_keys(dims[k], tkeys[k], tvals[k], coo::SortAlgo::Argsort);
                        else cn[k] = coo::NcCoo::from_keys(dims[k], tkeys[k].data(), tvals[k].data(), tkeys[k].size());
                    }
                }, min_time);
                row(w, d, std::string(var) == "numcpp" ? "numcpp" : "std", var, "ingest", t, static_cast<long>(total_nnz), 0);
            }
            // one in-place re-store of the first sparse operand to the reversed axis order (what a plan that disagrees with the stored order pays ONCE)
            for (std::size_t k = 0; k < nops; ++k) {
                if (w.roles[k] == 'P' || dims[k].size() < 2) continue;
                std::vector<int> rev(dims[k].size());
                for (std::size_t q = 0; q < rev.size(); ++q) rev[q] = static_cast<int>(rev.size() - 1 - q);
                std::vector<double> t;
                for (int rep = 0; rep < 9; ++rep) {
                    coo::Coo tmp = cs[k];
                    const auto a = clk::now();
                    tmp.reorder(rev);
                    t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count());
                }
                row(w, d, "std", "inplace_reorder", "reorder", Timing{median_of(t), *std::min_element(t.begin(), t.end()), 9}, static_cast<long>(cs[k].nnz()), 0);
                break;
            }
            // exact double-precision reference (value and sum of |terms|) for the err_u column
            const std::vector<double> ex_y = exact_einsum(w.eq, dims, dense, false), ex_a = exact_einsum(w.eq, dims, dense, true);
            // dense reference + baselines
            std::vector<NdVec> nds;
            for (std::size_t k = 0; k < nops; ++k) nds.emplace_back(IntShape(dims[k].begin(), dims[k].end()), dense[k]);
            NdVec::set_einsum_mode("dense");
            NdVec ref;
            auto td = measure([&] { ref = NdVec::einsum(w.eq, nds); }, min_time);
            row(w, d, "std", "dense_own", "total", td, static_cast<long>(ref.size()), 0, err_in_u(ref.values().data(), ex_y, ex_a));
            // densify baseline: needs a second dense copy of every sparse operand; skip the row (never risk an OOM kill) when it does not fit the budget
            unsigned long long extra = 0;
            for (std::size_t k = 0; k < nops; ++k) if (w.roles[k] != 'P') extra += logds::AGREE::memory::dense_bytes(static_cast<unsigned long long>(nds[k].size()));
            const unsigned long long resident = [&] { unsigned long long r = 0; for (auto& x : nds) r += logds::AGREE::memory::dense_bytes(static_cast<unsigned long long>(x.size())); return r + logds::AGREE::memory::dense_bytes(static_cast<unsigned long long>(ref.size())); }();
            if (!logds::AGREE::memory::fits(extra + logds::AGREE::memory::dense_bytes(static_cast<unsigned long long>(ref.size())), resident)) {
                std::fprintf(stderr, "[bench_coo] densify_then_dense skipped for %s: does not fit the memory budget\n", w.name.c_str());
            } else {
            NdVec rd;
            auto tdens = measure([&] {
                std::vector<NdVec> in;
                for (std::size_t k = 0; k < nops; ++k) {
                    if (w.roles[k] == 'P') { in.push_back(nds[k]); continue; }
                    NdVec x{IntShape(dims[k].begin(), dims[k].end())};
                    cs[k].to_dense(x.values().data());
                    in.push_back(std::move(x));
                }
                rd = NdVec::einsum(w.eq, in);
            }, min_time);
            row(w, d, "std", "densify_then_dense", "total", tdens, static_cast<long>(ref.size()), 0, err_in_u(rd.values().data(), ex_y, ex_a));
            }
            NdVec::set_einsum_mode("auto");
            // the COO einsum, std storage and NumCpp storage
            // variants: 0 csf_gallop (galloping only), 1 csf_adaptive (linear / SIMD block / offset jump / galloping), 2 csf_join (adaptive + per-fibre bitmaps with
            // rank: the default), 3 csf_numcpp (NumCpp-only storage). Same data, same process, one tuning switch: the strategies are compared like for like.
            const csf::Tuning saved_tuning = csf::tuning();
            for (int variant = 0; variant < 4; ++variant) {
                const int use_nc = variant == 3;
                csf::Tuning tn = saved_tuning;
                tn.adaptive = variant != 0;
                tn.bitmaps = variant == 2 || variant == 3;
                csf::set_tuning(tn);
                std::vector<coo::Arg> args(nops);
                for (std::size_t k = 0; k < nops; ++k) {
                    if (w.roles[k] == 'P') { args[k].dense = dense[k].data(); args[k].dense_dims = dims[k]; }
                    else if (use_nc) args[k].nc_sparse = &cn[k];
                    else args[k].sparse = &cs[k];
                }
                coo::EinsumStats st;
                coo::Coo res;
                std::vector<double> vc, vj, vf;
                auto tt = measure([&] {
                    res = coo::einsum(w.eq, args, &st);
                    vc.push_back(st.convert_ms); vj.push_back(st.join_ms); vf.push_back(st.finish_ms);
                }, min_time);
                std::vector<float> dres(ref.size(), 0.f);
                res.to_dense(dres.data());
                // error scale: the largest |reference| of the output (float sums of ~1e5 terms differ by rounding between summation orders)
                double scale = 1.0, err = 0;
                for (std::size_t i = 0; i < ref.size(); ++i) scale = std::max(scale, std::abs(static_cast<double>(ref.values().data()[i])));
                for (std::size_t i = 0; i < ref.size(); ++i) err = std::max(err, std::abs(static_cast<double>(dres[i]) - ref.values().data()[i]) / scale);
                if (err > 1e-3) { std::cerr << "MISMATCH " << w.name << " d=" << d << " err=" << err << "\n"; return 2; }
                const char* eng = use_nc ? "numcpp" : "std";
                const std::string var = variant == 0 ? "csf_gallop" : variant == 1 ? "csf_adaptive" : variant == 2 ? "csf_join" : "csf_numcpp";
                row(w, d, eng, var, "total", tt, static_cast<long>(res.nnz()), err, err_in_u(dres.data(), ex_y, ex_a));
                Timing pc{median_of(vc), 0, tt.reps}, pj{median_of(vj), 0, tt.reps}, pf{median_of(vf), 0, tt.reps};
                row(w, d, eng, var, "convert", pc, static_cast<long>(res.nnz()), err);
                row(w, d, eng, var, "join", pj, static_cast<long>(res.nnz()), err);
                row(w, d, eng, var, "finish", pf, static_cast<long>(res.nnz()), err);
                if (variant == 2) {  // cold: the cached in-place CSF index is dropped before every call (first call after ingest / after the data changed)
                    std::vector<double> cold, cold_tot;
                    auto tc = measure([&] {
                        for (std::size_t k = 0; k < nops; ++k) if (w.roles[k] != 'P') cs[k].invalidate_csf();
                        res = coo::einsum(w.eq, args, &st);
                        cold.push_back(st.convert_ms); cold_tot.push_back(st.convert_ms + st.join_ms + st.finish_ms);
                    }, min_time);
                    row(w, d, eng, var, "convert_cold", Timing{median_of(cold), 0, tc.reps}, static_cast<long>(res.nnz()), err);
                    row(w, d, eng, var, "total_cold", Timing{median_of(cold_tot), 0, tc.reps}, static_cast<long>(res.nnz()), err);
                }
            }
            csf::set_tuning(saved_tuning);
            // the dispatcher: auto (decides), auto_join (forced SparseJoin, with private-label pre-reduction), auto_dense (forced dense on the prefiltered domain).
            // Same pipeline, COO in / COO out, so regret = auto / min(auto_join, auto_dense) is measured, not modelled.
            {
                struct V { const char* name; int force; };
                for (const V& v : {V{"auto", -1}, V{"auto_join", 0}, V{"auto_dense", 1}}) {
                    std::vector<coo::Arg> args(nops);
                    for (std::size_t k = 0; k < nops; ++k) {
                        if (w.roles[k] == 'P') { args[k].dense = dense[k].data(); args[k].dense_dims = dims[k]; }
                        else args[k].sparse = &cs[k];
                    }
                    coo::AutoOptions o;
                    o.force = v.force;
                    coo::PlanInfo pi;
                    coo::Coo res;
                    Timing tt;
                    // COLD: empty plan cache, first call, no feedback -- the a-priori decision and everything it costs (analysis, prefilter, cold CSF index). Median of 7
                    // independent cold calls. This is the number that must be right without any warm-up.
                    try {
                        std::vector<double> cold, cexec, cpre, cfilt, cred, cana;
                        coo::PlanInfo pc;
                        for (int rep = 0; rep < 7; ++rep) {
                            coo::clear_plan_cache();
                            for (std::size_t k = 0; k < nops; ++k) if (w.roles[k] != 'P') cs[k].invalidate_csf();
                            const auto t0 = clk::now();
                            res = coo::einsum_auto(w.eq, args, &pc, o);
                            cold.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
                            cexec.push_back(pc.exec_ms); cfilt.push_back(pc.prefilter_ms); cred.push_back(pc.prereduce_ms); cana.push_back(pc.analyse_ms);
                        }
                        // the stages separately, so each can be compared with its own complexity formula: execution of the chosen route, prefilter, pre-reduction, analysis
                        row(w, d, "std", std::string(v.name) + "_exec", coo::strategy_name(pc.strategy), Timing{median_of(cexec), 0, 7}, static_cast<long>(res.nnz()), 0);
                        row(w, d, "std", std::string(v.name) + "_stage", "prefilter", Timing{median_of(cfilt), 0, 7}, static_cast<long>(res.nnz()), 0);
                        row(w, d, "std", std::string(v.name) + "_stage", "prereduce", Timing{median_of(cred), 0, 7}, static_cast<long>(res.nnz()), 0);
                        row(w, d, "std", std::string(v.name) + "_stage", "analysis", Timing{median_of(cana), 0, 7}, static_cast<long>(res.nnz()), 0);
                        row(w, d, "std", std::string(v.name) + "_cold", "total", Timing{median_of(cold), *std::min_element(cold.begin(), cold.end()), 7}, static_cast<long>(res.nnz()), 0);
                        if (v.force < 0) row(w, d, "std", "auto_cold_plan", coo::strategy_name(pc.strategy), Timing{pc.analyse_ms + pc.prefilter_ms + pc.prereduce_ms, 0, 7}, static_cast<long>(res.nnz()), 0);
                        // the model's own prediction for both routes at cold start (ms): compare with the measured *_cold rows of auto_join / auto_dense
                        row(w, d, "std", std::string(v.name) + "_pred", "sparse", Timing{pc.est_sparse_ns >= 1e299 ? 0 : pc.est_sparse_ns * 1e-6, 0, 7}, static_cast<long>(res.nnz()), 0);
                        row(w, d, "std", std::string(v.name) + "_pred", "dense", Timing{pc.est_dense_ns * 1e-6, 0, 7}, static_cast<long>(res.nnz()), 0);
                        // WARM (steady state): the cached plan after its measured refinement. Only ever improves on the cold choice.
                        for (int wu = 0; wu < o.explore_after + 4; ++wu) res = coo::einsum_auto(w.eq, args, &pi, o);
                        tt = measure([&] { res = coo::einsum_auto(w.eq, args, &pi, o); }, min_time);
                    }
                    catch (const logds::AGREE::memory::OutOfBudget&) { std::fprintf(stderr, "[bench_coo] %s skipped for %s: does not fit the memory budget\n", v.name, w.name.c_str()); continue; }
                    std::vector<float> dres(ref.size(), 0.f);
                    res.to_dense(dres.data());
                    double scale = 1.0, err = 0;
                    for (std::size_t i = 0; i < ref.size(); ++i) scale = std::max(scale, std::abs(static_cast<double>(ref.values().data()[i])));
                    for (std::size_t i = 0; i < ref.size(); ++i) err = std::max(err, std::abs(static_cast<double>(dres[i]) - ref.values().data()[i]) / scale);
                    if (err > 1e-3) { std::cerr << "MISMATCH " << v.name << " " << w.name << " d=" << d << " err=" << err << "\n"; return 2; }
                    row(w, d, "std", v.name, "total", tt, static_cast<long>(res.nnz()), err, err_in_u(dres.data(), ex_y, ex_a));
                    // the plan that ran, as a row: phase = strategy; time = analysis (estimate + prefilter) in ms
                    row(w, d, "std", std::string(v.name) + "_plan", coo::strategy_name(pi.strategy), Timing{pi.analyse_ms + pi.prefilter_ms + pi.prereduce_ms, 0, tt.reps}, static_cast<long>(res.nnz()), 0);
                }
            }
            // the same query delivered DENSE (the format a dense consumer wants; what torch.einsum returns): cold, 7 independent calls. Like for like with dense_own / torch.
            {
                std::vector<coo::Arg> args(nops);
                for (std::size_t k = 0; k < nops; ++k) {
                    if (w.roles[k] == 'P') { args[k].dense = dense[k].data(); args[k].dense_dims = dims[k]; }
                    else args[k].sparse = &cs[k];
                }
                for (int force : {-1, 0, 1}) {
                coo::AutoOptions o;
                o.explore_after = 0;
                o.force = force;
                const std::string vn = force < 0 ? "auto_dense_out" : force == 0 ? "auto_join_dense_out" : "auto_densefull_out";
                std::vector<double> cold;
                coo::PlanInfo pc;
                NdVec y;
                bool skipped = false;
                try {
                for (int rep = 0; rep < 7; ++rep) {
                    coo::clear_plan_cache();
                    for (std::size_t k = 0; k < nops; ++k) if (w.roles[k] != 'P') cs[k].invalidate_csf();
                    const auto t0 = clk::now();
                    y = coo::einsum_auto_dense(w.eq, args, &pc, o);
                    cold.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
                }
                } catch (const logds::AGREE::memory::OutOfBudget&) { skipped = true; }
                if (skipped) continue;
                double scale = 1.0, err = 0;
                for (std::size_t i = 0; i < ref.size(); ++i) scale = std::max(scale, std::abs(static_cast<double>(ref.values().data()[i])));
                for (std::size_t i = 0; i < ref.size(); ++i) err = std::max(err, std::abs(static_cast<double>(y.values().data()[i]) - ref.values().data()[i]) / scale);
                if (err > 1e-3) { std::cerr << "MISMATCH " << vn << " " << w.name << " d=" << d << " err=" << err << "\n"; return 2; }
                row(w, d, "std", vn, "total", Timing{median_of(cold), *std::min_element(cold.begin(), cold.end()), 7}, static_cast<long>(ref.size()), err, err_in_u(y.values().data(), ex_y, ex_a));
                row(w, d, "std", vn + "_plan", coo::strategy_name(pc.strategy), Timing{pc.analyse_ms + pc.prefilter_ms + pc.prereduce_ms, 0, 7}, static_cast<long>(ref.size()), 0);
                            }
            }
            std::cerr << w.name << " density " << d << " done\n";
        }
    }
    return 0;
}
