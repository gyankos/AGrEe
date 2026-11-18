// bench_einsum.cpp - einsum workloads through the whole C++ pipeline (TapeBuilder -> plain / JIT tape -> forward / backward) at several
// densities, checked against LibTorch's own einsum + autograd and timed against it.
//
//   bench_einsum [--threads 1] [--min-time 0.15] [--only matmul,triangle,...] [--densities 1,0.1,0.01] [--csv out.csv] [--scale 1.0]
//
// Rows: workload,eq,density,engine,variant,mode,phase,threads,reps,median_ms,min_ms,path,check_err
//   engine  std | numcpp | torch (our backend on libtorch tensors) | libtorch (eager torch::einsum + autograd, no tape)
//   variant plain | jit        mode  auto | dense | sparse (LOGDS_EINSUM of the std / numcpp einsum engine)
//   phase   fwd | fwd_bwd      path  what the einsum engine did on the forward pass: dense (GEMM plan) | sparse (CSF join) | n/a
//   check_err  max relative difference of the output and of every parameter gradient against libtorch (the run is marked FAIL above 2e-3)
// Roles. D = data input, sparse, no gradient; P = dense parameter (gradient); S = sparse-valued parameter (gradient). Sparsity is uniform random.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>

#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"
#include "logds/AGREE/grad_engine/config.hpp"

#ifdef MINI_WITH_TORCH
#ifdef CHECK
#undef CHECK
#endif
#endif

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;

namespace {

struct Workload {
    std::string name, eq;
    std::vector<std::string> labels;  // per operand
    std::string roles;                // per operand: D / P / S
    std::map<char, std::int64_t> size;
};

std::vector<Workload> workloads(double scale) {
    auto sc = [&](std::int64_t v) { return std::max<std::int64_t>(2, static_cast<std::int64_t>(std::llround(static_cast<double>(v) * scale))); };
    std::vector<Workload> w;
    w.push_back({"matmul", "bi,ij->bj", {"bi", "ij"}, "DP", {{'b', sc(2048)}, {'i', sc(512)}, {'j', sc(256)}}});
    w.push_back({"batched", "bij,bjk->bik", {"bij", "bjk"}, "DP", {{'b', sc(32)}, {'i', 64}, {'j', 64}, {'k', 64}}});
    w.push_back({"chain3", "bi,ia,ac->bc", {"bi", "ia", "ac"}, "DPP", {{'b', sc(1024)}, {'i', sc(512)}, {'a', 64}, {'c', 64}}});
    w.push_back({"star", "sa,sb,sc->s", {"sa", "sb", "sc"}, "DSS", {{'s', sc(4096)}, {'a', 64}, {'b', 64}, {'c', 64}}});
    w.push_back({"triangle", "ij,jk,ki->", {"ij", "jk", "ki"}, "SSS", {{'i', sc(500)}, {'j', sc(500)}, {'k', sc(500)}}});
    w.push_back({"mttkrp", "ijk,jr,kr->ir", {"ijk", "jr", "kr"}, "DPP", {{'i', sc(128)}, {'j', sc(128)}, {'k', sc(128)}, {'r', 32}}});
    w.push_back({"ttm", "abc,cd->abd", {"abc", "cd"}, "DP", {{'a', sc(96)}, {'b', sc(96)}, {'c', sc(96)}, {'d', 32}}});
    w.push_back({"outer2", "ab,cd->abcd", {"ab", "cd"}, "DD", {{'a', sc(48)}, {'b', sc(48)}, {'c', sc(48)}, {'d', sc(48)}}});
    return w;
}

struct Opts {
    int threads = 1;
    double min_time = 0.15, scale = 1.0;
    std::string only, csv;
    std::vector<double> densities = {1.0, 0.3, 0.1, 0.03, 0.01, 0.003};
};

IntShape shape_of(const Workload& w, const std::string& labels) {
    IntShape s;
    for (char c : labels) s.push_back(w.size.at(c));
    return s;
}
Shape to_shape(const IntShape& s) {
    Shape r;
    for (auto d : s) r.emplace_back(std::in_place_type<std::int64_t>, d);
    return r;
}

std::vector<float> make_data(std::size_t n, double density, std::uint32_t seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> val(-1.f, 1.f), u(0.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v) {
        const float a = val(g);
        x = u(g) < density && a != 0.f ? a : 0.f;
    }
    return v;
}

struct Timing { double median = 0, min = 0; int reps = 0; };
template <class F>
Timing measure(F&& f, double min_time) {
    for (int i = 0; i < 2; ++i) f();
    std::vector<double> t;
    const auto start = clk::now();
    while (t.size() < 5 || std::chrono::duration<double>(clk::now() - start).count() < min_time) {
        const auto a = clk::now();
        f();
        t.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count());
        if (t.size() >= 400) break;
    }
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], t.front(), static_cast<int>(t.size())};
}

struct Row { std::string engine, variant, mode, phase, path; Timing t; double err = -1; };

// the data of one (workload, density) cell: one array per operand
struct Cell {
    const Workload* w;
    double density;
    std::vector<std::vector<float>> data;
};
Cell make_cell(const Workload& w, double density) {
    Cell c{&w, density, {}};
    for (std::size_t k = 0; k < w.labels.size(); ++k) {
        const bool dense_param = w.roles[k] == 'P';
        c.data.push_back(make_data(element_count(shape_of(w, w.labels[k])), dense_param ? 1.0 : density, 1000 + static_cast<std::uint32_t>(k) * 31));
    }
    return c;
}

#ifdef MINI_WITH_TORCH
struct TorchRef {
    std::vector<float> out;
    std::map<std::string, std::vector<float>> grad;  // by parameter name
    Timing t_fwd, t_fwd_bwd;
};
TorchRef run_libtorch(const Cell& c, double min_time, bool time_it) {
    const Workload& w = *c.w;
    std::vector<torch::Tensor> ts;
    for (std::size_t k = 0; k < w.labels.size(); ++k) {
        const auto shp = shape_of(w, w.labels[k]);
        auto t = torch::from_blob(const_cast<float*>(c.data[k].data()), std::vector<std::int64_t>(shp.begin(), shp.end()), torch::kFloat32).clone();
        if (w.roles[k] != 'D') t.set_requires_grad(true);
        ts.push_back(t);
    }
    auto fwd = [&] { return torch::einsum(w.eq, ts); };
    TorchRef r;
    bool has_grad = false;
    for (char role : w.roles) has_grad = has_grad || role != 'D';
    auto out = fwd();
    if (has_grad) out.sum().backward();
    {
        const auto o = out.detach().contiguous();
        r.out.assign(o.data_ptr<float>(), o.data_ptr<float>() + o.numel());
        for (std::size_t k = 0; k < ts.size(); ++k)
            if (w.roles[k] != 'D') {
                const auto g = ts[k].grad().contiguous();
                r.grad["P" + std::to_string(k)] = std::vector<float>(g.data_ptr<float>(), g.data_ptr<float>() + g.numel());
            }
    }
    if (time_it) {
        r.t_fwd = measure([&] { torch::NoGradGuard ng; fwd(); }, min_time);
        if (has_grad)
            r.t_fwd_bwd = measure([&] {
                for (auto& t : ts) if (t.grad().defined()) t.grad().zero_();
                fwd().sum().backward();
            }, min_time);
    }
    return r;
}
#endif

double rel_err(const std::vector<float>& a, const std::vector<float>& ref) {
    if (a.size() != ref.size()) return 1e30;
    double m = 0, s = 1e-12;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(double(a[i]) - double(ref[i])));
        s = std::max(s, std::abs(double(ref[i])));
    }
    return m / s;
}

template <class Bk>
void run_logds(const Cell& c, const Opts& o, const std::string& engine, const std::vector<std::pair<bool, const char*>>& configs,
               const std::vector<float>* ref_out, const std::map<std::string, std::vector<float>>* ref_grad, std::vector<Row>& rows) {
    using Tp = typename Bk::tensor_type;
    const Workload& w = *c.w;
    for (auto [jit, mode] : configs) {
        if constexpr (std::is_same_v<Bk, StdBackend> || std::is_same_v<Bk, NumCppBackend>) NdVec::set_einsum_mode(mode);
        auto bk = std::make_shared<Bk>();
        TapeBuilder<Tp> bd(bk);
        bd.set_grad_clip(GradClip::off());
        std::vector<std::string> names;
        std::map<std::string, Tp> inputs;
        bool has_grad = false;
        for (std::size_t k = 0; k < w.labels.size(); ++k) {
            const std::string nm = (w.roles[k] == 'D' ? "X" : "P") + std::to_string(k);
            names.push_back(nm);
            const Tp t = bk->from_vector(c.data[k], shape_of(w, w.labels[k]));
            if (w.roles[k] == 'D') { bd.register_input(nm, to_shape(shape_of(w, w.labels[k]))); inputs.emplace(nm, t); }
            else { bd.register_parameter(nm, t, {.requires_grad = true}); has_grad = true; }
        }
        bd.add_operation("EinsteinSum", "out", names, {.params = {{"equation", w.eq}}});
        auto tape = bd.build(jit);
        tape->set_verbose(false);
        // output shape -> all-ones upstream gradient
        std::string out_labels = w.eq.substr(w.eq.find("->") + 2);
        const IntShape oshape = shape_of(w, out_labels);
        const Tp ones = bk->from_vector(std::vector<float>(element_count(oshape), 1.f), oshape);
        auto fwd = [&] { tape->forward(inputs); };
        auto fwd_bwd = [&] { tape->forward(inputs); tape->backward_with_external_grad("out", ones); };
        Row base{engine, jit ? "jit" : "plain", mode, "", "n/a", {}, -1};
        // correctness against LibTorch
        fwd_bwd();
        double err = 0;
        if (ref_out) {
            err = rel_err(bk->to_vector(tape->tensor("out").value_of_data()), *ref_out);
            if (has_grad && ref_grad)
                for (auto& [pn, g] : *ref_grad) {
                    const auto& tn = tape->tensor(pn);
                    err = std::max(err, tn.has_grad() ? rel_err(bk->to_vector(tn.grad), g) : 1e30);
                }
        }
        fwd();
        if constexpr (std::is_same_v<Bk, StdBackend> || std::is_same_v<Bk, NumCppBackend>) { const auto& rp = NdVec::last_einsum_report(); base.path = std::string(rp.path) + "/" + rp.strategy + ";est_dense_ms=" + std::to_string(rp.dense_ns * 1e-6) + ";est_sparse_ms=" + std::to_string(rp.sparse_ns * 1e-6) + ";est_fact_ms=" + std::to_string(rp.factorised_ns * 1e-6); }
        base.err = err;
        Row r1 = base; r1.phase = "fwd"; r1.t = measure(fwd, o.min_time); rows.push_back(r1);
        if (has_grad) { Row r2 = base; r2.phase = "fwd_bwd"; r2.t = measure(fwd_bwd, o.min_time); rows.push_back(r2); }
    }
    if constexpr (std::is_same_v<Bk, StdBackend> || std::is_same_v<Bk, NumCppBackend>) NdVec::set_einsum_mode("auto");
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return std::string(argv[++i]); };
        if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "--min-time") o.min_time = std::stod(next());
        else if (a == "--scale") o.scale = std::stod(next());
        else if (a == "--only") o.only = next();
        else if (a == "--csv") o.csv = next();
        else if (a == "--densities") {
            o.densities.clear();
            std::stringstream ss(next());
            std::string t;
            while (std::getline(ss, t, ',')) o.densities.push_back(std::stod(t));
        }
    }
    kernels::set_threads(o.threads);
#ifdef MINI_WITH_TORCH
    at::set_num_threads(o.threads);
#endif
    std::ostringstream out;
    out << "workload,eq,density,engine,variant,mode,phase,threads,reps,median_ms,min_ms,path,check_err\n";
    bool any_fail = false;
    for (const auto& w : workloads(o.scale)) {
        if (!o.only.empty() && o.only.find(w.name) == std::string::npos) continue;
        for (double d : o.densities) {
            const Cell cell = make_cell(w, d);
            std::vector<Row> rows;
            const std::vector<float>* ro = nullptr;
            const std::map<std::string, std::vector<float>>* rg = nullptr;
#ifdef MINI_WITH_TORCH
            TorchRef ref = run_libtorch(cell, o.min_time, true);
            ro = &ref.out;
            rg = &ref.grad;
            {
                Row a{"libtorch", "eager", "native", "fwd", "n/a", ref.t_fwd, 0};
                rows.push_back(a);
                bool grads = false;
                for (char r : w.roles) grads = grads || r != 'D';
                if (grads) { Row b{"libtorch", "eager", "native", "fwd_bwd", "n/a", ref.t_fwd_bwd, 0}; rows.push_back(b); }
            }
#endif
            // forced "sparse" (every operand converted, one multiway join) is timed only up to density 0.1: above it, it is orders of magnitude
            // slower than dense (matmul at density 1: 3.5 s vs 5 ms) and `auto` never selects it; the cost model's own estimate is in the report.
            std::vector<std::pair<bool, const char*>> variants = {{false, "auto"}, {false, "dense"}};
            if (d <= 0.1) variants.push_back({false, "sparse"});
            variants.push_back({true, "auto"});
            variants.push_back({true, "dense"});
            run_logds<StdBackend>(cell, o, "std", variants, ro, rg, rows);
            {
                bool two_d = w.eq.substr(w.eq.find("->") + 2).size() == 2;  // the NumCpp backend is 2-D only
                for (auto& l : w.labels) two_d = two_d && l.size() == 2;
                if (two_d) run_logds<NumCppBackend>(cell, o, "numcpp", {{true, "auto"}}, ro, rg, rows);
            }
#ifdef MINI_WITH_TORCH
            run_logds<TorchBackend>(cell, o, "torch", {{false, "native"}, {true, "native"}}, ro, rg, rows);
#endif
            for (auto& r : rows) {
                const bool fail = r.err > 2e-3;
                any_fail = any_fail || fail;
                out << w.name << ",\"" << w.eq << "\","  << d << ',' << r.engine << ',' << r.variant << ',' << r.mode << ',' << r.phase << ',' << o.threads << ',' << r.t.reps << ','
                    << r.t.median << ',' << r.t.min << ',' << r.path << ',' << (fail ? "FAIL:" : "") << r.err << '\n';
            }
            std::cerr << w.name << " density " << d << " done\n";
        }
    }
    std::cout << out.str();
    if (!o.csv.empty()) std::ofstream(o.csv) << out.str();
    if (any_fail) std::cerr << "WARNING: at least one configuration differs from LibTorch by more than 2e-3 (relative)\n";
    return any_fail ? 2 : 0;
}
