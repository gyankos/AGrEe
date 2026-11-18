// bench_scalability.cpp - C++ twin of python/logds/AGREE/experiments/benchmarks/bench_scalability.py (same network, same shapes, one process, no Python).
//
// It separates three costs that the Python benchmark mixes together:
//   * the tape itself (graph walk, allocation, dispatch)           -> compare plain / jit columns
//   * the kernels                                                  -> compare backends
//   * the Python boundary and PyTorch's eager dispatcher           -> compare with the `libtorch-eager` rows (built with -DLOGDS_WITH_TORCH=ON)
//
//   bench_cpp [--depth 4] [--width 128] [--batch 8] [--threads 1] [--min-time 0.3] [--csv out.csv] [--only std,numcpp,torch,libtorch]
// Output: one CSV line per (engine, phase): engine,variant,phase,depth,width,batch,threads,reps,median_ms,min_ms
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <new>
#include <execinfo.h>
#include <sys/resource.h>

#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/computation_graph/components/nodes/maths/dense_kernels.hpp"

#ifdef MINI_WITH_TORCH
#ifdef CHECK
#undef CHECK
#endif
#include <ATen/record_function.h>
#include <c10/core/Allocator.h>
#include <mutex>
#endif

using namespace logds::AGREE;
using clk = std::chrono::steady_clock;

// allocation accounting (LOGDS_ALLOC_STATS=1): operator new count / bytes and minor page faults per step, to see whether allocation matters
// LOGDS_ALLOC_TRACE=<min bytes>: with --probe, every operator-new request of at least that size during ONE measured step prints its call stack
// (raw frames on stderr; resolve with `setarch -R ... ; addr2line -f -C -e bench_scalability <offset>`).
namespace alloc_stats { inline std::size_t count = 0, bytes = 0, trace_min = 0; inline bool tracing = false; }
void* operator new(std::size_t n) {
    ++alloc_stats::count; alloc_stats::bytes += n;
    if (alloc_stats::tracing && n >= alloc_stats::trace_min) { alloc_stats::tracing = false; void* bt[14]; const int k = backtrace(bt, 14); dprintf(2, "ALLOC %zu bytes\n", n); backtrace_symbols_fd(bt, k, 2); alloc_stats::tracing = true; }
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"   // allocation counter: replaced operator new/delete pair over malloc/free, GCC 15 cannot see the pairing through the inlined counters
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#pragma GCC diagnostic pop
static long minor_faults() { rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_minflt; }

namespace {
constexpr int kIn = 64, kOut = 16;

struct Cfg { int depth = 4, width = 128, batch = 8, threads = 1; double min_time = 0.3; std::string csv, only, probe; };

// ---- probe: memory and operator accounting of ONE step (--probe base: writes base_alloc.csv and, with torch, base_ops.csv) ----
//   alloc.csv : engine,variant,depth,width,batch,threads,cpp_new_count,cpp_new_mb,aten_alloc_count,aten_alloc_mb,minor_faults,max_rss_mb  (per step)
//   ops.csv   : engine,variant,depth,width,batch,op,calls_per_step,ms_per_step    (top-level ATen / autograd operators, inclusive time)
// Everything is measured over 10 extra steps after the timed runs; the counting allocator is installed only when probing.
#ifdef MINI_WITH_TORCH
struct CountingAllocator final : c10::Allocator {
    c10::Allocator* base = nullptr;
    std::size_t count = 0, bytes = 0;
    c10::DataPtr allocate(std::size_t n) override { ++count; bytes += n; return base->allocate(n); }
    void copy_data(void* d, const void* s, std::size_t n) const override { base->copy_data(d, s, n); }
    c10::DeleterFnPtr raw_deleter() const override { return base->raw_deleter(); }
};
inline CountingAllocator& counting_allocator() { static CountingAllocator a; return a; }
struct OpStat { double ms = 0; std::size_t calls = 0; };
inline std::map<std::string, OpStat>& op_stats() { static std::map<std::string, OpStat> m; return m; }
inline std::mutex& op_mutex() { static std::mutex m; return m; }
inline thread_local int op_depth = 0;
struct OpCtx final : at::ObserverContext { clk::time_point t0; bool top = false; };
inline void install_probe_callbacks() {
    static bool done = false;
    if (done) return;
    done = true;
    auto& a = counting_allocator();
    a.base = c10::GetAllocator(c10::DeviceType::CPU);
    c10::SetAllocator(c10::DeviceType::CPU, &a, 255);
    at::addGlobalCallback(at::RecordFunctionCallback(
        [](const at::RecordFunction&) -> std::unique_ptr<at::ObserverContext> {
            auto c = std::make_unique<OpCtx>();
            c->top = op_depth++ == 0;
            c->t0 = clk::now();
            return c;
        },
        [](const at::RecordFunction& fn, at::ObserverContext* ctx) {
            auto* c = static_cast<OpCtx*>(ctx);
            --op_depth;
            if (!c->top) return;
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - c->t0).count();
            std::lock_guard<std::mutex> lk(op_mutex());
            auto& st = op_stats()[fn.name()];
            st.ms += ms;
            ++st.calls;
        }));
}
#endif

template <class F>
void probe_step(const Cfg& c, const std::string& engine, const std::string& variant, F&& step) {
    if (c.probe.empty()) return;
    constexpr int kSteps = 10;
#ifdef MINI_WITH_TORCH
    install_probe_callbacks();
    op_stats().clear();
    auto& ca = counting_allocator();
    ca.count = ca.bytes = 0;
#endif
    step();  // warm up (persistent buffers, caches)
    if (const char* t = std::getenv("LOGDS_ALLOC_TRACE")) {  // one extra traced step (not counted)
        alloc_stats::trace_min = static_cast<std::size_t>(std::atoll(t));
        std::fprintf(stderr, "TRACE %s/%s\n", engine.c_str(), variant.c_str());
        alloc_stats::tracing = true;
        step();
        alloc_stats::tracing = false;
    }
    const auto n0 = alloc_stats::count, b0 = alloc_stats::bytes;
    const long f0 = minor_faults();
#ifdef MINI_WITH_TORCH
    ca.count = ca.bytes = 0;
    op_stats().clear();
#endif
    for (int i = 0; i < kSteps; ++i) step();
    rusage r;
    getrusage(RUSAGE_SELF, &r);
    std::ofstream fa(c.probe + "_alloc.csv", std::ios::app);
    if (fa.tellp() == 0) fa << "engine,variant,depth,width,batch,threads,cpp_new_count,cpp_new_mb,aten_alloc_count,aten_alloc_mb,minor_faults,max_rss_mb\n";
    double ac = 0, ab = 0;
#ifdef MINI_WITH_TORCH
    ac = static_cast<double>(ca.count) / kSteps;
    ab = static_cast<double>(ca.bytes) / kSteps / 1048576.0;
#endif
    fa << engine << ',' << variant << ',' << c.depth << ',' << c.width << ',' << c.batch << ',' << c.threads << ',' << (alloc_stats::count - n0) / kSteps << ','
       << (alloc_stats::bytes - b0) / kSteps / 1048576.0 << ',' << ac << ',' << ab << ',' << (minor_faults() - f0) / kSteps << ',' << r.ru_maxrss / 1024.0 << '\n';
#ifdef MINI_WITH_TORCH
    std::ofstream fo(c.probe + "_ops.csv", std::ios::app);
    if (fo.tellp() == 0) fo << "engine,variant,depth,width,batch,op,calls_per_step,ms_per_step\n";
    for (auto& [name, st] : op_stats())
        fo << engine << ',' << variant << ',' << c.depth << ',' << c.width << ',' << c.batch << ',' << name << ',' << static_cast<double>(st.calls) / kSteps << ','
           << st.ms / kSteps << '\n';
#endif
}

std::vector<float> randn(std::size_t n, unsigned seed, double scale) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.f, static_cast<float>(scale));
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

// every parameter of the network by name, row-major
struct Params {
    std::vector<std::pair<std::string, std::pair<IntShape, std::vector<float>>>> list;
    explicit Params(const Cfg& c) {
        unsigned s = 0;
        auto add = [&](std::string n, IntShape sh, double scale) { list.push_back({std::move(n), {sh, randn(element_count(sh), ++s, scale)}}); };
        add("Win", {kIn, c.width}, 1.0 / std::sqrt(kIn));
        add("bin", {1, c.width}, 0.0);
        for (int l = 0; l < c.depth; ++l) {
            for (const char* k : {"W", "Wu", "Wv"}) add(k + std::to_string(l), {c.width, c.width}, 0.5 / std::sqrt(c.width));
            for (const char* k : {"b", "bu", "bv"}) add(k + std::to_string(l), {1, c.width}, 0.01);
        }
        add("Wout", {c.width, kOut}, 1.0 / std::sqrt(c.width));
        add("bout", {1, kOut}, 0.0);
    }
};

struct Stat { double median_ms, min_ms; std::size_t reps; };
template <class F>
Stat measure(F&& step, double min_time) {
    for (int i = 0; i < 3; ++i) step();
    std::vector<double> ts;
    const auto t0 = clk::now();
    while (true) {
        const auto a = clk::now();
        step();
        const auto b = clk::now();
        ts.push_back(std::chrono::duration<double, std::milli>(b - a).count());
        const double total = std::chrono::duration<double>(b - t0).count();
        if ((total >= min_time && ts.size() >= 5) || total > 6.0 || ts.size() >= 20000) break;
    }
    std::sort(ts.begin(), ts.end());
    return {ts[ts.size() / 2], ts.front(), ts.size()};
}

void emit(std::ostream& os, const Cfg& c, const std::string& engine, const std::string& variant, const std::string& phase, const Stat& s) {
    os << engine << ',' << variant << ',' << phase << ',' << c.depth << ',' << c.width << ',' << c.batch << ',' << c.threads << ',' << s.reps << ','
       << s.median_ms << ',' << s.min_ms << '\n';
}

template <class Bk>
void run_logds(const Cfg& c, const Params& P, std::ostream& os) {
    using Tp = typename Bk::tensor_type;
    for (bool jit : {false, true}) {
        auto bk = std::make_shared<Bk>();
        TapeBuilder<Tp> bd(bk);
        bd.set_grad_clip(GradClip::off());
        bd.register_input("X", Shape{"B", kIn});
        for (auto& [n, p] : P.list) bd.register_parameter(n, bk->from_vector(p.second, p.first), {.requires_grad = true});
        bd.add_operation("Linear", "x0", {"X", "Win", "bin"});
        std::string x = "x0";
        for (int l = 0; l < c.depth; ++l) {
            const auto s = std::to_string(l);
            bd.add_operation("Linear", "z" + s, {x, "W" + s, "b" + s}).add_operation("GELU", "g" + s, {"z" + s})
                .add_operation("ScalarAlgebra", "m" + s, {"g" + s}, {.params = {{"mode", "MUL"}, {"scalar", 0.5}}})
                .add_operation("ScalarAlgebra", "a" + s, {"m" + s}, {.params = {{"mode", "ADD"}, {"scalar", 0.1}}})
                .add_operation("Linear", "u" + s, {"a" + s, "Wu" + s, "bu" + s}).add_operation("Sigmoid", "su" + s, {"u" + s})
                .add_operation("Linear", "v" + s, {"a" + s, "Wv" + s, "bv" + s}).add_operation("Tanh", "sv" + s, {"v" + s})
                .add_operation("HadamardProduct", "h1_" + s, {"su" + s, "sv" + s}).add_operation("HadamardProduct", "h2_" + s, {"h1_" + s, "a" + s})
                .add_operation("CellWiseSum", "x" + std::to_string(l + 1), {x, "h2_" + s});
            x = "x" + std::to_string(l + 1);
        }
        bd.add_operation("Linear", "out", {x, "Wout", "bout"});
        auto tape = bd.build(jit);
        tape->set_verbose(false);
        const auto xv = randn(static_cast<std::size_t>(c.batch) * kIn, 99, 1.0);
        const Tp X = bk->from_vector(xv, {c.batch, kIn});
        const Tp ones = bk->from_vector(std::vector<float>(static_cast<std::size_t>(c.batch) * kOut, 1.f), {c.batch, kOut});
        const std::string eng = std::string(Bk::kName), var = jit ? "jit" : "plain";
        if (!c.probe.empty()) {  // probe mode: accounting only, no timing (the probe's callbacks would disturb it)
            probe_step(c, eng, var, [&] { tape->forward({{"X", X}}); tape->backward_with_external_grad("out", ones); });
            continue;
        }
        emit(os, c, eng, var, "fwd", measure([&] { tape->forward({{"X", X}}); }, c.min_time));
        emit(os, c, eng, var, "fwd_bwd", measure([&] { tape->forward({{"X", X}}); tape->backward_with_external_grad("out", ones); }, c.min_time));
        if (std::getenv("LOGDS_PROFILE")) {  // per operator-type wall time of our tape
            tape->profile(true);
            for (int i = 0; i < 10; ++i) { tape->forward({{"X", X}}); tape->backward_with_external_grad("out", ones); }
            std::cerr << "PROFILE " << eng << '/' << var << " (ms summed over 10 steps)\n" << tape->profile_report();
            tape->profile(false);
        }
        // split of the combined step: forward alone, then backward alone (forward re-run outside the timer)
        std::vector<double> bw;
        tape->forward({{"X", X}});
        emit(os, c, eng, var, "bwd_only", measure([&] { tape->backward_with_external_grad("out", ones); }, c.min_time));
    }
}

#ifdef MINI_WITH_TORCH
void run_libtorch_eager(const Cfg& c, const Params& P, std::ostream& os) {
    torch::NoGradGuard* none = nullptr;
    (void)none;
    std::map<std::string, torch::Tensor> p;
    for (auto& [n, q] : P.list) p[n] = torch::from_blob(const_cast<float*>(q.second.data()), q.first, torch::kFloat32).clone().set_requires_grad(true);
    const auto xv = randn(static_cast<std::size_t>(c.batch) * kIn, 99, 1.0);
    const torch::Tensor X = torch::from_blob(const_cast<float*>(xv.data()), {c.batch, kIn}, torch::kFloat32).clone();
    const torch::Tensor ones = torch::ones({c.batch, kOut});
    auto net = [&]() {
        torch::Tensor x = torch::addmm(p["bin"], X, p["Win"]);
        for (int l = 0; l < c.depth; ++l) {
            const auto s = std::to_string(l);
            auto z = torch::addmm(p["b" + s], x, p["W" + s]);
            auto a = torch::gelu(z, "tanh") * 0.5 + 0.1;
            auto su = torch::sigmoid(torch::addmm(p["bu" + s], a, p["Wu" + s]));
            auto sv = torch::tanh(torch::addmm(p["bv" + s], a, p["Wv" + s]));
            x = x + su * sv * a;
        }
        return torch::addmm(p["bout"], x, p["Wout"]);
    };
    auto eager_step = [&] {
        for (auto& [n, t] : p) t.mutable_grad() = torch::Tensor();
        net().backward(ones);
    };
    if (!c.probe.empty()) { probe_step(c, "libtorch-eager", "autograd", eager_step); return; }
    emit(os, c, "libtorch-eager", "autograd", "fwd", measure([&] { net(); }, c.min_time));
    emit(os, c, "libtorch-eager", "autograd", "fwd_bwd", measure(eager_step, c.min_time));
}
#endif
}  // namespace

int main(int argc, char** argv) {
    Cfg c;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return std::string(argv[++i]); };
        if (a == "--depth") c.depth = std::stoi(next());
        else if (a == "--width") c.width = std::stoi(next());
        else if (a == "--batch") c.batch = std::stoi(next());
        else if (a == "--threads") c.threads = std::stoi(next());
        else if (a == "--min-time") c.min_time = std::stod(next());
        else if (a == "--csv") c.csv = next();
        else if (a == "--only") c.only = next();
        else if (a == "--probe") c.probe = next();
    }
    kernels::set_threads(c.threads);
#ifdef MINI_WITH_TORCH
    at::set_num_threads(c.threads);
#endif
    auto want = [&](const char* n) { return c.only.empty() || c.only.find(n) != std::string::npos; };
    Params P(c);
    std::ofstream f;
    if (!c.csv.empty()) f.open(c.csv, std::ios::app);
    std::ostringstream buf;
    if (want("numcpp")) run_logds<NumCppBackend>(c, P, buf);
    if (want("std")) run_logds<StdBackend>(c, P, buf);
#ifdef MINI_WITH_TORCH
    if (want("torch")) run_logds<TorchBackend>(c, P, buf);
    if (want("libtorch")) run_libtorch_eager(c, P, buf);
#endif
    std::cout << "engine,variant,phase,depth,width,batch,threads,reps,median_ms,min_ms\n" << buf.str();
    if (f) f << buf.str();
    return 0;
}
