// bench_engine.cpp - forward and forward+backward of tapes whose EinsteinSum nodes see sparse operands: the legacy einsum engine against the auto engine
// (registry / query planner), same tape, same data, JIT on. One process per call so state (plan cache, feedback) is per run.
//   bench_engine --workload spmm|chain3|star|batched --n 1024 --density 0.01 --backend std|numcpp --engine legacy|auto [--min-time 0.3] [--csv out.csv] [--threads 1]
// Output: workload,n,density,backend,engine,phase,reps,median_ms,min_ms,auto_used,fallback_dense,fallback_other,convert_ms_per_call,auto_ms_per_call,gated_dense,gated_tiny,count_hits,view_hits,calls,memo_hits
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
using namespace logds::AGREE;
using clk = std::chrono::steady_clock;
namespace {
std::vector<float> sparse_vec(std::size_t n, double density, std::uint32_t seed) {
    std::mt19937 g(seed); std::uniform_real_distribution<float> u(0.f, 1.f), w(-1.f, 1.f);
    std::vector<float> v(n); for (auto& x : v) x = u(g) < density ? w(g) : 0.f; return v;
}
std::vector<float> dense_vec(std::size_t n, double scale, std::uint32_t seed) {
    std::mt19937 g(seed); std::normal_distribution<float> w(0.f, static_cast<float>(scale));
    std::vector<float> v(n); for (auto& x : v) x = w(g); return v;
}
template <class F> std::pair<double, double> timeit(F f, double min_time, int& reps) {
    f(); f();
    std::vector<double> ts; double total = 0;
    while (total < min_time || ts.size() < 5) { const auto t0 = clk::now(); f(); const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count(); ts.push_back(ms); total += ms / 1000; if (ts.size() > 2000) break; }
    std::sort(ts.begin(), ts.end()); reps = static_cast<int>(ts.size());
    return {ts[ts.size() / 2], ts.front()};
}
template <class B>
int run(const std::string& wl, std::int64_t n, double density, const std::string& engine_name, double min_time, const std::string& csv, const std::string& backend_name) {
    using A = typename B::tensor_type;
    auto b = std::make_shared<B>();
    using Builder = TapeBuilder<A>;
    Builder bd(b);
    bd.set_grad_clip(GradClip::off());
    std::vector<std::string> params;
    A x;
    auto from = [&](const std::vector<float>& v, IntShape s) { return b->from_vector(v, s); };
    if (wl == "spmm") {          // X[B,I] sparse input times dense W[I,H]
        const std::int64_t Bt = 1024, I = n, H = 64;
        bd.register_input("X", Shape{"B", I});
        bd.register_parameter("W", from(dense_vec(I * H, 0.05, 1), {I, H}), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e", {"X", "W"}, {.params = {{"equation", "bi,ih->bh"}}});
        x = from(sparse_vec(Bt * I, density, 2), {Bt, I}); params = {"W"};
    } else if (wl == "chain3") { // X[B,I] sparse, W1[I,H], W2[H,K] in one 3-operand node
        const std::int64_t Bt = 1024, I = n, H = 64, K = 32;
        bd.register_input("X", Shape{"B", I});
        bd.register_parameter("W1", from(dense_vec(I * H, 0.05, 1), {I, H}), {.requires_grad = true}).register_parameter("W2", from(dense_vec(H * K, 0.1, 3), {H, K}), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e", {"X", "W1", "W2"}, {.params = {{"equation", "bi,ih,hk->bk"}}});
        x = from(sparse_vec(Bt * I, density, 2), {Bt, I}); params = {"W1", "W2"};
    } else if (wl == "star") {   // three tensors sharing s: X input, P2, P3 sparse parameters
        const std::int64_t S = n, Bd = 8, Xd = 16;
        bd.register_input("X", Shape{S, Bd, Xd});
        bd.register_parameter("P2", from(sparse_vec(S * Bd * Xd, density, 5), {S, Bd, Xd}), {.requires_grad = true}).register_parameter("P3", from(sparse_vec(S * Bd * Xd, density, 6), {S, Bd, Xd}), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e", {"X", "P2", "P3"}, {.params = {{"equation", "sbx,sby,sbz->s"}}});
        x = from(sparse_vec(S * Bd * Xd, density, 4), {S, Bd, Xd}); params = {"P2", "P3"};
    } else if (wl == "batched") { // S[b,i,k] sparse input times D[b,k,j] parameter
        const std::int64_t Bb = 8, I = n, K = 128, J = 32;
        bd.register_input("X", Shape{Bb, I, K});
        bd.register_parameter("D", from(dense_vec(Bb * K * J, 0.1, 7), {Bb, K, J}), {.requires_grad = true});
        bd.add_operation("EinsteinSum", "e", {"X", "D"}, {.params = {{"equation", "bik,bkj->bij"}}});
        x = from(sparse_vec(Bb * I * K, density, 8), {Bb, I, K}); params = {"D"};
    } else { std::cerr << "unknown workload\n"; return 2; }
    EinsumEngine eng; parse_einsum_engine(engine_name, eng); set_einsum_engine(eng);
    auto tape = bd.build(true);
    tape->set_verbose(false);
    std::map<std::string, A> ext;
    { auto outs = tape->transform({{"X", x}}); for (auto& [nm, v] : outs) ext.emplace(nm, b->from_vector(std::vector<float>(b->to_vector(v).size(), 1.f), b->shape(v))); }
    int reps_f = 0, reps_fb = 0;
    reset_einsum_engine_stats();
    const auto f = timeit([&] { (void)tape->transform({{"X", x}}); }, min_time, reps_f);
    const auto fb = timeit([&] { (void)tape->transform({{"X", x}}); tape->backward_with_multiple_external_grads(ext); }, min_time, reps_fb);
    const auto st = einsum_engine_stats();
    std::ostream* os = &std::cout; std::ofstream fo; if (!csv.empty()) { fo.open(csv, std::ios::app); os = &fo; }
    for (auto [ph, t, r] : {std::tuple<const char*, std::pair<double, double>, int>{"fwd", f, reps_f}, {"fwd_bwd", fb, reps_fb}})
        *os << wl << ',' << n << ',' << density << ',' << backend_name << ',' << engine_name << ',' << ph << ',' << r << ',' << t.first << ',' << t.second << ',' << st.auto_used << ',' << st.fallback_dense << ',' << st.fallback_other << ',' << (st.auto_used ? st.convert_ms / st.auto_used : 0) << ',' << (st.auto_used ? st.auto_ms / st.auto_used : 0) << ',' << st.gated_dense << ',' << st.gated_tiny << ',' << st.count_hits << ',' << st.view_hits << ',' << st.calls << ',' << st.memo_hits << '\n';
    // a numeric fingerprint, so legacy and auto can be compared from the outside
    double chk = 0; for (auto& [nm, v] : tape->transform({{"X", x}})) for (float q : b->to_vector(v)) chk += q;
    std::cerr << "checksum " << chk << '\n';
    return 0;
}
}  // namespace
int main(int argc, char** argv) {
    std::string wl = "spmm", engine = "legacy", backend = "std", csv; std::int64_t n = 1024; double density = 0.01, min_time = 0.3;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--workload") wl = v; else if (k == "--n") n = std::stoll(v); else if (k == "--density") density = std::stod(v); else if (k == "--engine") engine = v;
        else if (k == "--backend") backend = v; else if (k == "--min-time") min_time = std::stod(v); else if (k == "--csv") csv = v;
    }
    return backend == "numcpp" ? run<NumCppBackend>(wl, n, density, engine, min_time, csv, backend) : run<StdBackend>(wl, n, density, engine, min_time, csv, backend);
}
