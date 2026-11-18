// bench_layouts.cpp - the Coo layout kept between operators against the same graph executed dense.
// Graph: X (input, COO) -> h1 = X*W1 -> r = ReLU(h1) -> h2 = r*W2 -> o = ReLU(h2); forward and forward+backward, one process per call.
//   bench_layouts --n 2048 --density 0.01 --mode sparse|dense [--min-time 0.5] [--csv out.csv]
// Output: n,density,mode,phase,reps,median_ms,min_ms,sparse_fwd,sparse_bwd,densified
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include "logds/AGREE/grad_engine/config.hpp"
using namespace logds::AGREE;
using A = StdBackend::tensor_type;
using clk = std::chrono::steady_clock;
template <class F> std::pair<double, double> timeit(F f, double min_time, int& reps) {
    f(); f();
    std::vector<double> ts; double total = 0;
    while (total < min_time || ts.size() < 7) { const auto t0 = clk::now(); f(); const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count(); ts.push_back(ms); total += ms / 1e3; }
    std::sort(ts.begin(), ts.end()); reps = static_cast<int>(ts.size());
    return {ts[ts.size() / 2], ts.front()};
}
int main(int argc, char** argv) {
    std::size_t n = 2048; double density = 0.01, min_time = 0.5; std::string mode = "sparse", csv; bool prof = false;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--n") n = std::stoul(v); else if (k == "--density") density = std::stod(v); else if (k == "--mode") mode = v; else if (k == "--min-time") min_time = std::stod(v); else if (k == "--csv") csv = v; else if (k == "--profile") prof = v == "1";
    }
    auto b = std::make_shared<StdBackend>();
    std::mt19937 g(7); std::uniform_real_distribution<float> u(0.f, 1.f), w(-1.f, 1.f);
    const std::size_t numel = n * n; std::vector<float> x(numel, 0.f), w1(numel), w2(numel), up(numel);
    std::vector<std::uint64_t> keys; std::vector<float> vals;
    for (std::size_t i = 0; i < numel; ++i) if (u(g) < density) { x[i] = w(g); keys.push_back(i); vals.push_back(x[i]); }
    for (auto& v : w1) v = w(g); for (auto& v : w2) v = w(g); for (auto& v : up) v = w(g);
    const IntShape sh{static_cast<std::int64_t>(n), static_cast<std::int64_t>(n)};
    TapeBuilder<A> bd(b);
    bd.register_input("X", Shape{static_cast<std::int64_t>(n), static_cast<std::int64_t>(n)});
    bd.register_parameter("W1", b->from_vector(w1, sh)); bd.register_parameter("W2", b->from_vector(w2, sh));
    auto tape = bd.add_operation("HadamardProduct", "h1", {"X", "W1"}).add_operation("ReLU", "r", {"h1"}).add_operation("HadamardProduct", "h2", {"r", "W2"}).add_operation("ReLU", "o", {"h2"}).build();
    tape->set_verbose(false);
    auto c = std::make_shared<coo::Coo>(coo::Coo::from_sorted_unique(coo::Dims{static_cast<std::int64_t>(n), static_cast<std::int64_t>(n)}, keys, vals));
    const A xd = b->from_vector(x, sh), upd = b->from_vector(up, sh);
    const bool sparse = mode == "sparse";
    auto fwd = [&] { if (sparse) tape->forward({}, {{"X", c}}); else tape->forward({{"X", xd}}); };
    auto fb = [&] { fwd(); tape->backward_with_external_grad("o", upd); };
    if (prof) { tape->profile(true); fb(); tape->profile(true); for (int i = 0; i < 5; ++i) fb(); std::cerr << tape->profile_report(); }
    int r1 = 0, r2 = 0; layout_stats().reset();
    const auto f = timeit(fwd, min_time, r1);
    const auto s_f = layout_stats().sparse_fwd.load() / static_cast<std::uint64_t>(r1 + 2), d_f = layout_stats().densified.load() / static_cast<std::uint64_t>(r1 + 2);
    layout_stats().reset();
    const auto fbk = timeit(fb, min_time, r2);
    const auto s_b = layout_stats().sparse_bwd.load() / static_cast<std::uint64_t>(r2 + 2);
    std::ostringstream os;
    os << n << ',' << density << ',' << mode << ",fwd," << r1 << ',' << f.first << ',' << f.second << ',' << s_f << ",0," << d_f << '\n'
       << n << ',' << density << ',' << mode << ",fwd_bwd," << r2 << ',' << fbk.first << ',' << fbk.second << ',' << s_f << ',' << s_b << ",-\n";
    std::cout << os.str();
    if (!csv.empty()) std::ofstream(csv, std::ios::app) << os.str();
}
