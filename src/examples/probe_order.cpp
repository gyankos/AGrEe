// probe_order.cpp - which pairwise contraction order does EinsumPlanner pick for the chain3 equation, and what flops does it count
#include <cstdio>
#include <map>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_path.hpp"
using namespace logds::AGREE;
int main() {
    struct C { int rank; double n, R; };
    for (C c : {C{7, 14, 14}, C{4, 18, 16}, C{2, 1000, 16}, C{3, 100, 8}}) {
        std::string lab; for (int i = 0; i < c.rank; ++i) lab += char('a' + i);
        const std::string g(1, lab.back());
        std::vector<std::string> in{lab, g + "y", "yz"};
        const std::string out = lab.substr(0, lab.size() - 1) + "z";
        std::map<char, double> sz; for (char ch : lab) sz[ch] = c.n; sz['y'] = c.R; sz['z'] = c.R;
        const EinsumPlan p = EinsumPlanner::plan(in, out, sz);
        std::printf("rank %d n %g R %g: %s  (flops %.4g, naive %.4g, dp=%d)\n", c.rank, c.n, c.R, p.describe().c_str(), p.flops, p.naive_flops, int(p.dp));
    }
}
// (appended) per-call cost of planning + estimating, which NdVec::einsum pays on every call
#include <chrono>
#include "logds/AGREE/computation_graph/operands/backends/std/nd_vec_tensor.hpp"
struct Timer { Timer() {
    using clk = std::chrono::steady_clock;
    std::vector<std::string> in{"abcde", "ey", "yz"}; const std::string out = "abcdz";
    std::map<char, double> sz; for (char ch : std::string("abcde")) sz[ch] = 10; sz['y'] = 16; sz['z'] = 16;
    std::map<char, std::int64_t> si; for (auto& [c, v] : sz) si[c] = static_cast<std::int64_t>(v);
    std::vector<double> numels{1e5, 160, 256};
    auto t = [&](const char* nm, auto&& f) { for (int i = 0; i < 2000; ++i) f(); const auto a = clk::now(); for (int i = 0; i < 20000; ++i) f(); std::printf("  %-34s %.2f us/call\n", nm, std::chrono::duration<double, std::micro>(clk::now() - a).count() / 20000); };
    std::printf("planning overhead per call (chain3 r5 n10 R16):\n");
    t("EinsumPlanner::plan", [&] { auto p = logds::AGREE::EinsumPlanner::plan(in, out, sz); asm volatile("" :: "r"(&p) : "memory"); });
    t("NdVec::estimate_einsum_cost", [&] { auto e = logds::AGREE::NdVec::estimate_einsum_cost("abcde,ey,yz->abcdz", {{10,10,10,10,10},{10,16},{16,16}}, {1.0,1.0,1.0}, std::vector<bool>{false,false,false}, false, {}); asm volatile("" :: "r"(&e) : "memory"); });
} } g_timer;
