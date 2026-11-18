// gateway.hpp - the piecewise-linear gateway: a constant-time route picker for SMALL queries, where the ~17 us decision of ForeSum (student + forests) costs more than the computation itself.
// Per query class and per route the log of the delivered time is a piecewise-linear function of d = log10(dflops) (nine unit-width segments: slope and intercept) plus a linear part in
//   de = log10(sparse density), oc = log10(output cells), ns / nd = number of sparse / dense operands.
//   score_r = slope_r[seg]*d + icpt_r[seg] + wde_r*de + woc_r*oc + wns_r*ns + wnd_r*nd,   seg = clamp(int(d), 0, 8)       (lower = faster)
// One SIMD pass (Highway, 6 FMAs per vector of routes) scores every route of the class: the tables are stored column-wise, [segment][route] and [term][route], so the loads are contiguous (no gather) - the
// segment is the same for all routes of a query. Trained on the small cases of the TRAIN split only by python/logds/AGREE/train_models/gateway/fit_gateway.py (file: "gateway 1"). The model is a member of experts::DecisionModel:
// set up once before any query, read-only afterwards (a plain pointer load: no lock, no reference count, no string). Route names are converted to numeric keys ONCE, at load.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/DecisionModel.hpp"
namespace logds::AGREE::coo::routes::experts {
enum class QClass : std::uint8_t { Other, Outer, Batched, Chain3, Star, Triangle, kCount };   // the structure class of a query (routes.cpp: query_class); Other has no gateway
constexpr std::size_t kQClasses = static_cast<std::size_t>(QClass::kCount);
struct GatewayX { float d, de, oc, ns, nd; };   // the query's inputs (see above)
class Gateway {
public:
    static constexpr int kSeg = 9, kLin = 4;
    static constexpr std::size_t kPad = 16;      // routes per class are padded to a multiple of 16 (>= the lanes of any target): no tail loop; padding scores +1e30
    LoadError load(const std::string& path);
    bool empty() const noexcept { for (const Cls& c : cls_) if (c.n) return false; return true; }
    std::size_t routes(QClass c) const noexcept { return cls_[static_cast<std::size_t>(c)].n; }
    std::uint64_t key(QClass c, std::size_t i) const noexcept { return cls_[static_cast<std::size_t>(c)].key[i]; }   // RouteKey (routes.hpp) of route i of the class
    // scores of the routes of the class into out[0 .. padded(c)) (the caller provides padded(c) floats); returns the number of routes
    std::size_t score(QClass c, const GatewayX& x, float* out) const noexcept;
    std::size_t padded(QClass c) const noexcept { return cls_[static_cast<std::size_t>(c)].np; }
private:
    struct Cls { std::size_t n = 0, np = 0; std::vector<std::uint64_t> key; std::vector<float> slope, icpt, lin; };   // slope/icpt: [kSeg][np], lin: [kLin][np]
    Cls cls_[kQClasses];
};
namespace gateway_simd { void score(const float* slope, const float* icpt, const float* lin, std::size_t np, int seg, const float* x /* d de oc ns nd */, float* out); }
}  // namespace logds::AGREE::coo::routes::experts
