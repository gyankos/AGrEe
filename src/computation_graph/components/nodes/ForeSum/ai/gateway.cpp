#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/gateway.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include <fstream>
#include <limits>
namespace logds::AGREE::coo::routes::experts {
namespace {
// the class names of the file (the family prefix of the case names) -> the structure class; text only at load
QClass class_of(const std::string& n) {
    if (n == "outer2") return QClass::Outer; if (n == "batched") return QClass::Batched; if (n == "chain3") return QClass::Chain3; if (n == "star") return QClass::Star; if (n == "triangle") return QClass::Triangle;
    return QClass::Other;
}
}  // namespace
LoadError Gateway::load(const std::string& path) {
    std::ifstream in(path); if (!in) return LoadError::CannotOpen;
    std::string kw; int ver = 0;
    if (!(in >> kw >> ver) || kw != "gateway" || ver != 1) return LoadError::NotGateway;
    Cls tmp[kQClasses];
    while (in >> kw) {
        if (kw != "class") return LoadError::BadGateway;
        std::string cname; std::size_t n = 0; if (!(in >> cname >> n)) return LoadError::BadGateway;
        const QClass qc = class_of(cname); if (qc == QClass::Other) return LoadError::BadGatewayClass;
        Cls& c = tmp[static_cast<std::size_t>(qc)];
        c.n = n; c.np = (n + kPad - 1) / kPad * kPad; if (c.np == 0) c.np = kPad;
        c.key.assign(n, 0); c.slope.assign(static_cast<std::size_t>(kSeg) * c.np, 0.f); c.icpt.assign(static_cast<std::size_t>(kSeg) * c.np, 1e30f); c.lin.assign(static_cast<std::size_t>(kLin) * c.np, 0.f);
        for (std::size_t i = 0; i < n; ++i) {
            std::string rk, rn; if (!(in >> rk >> rn) || rk != "route") return LoadError::BadGateway;
            const RouteKey key = parse_route(rn); if (key == 0) return LoadError::BadGateway;   // the one name -> number conversion
            c.key[i] = key;
            for (int s = 0; s < kSeg; ++s) { float a, b; if (!(in >> a >> b)) return LoadError::BadGateway; c.slope[static_cast<std::size_t>(s) * c.np + i] = a; c.icpt[static_cast<std::size_t>(s) * c.np + i] = b; }
            for (int k = 0; k < kLin; ++k) { float w; if (!(in >> w)) return LoadError::BadGateway; c.lin[static_cast<std::size_t>(k) * c.np + i] = w; }
        }
    }
    if (!in.eof()) return LoadError::ReadError;
    for (std::size_t q = 0; q < kQClasses; ++q) cls_[q] = std::move(tmp[q]);
    return LoadError::Ok;
}
std::size_t Gateway::score(QClass qc, const GatewayX& x, float* out) const noexcept {
    const Cls& c = cls_[static_cast<std::size_t>(qc)]; if (!c.n) return 0;
    int seg = static_cast<int>(x.d); seg = seg < 0 ? 0 : (seg >= kSeg ? kSeg - 1 : seg);   // knots at 1..8: unit-width segments
    const float v[5] = {x.d, x.de, x.oc, x.ns, x.nd};
    gateway_simd::score(c.slope.data(), c.icpt.data(), c.lin.data(), c.np, seg, v, out);
    return c.n;
}
}  // namespace logds::AGREE::coo::routes::experts
