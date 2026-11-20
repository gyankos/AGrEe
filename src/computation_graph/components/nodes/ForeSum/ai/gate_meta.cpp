#include "logds/AGREE/sync.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/gate_meta.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>

namespace logds::AGREE::gate_meta {
namespace {
meta::RegretTree<F, C> g_tree;
logds::sync::Mutex g_mu;
bool g_loaded = false, g_init = false;
const char* kDefault =
#include "gate_meta_default.inc"
    ;
void init_once() {
    if (g_init) return;
    g_init = true;
    std::string why; if (!load_text(kDefault, &why) && std::getenv("LOGDS_DEBUG_ROUTES")) std::fprintf(stderr, "gate_meta: compiled-in tree: %s\n", why.c_str());
    if (const char* e = std::getenv("LOGDS_GATE_META")) if (!load_file(e, &why)) std::fprintf(stderr, "gate_meta: %s\n", why.c_str());
}
}  // namespace
Model& model() { static Model m; return m; }
bool tree_loaded() { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); init_once(); return g_loaded; }
bool load_text(const std::string& text, std::string* why) {
    std::istringstream is(text); std::string tag; Model m;
    if (!(is >> tag) || tag != "model") { if (why) *why = "no model line"; return false; }
    is >> m.l[0] >> m.l[1] >> m.d[0] >> m.d[1] >> m.d[2] >> m.r[0] >> m.r[1] >> m.r[2];
    std::string rest, line; std::getline(is, line); while (std::getline(is, line)) rest += line + "\n";
    meta::RegretTree<F, C> t;
    try { t.deserialize(rest); } catch (const std::exception& e) { if (why) *why = e.what(); return false; }
    model() = m; g_tree = std::move(t); g_loaded = true; return true;
}
bool load_file(const std::string& path, std::string* why) {
    std::ifstream f(path); if (!f) { if (why) *why = "cannot read " + path; return false; }
    std::stringstream ss; ss << f.rdbuf(); return load_text(ss.str(), why);
}
std::string dump_text(const Model& m, const meta::RegretTree<F, C>& t) {
    std::ostringstream os; os.precision(10);
    os << "model " << m.l[0] << ' ' << m.l[1] << ' ' << m.d[0] << ' ' << m.d[1] << ' ' << m.d[2] << ' ' << m.r[0] << ' ' << m.r[1] << ' ' << m.r[2] << '\n' << t.serialize();
    return os.str();
}
C decide(const Inputs& x, double* margin) {
    { logds::sync::Guard<logds::sync::Mutex> lk(g_mu); init_once(); }
    const Model& m = model();
    if (g_loaded) { const auto p = g_tree.predict(features(m, x)); if (margin) *margin = p.margin; return p.choice; }
    const double t[3] = {pred_legacy(m, x), pred_dense(m, x), pred_routes(m, x)};
    if (margin) *margin = 0;
    return static_cast<C>(std::min_element(t, t + 3) - t);
}
}  // namespace logds::AGREE::gate_meta
