// bench_yaml.cpp - THE C++ entry point of the benchmarks: the model (graph, parameters, operations) comes from a YAML file and every tensor from a .npy file,
// so the Python twin (python/logds/AGREE/experiments/commons/bench_yaml.py) reads exactly the same bytes. One process runs one case (cases are listed with --list).
//
//   bench_yaml --config experiments/jit.yaml --list
//   bench_yaml --config experiments/jit_memory.yaml --case L4_H128_B128 --impl std --engine auto --variant jit --csv out.csv [--min-time 0.3] [--dump dir]
//
// Config file : suite, defaults{min_time, threads}, cases[{id, attrs{...}, model: path, tensors: dir, reference: dir}]   (paths relative to the config file)
// Model file  : STRUCTURE only - inputs[{name, shape}], parameters[{name, shape, requires_grad}], operations[{type, name, inputs, params}], output: node,
//               external_grad: ones | <name>
// Tensors     : a directory with <name>.npy for every input / parameter (and external gradient): a separate argument, `--tensors DIR` overrides the case's
// Reference   : a directory with out.npy and grad_<parameter>.npy (float64 truth from python/logds/AGREE/data_gen/gen_experiments.py): `--reference DIR` overrides the case's; `--reference none` skips the check
// CSV (shared with the Python runner, so rows merge with cat):
//   suite,case,attrs,impl,variant,engine,phase,threads,reps,median_ms,min_ms,err_out,err_grad,extra
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <yaml-cpp/yaml.h>

#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/utilities/npy.hpp"
#include "logds/AGREE/utilities/yaml_util.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/einsum_engine.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/learned_prior.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/run_params.hpp"

using namespace logds::AGREE;
namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

namespace {

static bool g_open_gate = false;
struct Args { bool profile = false, sparse_inputs = false, grad_pattern = false, keep_compact = false; std::string dot; std::string sparse_params;   // sparse_params: comma list of PARAMETERS bound as pinned COO (the fixed-mask parameter of the prototype memory); grad_pattern: their gradient only at the stored cells
     std::string model, tensors, reference, config, case_id, impl = "std", engine = "legacy", variant = "jit", csv, dump, phases = "fwd,fwd_bwd"; double min_time = -1; bool list = false; int threads = -1; };
static std::string g_forced;   // --force-route
// the run parameters appended to every row (key=value, '|'-separated, same keys as the Python bench where they exist): what is not in the engine / variant columns
static std::string params_extra(const Args& A) {
    static const coo::ParamList base = coo::run_parameters("bench_yaml", "");
    std::ostringstream o;
    for (const auto& kv : base) if (kv.first == "route_models" || kv.first == "learned_prior" || kv.first == "gemm" || kv.first == "cpu_affinity" || kv.first == "OMP_NUM_THREADS" || kv.first == "MKL_NUM_THREADS" || kv.first == "build" || kv.first == "machine") { std::string v = kv.second; for (char& c : v) if (c == '|' || c == ',' || c == '\n') c = ';'; o << "|" << kv.first << "=" << v; }
    o << "|sparse_params=" << (A.sparse_params.empty() ? "-" : A.sparse_params) << "|grad_pattern=" << (A.grad_pattern ? 1 : 0) << "|keep_compact=" << (A.keep_compact ? 1 : 0) << "|forced_route=" << (g_forced.empty() ? "-" : g_forced) << "|open_gate=" << (g_open_gate ? 1 : 0) << "|node_memo=" << einsum_engine_params().node_memo << "|min_time=" << A.min_time;
    return o.str();
}

std::vector<std::string> split(const std::string& s, char c) { std::vector<std::string> o; std::stringstream ss(s); std::string t; while (std::getline(ss, t, c)) if (!t.empty()) o.push_back(t); return o; }

struct Stat { double median_ms, min_ms; std::size_t reps; };
template <class F> Stat measure(F&& step, double min_time) {
    for (int i = 0; i < 3; ++i) step();
    std::vector<double> ts; const auto t0 = clk::now();
    while (true) {
        const auto a = clk::now(); step(); const auto b = clk::now();
        ts.push_back(std::chrono::duration<double, std::milli>(b - a).count());
        const double total = std::chrono::duration<double>(b - t0).count();
        if ((total >= min_time && ts.size() >= 5) || total > 6.0 || ts.size() >= 20000) break;
    }
    std::sort(ts.begin(), ts.end());
    return {ts[ts.size() / 2], ts.front(), ts.size()};
}

double rel_err(const std::vector<float>& got, const npy::Array& ref) {   // max |got - ref| / max(max|ref|, 1e-6)
    if (got.size() != ref.size()) return std::numeric_limits<double>::infinity();
    double m = 0, e = 0;
    for (std::size_t i = 0; i < got.size(); ++i) { m = std::max(m, std::abs(static_cast<double>(ref.data[i]))); e = std::max(e, std::abs(static_cast<double>(got[i]) - ref.data[i])); }
    return e / std::max(m, 1e-6);
}

std::string attrs_string(const YAML::Node& a) {
    std::string s; if (!a) return s;
    for (auto it = a.begin(); it != a.end(); ++it) { if (!s.empty()) s += ';'; s += it->first.as<std::string>() + "=" + it->second.as<std::string>(); }
    return s;
}

template <class Bk>
int run_case(const Args& A, const YAML::Node& cfg, const YAML::Node& cs, const fs::path& dir) {
    using Tp = typename Bk::tensor_type;
    const std::string mrel = A.model.empty() ? cs["model"].as<std::string>() : A.model;
    const YAML::Node model = YAML::LoadFile(A.model.empty() ? (dir / mrel).string() : A.model);
    const fs::path tdir = A.tensors.empty() ? dir / cs["tensors"].as<std::string>() : fs::path(A.tensors);
    // reference directory: --reference DIR | none, else the case's `reference` (relative to the config file); absent = no check
    fs::path rdir;
    if (A.reference == "none") {}
    else if (!A.reference.empty()) rdir = A.reference;
    else if (!cs.IsNull() && cs["reference"]) rdir = dir / cs["reference"].as<std::string>();
    const YAML::Node defaults = !cfg.IsNull() ? cfg["defaults"] : YAML::Node();
    const double min_time = A.min_time >= 0 ? A.min_time : (defaults && defaults["min_time"] ? defaults["min_time"].as<double>() : 0.3);
    const int threads = A.threads > 0 ? A.threads : (defaults && defaults["threads"] ? defaults["threads"].as<int>() : 1);
    const std::string case_name = !cs.IsNull() ? cs["id"].as<std::string>() : tdir.filename().string();
    auto bk = std::make_shared<Bk>();
    EinsumEngine eng{}; if (!parse_einsum_engine(A.engine, eng)) { std::cerr << "unknown --engine " << A.engine << "\n"; return 2; }
    set_einsum_engine(eng);
    auto load_tensor = [&](const fs::path& f) { return npy::read(f.string()); };
    auto to_tp = [&](const npy::Array& a) { return bk->from_vector(std::span<const float>(a.data.data(), a.data.size()), IntShape(a.shape.begin(), a.shape.end())); };
    std::map<std::string, std::int64_t> syms;   // dimension symbols, bound by the tensors
    auto bind = [&](const YAML::Node& declared, const npy::Array& a, const std::string& what) {
        if (declared.size() != a.shape.size()) throw std::runtime_error(std::format("{}: rank {} declared, tensor has {}", what, declared.size(), a.shape.size()));
        for (std::size_t k = 0; k < a.shape.size(); ++k) {
            const std::string t = declared[k].Scalar();
            if (!t.empty() && std::all_of(t.begin(), t.end(), [](unsigned char c) { return std::isdigit(c); })) { if (std::stoll(t) != a.shape[k]) throw std::runtime_error(std::format("{}: dimension {} declared {} but is {}", what, k, t, a.shape[k])); }
            else { auto [it, fresh] = syms.emplace(t, a.shape[k]); if (!fresh && it->second != a.shape[k]) throw std::runtime_error(std::format("{}: symbol {} is {} elsewhere but {} here", what, t, it->second, a.shape[k])); }
        }
    };
    const bool jit = A.variant == "jit";
    TapeBuilder<Tp> bd(bk);
    bd.set_grad_clip(GradClip::off());
    std::map<std::string, Tp> inputs; std::vector<std::string> params;
    std::vector<std::string> sp_names; { std::stringstream ss(A.sparse_params); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) sp_names.push_back(t); }
    std::map<std::string, std::vector<float>> pmask;   // dense values of the fixed-mask parameters (the reference gradient is compared on their stored cells only)
    std::map<std::string, std::shared_ptr<coo::Coo>> sparse;   // --sparse-inputs: inputs that have <name>.keys/.vals/.dims.npy files are bound as COO (primary representation, see GradientTape::forward(dense, sparse))
    for (auto&& n : model["inputs"]) {
        const auto name = n["name"].as<std::string>(); const auto a = load_tensor(tdir / (name + ".npy")); bind(n["shape"], a, name); bd.register_input(name, yaml::shape_from_yaml(n["shape"]));
        if (A.sparse_inputs && fs::exists(tdir / (name + ".keys.npy"))) sparse.emplace(name, std::make_shared<coo::Coo>(coo::load_coo((tdir / name).string())));
        else inputs.emplace(name, to_tp(a));
    }
    std::vector<YAML::Node> init_params;
    for (auto&& n : model["parameters"]) {
        const auto name = n["name"].as<std::string>(); const bool rg = n["requires_grad"].as<bool>(true);
        if (n["init"] && n["init"].IsScalar()) { init_params.push_back(n); continue; }   // `init: ones` / `zeros`: made here; a map (`{type: …}`, as the pipeline and AGrEe write) is a training start, the measured values are the tensor files
        const auto a = load_tensor(tdir / (name + ".npy")); bind(n["shape"], a, name);
        bd.register_parameter(name, to_tp(a), {.requires_grad = rg}); if (rg) params.push_back(name);
        if (std::find(sp_names.begin(), sp_names.end(), name) != sp_names.end()) {   // fixed-mask parameter: its stored cells are the primary representation
            coo::Dims dm(a.shape.begin(), a.shape.end());
            sparse.emplace(name, std::make_shared<coo::Coo>(coo::Coo::from_dense(a.data.data(), dm))); pmask.emplace(name, std::vector<float>(a.data.begin(), a.data.end()));
        }
    }
    for (auto& n : init_params) {   // parameters created from the resolved symbols (ones / zeros)
        const auto name = n["name"].as<std::string>(); const bool rg = n["requires_grad"].as<bool>(true);
        IntShape shp; for (auto&& d : n["shape"]) { const std::string t = d.Scalar(); shp.push_back(std::isdigit(static_cast<unsigned char>(t[0])) ? std::stoll(t) : syms.at(t)); }
        bd.register_parameter(name, bk->from_vector(std::vector<float>(element_count(shp), n["init"].as<std::string>() == "ones" ? 1.f : 0.f), shp), {.requires_grad = rg}); if (rg) params.push_back(name);
    }
    for (auto&& o : model["operations"]) {
        std::vector<std::string> in; for (auto&& x : o["inputs"]) in.push_back(x.as<std::string>());
        auto bag = yaml::bag_from_yaml(o["params"]);
        if (A.grad_pattern && o["type"].as<std::string>() == "EinsteinSum") bag.set("grad_pattern", std::string("on"));
        bd.add_operation(o["type"].as<std::string>(), o["name"].as<std::string>(), in, {.params = bag});
    }
    const auto t_b0 = clk::now();
    auto tape = bd.build(jit);
    const double t_build_ms = std::chrono::duration<double, std::milli>(clk::now() - t_b0).count();
    tape->set_verbose(false);
    if (A.keep_compact) tape->set_keep_compact_grads(true);   // --keep-compact: the gradient of a sparse parameter stays nnz floats after backward (the timed loop never builds a dense one)
    const std::string out_node = model["output"].as<std::string>();
    Tp ext = bk->zeros({1, 1}); double t_ffwd_ms = 0, t_ffb_ms = 0;
    {   // all-ones gradient of the output's shape, or a file
        const auto t_f0 = clk::now(); tape->forward(inputs, sparse); t_ffwd_ms = std::chrono::duration<double, std::milli>(clk::now() - t_f0).count();   // cold: the first forward (the route decisions are made here)
        const auto shp = bk->shape(tape->tensor(out_node).data);
        const fs::path egf = tdir / "_external_grad.npy";
        if (fs::exists(egf)) ext = to_tp(load_tensor(egf)); else ext = bk->from_vector(std::vector<float>(element_count(shp), 1.f), shp);
    }
    // ---- precision first: output and parameter gradients against the float64 reference ----
    double err_out = std::nan(""), err_grad = std::nan("");
    { const auto t_g0 = clk::now(); tape->forward(inputs, sparse); tape->backward_with_external_grad(out_node, ext); t_ffb_ms = std::chrono::duration<double, std::milli>(clk::now() - t_g0).count(); }   // cold: the first forward + backward
    if (!rdir.empty() && fs::exists(rdir / "out.npy")) {
        err_out = rel_err(bk->to_vector(tape->tensor(out_node).data), npy::read((rdir / "out.npy").string()));
        err_grad = 0;
        for (const auto& p : params) {
            tape->tensor(p).materialize_compact(*bk); auto& tp = tape->tensor(p); if (!tp.has_grad()) { err_grad = std::numeric_limits<double>::infinity(); continue; } const auto& g = tp.grad;
            auto refg = npy::read((rdir / ("grad_" + p + ".npy")).string());
            if (A.grad_pattern && pmask.count(p)) { const auto& pm = pmask.at(p); for (std::size_t i = 0; i < refg.data.size() && i < pm.size(); ++i) if (pm[i] == 0.f) refg.data[i] = 0.f; }   // the gradient of a fixed-mask parameter lives on its stored cells
            err_grad = std::max(err_grad, rel_err(bk->to_vector(g), refg));
        }
    }
    if (!A.dump.empty()) {
        fs::create_directories(A.dump);
        const auto o = bk->to_vector(tape->tensor(out_node).data); const auto sh = bk->shape(tape->tensor(out_node).data);
        npy::write((fs::path(A.dump) / (case_name + "_out.npy")).string(), std::vector<std::int64_t>(sh.begin(), sh.end()), o.data());
        for (auto& p : params) { tape->tensor(p).materialize_compact(*bk); const auto g = bk->to_vector(tape->tensor(p).grad); const auto s2 = bk->shape(tape->tensor(p).grad);
            npy::write((fs::path(A.dump) / (case_name + "_grad_" + p + ".npy")).string(), std::vector<std::int64_t>(s2.begin(), s2.end()), g.data()); }
    }
    if (A.profile) { tape->profile(true); for (int i = 0; i < 20; ++i) { tape->forward(inputs, sparse); tape->backward_with_external_grad(out_node, ext); } std::cerr << tape->profile_report(); tape->profile(false); }
    // ---- time ----
    std::ostream* os = &std::cout; std::ofstream fo;
    if (!A.csv.empty()) { const bool fresh = !fs::exists(A.csv) || fs::file_size(A.csv) == 0; fo.open(A.csv, std::ios::app); os = &fo;
        if (fresh) fo << "suite,case,attrs,impl,variant,engine,phase,threads,reps,median_ms,min_ms,err_out,err_grad,extra\n"; }
    const std::string suite = !cfg.IsNull() ? cfg["suite"].as<std::string>("suite") : std::string("adhoc");
    auto phases = split(A.phases, ','); for (const char* cp : {"cold_build", "cold_first_fwd", "cold_first_fwd_bwd"}) if (std::find(phases.begin(), phases.end(), cp) == phases.end()) phases.push_back(cp);   // time-to-first-result rows (one sample each)
    for (const auto& ph : phases) {
        reset_einsum_engine_stats();
        Stat st{};
        if (ph == "fwd") st = measure([&] { tape->forward(inputs, sparse); }, min_time);
        else if (ph == "bind") { st = measure([&] { for (auto& [nm, c] : sparse) { auto cp = std::make_shared<coo::Coo>(*c); tape->bind_sparse({{nm, cp}}); } }, min_time); tape->bind_sparse(sparse); }   // the cost of binding the sparse inputs alone
        else if (ph == "fwd_bwd") st = measure([&] { tape->forward(inputs, sparse); tape->backward_with_external_grad(out_node, ext); }, min_time);
        else if (ph == "cold_build") st = {t_build_ms, t_build_ms, 1};
        else if (ph == "cold_first_fwd") st = {t_ffwd_ms, t_ffwd_ms, 1};
        else if (ph == "cold_first_fwd_bwd") st = {t_ffb_ms, t_ffb_ms, 1};
        else { std::cerr << "unknown phase " << ph << "\n"; return 2; }
        const auto s = einsum_engine_stats();
        std::ostringstream extra; extra << "auto_used=" << s.auto_used << "|gated_dense=" << s.gated_dense << "|memo_hits=" << s.memo_hits << "|convert_ms=" << s.convert_ms << "|auto_ms=" << s.auto_ms << "|pinned_hits=" << s.pinned_hits << "|sparse_inputs=" << sparse.size() << "|gated_legacy=" << s.gated_legacy << "|dense_fused=" << s.dense_fused << "|calls=" << s.calls << params_extra(A);
        *os << suite << ',' << case_name << ',' << attrs_string(!cs.IsNull() ? cs["attrs"] : YAML::Node()) << ',' << "logds-" << Bk::kName << ',' << (jit ? "jit" : "plain") << ',' << (A.engine + (A.engine != "auto" ? "" : coo::routes::cold() ? "-cold" : (!einsum_engine_params().meta_gate && !g_open_gate) ? "-prev" : A.sparse_inputs ? "+bound" : "") + (A.engine == "auto" && g_open_gate ? "+open" : "") + (A.engine == "auto" && coo::routes::param("routes.prior") != 0 ? "+prior" : "")) << ',' << ph << ',' << threads << ','
            << st.reps << ',' << st.median_ms << ',' << st.min_ms << ',' << err_out << ',' << err_grad << ',' << extra.str() << '\n';
    }
    if (!A.dot.empty()) std::ofstream(A.dot) << tape->to_dot();   // per-node decisions (route, replays / decisions)
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    // (g_forced / g_params: the parameters of this run, appended to every row's extra column)
    Args A;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i]; auto v = [&]() { if (i + 1 >= argc) { std::cerr << "missing value for " << k << "\n"; std::exit(2); } return std::string(argv[++i]); };
        if (k == "--config") A.config = v(); else if (k == "--case") A.case_id = v(); else if (k == "--model") A.model = v(); else if (k == "--tensors") A.tensors = v(); else if (k == "--reference") A.reference = v(); else if (k == "--impl") A.impl = v(); else if (k == "--engine") A.engine = v();
        else if (k == "--variant") A.variant = v(); else if (k == "--csv") A.csv = v(); else if (k == "--dump") A.dump = v(); else if (k == "--phases") A.phases = v();
        else if (k == "--sparse-params") A.sparse_params = v(); else if (k == "--grad-pattern") A.grad_pattern = true; else if (k == "--keep-compact") A.keep_compact = true; else if (k == "--profile") A.profile = true; else if (k == "--dot") A.dot = v(); else if (k == "--min-time") A.min_time = std::stod(v()); else if (k == "--tensors") A.tensors = v(); else if (k == "--reference") A.reference = v(); else if (k == "--threads") A.threads = std::stoi(v()); else if (k == "--list") A.list = true; else if (k == "--sparse-inputs") A.sparse_inputs = true;
        else if (k == "--force-route") { g_forced = argv[++i]; coo::routes::set_force_route(g_forced.c_str()); auto& P = einsum_engine_params(); P.meta_gate = false; P.gate_ratio = -1; P.spmm_over_gemm = 0; P.min_dense_work_ns = 0; } else if (k == "--list-routes") { coo::routes::ensure_builtin_routes(); for (const auto& n : coo::routes::route_names()) std::printf("%s\n", n.c_str()); return 0; } else if (k == "--prior") { coo::routes::ensure_builtin_routes(); std::string why; if (!coo::prior::load_file(argv[++i], &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 2; } coo::routes::set_param("routes.prior", 1.0); } else if (k == "--open-gate") { auto& P = einsum_engine_params(); P.meta_gate = false; P.gate_ratio = -1; P.spmm_over_gemm = 0; P.min_dense_work_ns = 0; g_open_gate = true; } else if (k == "--cold") coo::routes::set_cold(true); else if (k == "--no-meta-gate") einsum_engine_params().meta_gate = false; else if (k == "--share-rowsums") einsum_engine_params().share_rowsums = std::atoi(argv[++i]) != 0; else if (k == "--node-memo") einsum_engine_params().node_memo = std::atoi(argv[++i]);   // per-node decision cache: replays per full decision (0 = off)
        else { std::cerr << "unknown option " << k << "\n"; return 2; }
    }
    if (A.config.empty() && (A.model.empty() || A.tensors.empty())) { std::cerr << "usage: bench_yaml (--config file.yaml (--list | --case id) | --model m.yaml --tensors dir) [--impl std|numcpp] [--engine legacy|auto] [--variant plain|jit] [--phases fwd,fwd_bwd] [--min-time s] [--csv f] [--dump dir] [--reference subdir]\n"; return 2; }
    // The decision model (route registry, compiled-in cost models, the LOGDS_EXPERTS / STUDENT / GATEWAY files) is set up ONCE here, before any timed phase: loading is never part of a decision or of a timing (CLAUDE.md). Before this, the first routed call
    // did it inside cold_first_fwd (profile: 92% of the instructions of a fs_gate first forward were the text parse of experts.txt). The legacy engine never routes and is left alone.
    const auto preload = [&] { if (A.engine == "auto") coo::routes::ensure_builtin_routes(); };
    if (A.config.empty()) { preload(); return A.impl == "numcpp" ? run_case<NumCppBackend>(A, YAML::Node(), YAML::Node(), fs::path(".")) : run_case<StdBackend>(A, YAML::Node(), YAML::Node(), fs::path(".")); }
    const YAML::Node cfg = YAML::LoadFile(A.config);
    const fs::path dir = fs::path(A.config).parent_path();
    if (A.list) { for (auto&& c : cfg["cases"]) std::cout << c["id"].as<std::string>() << '\n'; return 0; }
    for (auto&& c : cfg["cases"]) if (c["id"].as<std::string>() == A.case_id) {
        preload();
        return A.impl == "numcpp" ? run_case<NumCppBackend>(A, cfg, c, dir) : run_case<StdBackend>(A, cfg, c, dir);
    }
    std::cerr << "case '" << A.case_id << "' not found in " << A.config << "\n";
    return 2;
}
