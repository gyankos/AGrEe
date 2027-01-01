// tune_routes.cpp - retunes the route registry in C++ only (no Python): measures routes on the case files, fits the predictors, saves the models, reports the decision quality and compares against
// any other results table (e.g. a CSV written by a Python experiment).
//   tune_routes measure <cases_dir> <table.csv> [--only substr] [--family f] [--reps N] [--routes a,b] [--wants dense,coo] [--threads 2]   append measurements (--wants: also time run + conversion into those formats) (run one process per case for clean timings)
//   tune_routes refeat  <table.csv> <cases_dir[,dir...]>                                                    recompute the header features of every row from the case data (no timing)
//   tune_routes prune   <table.csv> <models.txt> [--slack 0.05]                                              keep only the routes needed to stay within slack of the best on every case (the others: non-automatic)
//   tune_routes estimate <table.csv> [--min-ms 0.05]                                                          per route: measured / estimated time of the installed cost model (the est_ms column written by measure / add-eq)
//   tune_routes split <table.csv> <train.csv> <test.csv> [--test-frac 0.25] [--seed 1] [--by case|group]   train / test split, stratified by group, a case never straddles the two
//   tune_routes estimate <table.csv> --models m.txt [--write out.csv]   re-estimate every row from its stored features with a fitted models file (no timing): run it on the TEST table
//   (measure / add-eq) --isolate 1 [--mem-limit-gb G] [--case-timeout S]   every case runs in a child process: a run that kills it (OOM killer, crash) or exceeds the time limit is recorded with status killed / timeout and skipped, and the case is measured again; 0 = in-process
//   tune_routes witnesses [table.csv]       every route runs on the witness query its algorithm declares, checked against a brute-force dense reference (exit 1 if one does not); with a table the witnesses are measured into it
//   (measure, cover, add-eq, conversions: the machine constants llc_cells / hp4_us / hp2_us are measured into $LOGDS_MACHINE or <project>/config/machine.conf the first time; --machine <file>, --recalibrate-machine 1)
//   tune_routes cover <table.csv> [--scales 1,2,4,8] [--densities 0.5,1,2] [--bind native] [--reps 5]   measures every registered algorithm on its witness query at several sizes and densities (cases cover.<route>.s<k>.d<f>)
//   tune_routes coverage <table.csv> [--min-cases 6] [--strict 1]   per route: ok rows, failed rows, ok cases, and whether `auto` can ever choose it (placeholder models are never chosen)
//   tune_routes tree    <table.csv> <tree.txt> [--test t.csv] [--grid 1] [--max-depth 8] [--min-samples 4] [--folds 5] [--objective ratio|ms] [--rules 3]   train the route tree on every pre-run column of the table (classes = routes); report vs the cost models
//   tune_routes report ... --tree tree.txt | --no-tree 1                                                         (decision quality with the route tree loaded / with the tree off)
//   tune_routes classes <cases_dir | table.csv>   case, query class, operand count (tab separated): what fit_gateway.py --classes reads
//   tune_routes declined <cases_dir> <table.csv>   append a "declined" row for every route whose probe refuses a case of the table (no timing)
//   tune_routes autotime <cases_dir> <table.csv> [--tree f | --no-tree 1] [--models m.txt] [--reps 5] [--out f.csv]   what einsum_auto_dense really costs per case (cold, decision included) against the best measured route
//   tune_routes merge   <out.csv> <in.csv>...                                                                concatenate tables (duplicates dropped)
//   tune_routes fit     <table.csv> <models.txt> [--max-terms N]                                           refit every route present in the table, save the models, print them
//   (measure / add-eq) --bind native,dense:fresh,coo:pinned,SDS,all   re-bind every case's operands (dense = all dense, coo = all COO, SDS = per operand, all = every S/D assignment) once per entry; :fresh charges the per-call conversion in the row feature bind_ms, :pinned records it as free
//   (measure / add-eq) --routes a,b,c                         only these routes (e.g. the new backward routes, to append their rows to an existing table)
//   (measure / add-eq) --backward 1                            also measure the gradient einsum of every operand (phase bwd; a sparse operand's gradient restricted to its pattern)
//   (measure / add-eq) --models m.txt                           estimate est_ms with a fitted models file instead of the compiled-in defaults
//   (measure / add-eq) --stream 1                              also time the streamed delivery (route stream.auto)
//   tune_routes add-eq  <table.csv> "<einsum>" <operand specs...> [--group g] [--reps N] [--wants dense,coo] [--seed S] [--name n] [--models m.txt]
//                                                                                                           ONE command for an unfamiliar equation: random operands from the specs, every applicable route measured and appended to the table.
//                                                                                                           spec: S:<dims>:<density> (sparse, dims like 1000x1000x8) or D:<dims> (dense), e.g.  add-eq t.csv "bij,bjk->bik" S:8x500x500:0.01 D:8x500x64
//   tune_routes report  <cases_dir> <table.csv> [--models m.txt] [--want dense|coo|any|all] [--holdout] [--only s]      what would `choose` pick per case vs the best measured route (regrets)
//   tune_routes compare <table.csv> <wide.csv> [--ours prefix] [--other prefix]                            ours-best vs the best row of another table (wide format: <route>_ms/_status columns)
//   tune_routes emit    <models.txt>                                                                       print the models as C++ initialiser lines (src/backends/routes_defaults.inc)
//   tune_routes conversions <models.txt>                                                                   measure the format conversions, store the conv.* parameters
#ifdef LOGDS_TRACE_ROI
#include <sys/stat.h>
#include "dr_api.h"
#endif
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <iostream>
#include <iterator>
#include <random>
#include <deque>
#include <map>
#include <new>
#include <functional>
#include <csignal>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <set>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/einsum_equation.hpp"
#include "logds/AGREE/computation_graph/operands/data/npy_io.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/learned_prior.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/case_features.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/algorithms.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/run_params.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/tune.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"
#include "logds/AGREE/hw/machine.hpp"
#include "logds/AGREE/hw/memory_budget.hpp"
using namespace logds::AGREE;
namespace {
struct Loaded { coo::tune::TuneCase tc; coo::Coo pat; std::vector<coo::Coo> sp; std::vector<std::vector<float>> dn, tw; };
// dense twins of the sparse operands (what the tape holds next to the COO view): lets the routes that want dense operands (ndvec.einsum) run on the case. Skipped for operands beyond --twin-max cells (never OOM).
double g_twin_max = 3e7; bool g_twins = true; bool g_exact_only = false;
void add_twins(Loaded& L) {
    if (!g_twins) return;
    L.tw.resize(L.tc.args.size());
    for (std::size_t k = 0; k < L.tc.args.size(); ++k) {
        coo::Arg& a = L.tc.args[k];
        if (!a.sparse || static_cast<double>(a.sparse->numel()) > g_twin_max) continue;
        L.tw[k].assign(static_cast<std::size_t>(a.sparse->numel()), 0.f);
        a.sparse->to_dense(L.tw[k].data());
        a.twin = L.tw[k].data();
    }
}
// every registered route takes part in the decision (except the streamed delivery, which `auto` cannot select): the compiled-in `automatic` flags come from an older pruning (tune_routes prune) that the
// route tree replaces - it learns which routes are worth choosing, and a route pruned on old data would never get the chance
void make_all_automatic() { coo::routes::ensure_builtin_routes(); for (const std::string& n : coo::routes::route_names()) if (coo::routes::Route* r = coo::routes::find_route(n)) if (r->family != "stream") r->automatic = true; }
std::set<std::string> g_case_filter;   // non-empty: only these cases are loaded (report on a held-out table: the other cases of the directory are not read)
// manifest2.csv: case,family,eq,rank,n,numel,density,nnz,R,roles,delivery
bool for_each_case(const std::string& dir, const std::string& only, const std::string& family, const std::function<void(Loaded&)>& fn) {
    std::ifstream man(dir + "/manifest2.csv"); std::string line;
    if (!man) { std::cerr << "no manifest2.csv in " << dir << "\n"; return false; }
    std::getline(man, line);
    while (std::getline(man, line)) {
        std::vector<std::string> f(1); bool q = false;
        for (char ch : line) { if (ch == '\r') continue; if (ch == '"') q = !q; else if (ch == ',' && !q) f.emplace_back(); else f.back() += ch; }
        if (f.size() < 10) continue;
        if (!only.empty() && (g_exact_only ? f[0] != only : f[0].find(only) == std::string::npos)) continue;   // --only is a substring match unless --exact 1 (d0.01 is a substring of d0.015)
        if (!family.empty() && f[1] != family) continue;
        if (!g_case_filter.empty() && !g_case_filter.count(f[0])) continue;
        Loaded L; const std::string& roles = f[9];
        L.sp.resize(roles.size()); L.dn.resize(roles.size()); L.tc.args.resize(roles.size());
        for (std::size_t k = 0; k < roles.size(); ++k) {
            const std::string pre = dir + "/" + f[0] + ".o" + std::to_string(k);
            if (roles[k] == 'S') { L.sp[k] = coo::load_coo(pre); L.tc.args[k].sparse = &L.sp[k]; }
            else { coo::Dims d; L.dn[k] = coo::load_dense(pre + ".npy", d); L.tc.args[k].dense = L.dn[k].data(); L.tc.args[k].dense_dims = d; }
        }
        L.tc.name = f[0]; L.tc.group = "r" + f[3]; L.tc.equation = f[2];
        add_twins(L);
        fn(L);
    }
    return true;
}
std::vector<std::string> split(const std::string& r) { std::vector<std::string> v; std::size_t p = 0; while (!r.empty() && p <= r.size()) { auto c = r.find(',', p); v.push_back(r.substr(p, c == std::string::npos ? c : c - p)); if (c == std::string::npos) break; p = c + 1; } return v; }
// DEFAULT = EVERY COMBINATION: all operand roles (S/D per operand), each pinned and fresh, forward + backward, streamed delivery, delivery into dense and coo. Opt-outs: --bind native, --backward 0, --stream 0, --wants none.
static const char* kAllBinds = "native,all:pinned,all:fresh";
// --bind native,dense:fresh,coo:pinned,...  (form[:fresh|:pinned]; the default of a form is pinned)
bool parse_binds(const std::string& list, coo::tune::MeasureOptions& mo) {
    std::size_t p = 0;
    while (!list.empty() && p <= list.size()) {
        const auto c = list.find(',', p); const std::string tok = list.substr(p, c == std::string::npos ? c : c - p);
        coo::tune::BindSpec b; const auto col = tok.find(':'); b.form = tok.substr(0, col); const std::string mode = col == std::string::npos ? "pinned" : tok.substr(col + 1);
        const bool roles = !b.form.empty() && b.form.find_first_not_of("SDN") == std::string::npos;   // one letter per operand: S = COO, D = dense, N = as given
        if ((b.form != "native" && b.form != "dense" && b.form != "coo" && b.form != "all" && !roles) || (mode != "fresh" && mode != "pinned")) { std::cerr << "bad --bind entry '" << tok << "' (form native|dense|coo|all|<letters S/D/N per operand>, optional :fresh|:pinned)\n"; return false; }
        b.fresh = mode == "fresh"; mo.binds.push_back(b);
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return true;
}
std::string opt(int argc, char** argv, const char* name, const char* def = "") { for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == name) return argv[i + 1]; return def; }
bool build_operands(Loaded& L, const std::vector<std::string>& specs, std::mt19937_64& rng) {
    L.sp.resize(specs.size()); L.dn.resize(specs.size()); L.tc.args.resize(specs.size());
        for (std::size_t k = 0; k < specs.size(); ++k) {
            const auto c1 = specs[k].find(':'); if (c1 == std::string::npos) { std::cerr << "bad spec " << specs[k] << "\n"; return false; }
            const char role = specs[k][0]; const auto c2 = specs[k].find(':', c1 + 1);
            const std::string dstr = specs[k].substr(c1 + 1, c2 == std::string::npos ? c2 : c2 - c1 - 1);
            coo::Dims dims; { std::size_t p = 0; while (p <= dstr.size()) { auto x = dstr.find('x', p); dims.push_back(std::atoll(dstr.substr(p, x == std::string::npos ? x : x - p).c_str())); if (x == std::string::npos) break; p = x + 1; } }
            double numel = 1; for (auto d : dims) numel *= static_cast<double>(d);
            if (role == 'S') {
                const double dens = c2 == std::string::npos ? 0.01 : std::atof(specs[k].c_str() + c2 + 1);
                const std::size_t n = std::max<std::size_t>(1, static_cast<std::size_t>(dens * numel));
                std::vector<std::uint64_t> keys(n); std::uniform_int_distribution<std::uint64_t> U(0, static_cast<std::uint64_t>(numel) - 1);
                for (auto& x : keys) x = U(rng);
                std::sort(keys.begin(), keys.end()); keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
                std::vector<float> v(keys.size()); std::uniform_real_distribution<float> R(0.1f, 1.f); for (auto& x : v) x = R(rng);
                L.sp[k] = coo::Coo::from_sorted_unique(dims, keys, v); L.tc.args[k].sparse = &L.sp[k];
            } else {
                L.dn[k].resize(static_cast<std::size_t>(numel)); std::uniform_real_distribution<float> R(-1.f, 1.f); for (auto& x : L.dn[k]) x = R(rng);
                L.tc.args[k].dense = L.dn[k].data(); L.tc.args[k].dense_dims = dims;
            }
        }
    return true;
}
}  // namespace

// the backward cases of a forward case: for every operand the gradient einsum (EinsumSpec::grad_plan: upstream gradient G, the other operands, ones for summed-out labels). A sparse operand's gradient is restricted to
// its own pattern (fixed-mask parameter: the SDDMM family); a dense one is a full gradient (dD = X^T g, the tspmm family). phase = bwd. Cases that cannot be written (diagonal operand) or whose G would not fit are skipped.
// One case in its own child process. The child measures into a table and writes it to a part file; before every run it records "<case>|<route>|<want>" in a marker file. When the child dies
// (the OOM killer, a segfault in a library, abort, the time limit) the parent reads the marker, records that run as a failure row (status killed / timeout), and measures the case again with that
// run skipped, so a single configuration never stops the table. mem_gb > 0 also sets RLIMIT_AS in the child (allocations fail with bad_alloc instead of the OOM killer); the address space the child
// inherited counts too, so give it room.
bool run_isolated(const std::string& label, coo::tune::MeasureOptions mo, const std::function<void(const coo::tune::MeasureOptions&, coo::tune::Table&)>& work, coo::tune::Table& out, double mem_gb, double timeout_s) {
    for (int attempt = 0; attempt < 64; ++attempt) {
        const std::string part = "/tmp/tune_part." + std::to_string(::getpid()) + "." + std::to_string(attempt) + ".csv", cur = part + ".cur";
        { std::ofstream(cur).put(' '); }
        const pid_t pid = ::fork();
        if (pid < 0) { std::cerr << "fork failed: measuring " << label << " in-process\n"; work(mo, out); return true; }
        if (pid == 0) {
            if (mem_gb > 0) { rlimit rl; rl.rlim_cur = rl.rlim_max = static_cast<rlim_t>(mem_gb * 1073741824.0); ::setrlimit(RLIMIT_AS, &rl); }
            const int fd = ::open(cur.c_str(), O_WRONLY | O_TRUNC);
            coo::tune::MeasureOptions m2 = mo; m2.marker = [fd](const std::string& k) {
                if (fd >= 0 && ::ftruncate(fd, 0) == 0) { const ssize_t w = ::pwrite(fd, k.data(), k.size(), 0); (void)w; }   // first record what is about to run ...
                if (const char* t = std::getenv("TUNE_TEST_KILL")) if (k.find(t) != std::string::npos) ::raise(SIGKILL);   // ... then (test hook) die like the OOM killer would
            };
            int code = 0;
            try { coo::tune::Table one; work(m2, one); std::string w; if (!one.write_csv(part, &w)) code = 3; }
            catch (const std::bad_alloc&) { code = 4; } catch (const std::exception&) { code = 5; }
            ::_exit(code);
        }
        int st = 0; bool timed_out = false; const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            const pid_t r = ::waitpid(pid, &st, WNOHANG);
            if (r == pid) break;
            if (timeout_s > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s && !timed_out) { ::kill(pid, SIGKILL); timed_out = true; }
            ::usleep(20000);
        }
        std::string key; { std::ifstream c(cur); std::getline(c, key); } while (!key.empty() && key.back() == ' ') key.pop_back(); while (!key.empty() && key.front() == ' ') key.erase(key.begin());
        std::remove(cur.c_str());
        if (!timed_out && WIFEXITED(st) && WEXITSTATUS(st) == 0) {
            coo::tune::Table one; std::string w; const bool ok = one.read_csv(part, &w, true); std::remove(part.c_str());
            if (!ok) { std::cerr << label << ": " << w << "\n"; return false; }
            for (auto& r : one.rows) out.add(r);
            return true;
        }
        std::remove(part.c_str());
        std::string status = timed_out ? "timeout" : WIFSIGNALED(st) ? "killed" : (WIFEXITED(st) && WEXITSTATUS(st) == 4) ? "oom" : "error";
        std::cerr << label << ": child " << (timed_out ? "timed out" : WIFSIGNALED(st) ? "killed by signal " + std::to_string(WTERMSIG(st)) : "exited with code " + std::to_string(WEXITSTATUS(st))) << " while running [" << (key.empty() ? "?" : key) << "] -> recorded as " << status << "; measuring the case again without it\n";
        if (key.empty() || mo.skip.count(key)) {   // died outside any run (loading, set-up) or on a run already skipped: the whole case fails
            coo::tune::Row r; r.case_name = label; r.route = "-"; r.want = "any"; r.ms = -1; r.status = status; out.add(r); return false;
        }
        mo.skip[key] = status;
    }
    return false;
}
void measure_backward(Loaded& F, const coo::tune::MeasureOptions& mo, coo::tune::Table& out, std::mt19937_64& rng) {
    using logds::AGREE::EinsumSpec;
    EinsumSpec sp; try { sp = EinsumSpec::parse(F.tc.equation, F.tc.args.size()); } catch (...) { return; }
    std::map<char, std::int64_t> ext;
    for (std::size_t k = 0; k < F.tc.args.size(); ++k) { const auto& d = F.tc.args[k].sparse ? F.tc.args[k].sparse->dims : F.tc.args[k].dense_dims; for (std::size_t j = 0; j < sp.inputs[k].size() && j < d.size(); ++j) ext[sp.inputs[k][j]] = d[j]; }
    std::size_t gcells = 1; coo::Dims gd; for (char c : sp.output) { gd.push_back(ext[c]); gcells *= static_cast<std::size_t>(ext[c]); }
    if (static_cast<double>(gcells) > g_twin_max) return;
    std::vector<float> G(gcells); { std::uniform_real_distribution<float> u(-1.f, 1.f); for (float& x : G) x = u(rng); }
    for (std::size_t i = 0; i < F.tc.args.size(); ++i) {
        EinsumSpec::GradPlan plan; try { plan = sp.grad_plan(i); } catch (...) { continue; }
        Loaded B; B.tc.equation = plan.equation; B.tc.group = F.tc.group + "-bwd"; B.tc.phase = 1; B.tc.name = F.tc.name + ":bwd" + std::to_string(i);
        coo::Arg g; g.dense = G.data(); g.dense_dims = gd; B.tc.args.push_back(g);
        for (std::size_t j = 0; j < F.tc.args.size(); ++j) if (j != i) B.tc.args.push_back(F.tc.args[j]);
        std::deque<std::vector<float>> ones;
        for (char lab : plan.ones_labels) { ones.emplace_back(static_cast<std::size_t>(ext[lab]), 1.f); coo::Arg o; o.dense = ones.back().data(); o.dense_dims = {ext[lab]}; B.tc.args.push_back(o); }
        if (F.tc.args[i].sparse) B.tc.out_pattern = F.tc.args[i].sparse;
        coo::tune::Table one; coo::tune::measure({B.tc}, mo, one);
        for (auto& r : one.rows) out.add(r);
        std::cerr << B.tc.name << ": " << one.rows.size() << " rows\n";
    }
}
// the counting build of the hardware experiments (probegen/instrument.py) defines these in the kernels; absent otherwise
extern "C" __attribute__((weak)) void logds_counts_reset();
extern "C" __attribute__((weak)) void logds_counts_dump();

// the region of interest of a traced run (kernel_descriptors/route_trace.py): the instructions between the two calls are the one execution that MeasureOptions::counting brackets
extern "C" __attribute__((noinline, used)) void logds_roi_begin() { asm volatile("" ::: "memory"); }
extern "C" __attribute__((noinline, used)) void logds_roi_end() { asm volatile("nop" ::: "memory"); }
#ifdef LOGDS_TRACE_ROI
// tune_routes_roi (cmake/trace_roi): the tracer is linked in and runs only between these two, each marked call into a directory of its own, $LOGDS_TRACE_OUT/<ordinal>. A tracer that
// does not start ends the program: a run that silently traced nothing would pass for a route that does nothing.
#ifdef __x86_64__
// DynamoRIO saves zmm16-31 and the mask registers only once it has seen an AVX-512 instruction. Attached in the middle of a run it has not, and glibc's AVX-512 string functions
// then return wrong results under it (seen: a string search failing inside the traced call, which then took another code path). One such instruction right after the start.
__attribute__((target("avx512f"))) static void show_avx512() { asm volatile("vpternlogd $0xff, %%zmm16, %%zmm16, %%zmm16\n\tkxorw %%k1, %%k1, %%k1" ::: "xmm16", "k1"); }
#endif
static void trace_start() {
    static int n = 0; const char* out = std::getenv("LOGDS_TRACE_OUT");
    if (!out) { std::cerr << "tune_routes_roi: LOGDS_TRACE_OUT (the folder for the traces) is not set\n"; std::exit(3); }
    char dir[4096]; std::snprintf(dir, sizeof dir, "%s/%04d", out, n++);
    if (mkdir(dir, 0700) != 0) { std::perror(dir); std::exit(3); }
    const std::string options = std::string("-stderr_mask 0xc -client_lib ';;-offline -outdir \"") + dir + "\"'";
    setenv("DYNAMORIO_OPTIONS", options.c_str(), 1);
    if (dr_app_setup_and_start() != 0 || !dr_app_running_under_dynamorio()) { std::cerr << "tune_routes_roi: DynamoRIO did not start\n"; std::exit(3); }
#ifdef __x86_64__
    if (__builtin_cpu_supports("avx512f")) show_avx512();
#endif
    // attaching takes longer than the 20 ms the library keeps its 'available memory' answer: asked again here, so that the traced call finds it kept, as a timed call does
    (void)memory::available_bytes();
}
static void trace_stop() { dr_app_stop_and_cleanup(); if (dr_app_running_under_dynamorio()) { std::cerr << "tune_routes_roi: DynamoRIO did not stop\n"; std::exit(3); } }
#else
static void trace_start() {}
static void trace_stop() {}
#endif
int main(int argc, char** argv) {
    if (argc < 3 && !(argc == 2 && std::string(argv[1]) == "witnesses")) { std::cerr << "usage: see the header of tune_routes.cpp\n"; return 2; }
    const std::string cmd = argv[1];
    {   // the machine constants (cache size, page-touch costs) live in ONE file: measured the first time a measuring command runs (or with --recalibrate-machine 1), read by every program afterwards
        if (const std::string mp = opt(argc, argv, "--machine", ""); !mp.empty()) coo::machine::set_config_path(mp);
        if (cmd == "measure" || cmd == "cover" || cmd == "add-eq" || cmd == "conversions" || opt(argc, argv, "--recalibrate-machine", "0") == "1") {
            std::string note; const auto m = coo::machine::ensure_machine(opt(argc, argv, "--recalibrate-machine", "0") == "1", &note);
            std::cerr << "machine: " << coo::machine::config_path() << " - " << note << " (llc_cells " << m.llc_cells << ", hp4_us " << m.hp4_us << ", hp2_us " << m.hp2_us << ")\n";
        }
    }
    coo::routes::ensure_builtin_routes();
    // --param name=value (any command; for `report` it is applied after the models file, so it wins for that run)
    auto apply_params = [&] { for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == "--param") { const std::string kv = argv[i + 1]; const auto e = kv.find('='); if (e != std::string::npos) coo::routes::set_param(kv.substr(0, e), std::atof(kv.c_str() + e + 1)); } };
    apply_params();
    g_exact_only = opt(argc, argv, "--exact", "0") == "1"; g_twins = opt(argc, argv, "--twins", "1") == "1"; g_twin_max = std::atof(opt(argc, argv, "--twin-max", "3e7").c_str());
    if ((cmd == "measure" || cmd == "add-eq") && !opt(argc, argv, "--models").empty()) { std::string w; if (!coo::routes::load_models(opt(argc, argv, "--models"), &w)) { std::cerr << w << "\n"; return 1; } }   // est_ms is computed with these models (default: the ones compiled in)
    if (cmd == "measure" && argc >= 4) {
        if (opt(argc, argv, "--allow-mirror", "0") == "1") coo::routes::set_param("allow_mirror", 1.0);   // mirror routes build their dense mirror on the probe run (outside the timed repetitions)
        coo::tune::MeasureOptions mo; mo.reps = std::atoi(opt(argc, argv, "--reps", "5").c_str()); mo.kept = opt(argc, argv, "--kept", "0") == "1"; mo.rep_rows = opt(argc, argv, "--rep-rows", "0") == "1"; mo.session = std::atoi(opt(argc, argv, "--session", "0").c_str());
        { std::string r = opt(argc, argv, "--routes"); std::size_t p = 0; while (!r.empty() && p <= r.size()) { auto c = r.find(',', p); mo.routes.push_back(r.substr(p, c == std::string::npos ? c : c - p)); if (c == std::string::npos) break; p = c + 1; } }
        for (const std::string& w : split(opt(argc, argv, "--wants", "dense,coo"))) { if (w == "none") continue; coo::routes::Format f; if (coo::routes::parse_format(w, f)) mo.wants.push_back(f); else { std::cerr << "unknown format " << w << "\n"; return 2; } }
        for (const std::string& w : split(opt(argc, argv, "--threads"))) mo.threads.push_back(std::atoi(w.c_str()));
        if (!parse_binds(opt(argc, argv, "--bind", kAllBinds), mo)) return 2;
        mo.stream = opt(argc, argv, "--stream", "1") == "1";
        if (logds_counts_reset && logds_counts_dump) mo.counting = [](const std::string& k, bool begin) { if (begin) { setenv("LOGDS_CALL_CONTEXT", k.c_str(), 1); logds_counts_reset(); } else logds_counts_dump(); };
        const bool backward = opt(argc, argv, "--backward", "1") == "1";
        coo::tune::Table t; std::string why; { std::ifstream e(argv[3]); if (e) t.read_csv(argv[3], &why); }   // only to skip the cases already measured
        const bool redo = opt(argc, argv, "--redo", "0") == "1";
        const std::string parts = opt(argc, argv, "--parts-dir"); if (!parts.empty()) std::filesystem::create_directories(parts);   // one CSV per case instead of rewriting one big table after every case (with --rep-rows the table is 5x longer)
        const bool isolate = opt(argc, argv, "--isolate", "1") == "1"; const double mem_gb = std::atof(opt(argc, argv, "--mem-limit-gb", "0").c_str()), case_timeout = std::atof(opt(argc, argv, "--case-timeout", "0").c_str());
        bool merge_ok = true;
        const bool ok = for_each_case(argv[2], opt(argc, argv, "--only"), opt(argc, argv, "--family"), [&](Loaded& L) {
            const std::string part = parts.empty() ? std::string() : parts + "/" + L.tc.name + ".csv";
            if (!part.empty() && !redo && std::filesystem::exists(part)) { std::cerr << L.tc.name << ": part exists (--redo 1 to measure again)\n"; return; }
            if (part.empty() && !redo && t.has_case(L.tc.name)) { std::cerr << L.tc.name << ": already in " << argv[3] << " (--redo 1 to measure again)\n"; return; }
            coo::tune::Table one;
            auto work = [&](const coo::tune::MeasureOptions& m, coo::tune::Table& o) { coo::tune::measure({L.tc}, m, o); if (backward) { std::mt19937_64 brng(7); measure_backward(L, m, o, brng); } };
            if (isolate) run_isolated(L.tc.name, mo, work, one, mem_gb, case_timeout); else work(mo, one);
            for (auto& r : one.rows) std::cerr << r.case_name << " " << r.route << (r.want == "any" ? "" : "->" + r.want) << " " << r.ms << " ms\n";
            std::string w2;
            if (!part.empty()) { const std::string tmp = part + ".tmp"; if (!one.write_csv(tmp, &w2) || std::rename(tmp.c_str(), part.c_str()) != 0) { std::cerr << "cannot write " << part << " " << w2 << "\n"; merge_ok = false; } }
            else if (!coo::tune::Table::merge_into_file(argv[3], one.rows, redo ? std::vector<std::string>{L.tc.name} : std::vector<std::string>{}, &w2)) { std::cerr << w2 << "\n"; merge_ok = false; }
        });
        if (!ok || !merge_ok) { std::cerr << why << "\n"; return 1; }
        { auto pl = coo::run_parameters("tune_routes measure", "std"); coo::add_param(pl, "reps", std::to_string(mo.reps)); coo::add_param(pl, "bind", opt(argc, argv, "--bind", kAllBinds)); coo::add_param(pl, "stream", mo.stream ? "1" : "0");
          coo::add_param(pl, "threads", opt(argc, argv, "--threads", "1")); coo::add_param(pl, "wants", opt(argc, argv, "--wants", "dense,coo")); coo::write_params_sidecar(argv[3], pl); }
        return 0;
    }
    if (cmd == "add-eq" && argc >= 5) {
        coo::tune::MeasureOptions mo; mo.reps = std::atoi(opt(argc, argv, "--reps", "5").c_str()); mo.kept = opt(argc, argv, "--kept", "0") == "1"; mo.rep_rows = opt(argc, argv, "--rep-rows", "0") == "1"; mo.session = std::atoi(opt(argc, argv, "--session", "0").c_str());
        if (opt(argc, argv, "--allow-mirror", "1") == "1") coo::routes::set_param("allow_mirror", 1.0);
        { std::string r = opt(argc, argv, "--routes"); std::size_t p = 0; while (!r.empty() && p <= r.size()) { auto c = r.find(',', p); mo.routes.push_back(r.substr(p, c == std::string::npos ? c : c - p)); if (c == std::string::npos) break; p = c + 1; } }   // restrict to these routes (as in measure)
        for (const std::string& w : split(opt(argc, argv, "--wants", "dense,coo"))) { if (w == "none") continue; coo::routes::Format f; if (coo::routes::parse_format(w, f)) mo.wants.push_back(f); }
        if (!parse_binds(opt(argc, argv, "--bind", kAllBinds), mo)) return 2;
        mo.stream = opt(argc, argv, "--stream", "1") == "1";
        std::mt19937_64 rng(static_cast<std::uint64_t>(std::atoll(opt(argc, argv, "--seed", "1").c_str())));
        Loaded L; L.tc.equation = argv[3]; L.tc.group = opt(argc, argv, "--group", "user");
        std::vector<std::string> specs;
        for (int i = 4; i < argc; ++i) { const std::string a = argv[i]; if (a.rfind("--", 0) == 0) { ++i; continue; } specs.push_back(a); }
        {   // "O:<dims>:<density>" is not an operand: it is the OUTPUT PATTERN (only those cells are wanted: the gradient of a sparse parameter with a fixed mask)
            std::vector<std::string> ops, pats; for (const auto& sp_ : specs) (sp_.rfind("O:", 0) == 0 ? pats : ops).push_back(sp_);
            if (!build_operands(L, ops, rng)) return 2;
            if (!pats.empty()) { Loaded P; if (!build_operands(P, {"S" + pats[0].substr(1)}, rng)) return 2; L.pat = std::move(P.sp[0]); L.tc.out_pattern = &L.pat; }
            if (opt(argc, argv, "--phase", "fwd") == "bwd") L.tc.phase = 1;
        }
        add_twins(L);
        L.tc.name = opt(argc, argv, "--name", ("eq:" + L.tc.equation + ":" + (specs.empty() ? "" : specs[0])).c_str());
        for (char& ch : L.tc.name) if (ch == ',') ch = ';';   // the table is a CSV
        coo::tune::Table t; std::string why; { std::ifstream e(argv[2]); if (e) t.read_csv(argv[2], &why); }
        coo::tune::Table one;
        { const bool bw = opt(argc, argv, "--backward", "1") == "1";
          auto work = [&](const coo::tune::MeasureOptions& m, coo::tune::Table& o) { coo::tune::measure({L.tc}, m, o); if (bw) { std::mt19937_64 brng(7); measure_backward(L, m, o, brng); } };
          if (opt(argc, argv, "--isolate", "1") == "1") run_isolated(L.tc.name, mo, work, one, std::atof(opt(argc, argv, "--mem-limit-gb", "0").c_str()), std::atof(opt(argc, argv, "--case-timeout", "0").c_str())); else work(mo, one); }
        double conv_ms = 0;   // time to build the COO views from the dense images (what an UNPINNED sparse operand pays before any COO route can run; a pinned one pays nothing)
        for (std::size_t k = 0; k < L.tc.args.size(); ++k) if (L.tc.args[k].sparse && !L.tw.empty() && !L.tw[k].empty()) {
            std::vector<double> ts; for (int q = 0; q < 3; ++q) { const auto t0 = std::chrono::steady_clock::now(); coo::Coo c = coo::Coo::from_dense(L.tw[k].data(), L.tc.args[k].sparse->dims); ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); if (c.nnz() == 0) break; }
            std::sort(ts.begin(), ts.end()); conv_ms += ts[ts.size() / 2];
        }
        for (auto& r : one.rows) { r.feat["conv_ms"] = conv_ms; std::printf("%-24s %-9s %.4g ms\n", r.route.c_str(), r.want.c_str(), r.ms); t.add(r); }
        if (one.rows.empty()) std::printf("no route accepts this equation: the legacy planner handles it\n");
        if (const std::string mf = opt(argc, argv, "--models"); !mf.empty() && !one.rows.empty()) {   // the new plan joins the plan memory of the models file (and its ranges widen on the next `fit`)
            std::string w2; coo::routes::load_models(mf, &w2); coo::tune::memorise(L.tc, one); coo::routes::save_models(mf, &w2);
            std::printf("plan memory: %zu cases (%s)\n", coo::routes::memory_size(), mf.c_str());
        }
        if (!coo::tune::Table::merge_into_file(argv[2], one.rows, {L.tc.name}, &why)) { std::cerr << why << "\n"; return 1; }   // locked, atomic; a rerun of the same query replaces its rows
        if (cmd == "add-eq") { auto pl = coo::run_parameters("tune_routes add-eq", "std"); coo::add_param(pl, "reps", std::to_string(mo.reps)); coo::add_param(pl, "bind", opt(argc, argv, "--bind", kAllBinds)); coo::add_param(pl, "stream", mo.stream ? "1" : "0"); coo::write_params_sidecar(argv[2], pl); }
        return 0;
    }
    if (cmd == "pick-table" && argc >= 4) {   // tune_routes pick-table <table.csv> <out.csv> [--models m.txt] [--want dense|any]: what `choose` ranks first (and second, third) on every query of a table written by add-eq
        if (const std::string mf = opt(argc, argv, "--models"); !mf.empty()) { std::string w; if (!coo::routes::load_models(mf, &w)) { std::cerr << w << "\n"; return 1; } }
        apply_params();
        if (const std::string pf = opt(argc, argv, "--prior"); !pf.empty()) { std::string w; if (!coo::prior::load_file(pf, &w)) { std::cerr << w << "\n"; return 1; } coo::routes::set_param("routes.prior", 1.0); }
        if (opt(argc, argv, "--allow-mirror", "1") == "1") coo::routes::set_param("allow_mirror", 1.0);
        coo::routes::Format want = coo::routes::Format::Dense; coo::routes::parse_format(opt(argc, argv, "--want", "dense"), want);
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        std::vector<std::string> names; for (auto& r : t.rows) if (std::find(names.begin(), names.end(), r.case_name) == names.end()) names.push_back(r.case_name);
        std::ofstream out(argv[3]); out << "case,rank1,rank2,rank3,pred1_ms\n";
        for (const std::string& nm : names) {
            const auto b1 = nm.find('|'), b2 = nm.find('|', b1 + 1); if (b1 == std::string::npos || b2 == std::string::npos) continue;
            std::string eq = nm.substr(b1 + 1, b2 - b1 - 1); for (char& c : eq) if (c == '+') c = ',';
            std::vector<std::string> specs; { std::string r = nm.substr(b2 + 1); std::size_t p = 0; while (p <= r.size()) { auto c = r.find('&', p); specs.push_back(r.substr(p, c == std::string::npos ? c : c - p)); if (c == std::string::npos) break; p = c + 1; } }
            Loaded L; L.tc.equation = eq; std::mt19937_64 rng(1);
            if (!build_operands(L, specs, rng)) continue;
            add_twins(L);
            const auto* E = coo::compile_equation(eq); if (!E) continue;
            coo::routes::Request rq; rq.want = want; rq.explore_after = 0; rq.threads = 1;   // the tables are single-thread timings
            const auto c = coo::routes::choose(*E, L.tc.args, rq);
            out << '"' << nm << '"';
            for (int k = 0; k < 3; ++k) out << ',' << (k < static_cast<int>(c.size()) ? coo::routes::route_name(c[static_cast<std::size_t>(k)].route) : std::string());
            out << ',' << (c.empty() ? 0.0 : c[0].predicted_ms + c[0].conversion_ms) << '\n';
        }
        return 0;
    }
    if (cmd == "features" && argc >= 4) {   // tune_routes features <table.csv> <out.csv>: the structural feature vector (learned_prior.cpp) of every query of a table, from the operands add-eq rebuilds
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        std::vector<std::string> names; for (auto& r : t.rows) if (std::find(names.begin(), names.end(), r.case_name) == names.end()) names.push_back(r.case_name);
        std::ofstream out(argv[3]);
        for (const std::string& nm : names) {
            const auto b1 = nm.find('|'), b2 = nm.find('|', b1 + 1); if (b1 == std::string::npos || b2 == std::string::npos) continue;
            std::string eq = nm.substr(b1 + 1, b2 - b1 - 1); for (char& c : eq) if (c == '+') c = ',';
            std::vector<std::string> specs; { std::string r = nm.substr(b2 + 1); std::size_t p = 0; while (p <= r.size()) { auto c = r.find('&', p); specs.push_back(r.substr(p, c == std::string::npos ? c : c - p)); if (c == std::string::npos) break; p = c + 1; } }
            Loaded L; L.tc.equation = eq; std::mt19937_64 rng(1);
            if (!build_operands(L, specs, rng)) continue;
            const auto* E = coo::compile_equation(eq); if (!E) continue;
            double x[coo::prior::kNumFeatures]; if (!coo::prior::features(*E, L.tc.args, x)) continue;
            out << '"' << nm << '"'; for (int k = 0; k < coo::prior::kNumFeatures; ++k) out << ',' << x[k]; out << '\n';
        }
        return 0;
    }
    if (cmd == "refeat" && argc >= 4) {   // tune_routes refeat <table.csv> <cases_dir[,dir...]>: (re)computes the header features (dflops, anumel) of every row from the case data - no timing
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        std::size_t n = 0;
        for (const std::string& d : split(argv[3])) for_each_case(d, "", "", [&](Loaded& L) {
            const auto* E = coo::compile_equation(L.tc.equation); if (!E) return;
            coo::routes::Feat hf; coo::routes::header_features(*E, L.tc.args, hf);
            for (auto& r : t.rows) if (r.case_name == L.tc.name) { r.feat["dflops"] = hf.v[coo::routes::feature_id("dflops")]; r.feat["anumel"] = hf.v[coo::routes::feature_id("anumel")]; ++n; }
        });
        std::printf("%zu rows updated\n", n);
        if (!t.write_csv(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        return 0;
    }
    if (cmd == "prune" && argc >= 4) {   // tune_routes prune <table.csv> <models.txt> [--slack 0.05]: routes not needed to stay within slack of the best delivery on every (case, want) become non-automatic
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        t.dedupe(); coo::routes::load_models(argv[3], &why);
        const int min_cases = std::atoi(opt(argc, argv, "--min-cases", "5").c_str());
        if (!opt(argc, argv, "--slack").empty()) {   // a fixed slack (explicit)
            const auto keep = coo::tune::prune(t, std::atof(opt(argc, argv, "--slack").c_str()), 0.005, true, min_cases);
            std::printf("kept %zu of %zu routes (slack %s, min-cases %d):\n", keep.size(), coo::routes::route_names().size(), opt(argc, argv, "--slack").c_str(), min_cases);
            for (auto& k : keep) std::printf("  %s\n", k.c_str());
        } else {   // derived from the table: cross-validated regret decides the slack (default)
            const auto rep = coo::tune::prune_select(t, std::atof(opt(argc, argv, "--tol", "0.03").c_str()), std::atoi(opt(argc, argv, "--folds", "5").c_str()), 0.005, min_cases);
            for (auto& [sl, rg] : rep.regret_by_slack) std::printf("slack %.2f: held-out regret x%.4f\n", sl, rg);
            if (rep.pruned) std::printf("slack %.2f chosen: kept %zu of %zu routes\n", rep.slack, rep.kept.size(), coo::routes::route_names().size());
            else std::printf("no slack within tolerance: nothing pruned (%zu routes stay automatic)\n", rep.kept.size());
            for (auto& k : rep.kept) std::printf("  %s\n", k.c_str());
        }
        coo::routes::save_models(argv[3], &why);
        return 0;
    }
    if (cmd == "estimate" && argc >= 3) {   // tune_routes estimate <table.csv> [--min-ms 0.05]: per route and delivery, how far the installed cost model is from the measured time (ratio = measured / estimated)
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
        const double minms = std::atof(opt(argc, argv, "--min-ms", "0.05").c_str());
        if (const std::string mf = opt(argc, argv, "--models"); !mf.empty()) {   // re-estimate every row from its stored features with the given models (no timing): the estimate of a fitted model on rows it was or was not fitted on
            if (!coo::routes::load_models(mf, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            int n = 0;
            for (auto& r : t.rows) {
                coo::routes::Route* rt = coo::routes::find_route(r.route); if (!rt) { r.est_ms = -1; continue; }
                std::map<std::string, double> fm; for (auto& [k, v] : r.feat) { const auto a = r.avail.find(k); if (a == r.avail.end() || coo::tune::fit_usable(a->second)) fm[k] = v; }   // values a route model may use
                coo::routes::derive(fm);
                coo::routes::Feat f; for (auto& [k, v] : fm) { const int id = coo::routes::feature_id_if(k); if (id >= 0 && id < coo::routes::kMaxFeat) f.v[id] = v; }   // only features a model or probe knows (table-only columns stay out)
                coo::routes::Format w = coo::routes::Format::Any; coo::routes::parse_format(r.want.c_str(), w);
                double cv = 0; r.est_ms = coo::routes::delivery_ms(*rt, w, f, &cv) + cv; ++n;
            }
            std::printf("re-estimated %d rows with %s\n", n, mf.c_str());
            if (const std::string o = opt(argc, argv, "--write"); !o.empty()) t.write_csv(o, &why);
        }
        std::map<std::pair<std::string, std::string>, std::vector<double>> by;
        for (const auto& r : t.rows) if (r.est_ms > 0 && r.ms > minms && !(r.feat.count("thr") && r.feat.at("thr") > 1)) by[{r.route, r.want}].push_back(r.ms / r.est_ms);
        std::printf("%-44s %-6s %6s %8s %8s %8s %8s\n", "route", "want", "rows", "median", "p10", "p90", "|log2|");
        for (auto& [k, v] : by) { std::sort(v.begin(), v.end()); double la = 0; for (double x : v) la += std::fabs(std::log2(x)); std::printf("%-44s %-6s %6zu %8.2f %8.2f %8.2f %8.2f\n", k.first.c_str(), k.second.c_str(), v.size(), v[v.size() / 2], v[v.size() / 10], v[(v.size() * 9) / 10], la / v.size()); }
        return 0;
    }
    if (cmd == "split" && argc >= 5) {   // tune_routes split <table.csv> <train.csv> <test.csv> [--test-frac 0.25] [--seed 1] [--by case|base|group]: a train / test split of a table, stratified by the group column (family), all rows of a case (every route, binding, delivery) on the same side
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
        const double frac = std::atof(opt(argc, argv, "--test-frac", "0.25").c_str()); const std::string by = opt(argc, argv, "--by", "case"); const bool by_group = by == "group";
        auto unit_of = [&](const coo::tune::Row& r) { return by == "base" ? r.case_name.substr(0, r.case_name.find_first_of("@:")) : by_group ? r.group : r.case_name; };   // base: a case, its backward case and its bindings are one unit (they share the data)
        std::mt19937 g(static_cast<unsigned>(std::atoi(opt(argc, argv, "--seed", "1").c_str())));
        std::map<std::string, std::vector<std::string>> units;   // group -> its units (case names, or the group itself)
        { std::set<std::pair<std::string, std::string>> seen; for (auto& r : t.rows) { const std::string u = unit_of(r); if (seen.insert({r.group, u}).second) units[r.group].push_back(u); } }
        std::set<std::string> test;
        for (auto& [grp, v] : units) { std::sort(v.begin(), v.end()); std::shuffle(v.begin(), v.end(), g); std::size_t k = static_cast<std::size_t>(std::llround(frac * static_cast<double>(v.size()))); if (v.size() >= 2) k = std::max<std::size_t>(1, std::min(k, v.size() - 1)); else k = 0; for (std::size_t i = 0; i < k; ++i) test.insert(v[i]); }
        coo::tune::Table a, b; for (auto& r : t.rows) (test.count(unit_of(r)) ? b : a).rows.push_back(r);
        if (!a.write_csv(argv[3], &why) || !b.write_csv(argv[4], &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
        std::printf("train %zu rows, test %zu rows (%zu test %s of %zu)\n", a.rows.size(), b.rows.size(), test.size(), by_group ? "groups" : "cases", [&] { std::size_t n = 0; for (auto& [k2, v] : units) n += v.size(); return n; }());
        return 0;
    }
    if (cmd == "witnesses") {   // tune_routes witnesses [table.csv]: every registered route runs on the witness query its algorithm declares and is compared with a brute-force dense reference; with a table, the witness queries are also measured into it
        const auto res = coo::tune::run_witnesses(); int bad = 0;
        for (const auto& r : res) { const bool ok = r.status == "ok" || (r.status == "declined" && r.route.rfind("plan.", 0) == 0); if (!ok) ++bad; std::printf("%-34s %-10s err=%-10.3g %s%s\n", r.route.c_str(), r.status.c_str(), r.err, ok ? "" : "<-- ", r.note.c_str()); }
        std::printf("%zu routes, %d without a correct run on their witness (a planner route may decline a query its strategy does not apply to)\n", res.size(), bad);
        if (argc >= 3) {
            coo::tune::MeasureOptions mo; mo.reps = std::atoi(opt(argc, argv, "--reps", "3").c_str()); mo.stream = true; mo.verify = true;
            std::set<std::string> done;
            for (const std::string& n : coo::routes::route_names()) { const coo::routes::Route* r = coo::routes::find_route(n); if (!r || r->meta.witness_eq.empty()) continue;
                const std::string key = r->meta.witness_eq + "|" + r->meta.witness_ops + (r->meta.witness_bwd ? "|b" : "") + (r->meta.witness_pattern ? "|p" : ""); if (!done.insert(key).second) continue;
                auto w = coo::tune::build_witness(r->meta.witness_eq, r->meta.witness_ops, r->meta.witness_bwd, r->meta.witness_pattern, "witness:" + r->meta.witness_eq + ":" + r->meta.witness_ops);
                for (char& ch : w->tc.name) if (ch == ',' || ch == ' ') ch = ';';
                coo::tune::Table one; coo::tune::measure({w->tc}, mo, one); std::string why;
                if (!coo::tune::Table::merge_into_file(argv[2], one.rows, {w->tc.name}, &why)) { std::cerr << why << "\n"; return 1; } }
        }
        return bad ? 1 : 0;
    }
    if (cmd == "cover" && argc >= 3) {   // tune_routes cover <table.csv>: every registered algorithm gets cases (its witness query at several sizes and densities), whatever the workload manifest contains
        if (opt(argc, argv, "--allow-mirror", "1") == "1") coo::routes::set_param("allow_mirror", 1.0);
        coo::tune::MeasureOptions mo; mo.reps = std::atoi(opt(argc, argv, "--reps", "5").c_str()); mo.kept = opt(argc, argv, "--kept", "0") == "1"; mo.rep_rows = opt(argc, argv, "--rep-rows", "0") == "1"; mo.session = std::atoi(opt(argc, argv, "--session", "0").c_str());
        for (const std::string& w : split(opt(argc, argv, "--wants", "dense,coo"))) { coo::routes::Format f; if (coo::routes::parse_format(w, f)) mo.wants.push_back(f); }
        if (!parse_binds(opt(argc, argv, "--bind", "native"), mo)) return 2;
        mo.stream = opt(argc, argv, "--stream", "1") == "1";
        std::vector<int> scales; for (const std::string& x : split(opt(argc, argv, "--scales", "1,2,4,8"))) scales.push_back(std::atoi(x.c_str()));
        std::vector<double> dens; for (const std::string& x : split(opt(argc, argv, "--densities", "0.5,1,2"))) dens.push_back(std::atof(x.c_str()));
        const bool isolate = opt(argc, argv, "--isolate", "1") == "1"; const double mem_gb = std::atof(opt(argc, argv, "--mem-limit-gb", "0").c_str()), case_timeout = std::atof(opt(argc, argv, "--case-timeout", "0").c_str());
        const std::string parts = opt(argc, argv, "--parts-dir"); if (!parts.empty()) std::filesystem::create_directories(parts);
        coo::tune::Table t; std::string why; if (parts.empty()) { std::ifstream e(argv[2]); if (e) t.read_csv(argv[2], &why); }
        auto cases = coo::tune::cover_cases(scales, dens); int done = 0;
        for (auto& w : cases) {
            const std::string part = parts.empty() ? std::string() : parts + "/" + w->tc.name + ".csv";
            if (!part.empty() ? std::filesystem::exists(part) : t.has_case(w->tc.name)) continue;
            coo::tune::Table one;
            auto work = [&](const coo::tune::MeasureOptions& m, coo::tune::Table& o) { coo::tune::measure({w->tc}, m, o); };
            if (isolate) run_isolated(w->tc.name, mo, work, one, mem_gb, case_timeout); else work(mo, one);
            std::string w2;
            if (!part.empty()) { const std::string tmp = part + ".tmp"; if (!one.write_csv(tmp, &w2) || std::rename(tmp.c_str(), part.c_str()) != 0) { std::cerr << "cannot write " << part << "\n"; return 1; } }
            else if (!coo::tune::Table::merge_into_file(argv[2], one.rows, {}, &w2)) { std::cerr << w2 << "\n"; return 1; }
            ++done;
        }
        std::cerr << "cover: " << done << " new cases of " << cases.size() << "\n";
        coo::tune::Table t2; if (parts.empty() && t2.read_csv(argv[2], &why)) for (const auto& c : coo::tune::coverage(t2)) if (c.ok_cases < 3 && c.route.rfind("test", 0) != 0) std::cerr << "  few cases: " << c.route << " (" << c.ok_cases << " ok)\n";
        return 0;
    }
    if ((cmd == "calls" || cmd == "sized") && argc >= 3) {
        // tune_routes calls <cases.jsonl> [--bytes a,b] [--routes a,b] [--mem-bytes N]   every registered algorithm runs ONCE on its witness scaled to each operand size, with LOGDS_CALL_CONTEXT naming the route and case: the call recorder
        //                                                                 (probegen/record.py, linked in as tune_routes_calls) appends which kernels ran and with what sizes. One line per (route, case) here.
        // tune_routes sized <table.csv> [--bytes a,b] [--routes a,b] [--reps 5]   the same cases, timed into a measurement table (a fresh process per case unless --isolate 0)
        //   --sets 1      one case per distinct witness, and EVERY algorithm that accepts it runs on those same operands (to compare algorithms with each other); --routes then picks the witnesses
        //   --rep-rows 1  every repetition is its own row (feature rep_idx), for the spread
        //   --widths a,b  with --sets 1: the same sets at these inner-loop widths (case set.<witness>.n<width>.b<bytes>); 0 = the witness's own
        namespace R = coo::routes; R::set_param("allow_mirror", 1.0);
        // --mem-bytes: what the cases may take together with the process (detected once by the caller at the start of a campaign); default 60% of what is free now
        std::size_t budget = std::strtoull(opt(argc, argv, "--mem-bytes", "0").c_str(), nullptr, 10);
        if (!budget) { std::ifstream mi("/proc/meminfo"); std::string key; std::size_t kb = 0; while (mi >> key >> kb) { if (key == "MemAvailable:") { budget = kb * 1024 / 10 * 6; break; } mi.ignore(64, '\n'); } }
        const double child_limit_gb = static_cast<double>(budget) / 1073741824.0 + 2.0;   // address space: the libraries map far more than they use
        std::vector<std::size_t> sizes; for (const std::string& x : split(opt(argc, argv, "--bytes", "32768,524288,8388608,67108864,536870912"))) sizes.push_back(std::strtoull(x.c_str(), nullptr, 10));
        const std::vector<std::string> only = split(opt(argc, argv, "--routes"));
        std::ofstream out; coo::tune::Table table; std::string why;
        if (cmd == "calls") out.open(argv[2]); else { std::ifstream e(argv[2]); if (e) table.read_csv(argv[2], &why); }
        const bool sets = cmd == "sized" && opt(argc, argv, "--sets", "0") == "1";
        const bool roi = cmd == "sized" && opt(argc, argv, "--roi", "0") == "1";   // mark one execution per route for a tracer
        std::vector<std::string> algorithms; for (const auto& entry : R::algorithm_entries()) if (std::string(entry.name).rfind("plan.", 0) != 0) algorithms.emplace_back(entry.name);
        std::set<std::string> witnessed;
        std::vector<std::size_t> widths; if (sets) for (const std::string& x : split(opt(argc, argv, "--widths", "0"))) if (!x.empty()) widths.push_back(std::strtoull(x.c_str(), nullptr, 10));
        if (widths.empty()) widths.push_back(0);
        for (const auto& entry : R::algorithm_entries()) {
            const std::string name(entry.name); if (cmd == "sized" && name.rfind("plan.", 0) == 0) continue;   // plans compose the algorithms below: recorded (which kernels a strategy runs), not timed
            if (!only.empty() && !only[0].empty() && std::find(only.begin(), only.end(), name) == only.end()) continue;
            R::Route* r = R::find_route(name); if (!r) continue;
            if (sets && !witnessed.insert(r->meta.witness_eq + "|" + r->meta.witness_ops + "|" + std::to_string(r->meta.witness_bwd) + std::to_string(r->meta.witness_pattern)).second) continue;
            for (std::size_t width : widths) for (std::size_t bytes : sizes) {
                double need = 0; auto w = coo::tune::sized_case(name, bytes, budget, &need, width);
                if (!w) { if (need > static_cast<double>(budget) && budget) std::cerr << name << " @" << bytes << ": left out, needs about " << static_cast<std::size_t>(need / 1048576) << " MB of " << budget / 1048576 << "\n"; continue; }
                std::cerr << name << " @" << bytes << "  " << w->tc.equation << "\n";
                if (cmd == "sized") {
                    if (sets) w->tc.name = "set." + name + (width ? ".n" + std::to_string(width) : std::string()) + ".b" + std::to_string(bytes);
                    if (table.has_case(w->tc.name)) continue;
                    coo::tune::MeasureOptions mo; mo.reps = std::atoi(opt(argc, argv, "--reps", "5").c_str()); mo.routes = sets ? algorithms : std::vector<std::string>{name}; mo.stream = sets || r->family == "stream";
                    mo.rep_rows = opt(argc, argv, "--rep-rows", "0") == "1";
                    if (roi) mo.counting = [](const std::string& k, bool begin) { if (begin) { std::fprintf(stderr, "roi %s\n", k.c_str()); trace_start(); logds_roi_begin(); } else { logds_roi_end(); trace_stop(); } };
                    if (roi) {   // the trace holds the whole process: no repetitions and no verification, and --algorithms runs only those (a large case is traced one algorithm at a time)
                        mo.reps = 0; mo.verify = false; const std::vector<std::string> pick = split(opt(argc, argv, "--algorithms")); if (!pick.empty() && !pick[0].empty()) mo.routes = pick;
                    }
                    coo::tune::Table one; auto work = [&](const coo::tune::MeasureOptions& m, coo::tune::Table& o) { coo::tune::measure({w->tc}, m, o); };
                    if (opt(argc, argv, "--isolate", "1") == "1") run_isolated(w->tc.name, mo, work, one, child_limit_gb, std::atof(opt(argc, argv, "--case-timeout", "120").c_str()) * (sets ? 4 : 1)); else work(mo, one);
                    if (!coo::tune::Table::merge_into_file(argv[2], one.rows, {}, &why)) { std::cerr << why << "\n"; return 1; }
                    continue;
                }
                // one process per case: a case that runs out of memory or time is recorded as such and the others still run
                const coo::tune::MeasureOptions none; coo::tune::Table one;
                auto work = [&](const coo::tune::MeasureOptions&, coo::tune::Table& o) {
                    coo::tune::Row row; row.case_name = w->tc.name; row.route = name; row.want = "any"; row.status = "ok";
                    const coo::Equation* E = coo::compile_equation(w->tc.equation);
                    coo::routes::RequestScope rscope(w->tc.out_pattern, w->tc.phase); coo::routes::BindScope bscope(true, r->family == "stream");
                    R::Feat f; R::Output result;
                    if (!E || !r->probe || !r->probe(*E, w->tc.args, f)) row.status = "rejected";
                    else { setenv("LOGDS_CALL_CONTEXT", (name + "\t" + w->tc.name).c_str(), 1); if (logds_counts_reset) logds_counts_reset(); if (!r->run(*E, w->tc.args, result)) row.status = "declined"; if (logds_counts_dump) logds_counts_dump(); }
                    o.add(row);
                };
                run_isolated(w->tc.name, none, work, one, child_limit_gb, std::atof(opt(argc, argv, "--case-timeout", "60").c_str()));
                const std::string status = one.rows.empty() ? "error" : one.rows.front().status;
                out << "{\"route\": \"" << name << "\", \"case\": \"" << w->tc.name << "\", \"status\": \"" << status << "\", \"bytes\": " << bytes << "}\n" << std::flush;
            }
        }
        return 0;
    }
    if (cmd == "coverage" && argc >= 3) {   // tune_routes coverage <table.csv> [--min-cases 6] [--strict 1]: per registered route, the cases with an ok row and whether it can be fitted and chosen. A route that no training case reaches keeps its placeholder model and `auto` never picks it
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why, true)) { std::cerr << why << "\n"; return 1; }
        const int minc = std::atoi(opt(argc, argv, "--min-cases", "6").c_str()); int lacking = 0;
        std::printf("%-34s %8s %8s %9s  %s\n", "route", "ok rows", "failed", "ok cases", "state");
        for (const auto& c : coo::tune::coverage(t)) {
            const bool builtin_family = c.route.rfind("t.", 0) != 0 && c.route.rfind("test.", 0) != 0;
            if (!builtin_family) continue;
            const char* st = c.ok_cases == 0 ? "NEVER MEASURED: cannot be fitted or chosen" : c.ok_cases < minc ? "too few cases to fit" : c.placeholder_model ? "measured enough, model still the placeholder: run fit + emit" : "fitted";
            if (c.ok_cases < minc || c.placeholder_model) ++lacking;
            std::printf("%-34s %8d %8d %9d  %s\n", c.route.c_str(), c.ok_rows, c.failed_rows, c.ok_cases, st);
        }
        std::printf("%d routes would not (yet) take part in `auto`\n", lacking);
        return opt(argc, argv, "--strict", "0") == "1" && lacking ? 1 : 0;
    }
    if (cmd == "merge" && argc >= 4) {   // tune_routes merge <out.csv> <in1.csv> <in2.csv>...: concatenates tables (feature columns are united; the first row of a (case, route, want, threads) wins at fit time)
        coo::tune::Table t; std::string why;
        for (int i = 3; i < argc; ++i) { coo::tune::Table x; if (!x.read_csv(argv[i], &why)) { std::cerr << argv[i] << ": " << why << "\n"; return 1; } for (auto& r : x.rows) t.add(r); }
        t.dedupe();
        if (!t.write_csv(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        std::printf("%zu rows\n", t.rows.size());
        return 0;
    }
    if (cmd == "fit" && argc >= 4) {
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        t.dedupe();
        coo::tune::FitOptions fo; fo.max_terms = std::atoi(opt(argc, argv, "--max-terms", "4").c_str()); fo.abs_weight = std::atof(opt(argc, argv, "--abs-weight", "0").c_str());
        { std::string m = opt(argc, argv, "--models-in"); if (!m.empty()) coo::routes::load_models(m, &why); }
        // plan memory: every case of --cases dir[,dir...] present in the table becomes a neighbour for plans the models have not seen
        if (const std::string cd = opt(argc, argv, "--cases"); !cd.empty()) {
            coo::routes::clear_memory();
            for (const std::string& d : split(cd)) for_each_case(d, "", "", [&](Loaded& L) { coo::tune::memorise(L.tc, t); });
            std::printf("plan memory: %zu cases\n", coo::routes::memory_size());
        }
        for (const std::string& r : t.route_names()) {
            const auto f = coo::tune::refit_route(t, r, fo, true);
            if (f.cv_error < 0) { std::printf("%-26s (no fit, n=%zu)\n", r.c_str(), f.n); continue; }
            std::printf("%-26s n=%-4zu cv|rel|=%.2f  t_ms = %s\n", r.c_str(), f.n, f.cv_error, f.model.describe().c_str());
        }
        for (const std::string& r : t.route_names()) for (const std::string& w : t.wants()) {   // delivery models of the (route, want) pairs measured
            coo::routes::Format wf; if (w == "any" || !coo::routes::parse_format(w, wf)) continue;
            const auto f = coo::tune::refit_into(t, r, wf, fo, true);
            if (f.cv_error < 0) continue;
            const auto* rt = coo::routes::find_route(r);
            std::printf("%-26s ->%-6s n=%-4zu cv|rel|=%.2f vs native+conversion %.2f  %s  t_ms = %s\n", r.c_str(), w.c_str(), f.n, f.cv_error, f.baseline_error, rt && rt->into.count(wf) ? "INSTALLED" : "kept separable", f.model.describe().c_str());
        }
        if (!coo::routes::save_models(argv[3], &why)) { std::cerr << why << "\n"; return 1; }
        return 0;
    }
    if (cmd == "tree" && argc >= 4) {   // tune_routes tree <table.csv> <tree.txt> [--test test.csv] [--grid 1] [--max-depth 8] [--min-samples 4] [--min-gain 0.002] [--folds 5] [--objective ratio|ms] [--rules 3]
        // trains the route tree (meta/route_tree.hpp) on a measured table: inputs = every pre-run column (case_features.hpp) + want, classes = the routes. Reports, on the training table (cross-validated by case group) and on --test:
        // the tree's pick against the best route of every (case, want), the installed cost models' argmin and the best single route.
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        coo::routes::ensure_builtin_routes(); if (opt(argc, argv, "--all-automatic", "1") == "1") make_all_automatic();
        coo::tune::TreeOptions to; to.ratio = opt(argc, argv, "--objective", "ratio") != "ms"; to.cap = std::atof(opt(argc, argv, "--cap", "1000").c_str()); to.log_cost = opt(argc, argv, "--log", "0") == "1";
        const coo::tune::TreeData d = coo::tune::tree_data(t, to);
        for (const auto& n : d.notes) std::printf("data: %s\n", n.c_str());
        if (d.name.empty()) { std::cerr << "no samples\n"; return 1; }
        meta::TreeParams p; p.max_depth = std::atoi(opt(argc, argv, "--max-depth", "8").c_str()); p.min_samples = static_cast<std::size_t>(std::atoi(opt(argc, argv, "--min-samples", "4").c_str())); p.min_gain = std::atof(opt(argc, argv, "--min-gain", "0.002").c_str());
        const int folds = std::max(2, std::atoi(opt(argc, argv, "--folds", "5").c_str()));
        auto show = [&](const char* what, const coo::tune::TreeReport& r) {
            std::printf("%-26s n %-5zu  picked %.1f ms | oracle %.1f ms (regret %+.1f%%) | mean x%.3f of best | best pick %.1f%% | within 5%% %.1f%%\n", what, r.n, r.tree_ms, r.oracle_ms, r.oracle_ms > 0 ? 100.0 * (r.tree_ms / r.oracle_ms - 1) : 0.0, r.mean_ratio, 100 * r.exact, 100 * r.within5);
        };
        if (opt(argc, argv, "--grid", "0") == "1") {   // depth / leaf size by cross-validation on mean ratio
            double bestv = 1e300; meta::TreeParams bp = p;
            for (int dep : {3, 5, 7, 9, 12}) for (std::size_t ms : {2u, 4u, 8u, 16u}) {
                meta::TreeParams q = p; q.max_depth = dep; q.min_samples = ms;
                const auto r = coo::tune::tree_cv(d, q, folds, to); std::printf("grid depth %2d min-samples %2zu : cv mean x%.3f  best pick %.1f%%  picked %.1f ms\n", dep, ms, r.mean_ratio, 100 * r.exact, r.tree_ms);
                const double v = to.ratio ? r.mean_ratio : r.tree_ms; if (v < bestv) { bestv = v; bp = q; }
            }
            p = bp; std::printf("grid best: depth %d min-samples %zu\n", p.max_depth, p.min_samples);
        }
        std::vector<std::size_t> all(d.name.size()); for (std::size_t i = 0; i < all.size(); ++i) all[i] = i;
        const auto cv = coo::tune::tree_cv(d, p, folds, to);
        const auto tree = coo::tune::tree_train(d, all, p, to);
        show("installed cost models", coo::tune::tree_eval(nullptr, d, all, to));
        { const auto r = coo::tune::tree_eval(nullptr, d, all, to); if (!r.constant.empty()) std::printf("best single route: %s (total %.1f ms)\n", r.constant.c_str(), r.const_ms); else std::printf("no single route ran on 90%% of the samples\n"); }
        show("tree, on its training", coo::tune::tree_eval(&tree, d, all, to));
        show("tree, cross-validated", cv);
        std::printf("tree: %zu nodes, depth %d\n", tree.size(), tree.depth());
        if (const std::string tp = opt(argc, argv, "--test"); !tp.empty()) {
            coo::tune::Table tt; if (!tt.read_csv(tp, &why)) { std::cerr << why << "\n"; return 1; }
            coo::tune::TreeData dt = coo::tune::tree_data(tt, to);
            // the test samples are expressed in the training classes: a class the tree has never seen cannot be picked, its measurements still count for the oracle
            std::vector<std::size_t> ti(dt.name.size()); for (std::size_t i = 0; i < ti.size(); ++i) ti[i] = i;
            coo::tune::TreeData re = dt; re.classes = tree.classes; const std::size_t C = tree.classes.size();
            re.ms.assign(dt.name.size(), std::vector<double>(C, std::numeric_limits<double>::infinity())); re.est = re.ms;
            for (std::size_t s = 0; s < dt.name.size(); ++s) for (std::size_t c = 0; c < dt.classes.size(); ++c) { const int k = tree.class_index(dt.classes[c]); if (k >= 0) { re.ms[s][static_cast<std::size_t>(k)] = dt.ms[s][c]; re.est[s][static_cast<std::size_t>(k)] = dt.est[s][c]; } }
            for (const auto& n : dt.notes) std::printf("test data: %s\n", n.c_str());
            show("installed cost models (test)", coo::tune::tree_eval(nullptr, re, ti, to));
            show("tree (test)", coo::tune::tree_eval(&tree, re, ti, to));
        }
        tree.save(argv[3]); std::printf("saved %s\n", argv[3]);
        if (const int top = std::atoi(opt(argc, argv, "--rules", "0").c_str()); top > 0) std::printf("%s", tree.rules(static_cast<std::size_t>(top)).c_str());
        return 0;
    }
    if (cmd == "gateway-time" && argc >= 4) {   // tune_routes gateway-time <cases_dir> <gateway.txt> --only s [--iters N]: ns per gateway decision (features + SIMD scoring + masked argmin, no run), median of 15 blocks
        coo::routes::ensure_builtin_routes();
        if (const auto e = coo::routes::load_gateway(argv[3]); e != coo::routes::experts::LoadError::Ok) { std::cerr << "gateway: " << coo::routes::experts::to_string(e) << "\n"; return 1; }
        const int iters = std::stoi(opt(argc, argv, "--iters", "20000"));
        for_each_case(argv[2], opt(argc, argv, "--only"), "", [&](Loaded& L) {
            const coo::Equation* E = coo::compile_equation(L.tc.equation); if (!E) return;
            const coo::routes::RouteKey k = coo::routes::gateway_decide(*E, L.tc.args); if (!k) return;
            std::vector<double> ns; coo::routes::RouteKey sink = 0;
            for (int b = 0; b < 15; ++b) { const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < iters; ++i) sink ^= coo::routes::gateway_decide(*E, L.tc.args); ns.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / iters); }
            std::sort(ns.begin(), ns.end()); std::printf("%s\t%s\t%.1f ns\t%llu\n", L.tc.name.c_str(), coo::routes::route_name(k).c_str(), ns[7], static_cast<unsigned long long>(sink & 1));
        });
        return 0;
    }
    if (cmd == "classes" && argc >= 3) {   // tune_routes classes <cases_dir>: per case and per operand gradient (":bwdN", the equation measure --backward builds) the query class the decision sees, and the operand count (tab separated: case, class, nin)
        coo::routes::ensure_builtin_routes();
        if (std::filesystem::is_regular_file(argv[2])) {   // tune_routes classes <table.csv>: the cases an add-eq query list named by their equation ("eq|bi+ih->bh|<operands>[:bwdN][@binding]", data_gen/gen_structural_dataset.py); others are not listed
            coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            std::set<std::string> seen;
            for (const auto& r : t.rows) {
                const std::string& n = r.case_name; if (!n.starts_with("eq|") || !seen.insert(n).second) continue;
                const auto bar = n.find('|', 3); if (bar == std::string::npos) continue;
                std::string eq = n.substr(3, bar - 3); std::replace(eq.begin(), eq.end(), '+', ','); std::size_t nin = static_cast<std::size_t>(std::count(eq.begin(), eq.end(), ',')) + 1;
                if (const auto b = n.rfind(":bwd"); b != std::string::npos) { try { eq = logds::AGREE::EinsumSpec::parse(eq, nin).grad_plan(std::stoul(n.substr(b + 4))).equation; } catch (...) { continue; } }
                if (const coo::Equation* E = coo::compile_equation(eq)) std::printf("%s\t%s\t%zu\n", n.c_str(), coo::routes::query_class_name(*E), static_cast<std::size_t>(E->nin));
            }
            return 0;
        }
        for_each_case(argv[2], opt(argc, argv, "--only"), "", [&](Loaded& L) {
            if (const coo::Equation* E = coo::compile_equation(L.tc.equation)) std::printf("%s\t%s\t%zu\n", L.tc.name.c_str(), coo::routes::query_class_name(*E), L.tc.args.size());
            using logds::AGREE::EinsumSpec; EinsumSpec sp; try { sp = EinsumSpec::parse(L.tc.equation, L.tc.args.size()); } catch (...) { return; }
            for (std::size_t i = 0; i < L.tc.args.size(); ++i) {
                EinsumSpec::GradPlan plan; try { plan = sp.grad_plan(i); } catch (...) { continue; }
                if (const coo::Equation* B = coo::compile_equation(plan.equation)) std::printf("%s:bwd%zu\t%s\t%zu\n", L.tc.name.c_str(), i, coo::routes::query_class_name(*B), static_cast<std::size_t>(B->nin));
            }
        });
        return 0;
    }
    if (cmd == "gateway-scores" && argc >= 4) {   // tune_routes gateway-scores <cases_dir> <gateway.txt> [--only s]: per case the gateway's score of every applicable route (tab separated: case, route, log-ms score), best first; the check against python/logds/AGREE/train_models/gateway/fit_gateway.py
        coo::routes::ensure_builtin_routes();
        if (const auto e = coo::routes::load_gateway(argv[3]); e != coo::routes::experts::LoadError::Ok) { std::cerr << "gateway: " << coo::routes::experts::to_string(e) << "\n"; return 1; }
        for_each_case(argv[2], opt(argc, argv, "--only"), "", [&](Loaded& L) {
            const coo::Equation* E = coo::compile_equation(L.tc.equation); if (!E) return;
            bool m = false; const auto v = coo::routes::gateway_scores(*E, L.tc.args, &m); if (!m) return;
            for (const auto& p : v) std::printf("%s\t%s\t%.7g\n", L.tc.name.c_str(), coo::routes::route_name(p.route).c_str(), static_cast<double>(p.score));
        });
        return 0;
    }
    if (cmd == "tree-explain" && argc >= 5) {   // tune_routes tree-explain <cases_dir> <table.csv> <tree.txt> --only <case> [--want coo]: the feature row the decision reads for a case next to the row the table holds, and the leaf's best classes
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[3], &why)) { std::cerr << why << "\n"; return 1; }
        if (!coo::routes::load_route_tree(argv[4], &why)) { std::cerr << why << "\n"; return 1; }
        coo::routes::ensure_builtin_routes();
        const auto tree = coo::routes::route_tree(); coo::routes::Format w = coo::routes::Format::Any; coo::routes::parse_format(opt(argc, argv, "--want", "any"), w);
        for_each_case(argv[2], opt(argc, argv, "--only"), "", [&](Loaded& L) {
            const coo::Equation* E = coo::compile_equation(L.tc.equation); if (!E) return;
            const std::vector<double> x = coo::routes::tree_row(*tree, *E, L.tc.args, w);
            const coo::tune::Row* tr = nullptr; for (const auto& r : t.rows) if (r.case_name == L.tc.name && r.want == coo::routes::format_name(w)) { tr = &r; break; }
            std::printf("case %s want %s\n%-16s %16s %16s\n", L.tc.name.c_str(), coo::routes::format_name(w), "feature", "decision", "table");
            for (std::size_t i = 0; i < tree->features.size(); ++i) { const auto it = tr ? tr->feat.find(tree->features[i]) : decltype(tr->feat.end()){}; const bool have = tr && it != tr->feat.end(); std::printf("%-16s %16.6g %16s%s\n", tree->features[i].c_str(), x[i], have ? std::to_string(it->second).c_str() : "-", have && std::fabs(it->second - x[i]) > 1e-9 * std::max(1.0, std::fabs(x[i])) ? "   <-- differs" : ""); }
            const auto& leaf = tree->node(tree->leaf_of(x)); std::vector<std::size_t> o(tree->classes.size()); for (std::size_t i = 0; i < o.size(); ++i) o[i] = i; std::sort(o.begin(), o.end(), [&](std::size_t a, std::size_t b) { return leaf.score[a] < leaf.score[b]; });
            std::printf("leaf n=%zu, best classes:", leaf.n); for (std::size_t i = 0; i < 6 && i < o.size(); ++i) std::printf(" %s(%.3g)", tree->classes[o[i]].c_str(), leaf.score[o[i]]); std::printf("\n");
            const auto cand = coo::routes::choose(*E, L.tc.args, coo::routes::Request{w, "", true}); std::printf("choose:"); for (std::size_t i = 0; i < 6 && i < cand.size(); ++i) std::printf(" %s(%.3g,%s)", coo::routes::route_name(cand[i].route).c_str(), cand[i].predicted_ms, coo::routes::to_string(cand[i].basis)); std::printf("\n");
        });
        return 0;
    }
    if (cmd == "gate-check" && argc >= 4) {   // tune_routes gate-check <cases_dir> <table_with_declined.csv>: the compiled applicability mask against the table (declined rows must be out of the mask, measured rows in it) and against live probes
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[3], &why, true)) { std::cerr << why << "\n"; return 1; }
        std::set<std::string> cases; std::map<std::string, std::map<std::string, bool>> app;   // case -> route -> applicable (from the table)
        for (const auto& r : t.rows) { if (r.case_name.find_first_of("@:") != std::string::npos || r.route == "stream.auto") continue; cases.insert(r.case_name); auto& m = app[r.case_name]; const bool a = r.status != "declined"; if (m.count(r.route) && m[r.route] != a) m[r.route] = a; else m[r.route] = a; }
        g_case_filter = cases; coo::routes::ensure_builtin_routes(); coo::routes::set_param("routes.gate_verify", 1.0);
        std::size_t n = 0, wrong_in = 0, wrong_out = 0, checked = 0; double t_first = 0, t_hit = 0; std::size_t nfirst = 0, nhit = 0;
        for_each_case(argv[2], opt(argc, argv, "--only"), "", [&](Loaded& L) {
            const coo::Equation* E = coo::compile_equation(L.tc.equation); if (!E) return; ++n;
            const coo::routes::Request rq{coo::routes::Format::Any, "", true};
            auto tm = [&](auto&& f) { const auto a = std::chrono::steady_clock::now(); f(); return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count(); };
            std::vector<std::string> v; const double t1 = tm([&] { v = coo::routes::applicable_routes(*E, L.tc.args, rq); });
            const double t2 = tm([&] { (void)coo::routes::applicable_routes(*E, L.tc.args, rq); });
            t_first += t1; ++nfirst; t_hit += t2; ++nhit;
            const std::set<std::string> in(v.begin(), v.end());
            for (const auto& [route, a] : app[L.tc.name]) { ++checked; if (a && !in.count(route)) { ++wrong_out; std::printf("  measured but masked out: %s %s\n", L.tc.name.c_str(), route.c_str()); } if (!a && in.count(route)) { ++wrong_in; std::printf("  declined but in the mask: %s %s\n", L.tc.name.c_str(), route.c_str()); } }
            (void)coo::routes::choose(*E, L.tc.args, rq);   // routes.gate_verify: re-probes every masked-out route
        });
        std::printf("cases %zu, (case, route) labels checked %zu: measured-but-masked-out %zu, declined-but-in-mask %zu; gate_verify mismatches in choose: %llu; mask build+probe %.1f us/case, cached lookup %.2f us/case\n", n, checked, wrong_out, wrong_in, static_cast<unsigned long long>(coo::routes::gate_mismatches()), nfirst ? t_first / nfirst : 0.0, nhit ? t_hit / nhit : 0.0);
        return wrong_in + wrong_out + coo::routes::gate_mismatches() ? 1 : 0;
    }
    if (cmd == "declined" && argc >= 4) {   // tune_routes declined <cases_dir> <table.csv> [--routes a,b]: adds a status "declined" row for every route whose probe refuses a case of the table (no timing: the probes only)
        // The table otherwise holds no negative example of "this route does not apply to this query", so a model could not learn applicability from the query columns (q.*). The rows carry the case-level
        // features and the route's traits; ms = -1. Cases and routes that already have a row are left alone.
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[3], &why, true)) { std::cerr << why << "\n"; return 1; }
        std::set<std::string> have, cases; for (const auto& r : t.rows) { have.insert(r.case_name + "|" + r.route + "|" + r.want); cases.insert(r.case_name); }
        g_case_filter.clear(); for (const auto& c : cases) if (c.find_first_of("@:") == std::string::npos) g_case_filter.insert(c);
        coo::routes::ensure_builtin_routes();
        std::vector<coo::tune::Row> add; std::size_t ncase = 0;
        for_each_case(argv[2], opt(argc, argv, "--only"), "", [&](Loaded& L) {
            const coo::Equation* E = coo::compile_equation(L.tc.equation); if (!E) return; ++ncase;
            const coo::routes::CaseFeatures cf = coo::routes::case_features(*E, L.tc.args, true);
            for (const std::string& n : coo::routes::route_names()) {
                coo::routes::Route* r = coo::routes::find_route(n); if (!r || !r->probe || r->family == "stream") continue;
                if (have.count(L.tc.name + "|" + n + "|any")) continue;
                coo::routes::Feat f; coo::routes::BindScope sc(true, false);
                if (r->probe(*E, L.tc.args, f)) continue;   // applicable: it simply was not measured (a --routes subset, a skipped size)
                coo::tune::Row row; row.case_name = L.tc.name; row.group = L.tc.group; row.route = n; row.want = "any"; row.status = "declined"; row.ms = -1; row.err = -1;
                for (const auto& [k, v] : cf) { if (v.avail == 6) continue; row.feat[k] = v.v; row.avail[k] = v.avail; }
                auto set = [&](const char* k, double v) { row.feat[k] = v; row.avail[k] = 3; };
                set("r.family", coo::routes::algo::family_id(r->family)); set("r.native", static_cast<double>(r->native)); set("r.phase", r->phase == "fwd" ? 1 : r->phase == "bwd" ? 2 : 0);
                set("r.parallel", r->parallel ? 1 : 0); set("r.pattern", r->exploits_pattern ? 1 : 0); set("r.auto", r->automatic ? 1 : 0);
                row.feat["thr"] = 1; row.avail["thr"] = 3;
                add.push_back(std::move(row));
            }
        });
        if (!coo::tune::Table::merge_into_file(argv[3], add, {}, &why)) { std::cerr << why << "\n"; return 1; }
        std::printf("%zu cases, %zu declined rows added\n", ncase, add.size());
        return 0;
    }
    if (cmd == "case-features" && argc >= 4) {   // tune_routes case-features <cases_dir> <out.csv> [--only s] [--backward 1]: the equation-level columns (q.*) of every case, and with --backward 1 of every gradient
        // einsum (<case>:bwd<i>, built exactly as `measure --backward 1` builds it). No route runs and no data pass: for adding newly defined q.* columns to a table measured before they existed (join on `case`).
        const bool bw = opt(argc, argv, "--backward", "1") == "1"; std::ofstream f(argv[3]); if (!f) { std::cerr << "cannot write " << argv[3] << "\n"; return 1; }
        std::vector<std::string> cols; long n = 0;
        auto emit = [&](const coo::tune::TuneCase& tc) {
            const coo::Equation* E = coo::compile_equation(tc.equation); if (!E) return;
            const coo::routes::CaseFeatures cf = coo::routes::case_features(*E, tc.args, false);
            if (cols.empty()) { for (const auto& [k, v] : cf) if (k.rfind("q.", 0) == 0) cols.push_back(k); f << "case,equation"; for (const auto& c : cols) f << ',' << c; f << '\n'; }
            f << tc.name << ',' << '"' << tc.equation << '"'; f.precision(17);
            for (const auto& c : cols) { const auto it = cf.find(c); if (c == "q.id") f << ',' << static_cast<long long>(it == cf.end() ? 0 : it->second.v); else f << ',' << (it == cf.end() ? 0.0 : it->second.v); }
            f << '\n'; ++n; };
        for_each_case(argv[2], opt(argc, argv, "--only"), opt(argc, argv, "--family"), [&](Loaded& L) {
            emit(L.tc); if (!bw) return;
            using logds::AGREE::EinsumSpec; EinsumSpec sp; try { sp = EinsumSpec::parse(L.tc.equation, L.tc.args.size()); } catch (...) { return; }
            std::map<char, std::int64_t> ext;
            for (std::size_t k = 0; k < L.tc.args.size(); ++k) { const auto& d = L.tc.args[k].sparse ? L.tc.args[k].sparse->dims : L.tc.args[k].dense_dims; for (std::size_t j = 0; j < sp.inputs[k].size() && j < d.size(); ++j) ext[sp.inputs[k][j]] = d[j]; }
            coo::Dims gd; for (char c : sp.output) gd.push_back(ext[c]);
            for (std::size_t i = 0; i < L.tc.args.size(); ++i) {
                EinsumSpec::GradPlan plan; try { plan = sp.grad_plan(i); } catch (...) { continue; }
                coo::tune::TuneCase B; B.equation = plan.equation; B.name = L.tc.name + ":bwd" + std::to_string(i); B.phase = 1;
                coo::Arg g; g.dense_dims = gd; B.args.push_back(g);                                            // the upstream gradient: its shape only (no data pass is made)
                for (std::size_t j = 0; j < L.tc.args.size(); ++j) if (j != i) B.args.push_back(L.tc.args[j]);
                for (char lab : plan.ones_labels) { coo::Arg o; o.dense_dims = {ext[lab]}; B.args.push_back(o); }
                emit(B);
            }
        });
        std::printf("case-features: %ld cases written to %s (%zu columns)\n", n, argv[3], cols.size()); return 0;
    }
    if (cmd == "features-check" && argc >= 4) {   // tune_routes features-check <cases_dir> <table.csv>: the array form of case_features (decision path) against the map form (reference), every case
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[3], &why)) { std::cerr << why << "\n"; return 1; }
        t.dedupe(); for (const auto& r : t.rows) g_case_filter.insert(r.case_name.substr(0, r.case_name.find_first_of("@:")));
        coo::routes::ensure_builtin_routes(); long cases = 0, bad = 0, vals = 0; double worst = 0;
        for_each_case(argv[2], opt(argc, argv, "--only"), opt(argc, argv, "--family"), [&](Loaded& L) {
            const coo::Equation* E = coo::compile_equation(L.tc.equation); if (!E) return;
            const auto ref = coo::routes::case_features(*E, L.tc.args, true); coo::routes::CaseFeatArr a;
            if (!coo::routes::case_features_fast(*E, L.tc.args, true, a)) { ++bad; std::cerr << L.tc.name << ": fast form refused\n"; return; }
            ++cases;
            for (int i = 0; i < coo::routes::kCFCount; ++i) {
                const auto it = ref.find(coo::routes::case_feature_name(i));
                if (it == ref.end() || !a.has(i)) { if ((it == ref.end()) != !a.has(i)) { ++bad; std::cerr << L.tc.name << ": presence differs for " << coo::routes::case_feature_name(i) << "\n"; } continue; }
                ++vals; const double d = std::fabs(it->second.v - a.v[i]) / std::max(1e-300, std::fabs(it->second.v)); worst = std::max(worst, d);
                if (d > 1e-12 || it->second.avail != a.avail[i]) { ++bad; std::cerr << L.tc.name << ": " << coo::routes::case_feature_name(i) << " map " << it->second.v << " array " << a.v[i] << " avail " << it->second.avail << "/" << int(a.avail[i]) << "\n"; }
            }
        });
        std::printf("features-check: %ld cases, %ld values compared, %ld differences, worst relative difference %.3g\n", cases, vals, bad, worst); return bad ? 1 : 0;
    }
    if (cmd == "autotime" && argc >= 4) {   // tune_routes autotime <cases_dir> <table.csv> [--tree f] [--no-tree 1] [--models m.txt] [--reps 5] [--only s] [--out f.csv]
        // what `einsum_auto_dense` really costs on every case of the table (cold: no feedback, no exploration; the decision, the route tree's features and the run included), against the best route measured for that case
        // (delivered dense, as einsum_auto_dense delivers). One process for the whole list: run it on the timing core, nothing else running.
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[3], &why)) { std::cerr << why << "\n"; return 1; }
        t.dedupe();
        for (const auto& r : t.rows) g_case_filter.insert(r.case_name.substr(0, r.case_name.find_first_of("@:")));
        { std::string m = opt(argc, argv, "--models"); if (!m.empty() && !coo::routes::load_models(m, &why)) std::cerr << "models: " << why << "\n"; }
        if (const std::string tp = opt(argc, argv, "--tree"); !tp.empty() && !coo::routes::load_route_tree(tp, &why)) { std::cerr << "tree: " << why << "\n"; return 1; }
        if (opt(argc, argv, "--no-tree", "0") == "1") coo::routes::set_route_tree(nullptr);
        coo::routes::ensure_builtin_routes(); if (opt(argc, argv, "--all-automatic", "1") == "1") make_all_automatic(); coo::routes::set_cold(true);
        apply_params();   // --param wins over the compiled-in defaults (routes.min_dflops ...)
        if (const std::string fr = opt(argc, argv, "--force"); !fr.empty()) coo::routes::set_force_route(fr);   // every call runs this route (edge: the name is parsed once per request); cases it cannot run fall back to the default path
        const int reps = std::max(1, std::atoi(opt(argc, argv, "--reps", "5").c_str()));
        std::ofstream csv; if (const std::string op = opt(argc, argv, "--out"); !op.empty()) { csv.open(op); csv << "case,family,pick,auto_ms,table_pick_ms,best_ms,ratio,choose_ms,features_ms,header_ms,auto_mad_ms,reps\n"; }
        double tot_auto = 0, tot_best = 0, tot_pick = 0, worst = 1; int n = 0, within5 = 0, exact = 0, unscored = 0;
        for_each_case(argv[2], opt(argc, argv, "--only"), opt(argc, argv, "--family"), [&](Loaded& L) {
            const coo::Equation* E = coo::compile_equation(L.tc.equation); if (!E) return;
            const auto dr = coo::tune::decision_report(t, {L.tc}, coo::routes::Format::Dense);
            const bool scored = dr.cases > 0;   // false: the route `choose` ranks first has no measured row in the table (the table cannot score the pick); the call is still timed and the row written (table_pick_ms = best_ms = -1)
            std::string pick; { const auto c = coo::routes::choose(*E, L.tc.args, coo::routes::Request{coo::routes::Format::Dense, "", true}); if (!c.empty()) pick = coo::routes::route_name(c.front().route); }
            std::vector<double> ts;
            try {
                (void)coo::einsum_auto_dense(*E, L.tc.args);   // warm: statistics, caches
                for (int i = 0; i < reps; ++i) { const auto a = std::chrono::steady_clock::now(); (void)coo::einsum_auto_dense(*E, L.tc.args); ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()); if (ts.back() > 500) break; }
            } catch (const std::exception& ex) { std::cerr << "autotime: " << L.tc.name << ": " << ex.what() << "\n"; return; }
            std::sort(ts.begin(), ts.end()); const double am = ts[ts.size() / 2];
            double mad_ms = 0; { std::vector<double> dev; for (double t : ts) dev.push_back(std::fabs(t - am)); std::sort(dev.begin(), dev.end()); mad_ms = dev[dev.size() / 2]; }   // raw MAD of the repetitions (the analysis scales it by 1.4826)
            auto med = [&](auto&& f) { std::vector<double> v; for (int i = 0; i < 7; ++i) { const auto a = std::chrono::steady_clock::now(); f(); v.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()); } std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            const double ch_ms = med([&] { (void)coo::routes::choose(*E, L.tc.args, coo::routes::Request{coo::routes::Format::Dense, "", true}); });   // the decision alone
            const double cf_ms = med([&] { (void)coo::routes::case_features(*E, L.tc.args, true); });                                                  // its tree features alone
            const double hd_ms = med([&] { coo::routes::Feat h; coo::routes::header_features(*E, L.tc.args, h); });
            if (scored) { ++n; tot_auto += am; tot_best += dr.best_ms; tot_pick += dr.chosen_ms; worst = std::max(worst, am / std::max(dr.best_ms, 1e-6));
                within5 += am <= 1.05 * dr.best_ms + 0.02; exact += dr.chosen_ms <= dr.best_ms * 1.0000001; } else ++unscored;
            if (csv) csv << L.tc.name << ',' << L.tc.group << ',' << pick << ',' << am << ',' << (scored ? dr.chosen_ms : -1.0) << ',' << (scored ? dr.best_ms : -1.0) << ',' << (scored ? am / std::max(dr.best_ms, 1e-6) : -1.0) << ',' << ch_ms << ',' << cf_ms << ',' << hd_ms << ',' << mad_ms << ',' << ts.size() << '\n';
        });
        std::printf("cases %d | auto %.1f ms | best route %.1f ms (auto x%.3f) | the route choose picked, from the table: %.1f ms | picked the best route %d/%d | auto within 5%%(+0.02 ms) of best %d/%d | worst x%.2f | timed but not scorable against the table (the first-ranked route has no measured row): %d\n", n, tot_auto, tot_best, tot_best > 0 ? tot_auto / tot_best : 0.0, tot_pick, exact, n, within5, n, worst, unscored);
        return 0;
    }
    if (cmd == "report" && argc >= 4) {
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[3], &why)) { std::cerr << why << "\n"; return 1; }
        t.dedupe();
        if (opt(argc, argv, "--table-cases", "1") == "1") for (const auto& r : t.rows) g_case_filter.insert(r.case_name.substr(0, r.case_name.find_first_of("@:")));   // only the cases the table has measurements for
        if (const std::string tp = opt(argc, argv, "--tree"); !tp.empty() && !coo::routes::load_route_tree(tp, &why)) { std::cerr << "tree: " << why << "\n"; return 1; }
        if (opt(argc, argv, "--no-tree", "0") == "1") coo::routes::set_route_tree(nullptr);
        { std::string m = opt(argc, argv, "--models"); if (!m.empty() && !coo::routes::load_models(m, &why)) std::cerr << "models: " << why << "\n"; }
        if (opt(argc, argv, "--all-automatic", "1") == "1") make_all_automatic();
        apply_params();   // after the file: --param wins for this run
        const std::string w = opt(argc, argv, "--want", "any");
        bool holdout = false; for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--holdout") holdout = true;
        std::vector<std::string> ws = w == "all" ? std::vector<std::string>{"any", "dense", "coo"} : split(w);
        if (opt(argc, argv, "--allow-mirror", "0") == "1") coo::routes::set_param("allow_mirror", 1.0);
        for (const std::string& wn : ws) {
            coo::routes::Format want; if (!coo::routes::parse_format(wn, want)) { std::cerr << "unknown format " << wn << "\n"; return 2; }
            coo::tune::DecisionReport tot;
            for_each_case(argv[2], opt(argc, argv, "--only"), opt(argc, argv, "--family"), [&](Loaded& L) {
                const auto r = coo::tune::decision_report(t, {L.tc}, want, holdout);
                tot.cases += r.cases; tot.regrets += r.regrets; tot.chosen_ms += r.chosen_ms; tot.best_ms += r.best_ms; tot.worst_regret_ratio = std::max(tot.worst_regret_ratio, r.worst_regret_ratio);
                for (auto& c : r.regret_cases) tot.regret_cases.push_back(c);
            });
            std::printf("want %-5s cases %d  regrets %d  chosen %.1f ms  best %.1f ms  worst regret x%.2f\n", wn.c_str(), tot.cases, tot.regrets, tot.chosen_ms, tot.best_ms, tot.worst_regret_ratio);
            for (auto& c : tot.regret_cases) std::printf("  regret: %s\n", c.c_str());
        }
        return 0;
    }
    if (cmd == "compare" && argc >= 4) {
        coo::tune::Table a, b; std::string why;
        if (!a.read_csv(argv[2], &why) || !b.read_wide(argv[3], "case", "", &why)) { std::cerr << why << "\n"; return 1; }
        const auto c = coo::tune::compare_best(a, b, opt(argc, argv, "--ours"), opt(argc, argv, "--other"));
        std::printf("cases %d  ours faster %d  slower %d  totals ours %.1f ms vs other %.1f ms\n", c.cases, c.wins, c.losses, c.ours_total, c.other_total);
        for (auto& [n, r] : c.worst) std::printf("  %s x%.2f\n", n.c_str(), r);
        return 0;
    }
    if (cmd == "overhead" && argc >= 3) {   // tune_routes overhead <cases_dir> <models.txt> [--only s]: median cost of `choose` over the cases, stored as routes.overhead_ms (the maximum of the per-family medians)
        double worst = 0;
        for_each_case(argv[2], opt(argc, argv, "--only"), opt(argc, argv, "--family"), [&](Loaded& L) { const double ms = coo::tune::measure_overhead(L.tc); worst = std::max(worst, ms); std::printf("%s %.4f ms\n", L.tc.name.c_str(), ms); });
        std::printf("max overhead %.4f ms\n", worst);
        if (argc >= 4) { std::string why; coo::routes::load_models(argv[3], &why); coo::routes::set_param("routes.overhead_ms", worst); coo::routes::save_models(argv[3], &why); }
        return 0;
    }
    if (cmd == "experts-dump" && argc >= 6) {   // tune_routes experts-dump <cases_dir> <table.csv> <experts.txt> <out.csv> [--lambda x]: what the C++ expert stack predicts for every candidate of every (case, delivery) of the table
        // sample,cand,mean,sd,pok,predicted_ms,rank: the numbers python/logds/AGREE/models/expert_stack/trees/cart/expert_stack.py --dump wrote for the same (sample, cand) - the parity check of the port
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[3], &why)) { std::cerr << why << "\n"; return 1; }
        for (const auto& r : t.rows) if (r.case_name.find_first_of("@:") == std::string::npos) g_case_filter.insert(r.case_name);
        coo::routes::ensure_builtin_routes(); make_all_automatic(); coo::routes::set_cold(true);
        if (const auto e = coo::routes::load_experts(argv[4]); e != coo::routes::experts::LoadError::Ok) { std::cerr << "experts: " << coo::routes::experts::to_string(e) << "\n"; return 1; }
        coo::routes::set_route_tree(nullptr); coo::routes::set_param("routes.min_dflops", 0.0);
        if (const std::string sp = opt(argc, argv, "--student"); !sp.empty()) { if (const auto e = coo::routes::load_student(sp); e != coo::routes::experts::LoadError::Ok) { std::cerr << "student: " << coo::routes::experts::to_string(e) << "\n"; return 1; } } else coo::routes::clear_student();
        if (const std::string sb = opt(argc, argv, "--student-bwd"); !sb.empty()) { if (const auto e = coo::routes::load_student(sb, 1); e != coo::routes::experts::LoadError::Ok) { std::cerr << "student-bwd: " << coo::routes::experts::to_string(e) << "\n"; return 1; } }   // the backward student: its own model
        if (const std::string gb = opt(argc, argv, "--gateway-bwd"); !gb.empty()) { if (const auto e = coo::routes::load_gateway(gb, 1); e != coo::routes::experts::LoadError::Ok) { std::cerr << "gateway-bwd: " << coo::routes::experts::to_string(e) << "\n"; return 1; } }
        if (const std::string l = opt(argc, argv, "--lambda"); !l.empty()) coo::routes::set_param("experts.lambda", std::atof(l.c_str()));
        if (const std::string f = opt(argc, argv, "--fast"); !f.empty()) coo::routes::set_param("routes.fast", std::atof(f.c_str()));
        std::ofstream csv(argv[5]); csv << "sample,cand,mean,sd,pok,predicted_ms,rank,basis\n"; std::size_t n = 0;
        for_each_case(argv[2], opt(argc, argv, "--only"), "", [&](Loaded& L) {
            const coo::Equation* E = coo::compile_equation(L.tc.equation); if (!E) return;
            for (const char* w : {"any", "dense", "coo"}) {
                coo::routes::Format fm; coo::routes::parse_format(w, fm);
                const auto c = coo::routes::choose(*E, L.tc.args, coo::routes::Request{fm, "", true});
                for (std::size_t i = 0; i < c.size(); ++i) csv << L.tc.name << '|' << w << ',' << coo::routes::route_name(c[i].route, true) << ',' << c[i].expert_mean << ',' << c[i].expert_sd << ',' << c[i].expert_pok << ',' << c[i].predicted_ms << ',' << i << ',' << coo::routes::to_string(c[i].basis) << '\n';
            }
            ++n;
        });
        std::printf("%zu cases\n", n); return 0;
    }
    if (cmd == "tier" && argc >= 4) {   // tune_routes tier <cases_dir> <table.csv> [--tree f] [--models m.txt] [--overhead-ms x] [--holdout 1] [--write 1]: the size tier threshold routes.min_dflops
        // Per case: the time of the default path (the best planner row, dense delivery) against the time of the route the decision picks (from the table) PLUS the cost of deciding. The threshold is the dense-flops size
        // above which deciding pays in total (sum over the cases above it of default - (picked + decision) is maximal). --write 1 stores it in the machine configuration file (config/machine.conf), where
        // every program reads it. Pass a tree/models trained WITHOUT these cases (tune_routes split --by base) for an out-of-sample threshold.
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[3], &why)) { std::cerr << why << "\n"; return 1; }
        t.dedupe();
        for (const auto& r : t.rows) g_case_filter.insert(r.case_name.substr(0, r.case_name.find_first_of("@:")));
        { std::string m = opt(argc, argv, "--models"); if (!m.empty() && !coo::routes::load_models(m, &why)) std::cerr << "models: " << why << "\n"; }
        if (const std::string tp = opt(argc, argv, "--tree"); !tp.empty() && !coo::routes::load_route_tree(tp, &why)) { std::cerr << "tree: " << why << "\n"; return 1; }
        coo::routes::ensure_builtin_routes(); make_all_automatic(); coo::routes::set_cold(true);
        std::map<std::string, double> legacy;   // base case -> best planner row, dense delivery
        for (const auto& r : t.rows) { if (r.status != "ok" || r.want != "dense" || r.route.rfind("legacy.", 0) != 0) continue; const std::string b = r.case_name.substr(0, r.case_name.find_first_of("@:")); auto it = legacy.find(b); if (it == legacy.end() || r.ms < it->second) legacy[b] = r.ms; }
        struct Q { double flops, legacy, chosen; }; std::vector<Q> qs; std::vector<double> ovs;
        for_each_case(argv[2], opt(argc, argv, "--only"), opt(argc, argv, "--family"), [&](Loaded& L) {
            const coo::Equation* E = coo::compile_equation(L.tc.equation); if (!E) return;
            const auto lg = legacy.find(L.tc.name); if (lg == legacy.end()) return;
            const auto dr = coo::tune::decision_report(t, {L.tc}, coo::routes::Format::Dense, opt(argc, argv, "--holdout", "0") == "1"); if (dr.cases == 0) return;
            coo::routes::Feat h; coo::routes::header_features(*E, L.tc.args, h);
            qs.push_back({h.v[coo::routes::feature_id("dflops")], lg->second, dr.chosen_ms});
            if (opt(argc, argv, "--overhead-ms").empty()) ovs.push_back(coo::tune::measure_overhead(L.tc));
        });
        if (qs.empty()) { std::cerr << "no case\n"; return 1; }
        double ov = std::atof(opt(argc, argv, "--overhead-ms", "0").c_str());
        if (opt(argc, argv, "--overhead-ms").empty()) { std::sort(ovs.begin(), ovs.end()); ov = ovs[ovs.size() / 2]; }
        std::sort(qs.begin(), qs.end(), [](const Q& a, const Q& b) { return a.flops < b.flops; });
        std::vector<double> suffix(qs.size() + 1, 0.0); for (std::size_t i = qs.size(); i-- > 0;) suffix[i] = suffix[i + 1] + qs[i].legacy - (qs[i].chosen + ov);
        std::size_t bi = 0; for (std::size_t i = 0; i <= qs.size(); ++i) if (suffix[i] > suffix[bi]) bi = i;
        double T = bi == 0 ? 0.0 : bi == qs.size() ? qs.back().flops * 2 : std::sqrt(std::max(1.0, qs[bi - 1].flops) * std::max(1.0, qs[bi].flops));
        if (T > 0) { const double e = std::pow(10.0, std::floor(std::log10(T))); T = std::round(T / e * 2) / 2 * e; }   // two significant digits (steps of 0.5 x 10^k)
        std::printf("cases %zu, decision cost %.4f ms per query; default path %.2f ms, always deciding %.2f ms (picked %.2f + decisions %.2f)\n", qs.size(), ov, suffix[qs.size()] * 0 + [&] { double a = 0; for (auto& q : qs) a += q.legacy; return a; }(), [&] { double a = 0; for (auto& q : qs) a += q.chosen + ov; return a; }(), [&] { double a = 0; for (auto& q : qs) a += q.chosen; return a; }(), ov * static_cast<double>(qs.size()));
        std::printf("size tier: deciding only from %.3g dense flops up gains %.2f ms over always deciding; %zu of %zu cases are below it\n", T, suffix[bi] - suffix[0], bi, qs.size());
        if (opt(argc, argv, "--write", "0") == "1") { if (coo::machine::store(coo::machine::config_path(), "routes.min_dflops", T)) std::printf("stored routes.min_dflops %.6g in %s\n", T, coo::machine::config_path().c_str()); else { std::cerr << "cannot write " << coo::machine::config_path() << "\n"; return 1; } }
        return 0;
    }
    if (cmd == "gate" && argc >= 4) {   // tune_routes gate <table.csv> <models.txt> [--want dense|coo|any]
        coo::tune::Table t; std::string why; if (!t.read_csv(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        t.dedupe(); coo::routes::load_models(argv[3], &why);
        const std::string w = opt(argc, argv, "--want", "any"); const auto want = w == "dense" ? coo::routes::Format::Dense : w == "coo" ? coo::routes::Format::Coo : coo::routes::Format::Any;
        const double g = coo::tune::fit_gate(t, coo::routes::param("routes.overhead_ms"), want);
        std::printf("routes.min_work = %.4g (overhead %.4f ms)\n", g, coo::routes::param("routes.overhead_ms"));
        coo::routes::set_param("routes.min_work", g); coo::routes::save_models(argv[3], &why);
        return 0;
    }
    if (cmd == "dump-routes") {   // one line per registered route: every attribute the dispatcher reads (golden file for refactors of the registration code), the model and the metadata
        coo::routes::ensure_builtin_routes();
        for (const std::string& n : coo::routes::route_names()) {
            const coo::routes::Route* r = coo::routes::find_route(n); if (!r) continue;
            std::string lib; for (const auto& t : r->library) lib += (lib.empty() ? "" : ",") + t;
            std::printf("%s|%s|%s|%s|auto=%d|par=%d|pat=%d|key=%s|lib=%s|model=%s\n", n.c_str(), r->family.c_str(), coo::routes::format_name(r->native), r->phase.c_str(), r->automatic, r->parallel, r->exploits_pattern, r->probe_key.c_str(), lib.c_str(), r->model.describe().c_str());
        }
        return 0;
    }
    if (cmd == "docs") {   // the algorithm catalogue (markdown), generated from the metadata of the registered routes: tune_routes docs x > ALGORITHMS_ROUTES.md
        coo::routes::ensure_builtin_routes();
        std::map<std::string, std::vector<const coo::routes::Route*>> by_family;
        for (const std::string& n : coo::routes::route_names()) if (const auto* r = coo::routes::find_route(n)) by_family[r->family].push_back(r);
        std::printf("# Route catalogue\n\nGenerated by `tune_routes docs` from the metadata of the registered routes (`algorithm.hpp`); do not edit by hand. %zu routes. Source kinds: *literature* = a published algorithm, *library* = a routine of a library that is called, *own* = designed in this repository (such entries say so and name related work only as context). \"(checked)\" = the bibliographic data was verified against a publisher, author or index page on 2026-11-07 (or, for library calls, against the code); \"(unchecked)\" = from memory.\n\n", coo::routes::route_names().size());
        for (const auto& [fam, rs] : by_family) {
            std::printf("## %s\n\n", fam.c_str());
            for (const auto* r : rs) {
                std::printf("### `%s`\n\n%s\n\n- **takes**: %s\n- **result format**: %s; **phase**: %s%s%s%s\n- **time**: %s; **space**: %s\n", r->name.c_str(), r->meta.summary.c_str(), r->meta.inputs.c_str(), coo::routes::format_name(r->native), r->phase.c_str(),
                    r->parallel ? "; parallel" : "", r->exploits_pattern ? "; computes only the requested pattern" : "", r->automatic ? "" : "; never automatic", r->meta.time.c_str(), r->meta.space.c_str());
                if (!r->meta.backward_of.empty()) std::printf("- **gradient of**: %s\n", r->meta.backward_of.c_str());
                std::string lib; for (const auto& t : r->library) lib += (lib.empty() ? "" : ", ") + t;
                std::printf("- **cost-model terms**: %s\n- **model now**: `%s`\n- **sources**:\n", lib.c_str(), r->model.describe().c_str());
                for (const auto& sc : r->meta.sources) std::printf("  - *%s*%s: %s%s%s\n", sc.kind.c_str(), sc.verified ? " (checked)" : " (**unchecked**)", sc.cite.c_str(), sc.note.empty() ? "" : " - ", sc.note.c_str());
                std::printf("\n");
            }
        }
        return 0;
    }
    if (cmd == "conversions") {
        std::string why; if (argc >= 3) coo::routes::load_models(argv[2], &why);
        coo::tune::measure_conversions();
        for (auto& [k, v] : coo::routes::all_params()) if (k.rfind("conv.", 0) == 0) std::printf("%s = %.4g ns\n", k.c_str(), v);
        if (argc >= 3) coo::routes::save_models(argv[2], &why);
        return 0;
    }
    if (cmd == "emit" && argc >= 3) {   // models file -> src/backends/routes_defaults.inc: the cold-start models compiled into the library, as one raw string
        std::string why; if (!coo::routes::load_models(argv[2], &why)) { std::cerr << why << "\n"; return 1; }
        const std::string tmp = std::string(argv[2]) + ".emit"; if (!coo::routes::save_models(tmp, &why)) { std::cerr << why << "\n"; return 1; }
        std::ifstream f(tmp); std::printf("R\"LOGDSMODELS(%s)LOGDSMODELS\"\n", std::string(std::istreambuf_iterator<char>(f), {}).c_str());
        std::remove(tmp.c_str());
        return 0;
    }
    std::cerr << "unknown command\n"; return 2;
}
