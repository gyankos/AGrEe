// algorithm.hpp - an algorithm as a type. Everything the dispatcher, the cost model, the CART / prior and the documentation need to know about a kernel is a constexpr member of ONE struct, next to the kernel
// itself, so none of it can be forgotten (register_algorithm<A>() refuses to compile otherwise) and nothing is declared twice:
//
//   struct SpgemmTwoPhase {
//     static constexpr std::string_view name = "spgemm.twophase", family = "spgemm", summary = "...", inputs = "2 sparse operands, one contracted label";
//     static constexpr Phase phase = Phase::Fwd;            // the case the kernel was written for (Fwd, Bwd, Any)
//     static constexpr Format native = Format::Coo;         // the format of the result it produces without conversion
//     static constexpr bool automatic = true, parallel = false, exploits_pattern = false;
//     static constexpr std::string_view backward_of = "";   // for a gradient kernel: the forward algorithm it is the gradient of (documentation, reports, the learner's tags)
//     static constexpr std::array library = {Term{"1"}, Term{"flops"}, ...};     // candidate terms of the cost model (what `tune_routes fit` selects from)
//     static constexpr std::array cold    = {Term{"1", 5e-3}, Term{"flops", 4e-6}};   // cold-start coefficients (ms); empty = never chosen before it is fitted / measured
//     static constexpr std::array sources = {Source{SourceKind::Literature, "Gustavson 1978, ACM TOMS 4(3):250-269"}};
//     static constexpr Complexity complexity = {"O(flops)", "O(nnz(C))"};
//     static bool probe(const Equation&, const std::vector<Arg>&, Feat&);  // applicability + the structural features the models read
//     static bool run(const Equation&, const std::vector<Arg>&, Output&);  // the kernel (forward OR backward: the equation says which)
//   };
//   register_algorithm<SpgemmTwoPhase>();
//
// The fitted models (routes_defaults.inc) and the per-machine model files still override the cold-start coefficients by route name; the names, the model file format and the dispatcher are unchanged. Nothing here is
// on the hot path: the types are turned into the type-erased Route once, at registration.
#pragma once
#include <algorithm>
#include <array>
#include <concepts>
#include <string>
#include <string_view>
#include <vector>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/routes/routes.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/equation/equation_ids.hpp"
namespace logds::AGREE::coo::routes {

enum class Phase { Any, Fwd, Bwd };
constexpr std::string_view phase_label(Phase p) { return p == Phase::Fwd ? "fwd" : p == Phase::Bwd ? "bwd" : "any"; }
struct Term { std::string_view feature; double coef = 0; };   // a feature expression of the cost model ("flops", "nnzN*inv_thr", ...) and, in `cold`, its cold-start coefficient in ms per unit
// where the algorithm comes from: Literature = a published algorithm (citation), Library = a routine of a library the route calls (name + function), Own = designed here (related work may be named in `note`)
enum class SourceKind { Literature, Library, Own };
constexpr std::string_view kind_label(SourceKind k) { return k == SourceKind::Literature ? "literature" : k == SourceKind::Library ? "library" : "own"; }
// verified = the bibliographic data (authors, title, venue, year) was checked against the publisher's / author's / an index page (date in the note of the catalogue); false = written from memory, to be checked
struct Source { SourceKind kind; std::string_view cite; std::string_view note = ""; bool verified = false; };
struct Complexity { std::string_view time, space; };
// the smallest query the algorithm must run correctly on: tune_routes and the coverage test run every registered route on its witness and compare the result with a brute-force dense reference, so an algorithm that no case ever reaches
// is still exercised. operands: space-separated  S:<dims>:<density> (sparse, with its dense twin) | D:<dims> (dense) | O:<dims>:<density> (output pattern); dims joined by 'x'.
struct Witness { std::string_view equation, operands; bool bwd = false, pattern = false, mirror = false; };   // asymptotic, in the quantities the features measure (nnz, N, flops, ...)

template <class A> concept Algorithm = requires {
    { A::name } -> std::convertible_to<std::string_view>;
    { A::family } -> std::convertible_to<std::string_view>;
    { A::summary } -> std::convertible_to<std::string_view>;
    { A::inputs } -> std::convertible_to<std::string_view>;
    { A::backward_of } -> std::convertible_to<std::string_view>;
    { A::phase } -> std::convertible_to<Phase>;
    { A::native } -> std::convertible_to<Format>;
    { A::automatic } -> std::convertible_to<bool>;
    { A::parallel } -> std::convertible_to<bool>;
    { A::exploits_pattern } -> std::convertible_to<bool>;
    { A::complexity } -> std::convertible_to<Complexity>;
    { A::witness } -> std::convertible_to<Witness>;
    A::library.size(); A::cold.size(); A::sources.size();
    { A::probe(std::declval<const Equation&>(), std::declval<const std::vector<Arg>&>(), std::declval<Feat&>()) } -> std::same_as<bool>;
    { A::run(std::declval<const Equation&>(), std::declval<const std::vector<Arg>&>(), std::declval<Output&>()) } -> std::same_as<bool>;
};

template <Algorithm A> Route make_route() {
    static_assert(!A::name.empty() && !A::family.empty() && !A::summary.empty() && !A::inputs.empty(), "an algorithm names itself, its family, what it does and what it takes");
    static_assert(A::library.size() > 0, "an algorithm declares the candidate terms of its cost model");
    static_assert(A::sources.size() > 0, "an algorithm names where it comes from (literature, library or own)");
    static_assert(!A::witness.equation.empty() && !A::witness.operands.empty(), "an algorithm names a witness query it must run on");
    static_assert(!A::complexity.time.empty() && !A::complexity.space.empty(), "an algorithm states its time and space complexity");
    Route r;
    r.name = std::string(A::name); r.family = std::string(A::family); r.native = A::native; r.phase = std::string(phase_label(A::phase));
    r.automatic = A::automatic; r.parallel = A::parallel; r.exploits_pattern = A::exploits_pattern;
    if constexpr (requires { A::dense_args; }) r.dense_args = A::dense_args;
    // `equations`: the exact canonical equations (coo::EqId) the algorithm is written for; absent = a wildcard (a candidate for every equation). An undeclared equation is never prefiltered.
    if constexpr (requires { A::equations; }) { r.any_eq = false; for (const coo::EqId id : A::equations) r.eq_mask |= 1u << static_cast<unsigned>(id); }
    r.probe = &A::probe; r.run = &A::run;
    for (const Term& t : A::library) r.library.emplace_back(t.feature);
    if constexpr (A::cold.size() > 0) {
        std::vector<std::pair<std::string, double>> c; for (const Term& t : A::cold) c.emplace_back(std::string(t.feature), t.coef);
        r.model = make_model(c);
    } else r.model = make_model({{"1", 1e3}});   // no cold-start coefficients: never chosen before it is fitted (the fit, or feedback after exploration, replaces it)
    r.meta.summary = std::string(A::summary); r.meta.inputs = std::string(A::inputs); r.meta.backward_of = std::string(A::backward_of);
    r.meta.witness_eq = std::string(A::witness.equation); r.meta.witness_ops = std::string(A::witness.operands); r.meta.witness_bwd = A::witness.bwd; r.meta.witness_pattern = A::witness.pattern; r.meta.witness_mirror = A::witness.mirror;
    r.meta.time = std::string(A::complexity.time); r.meta.space = std::string(A::complexity.space);
    for (const Source& s : A::sources) r.meta.sources.push_back({std::string(kind_label(s.kind)), std::string(s.cite), std::string(s.note), s.verified});
    return r;
}
// Compile-time completeness of a kernel enumeration: every enumerator of `E` (but the `skip`ped ones) must be named in `covered` (the kernels some route runs). A new kernel added to the enum without a route stops the build.
template <class E, std::size_t N, std::size_t M = 0> constexpr bool all_kernels_routed(const std::array<E, N>& all, const std::array<E, M>& covered, E skip) {
    for (E k : all) { if (k == skip) continue; bool f = false; for (E c : covered) f = f || c == k; if (!f) return false; }
    return true;
}
template <Algorithm A> void register_algorithm() { register_route(make_route<A>()); }

// ---- self-registration (the pattern of registry.hpp): no list of the algorithms exists anywhere --------------------------------------------------------------------------------------------------------
// Every kernel publishes itself with ONE plain inline variable next to its definition:   inline const AutoRegisterAlgorithm<MyAlg> auto_register_my_alg{};
// During static initialisation it appends {name, family, maker} to a Meyers-singleton list; ensure_builtin_routes() turns the entries into routes. Within one translation unit the entries keep the order of the
// definitions, which is the registration order the route registry relies on (first route that ran = reference of err).
struct AlgorithmEntry { std::string_view name, family; int priority; Route (*make)(); mutable bool taken = false; };
inline std::vector<AlgorithmEntry>& algorithm_entries() { static std::vector<AlgorithmEntry> v; return v; }
// Priority is a template parameter: it is part of the type (a constant), the entries are ordered by it once at start-up, so the registration order does not depend on the order of static initialisation.
template <Algorithm A, int Priority = 0> struct AutoRegisterAlgorithm { static constexpr int priority = Priority; AutoRegisterAlgorithm() { algorithm_entries().push_back({A::name, A::family, Priority, &make_route<A>}); } };
inline void sort_algorithm_entries() { auto& v = algorithm_entries(); std::stable_sort(v.begin(), v.end(), [](const AlgorithmEntry& a, const AlgorithmEntry& b) { return a.priority < b.priority; }); }
}  // namespace logds::AGREE::coo::routes
