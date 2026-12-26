// catalog.hpp - what the operators, losses and optimizers ACCEPT, as data: the single source for the scripting language's drop-down suggestions, the operator palette and the docs.
//
// Filled by the auto-registrars (AutoRegisterOp / AutoRegisterLoss / AutoRegisterOptimizer) from the class's own declarations - kName, kDefaults, kRequired and the optional kChoices - so a new
// operator appears in the catalog by being registered, with no second table to keep in step. kChoices lists the accepted spellings of a string parameter ("SUM|PRODUCT|MAX|MIN",
// compared case-insensitively by the operator); an operator without kChoices has no closed string parameters.
// Not a decision-path structure: it is read by tools (dump_catalog) and by the GUI export only.
#pragma once
#include <algorithm>
#include <functional>
#include <array>
#include <cstdint>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>
#include "logds/AGREE/utilities/params.hpp"
#include "logds/AGREE/computation_graph/components/losses/loss_coo.hpp"

namespace logds::AGREE {

enum class CatalogKind : std::uint8_t { Operator, Loss, Optimizer };
enum class ParamType : std::uint8_t { Float, Int, Bool, Text, IntList };

struct ParamInfo {
    std::string name;
    ParamType type = ParamType::Float;
    std::string default_text;           // the default, as text ("" with required)
    bool required = false;
    std::vector<std::string> choices;   // closed set of accepted spellings (Text only)
};
struct CatalogEntry {
    CatalogKind kind = CatalogKind::Operator;
    std::string name;
    std::vector<std::string> aliases;
    std::vector<ParamInfo> params;
    std::string input;                  // losses: the declared input format ("dense" / "coo" / "stream")
};

class Catalog {
public:
    static Catalog& instance() { static Catalog c; return c; }
    // first registration of (kind, name) wins: the registrars run once per tensor type
    // The entry is built LAZILY (on the first entries() call, after main starts): the registrars run during static initialisation, when the `static inline` kDefaults of the classes
    // may not be constructed yet (unordered dynamic initialisation across translation units).
    bool add(CatalogKind kind, std::string name, std::function<CatalogEntry()> build) {
        std::lock_guard g(m_);
        for (const auto& x : builders_) if (x.kind == kind && x.name == name) return false;
        builders_.push_back({kind, std::move(name), std::move(build)}); return true;
    }
    void alias(CatalogKind k, std::string_view name, std::string alias) {
        std::lock_guard g(m_);
        pending_[{k, std::string(name)}].push_back(std::move(alias));
    }
    std::vector<CatalogEntry> entries() const {   // sorted by (kind, name): a stable order for the dump
        std::lock_guard g(m_);
        std::vector<CatalogEntry> v;
        for (const auto& b : builders_) v.push_back(b.build());
        for (auto& e : v) if (auto p = pending_.find({e.kind, e.name}); p != pending_.end()) for (const auto& a : p->second) if (std::find(e.aliases.begin(), e.aliases.end(), a) == e.aliases.end()) e.aliases.push_back(a);
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.kind != b.kind ? a.kind < b.kind : a.name < b.name; });
        return v;
    }

    static ParamInfo param_of(const std::string& name, const ParamValue& v) {
        ParamInfo p; p.name = name;
        struct V {
            ParamInfo& p;
            void operator()(double) const { p.type = ParamType::Float; }
            void operator()(std::int64_t) const { p.type = ParamType::Int; }
            void operator()(bool) const { p.type = ParamType::Bool; }
            void operator()(const std::string&) const { p.type = ParamType::Text; }
            void operator()(const std::vector<std::int64_t>&) const { p.type = ParamType::IntList; }
        };
        std::visit(V{p}, v.variant()); p.default_text = v.to_string(); return p;
    }
    static std::vector<std::string> split_choices(std::string_view s) {
        std::vector<std::string> out; std::size_t i = 0;
        while (i <= s.size()) { const auto j = s.find('|', i); out.emplace_back(s.substr(i, j == std::string_view::npos ? std::string_view::npos : j - i)); if (j == std::string_view::npos) break; i = j + 1; }
        return out;
    }

    template <class Op>
    void add_operator() { add(CatalogKind::Operator, std::string(Op::kName), [] { return make_operator<Op>(); }); }
    template <class Op>
    static CatalogEntry make_operator() {
        CatalogEntry e; e.kind = CatalogKind::Operator; e.name = std::string(Op::kName);
        for (const auto& [k, v] : Op::kDefaults.items()) e.params.push_back(param_of(k, v));
        if constexpr (requires { Op::kRequired; })
            for (auto key : Op::kRequired) {
                auto it = std::find_if(e.params.begin(), e.params.end(), [&](const auto& p) { return p.name == key; });
                if (it == e.params.end()) { ParamInfo p; p.name = std::string(key); p.type = ParamType::Text; p.required = true; e.params.push_back(p); } else it->required = true;
            }
        if constexpr (requires { Op::kChoices; })
            for (const auto& [key, list] : Op::kChoices) for (auto& p : e.params) if (p.name == key) p.choices = split_choices(list);
        return e;
    }
    template <class L>
    void add_loss() { add(CatalogKind::Loss, std::string(L::kName), [] { return make_loss<L>(); }); }
    template <class L>
    static CatalogEntry make_loss() {
        CatalogEntry e; e.kind = CatalogKind::Loss; e.name = std::string(L::kName);
        for (const auto& [k, v] : L::kDefaults.items()) e.params.push_back(param_of(k, v));
        e.input = "dense";
        if constexpr (requires { L::kInput; }) e.input = L::kInput == loss_coo::LossInput::Coo ? "coo" : L::kInput == loss_coo::LossInput::Stream ? "stream" : "dense";
        return e;
    }
    template <class Opt>
    void add_optimizer() { add(CatalogKind::Optimizer, std::string(Opt::kName), [] { return make_optimizer<Opt>(); }); }
    template <class Opt>
    static CatalogEntry make_optimizer() {
        CatalogEntry e; e.kind = CatalogKind::Optimizer; e.name = std::string(Opt::kName);
        for (const auto& [k, slot] : Opt::kDefaults.named()) if (*slot) { ParamInfo p; p.name = std::string(k); p.type = ParamType::Float; p.default_text = std::format("{}", **slot); e.params.push_back(p); }
        return e;
    }

private:
    mutable std::mutex m_;
    struct Builder { CatalogKind kind; std::string name; std::function<CatalogEntry()> build; };
    std::vector<Builder> builders_;
    std::map<std::pair<CatalogKind, std::string>, std::vector<std::string>> pending_;
};

}  // namespace logds::AGREE
