// lower.cpp - parse tree of an AGrEe program -> ModelConfig (see program.hpp, gui/language/NOTATION.md).
#include "logds/AGREE/language/program.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <optional>
#include <set>
#include <magic_enum/magic_enum.hpp>
#include "logds/AGREE/utilities/catalog.hpp"
#include "common.hpp"
#include "gen/AGrEeLexer.h"
#include "gen/AGrEeParser.h"

namespace logds::AGREE::lang {
namespace {

using P = AGrEeParser;
using antlr4::tree::TerminalNode;
using Labels = std::vector<std::string>;

struct CompileError {
    Diagnostic d;
};

// the value of a sub-expression: a graph node (with its axis labels when known) or a compile-time number
struct Val {
    bool scalar = false;
    double s = 0;
    std::string node;
    std::optional<Labels> labels;   // "" = an axis without a name
    bool indexed = false;           // the use carried an explicit index list (T[i,j])
    bool is_state = false;
};

class Lowerer {
public:
    Lowerer(const std::map<std::string, std::int64_t>& dims, Sizes when, Program& prog, std::set<std::string> written) : dims_(dims), when_(when), diags_(prog.diagnostics), lines_(prog.lines), written_(std::move(written)) {
        for (auto& [k, v] : dims_) axis_names_.insert(k);
        for (auto& e : Catalog::instance().entries()) {
            by_name_[e.name] = e;
            for (auto& a : e.aliases) by_name_[a] = e;
        }
        cfg_ = std::make_shared<ModelConfig>();
    }
    std::shared_ptr<ModelConfig> cfg() { return cfg_; }

    void program(P::ProgramContext* ctx) {
        name_ = ctx->name->getText();
        guard([&] { if (ctx->inSec()) inSec(ctx->inSec()); });
        guard([&] { if (ctx->parSec()) for (auto* d : ctx->parSec()->parDecl()) guard([&] { parDecl(d, false); }); });
        guard([&] { if (ctx->statesSec()) for (auto* d : ctx->statesSec()->parDecl()) guard([&] { parDecl(d, true); }); });
        body(ctx->body());
        if (ctx->outSec()) outSec(ctx->outSec());
        if (ctx->trainingSec()) guard([&] { training(ctx->trainingSec()); });
    }
    std::string name_;

private:
    const std::map<std::string, std::int64_t>& dims_;
    const Sizes when_;
    std::vector<Diagnostic>& diags_;
    std::map<std::string, int>& lines_;            // operation -> line of its statement
    const std::set<std::string> written_;          // every name the text uses (a name made up here avoids them)
    int line_ = 0; std::string statement_;         // the statement being lowered (its name, when it assigns)
    std::set<std::string> rows_;                   // tensors of shape [1, n]: the bias of a Linear
    std::map<std::string, std::set<int>> reads_;   // state -> the delays it is read at
    std::shared_ptr<ModelConfig> cfg_;
    std::map<std::string, CatalogEntry> by_name_;
    std::map<std::string, Val> env_;
    std::set<std::string> node_names_;
    std::map<std::string, std::string> producer_;   // state -> the node that refills it
    std::set<std::string> sequences_;
    struct Const { IntShape shape; std::vector<double> cells; };
    std::map<std::string, Const> consts_;           // tensors written out with numbers only: their cells are known here
    std::map<std::string, IntShape> shapes_;        // tensors whose shape is known here
    std::map<double, std::string> scalar_consts_;   // one constant per number that a tensor literal needs as a tensor
    std::set<std::string> axis_names_, summed_, assigned_;     // names that are axis labels in an index list; the labels of the enclosing Σ and of the left-hand side
    std::string eq_name_;                           // `w = ...` where w is not declared: the diagnostic says `:=`
    bool no_const_name_ = false;
    int counter_ = 0;
    struct LoopCtx { bool fixpoint; int steps; double tol; int max_iter; };
    std::vector<LoopCtx> loops_;
    bool loop_seen_ = false;

    // ------------------------------------------------------------------------------------------------------------ diagnostics
    [[noreturn]] void fail(antlr4::ParserRuleContext* c, const std::string& msg) { throw CompileError{{static_cast<int>(c->getStart()->getLine()), static_cast<int>(c->getStart()->getCharPositionInLine()), msg, statement_}}; }
    // a tensor whose own statement failed is not reported again where it is read: only the cause is an error (an empty message)
    [[noreturn]] void undefined(antlr4::ParserRuleContext* c, const std::string& n) {
        if (failed_.count(n)) throw CompileError{{0, 0, "", statement_}};
        if (n == eq_name_) fail(c, std::format("'{0}' is not defined: `=` compares, to define it write `{0} := ...`", n));
        if (axis_names_.count(n)) fail(c, std::format("the size of the axis '{}' is not known here: give it in the dimensions (sizes) to use it as a number", n));
        fail(c, std::format("'{}' is not defined", n));
    }
    std::set<std::string> failed_;
    template <class F> void guard(F&& f) {
        try { f(); } catch (const CompileError& e) {
            if (!e.d.message.empty()) diags_.push_back(e.d);
            if (!e.d.node.empty()) failed_.insert(e.d.node);
        }
    }
    static double num(P::NumberContext* n) { return std::stod(n->getText()); }
    static double snum(P::SignedNumContext* n) { return (n->MINUS() ? -1.0 : 1.0) * num(n->number()); }

    // ------------------------------------------------------------------------------------------------------------ nodes
    std::string fresh(const std::string* hint) {
        if (hint && !node_names_.count(*hint) && !env_.count(*hint)) return *hint;
        std::string n;
        do n = std::format("_n{}", ++counter_); while (node_names_.count(n) || env_.count(n));
        return n;
    }
    Val make(const std::string& type, std::vector<std::string> inputs, OpParams params, std::optional<Labels> labels, const std::string* hint) {
        OpSpec op; op.type = type; op.name = fresh(hint); op.inputs = std::move(inputs); op.params = std::move(params);
        node_names_.insert(op.name); lines_[op.name] = line_;
        if (op.inputs.size() == 1 && unary_elementwise(op.type) && rows_.count(op.inputs[0])) rows_.insert(op.name);
        cfg_->operations.push_back(op);
        if (op.inputs.size() == 1 && unary_elementwise(op.type)) if (auto k = shapes_.find(op.inputs[0]); k != shapes_.end()) { const IntShape keep = k->second; shapes_[op.name] = keep; }
        Val v; v.node = op.name; v.labels = std::move(labels); return v;
    }
    static std::vector<std::string> nodes_of(const std::vector<Val>& vs) { std::vector<std::string> r; for (auto& v : vs) r.push_back(v.node); return r; }
    Val tensorArg(antlr4::ParserRuleContext* c, const Val& v, const char* what) { if (v.scalar) fail(c, std::string(what) + ": a tensor is needed here, got a number"); return v; }
    // a scalar as a tensor is not possible: operators that take numbers (ScalarAlgebra, Filter, Clip) get them as parameters
    Val scale(const Val& t, double k, const std::string* hint) {
        return make("ScalarAlgebra", {t.node}, {{"mode", "MUL"}, {"scalar", k}, {"lhs", true}}, t.labels, hint);
    }
    Val shift(const Val& t, double k, const std::string* hint) {
        return make("ScalarAlgebra", {t.node}, {{"mode", "ADD"}, {"scalar", k}, {"lhs", true}}, t.labels, hint);
    }
    Val minus(const Val& t, double k, bool lhs, const std::string* hint) {   // lhs: t - k, else k - t
        return make("ScalarAlgebra", {t.node}, {{"mode", "SUB"}, {"scalar", k}, {"lhs", lhs}}, t.labels, hint);
    }
    const OpSpec* op_named(const std::string& n) const { for (auto& o : cfg_->operations) if (o.name == n) return &o; return nullptr; }
    static bool implicit(const std::string& n) { return n.rfind("_n", 0) == 0; }
    // X W + B with a bias of shape [1, n] is one Linear node: the product just made (nobody else reads it) takes the bias as its third input
    static bool row_bias(const std::set<std::string>& rows, const Val& v) { return rows.count(v.node) > 0; }
    void fuse_linear(std::vector<Val>& terms) {
        for (std::size_t b = 0; b < terms.size() && terms.size() > 1; ++b) {
            if (!row_bias(rows_, terms[b])) continue;
            for (std::size_t p = 0; p < terms.size(); ++p) {
                if (p == b || !implicit(terms[p].node)) continue;
                auto& ops = cfg_->operations;
                auto it = std::find_if(ops.begin(), ops.end(), [&](const OpSpec& o) { return o.name == terms[p].node; });
                if (it == ops.end() || !matrix_product(*it)) continue;
                OpSpec o = *it; ops.erase(it); o.type = "Linear"; o.inputs.push_back(terms[b].node); o.params = {}; ops.push_back(o);   // last: the bias may have been computed after the product
                terms.erase(terms.begin() + static_cast<std::ptrdiff_t>(b)); --b; break;
            }
        }
    }
    // the last node made takes the assigned name when it is still implicit (no identity node is needed)
    Val adopt(Val v, const std::string& name) {
        if (!v.scalar && v.node.rfind("_n", 0) == 0 && !cfg_->operations.empty() && cfg_->operations.back().name == v.node && !node_names_.count(name)) {
            node_names_.erase(v.node); lines_.erase(v.node); if (rows_.erase(v.node)) rows_.insert(name);
            cfg_->operations.back().name = name; node_names_.insert(name); lines_[name] = line_; v.node = name; return v;
        }
        return materialize(v, name);
    }
    // the value under a given name: an alias needs no node; an existing node gets an identity under the new name
    Val materialize(const Val& v, const std::string& name) {
        if (v.scalar) return v;
        if (v.node == name) return v;
        return scale(v, 1.0, &name);
    }

    // ------------------------------------------------------------------------------------------------------------ declarations
    static void keep_names(const Shape& shape, const Labels& labels, Shape& declared) {   // the axis names that were given a size
        bool named = false; Shape w = shape; for (size_t i = 0; i < w.size(); ++i) if (!labels[i].empty() && std::holds_alternative<std::int64_t>(w[i])) { w[i] = labels[i]; named = true; }
        if (named) declared = w;
    }
    Dim dim_of(P::DimContext* d, bool need_number, Labels& labels) {
        if (d->INT()) { labels.push_back(""); return static_cast<std::int64_t>(std::stoll(d->INT()->getText())); }
        const std::string n = d->ident()->getText(); labels.push_back(n); axis_names_.insert(n);
        if (auto it = dims_.find(n); it != dims_.end()) return it->second;
        if (need_number && when_ == Sizes::WithTheData) return std::int64_t{0};      // bound by GraphLoader from the tensors that are loaded
        if (need_number) fail(d, std::format("the size of the axis '{}' is not known (give it in the dimensions)", n));
        return n;
    }
    void inSec(P::InSecContext* c) {
        for (auto* d : c->tensorDecl()) guard([&] {
            InputSpec in; in.name = d->name->getText(); Labels labels;
            if (auto* sh = d->shape(); sh->INT_T() || sh->FLOAT_T()) in.shape = {};
            else for (auto* x : sh->dim()) in.shape.push_back(dim_of(x, false, labels));
            const bool seq = d->SEQUENCE() != nullptr;
            if (seq) {
                if (in.shape.empty()) fail(d, "a sequence needs a leading time axis");
                in.shape.erase(in.shape.begin()); labels.erase(labels.begin());      // the shape of ONE step
                in.kind = InputKind::Sequence; in.requires_grad = d->GRAD() != nullptr; sequences_.insert(in.name);
            }
            keep_names(in.shape, labels, in.declared);
            if (!seq) if (IntShape known; concrete(in.shape, known)) shapes_[in.name] = known;
            declare(d, in.name, Val{false, 0, in.name, labels});
            if (in.shape.size() == 2 && in.shape[0] == Dim{std::int64_t{1}}) rows_.insert(in.name);
            cfg_->inputs.push_back(std::move(in));
        });
    }
    void declare(antlr4::ParserRuleContext* c, const std::string& name, Val v) {
        if (env_.count(name)) fail(c, std::format("'{}' is already declared", name));
        node_names_.insert(name); env_[name] = std::move(v);
    }
    void parDecl(P::ParDeclContext* d, bool state) {
        const std::string name = d->name->getText(); Labels labels; IntShape shape;
        if (d->shape() && !(d->shape()->INT_T() || d->shape()->FLOAT_T()))
            for (auto* x : d->shape()->dim()) shape.push_back(std::get<std::int64_t>(dim_of(x, true, labels)));
        if (auto* m = d->matrix()) {                 // the cells themselves: kept where a configuration keeps them (`data`)
            std::vector<std::vector<double>> cells;
            for (auto* r : m->row()) {
                cells.emplace_back(); for (auto* x : r->signedNum()) cells.back().push_back(snum(x));
                if (cells.back().size() != cells.front().size()) fail(r, std::format("row {} of '{}' has {} numbers, the first one {}", cells.size(), name, cells.back().size(), cells.front().size()));
            }
            const auto rows = static_cast<std::int64_t>(cells.size()), cols = static_cast<std::int64_t>(cells.front().size());
            if (!d->shape()) { shape = {rows, cols}; labels.assign(2, ""); }
            else if (!(shape.size() == 2 && shape[0] == rows && shape[1] == cols) && !(shape.size() == 1 && rows == 1 && shape[0] == cols) && !(shape.empty() && rows * cols == 1))
                fail(m, std::format("'{}' is declared {}, the numbers given are {} x {}", name, repr(Shape(shape.begin(), shape.end())), rows, cols));
            cfg_->data[name] = std::move(cells);
        }
        InitSpec init;
        if (d->RAND()) { init.type = "randn"; if (d->seed) init.seed = static_cast<std::uint32_t>(std::stoul(d->seed->getText())); if (d->scale) init.scale = num(d->scale); }
        Val v; v.node = name; v.labels = labels; v.is_state = state;
        declare(d, name, v);
        if (std::all_of(shape.begin(), shape.end(), [](std::int64_t e) { return e > 0; })) shapes_[name] = shape;
        if (shape.size() == 2 && shape[0] == 1) rows_.insert(name);
        if (state) { StateSpec s; s.requires_grad = d->GRAD() != nullptr; s.name = name; s.shape = shape; s.init = init; keep_names(Shape(shape.begin(), shape.end()), labels, s.declared); cfg_->states.push_back(s); }
        else { ParamSpec p; p.name = name; p.shape = shape; p.init = init; keep_names(Shape(shape.begin(), shape.end()), labels, p.declared); p.requires_grad = d->GRADLESS() == nullptr; cfg_->parameters.push_back(p); }
    }

    static bool concrete(const Shape& s, IntShape& out) {
        for (auto& d : s) { if (!std::holds_alternative<std::int64_t>(d) || std::get<std::int64_t>(d) <= 0) return false; out.push_back(std::get<std::int64_t>(d)); }
        return true;
    }

    // ------------------------------------------------------------------------------------------------------------ tensors written out, and cells selected by them
    // A tensor of numbers is a gradless parameter with its cells in `data` (as `gradless C [1,h] := [...]` is); one that reads tensors is a Stack of them.
    Val constant(const IntShape& shape, std::vector<double> cells, const std::string* hint) {
        std::string name;
        if (hint && !no_const_name_ && !node_names_.count(*hint) && !env_.count(*hint)) name = *hint;
        else { int k = 0; do name = std::format("const{}", ++k); while (node_names_.count(name) || env_.count(name) || written_.count(name)); }
        const std::size_t rows = shape.size() == 2 ? static_cast<std::size_t>(shape[0]) : 1, cols = cells.size() / rows;
        auto& data = cfg_->data[name];
        for (std::size_t r = 0; r < rows; ++r) data.emplace_back(cells.begin() + static_cast<std::ptrdiff_t>(r * cols), cells.begin() + static_cast<std::ptrdiff_t>((r + 1) * cols));
        ParamSpec p; p.name = name; p.shape = shape; p.requires_grad = false; cfg_->parameters.push_back(p);
        node_names_.insert(name); shapes_[name] = shape; consts_[name] = {shape, std::move(cells)};
        if (shape.size() == 2 && shape[0] == 1) rows_.insert(name);
        Val v; v.node = name; v.labels = Labels(shape.size(), ""); return v;
    }
    Val scalar_tensor(double k) {
        if (auto it = scalar_consts_.find(k); it != scalar_consts_.end()) { Val v; v.node = it->second; v.labels = Labels{}; return v; }
        Val v = constant({}, {k}, nullptr); scalar_consts_[k] = v.node; return v;
    }
    std::optional<IntShape> shape_of(const Val& v) const { auto it = shapes_.find(v.node); return it == shapes_.end() ? std::nullopt : std::optional(it->second); }
    // the tensors / numbers along one new leading axis
    Val stack(antlr4::ParserRuleContext* c, std::vector<Val> items, const std::string* hint) {
        std::optional<IntShape> elem; bool all_known = true;
        for (auto& v : items) {
            if (v.scalar) v = scalar_tensor(v.s);
            auto s = shape_of(v); if (!s) { all_known = false; continue; }
            if (elem && *elem != *s) fail(c, "the elements of a tensor written out must have the same shape");
            elem = s;
        }
        std::optional<Labels> labels;
        if (items[0].labels) { labels = Labels{""}; labels->insert(labels->end(), items[0].labels->begin(), items[0].labels->end()); }
        else if (elem) labels = Labels(elem->size() + 1, "");
        std::optional<IntShape> out;
        if (all_known) { out = *elem; out->insert(out->begin(), static_cast<std::int64_t>(items.size())); }
        Val r;
        if (items.size() > 1) r = make("Stack", nodes_of(items), {}, labels, hint);
        else {                                                    // one element: the same cells under one more axis
            if (!out) fail(c, "a tensor of one element needs an element whose size is known here");
            r = make("Reshape", {items[0].node}, {{"new_shape", *out}}, labels, hint);
        }
        if (out) shapes_[r.node] = *out;
        return r;
    }
    // [a, b, c] (a vector), [a, b; c, d] (rows): numbers give a constant, tensors are stacked
    Val literal(P::LiteralContext* c, const std::string* hint) {
        std::vector<std::vector<Val>> rows; std::vector<Val> all;
        for (auto* r : c->exprRow()) {
            rows.emplace_back();
            for (auto* x : r->expr()) rows.back().push_back(expr(x, nullptr));
            if (rows.back().size() != rows.front().size()) fail(r, std::format("row {} has {} elements, the first one {}", rows.size(), rows.back().size(), rows.front().size()));
            all.insert(all.end(), rows.back().begin(), rows.back().end());
        }
        // [u; v] with one vector per row: the vectors are the rows (as [u, v] makes them), not a further axis of length 1
        if (rows.size() > 1 && std::all_of(rows.begin(), rows.end(), [&](const std::vector<Val>& r) { const auto k = r.size() == 1 && !r[0].scalar ? shape_of(r[0]) : std::nullopt; return k && !k->empty(); })) rows = {all};
        // numbers and constant tensors only: the cells are known now
        std::optional<IntShape> elem; std::vector<double> cells; bool fold = true;
        for (auto& v : all) {
            IntShape s; if (v.scalar) cells.push_back(v.s);
            else if (auto k = consts_.find(v.node); k != consts_.end()) { s = k->second.shape; cells.insert(cells.end(), k->second.cells.begin(), k->second.cells.end()); }
            else { fold = false; break; }
            fold = fold && (!elem || *elem == s); elem = s;
        }
        if (fold) {
            IntShape shape; if (rows.size() > 1) shape.push_back(static_cast<std::int64_t>(rows.size()));
            shape.push_back(static_cast<std::int64_t>(rows.front().size())); shape.insert(shape.end(), elem->begin(), elem->end());
            if (shape.size() <= 2) return constant(shape, std::move(cells), hint);
        }
        if (rows.size() == 1) return stack(c, std::move(rows[0]), hint);
        std::vector<Val> stacked; for (auto& r : rows) stacked.push_back(stack(c, std::move(r), nullptr));
        return stack(c, std::move(stacked), hint);
    }
    static P::IdentContext* bare(P::IndexItemContext* it) { return it->ident() && !it->PLUS() && !it->MINUS() ? it->ident() : nullptr; }
    // In T[...] a bare name is an axis label; anything else (1, v+1), and a declared tensor that is no axis name and no index of the statement, is a VALUE that selects along the axis
    bool is_value(P::IndexItemContext* it) const {
        auto* n = bare(it); if (!n) return true;
        const std::string name = n->getText();
        return (env_.count(name) || failed_.count(name)) && !axis_names_.count(name) && !summed_.count(name) && !assigned_.count(name);     // failed_: only its cause is reported
    }
    Val item(P::IndexListContext* il, P::IndexItemContext* it) {
        if (it->expr()) return expr(it->expr(), nullptr);
        if (it->ident()) {
            Val x = lookup(il, it->ident()->getText());
            if (it->INT()) { const double k = (it->MINUS() ? -1.0 : 1.0) * std::stod(it->INT()->getText()); if (x.scalar) x.s += k; else x = shift(x, k, nullptr); }
            return x;
        }
        Val x; x.scalar = true; x.s = std::stod(it->INT()->getText()); return x;
    }
    // a value known here: the positions it gives (a number: one, a constant vector: one per element)
    std::optional<std::vector<double>> known_positions(const Val& v) const {
        if (v.scalar) return std::vector<double>{v.s};
        if (auto k = consts_.find(v.node); k != consts_.end() && k->second.shape.size() <= 1) return k->second.cells;
        return std::nullopt;
    }
    void check_position(antlr4::ParserRuleContext* c, double x, std::size_t axis, const std::optional<IntShape>& shape) {
        if (x < 0 || x != std::floor(x) || (shape && axis < shape->size() && x >= static_cast<double>((*shape)[axis]))) fail(c, std::format("{} is not a position of axis {}", x, axis));
    }
    // fixed positions of single axes: a Slice of one cell and a Squeeze per axis (index maps: a sparse tensor stays sparse, and no size is needed)
    Val drop_axes(Val v, const std::vector<std::pair<std::size_t, double>>& fixed) {
        std::optional<IntShape> shape = shape_of(v);
        for (auto it = fixed.rbegin(); it != fixed.rend(); ++it) {           // the last axis first: the earlier ones keep their numbers
            const auto d = static_cast<std::int64_t>(it->first), x = static_cast<std::int64_t>(it->second);
            Val one = make("Slice", {v.node}, {{"dim", d}, {"start", x}, {"end", x + 1}}, v.labels, nullptr);
            std::optional<Labels> labels = v.labels; if (labels) labels->erase(labels->begin() + d);
            v = make("Squeeze", {one.node}, {{"axis", d}}, labels, nullptr);
            if (shape) { shape->erase(shape->begin() + d); shapes_[v.node] = *shape; }
        }
        return v;
    }
    // A[i,0], A[i,h,k], A[0,v,k]: the names keep their axes, every value fixes one axis (a vector of m values: m axes)
    Val mixed(P::IndexListContext* il, const Val& src) {
        if (!src.labels) fail(il, "the number of axes of this tensor is not known here: give it a name with index labels first");
        const std::size_t rank = src.labels->size(); const auto src_shape = shape_of(src);
        struct Part { Val v; std::size_t axis, width; std::optional<std::vector<double>> known; };
        std::vector<Part> parts; std::vector<std::size_t> kept; Labels labels; std::size_t axis = 0;
        for (auto* it : il->indexItem()) {
            if (!is_value(it)) { kept.push_back(axis++); labels.push_back(it->ident()->getText()); continue; }
            Part p{item(il, it), axis, 1, std::nullopt};
            p.known = known_positions(p.v);
            if (p.known) p.width = p.known->size();
            else if (auto sh = shape_of(p.v); sh && sh->size() == 1) p.width = static_cast<std::size_t>((*sh)[0]);
            else if ((sh && sh->size() > 1) || (p.v.labels && !p.v.labels->empty())) fail(il, "next to axis names a value is a number, a scalar or a vector of known length (one position per axis)");
            axis += p.width; parts.push_back(std::move(p));
        }
        if (axis != rank) fail(il, std::format("the index covers {} axes, the tensor has {} (a value covers one axis, a vector one per element)", axis, rank));
        const bool all_known = std::all_of(parts.begin(), parts.end(), [](const Part& p) { return p.known.has_value(); });
        Val r;
        if (all_known) {
            std::vector<std::pair<std::size_t, double>> fixed;
            for (auto& p : parts) for (std::size_t j = 0; j < p.width; ++j) { check_position(il, (*p.known)[j], p.axis + j, src_shape); fixed.emplace_back(p.axis + j, (*p.known)[j]); }
            r = drop_axes(src, fixed);
        } else {                                                              // positions known at run time: their axes are moved to the front and gathered
            IntShape perm; std::vector<Val> coords;
            for (auto& p : parts) for (std::size_t j = 0; j < p.width; ++j) perm.push_back(static_cast<std::int64_t>(p.axis + j));
            const std::size_t n = perm.size(); bool leading = true; for (std::size_t j = 0; j < n; ++j) leading = leading && perm[j] == static_cast<std::int64_t>(j);
            for (auto a : kept) perm.push_back(static_cast<std::int64_t>(a));
            Val from = src;
            if (!leading) { from = make("Permute", {src.node}, {{"permutation", perm}}, Labels(rank, ""), nullptr); if (src_shape) { IntShape s; for (auto a : perm) s.push_back((*src_shape)[static_cast<std::size_t>(a)]); shapes_[from.node] = s; } }
            Val idx;
            if (parts.size() == 1) idx = parts[0].width == 1 && !(shape_of(parts[0].v) && shape_of(parts[0].v)->size() == 1) ? stack(il, {parts[0].v}, nullptr) : parts[0].v;
            else {
                for (auto& p : parts) {
                    const auto sh = p.known ? std::nullopt : shape_of(p.v);
                    if (p.known) for (double x : *p.known) { Val c; c.scalar = true; c.s = x; coords.push_back(c); }
                    else if (sh && sh->size() == 1) for (std::size_t j = 0; j < p.width; ++j) { const IntShape one{1}; Val at = constant(one, {static_cast<double>(j)}, nullptr); Val e = make("GatherNd", {p.v.node, at.node}, {}, Labels{}, nullptr); shapes_[e.node] = IntShape{}; coords.push_back(e); }
                    else coords.push_back(p.v);
                }
                idx = stack(il, std::move(coords), nullptr);
            }
            Val g = make("GatherNd", {from.node, idx.node}, {}, labels, nullptr);
            if (src_shape) { IntShape s; for (auto a : kept) s.push_back((*src_shape)[a]); shapes_[g.node] = s; }
            r = g;
        }
        r.labels = labels; r.indexed = true; return r;
    }
    Val select(P::IndexListContext* il, const Val& src) {     // GatherNd: the coordinates address the leading axes
        std::vector<Val> items;
        for (auto* it : il->indexItem()) items.push_back(item(il, it));
        const auto src_shape = shape_of(src);
        Val idx;
        if (src.labels) {
            std::vector<std::pair<std::size_t, double>> fixed; bool all_known = true;
            for (auto& x : items) { const auto k = known_positions(x); if (!k || (!x.scalar && items.size() > 1 && k->size() != 1)) { all_known = false; break; } for (double p : *k) fixed.emplace_back(fixed.size(), p); }
            if (all_known && fixed.size() < src.labels->size()) { for (auto& [d, p] : fixed) check_position(il, p, d, src_shape); return drop_axes(src, fixed); }
        }
        const auto one = items.size() == 1 && !items[0].scalar ? shape_of(items[0]) : std::nullopt;
        const bool is_index = items.size() == 1 && !items[0].scalar && !(one && one->empty()) && !(items[0].labels && items[0].labels->empty());
        if (is_index) idx = items[0];                                    // a tensor of coordinates [k] (one cell) or [n, k] (n cells)
        else {
            bool numbers = true;
            for (std::size_t d = 0; d < items.size(); ++d) {
                const Val& x = items[d];
                if (x.scalar) { check_position(il, x.s, d, src_shape); continue; }
                numbers = false;
                const auto s = shape_of(x);
                if ((s && !s->empty()) || (x.labels && !x.labels->empty())) fail(il, "several coordinates are numbers or scalars; a tensor of coordinates stands alone: A[v]");
            }
            if (numbers) { std::vector<double> cells; for (auto& x : items) cells.push_back(x.s); const IntShape n{static_cast<std::int64_t>(cells.size())}; idx = constant(n, std::move(cells), nullptr); }
            else idx = stack(il, std::move(items), nullptr);
        }
        const auto is = shape_of(idx);
        std::optional<std::size_t> k; if (is && !is->empty()) k = static_cast<std::size_t>(is->back());
        const std::optional<std::size_t> rank = src.labels ? std::optional(src.labels->size()) : std::nullopt;
        if (k && rank && *k > *rank) fail(il, std::format("{} coordinates for a tensor of {} axes", *k, *rank));
        std::optional<Labels> labels;
        if (k && rank) { labels = Labels(is->size() - 1, ""); labels->insert(labels->end(), src.labels->begin() + static_cast<std::ptrdiff_t>(*k), src.labels->end()); }
        Val r = make("GatherNd", {src.node, idx.node}, {}, labels, nullptr);
        if (k && src_shape && *k <= src_shape->size()) { IntShape out(is->begin(), is->end() - 1); out.insert(out.end(), src_shape->begin() + static_cast<std::ptrdiff_t>(*k), src_shape->end()); shapes_[r.node] = out; }
        return r;
    }

    // ------------------------------------------------------------------------------------------------------------ body and loops
    void body(P::BodyContext* b) {
        for (auto* st : b->statement()) guard([&] {
            line_ = static_cast<int>(st->getStart()->getLine()); statement_.clear(); eq_name_.clear(); summed_.clear(); assigned_.clear();
            if (st->expr()) { const std::string t = st->expr()->getText(); const auto p = t.find('='); if (p != std::string::npos && p && t[p - 1] != '<' && t[p - 1] != '>' && t[p - 1] != '!') eq_name_ = t.substr(0, p); if (!env_.count(eq_name_)) statement_ = eq_name_; }
            if (st->assignment()) statement_ = st->assignment()->lhs()->ident()->getText();
            if (st->loop()) loop(st->loop());
            else if (st->assignment()) assignment(st->assignment());
            else { Val v = expr(st->expr(), nullptr); (void)v; }      // an implicit node
        });
    }
    void loop(P::LoopContext* l) {
        LoopCtx lc{l->FIXPOINT() != nullptr, 1, -1, -1};
        if (!loops_.empty()) fail(l, "a loop inside a loop is not available");
        if (l->TOL()) lc.tol = num(l->number());
        if (l->FOR()) lc.steps = std::stoi(l->INT()->getText());          // <= 0: the length of the sequence inputs
        if (l->DO()) lc.steps = 1;                                         // `do steps` is steps = 1
        if (lc.fixpoint && (l->FOR() || l->DO())) { if (lc.steps < 1) fail(l, "a fixpoint loop needs at least one iteration"); lc.max_iter = lc.steps; }   // for a fixed point the steps are the iteration limit
        if (!loop_seen_) {
            LoopConfig cfgl; cfgl.mode = lc.fixpoint ? LoopMode::FixedPoint : LoopMode::Recurrence;
            cfgl.warm_start = l->WARM_START() != nullptr; cfgl.throw_if_not_converged = l->THROW() != nullptr;
            if (!lc.fixpoint) cfgl.steps = lc.steps;
            if (lc.tol > 0) cfgl.tol = lc.tol;
            if (lc.max_iter > 0) cfgl.max_iter = lc.max_iter;
            cfg_->loop = cfgl; loop_seen_ = true;
        }
        loops_.push_back(lc);
        const std::size_t first = cfg_->feedbacks.size();
        body(l->body());
        loops_.pop_back();
        line_ = static_cast<int>(l->getStart()->getLine()); statement_.clear();
        close_loop(l, first);
    }
    // The delays are known when the body is complete: a state read at one delay d is one state with delay d; a further delay is a further state with the same initial value and producer.
    static std::string back_name(const std::string& s, int d) { return std::format("{}Back{}", s, d); }
    void close_loop(P::LoopContext* l, std::size_t first) {
        const std::size_t n = cfg_->feedbacks.size();
        if (n == first) fail(l, "the loop updates no state (write `h[t] := ...` for a tensor declared in states:)");
        for (std::size_t i = first; i < n; ++i) {
            FeedbackSpec fb = cfg_->feedbacks[i]; const std::string s = fb.state; auto rd = reads_[s];
            if (rd.empty()) { statement_ = s; fail(l, std::format("the state '{0}' is updated but never read: use {0}[t-1] in the loop", s)); }
            if (loops_.empty() && fb.delay == 0) continue;                    // a fixed point has only the previous iteration
            const int d0 = *rd.begin(); cfg_->feedbacks[i].delay = d0;
            if (d0 != 1) for (auto& o : cfg_->operations) for (auto& in : o.inputs) if (in == back_name(s, d0)) in = s;
            for (int d : rd) {
                if (d == d0) continue;
                StateSpec st = *std::find_if(cfg_->states.begin(), cfg_->states.end(), [&](const StateSpec& x) { return x.name == s; });
                st.name = back_name(s, d); if (node_names_.count(st.name)) fail(l, std::format("the name '{}' is needed for {}[t-{}]", st.name, s, d));
                node_names_.insert(st.name); cfg_->states.push_back(st);
                FeedbackSpec f2 = cfg_->feedbacks[i]; f2.state = st.name; f2.delay = d; cfg_->feedbacks.push_back(f2);
            }
        }
    }
    // `h[t] := expr` refills the state h (the producer is a node named h_next); `Y[i,k] := expr` names the axes (a different order is a Permute)
    void assignment(P::AssignmentContext* a) {
        auto* lhs = a->lhs(); const std::string name = lhs->ident()->getText();
        std::optional<Labels> out_labels; bool timed = false;
        for (auto* il : lhs->indexList()) {
            if (is_time(il)) { timed = true; continue; }
            Labels ls; for (auto* it : il->indexItem()) { if (!bare(it)) fail(il, "an index of the left-hand side must be a name"); ls.push_back(it->ident()->getText()); }
            out_labels = ls; assigned_ = std::set<std::string>(ls.begin(), ls.end());
        }
        if (timed) {
            if (loops_.empty()) fail(lhs, "a time index needs an enclosing loop");
            auto it = env_.find(name);
            if (it == env_.end() || !it->second.is_state) fail(lhs, std::format("'{}[t]' needs a declaration of '{}' in states:", name, name));
            std::string pname = name + "Next"; int k = 1; while (node_names_.count(pname) || env_.count(pname)) pname = std::format("{}Next{}", name, ++k);
            no_const_name_ = true; Val v = expr(a->expr(), &pname); no_const_name_ = false;
            tensorArg(a, v, "state update");
            if (implicit(v.node) || !op_named(v.node)) v = adopt(v, pname);      // `hs[t] := h` with h computed in the loop: h itself is the producer
            if (!producer_.count(name)) {
                FeedbackSpec fb; fb.state = name; fb.producer = v.node; const auto& lc = loops_.back();
                fb.delay = lc.fixpoint ? 0 : 1; fb.steps = lc.fixpoint ? -1 : lc.steps; fb.tol = lc.tol; fb.max_iter = lc.max_iter;
                cfg_->feedbacks.push_back(fb);
            } else fail(lhs, std::format("the state '{}' is already updated", name));
            producer_[name] = v.node; return;
        }
        if (env_.count(name)) fail(lhs, std::format("'{}' is already defined", name));
        Val v = expr(a->expr(), out_labels ? nullptr : &name);
        if (v.scalar) { v.node.clear(); env_[name] = v; return; }      // a number: a compile-time constant
        if (out_labels && v.labels) {
            if (out_labels->size() != v.labels->size()) fail(lhs, std::format("'{}' has {} axes, the expression {}", name, out_labels->size(), v.labels->size()));
            if (std::all_of(v.labels->begin(), v.labels->end(), [](const std::string& l) { return l.empty(); })) v.labels = *out_labels;     // a tensor written out: the left-hand side names its axes
            if (*out_labels != *v.labels) {
                if (reorder_product(v, *out_labels)) v = adopt(v, name);
                else {
                IntShape perm; for (auto& l : *out_labels) { auto p = std::find(v.labels->begin(), v.labels->end(), l); if (p == v.labels->end()) fail(lhs, std::format("the axis '{}' is not in the expression", l)); perm.push_back(p - v.labels->begin()); }
                v = make("Permute", {v.node}, {{"permutation", perm}}, *out_labels, &name);
                }
            } else v = adopt(v, name);
        } else {
            v = adopt(v, name); if (out_labels) v.labels = out_labels;
        }
        v.node = v.node.empty() ? name : v.node; env_[name] = v;
    }
    // `Y[k,i] := Σ_j A[i,j] B[j,k]`: the order of the left-hand side is the output order of the product, no Permute is needed
    bool reorder_product(Val& v, const Labels& want) {
        if (!implicit(v.node) || cfg_->operations.empty() || cfg_->operations.back().name != v.node || cfg_->operations.back().type != "EinsteinSum") return false;
        auto& o = cfg_->operations.back(); auto e = parse_equation(o.params.get_string("equation", "")); if (!e || e->out.size() != want.size()) return false;
        std::string out;
        for (auto& l : want) { auto p = std::find(v.labels->begin(), v.labels->end(), l); if (p == v.labels->end()) return false; out += e->out[static_cast<std::size_t>(p - v.labels->begin())]; }
        e->out = out; o.params.set("equation", text(*e)); v.labels = want; return true;
    }
    static bool is_time(P::IndexListContext* il) {
        return il->indexItem().size() == 1 && !il->sliceSpec() && il->indexItem(0)->ident() && il->indexItem(0)->ident()->getText() == "t";
    }

    // ------------------------------------------------------------------------------------------------------------ expressions
    Val expr(P::ExprContext* c, const std::string* hint) {
        if (auto* ite = dynamic_cast<P::IfThenElseContext*>(c)) {
            Val cnd = tensorArg(c, expr(ite->cond, nullptr), "if"), a = tensorArg(c, expr(ite->a, nullptr), "then"), b = tensorArg(c, expr(ite->b, nullptr), "else");
            return make("Where", {cnd.node, a.node, b.node}, {}, a.labels, hint);
        }
        return impl(dynamic_cast<P::PlainContext*>(c)->implExpr(), hint);
    }
    static std::string sub_text(P::SubContext* s) { return s ? s->getText().substr(1) : ""; }       // "_P" -> "P"; "_{0.1}" keeps the braces
    static std::string strip(std::string t) { if (!t.empty() && t.front() == '{') t = t.substr(1, t.size() - 2); return t; }
    Val impl(P::ImplExprContext* c, const std::string* hint) {
        if (!c->IMPL()) return orE(c->orExpr(), hint);
        Val a = tensorArg(c, orE(c->orExpr(), nullptr), "implication"), b = tensorArg(c, impl(c->implExpr(), nullptr), "implication");
        const std::string m = strip(sub_text(c->sub()));
        const std::string mode = (m == "G") ? "Goedel" : "Lukasiewicz";
        return make("FuzzyImplication", {a.node, b.node}, {{"mode", mode}}, a.labels, hint);
    }
    // operands and operators of a left-associative chain, in source order
    template <class Operand> struct Chain { std::vector<Operand*> operands; std::vector<std::pair<size_t, P::SubContext*>> ops; };
    template <class Operand> Chain<Operand> chain(antlr4::ParserRuleContext* c) {
        Chain<Operand> r; P::SubContext* pending = nullptr; size_t pending_type = 0; bool have = false;
        for (auto* ch : c->children) {
            if (auto* t = dynamic_cast<TerminalNode*>(ch)) { if (t->getSymbol()->getType() != P::NL) { if (have) r.ops.push_back({pending_type, pending}); pending_type = t->getSymbol()->getType(); pending = nullptr; have = true; } }
            else if (auto* s = dynamic_cast<P::SubContext*>(ch)) pending = s;
            else if (auto* o = dynamic_cast<Operand*>(ch)) r.operands.push_back(o);
        }
        if (have) r.ops.push_back({pending_type, pending});
        return r;
    }
    Val binary_logic(antlr4::ParserRuleContext* c, std::vector<Val> vals, const std::vector<std::pair<size_t, P::SubContext*>>& ops, bool is_or, const std::string* hint) {
        Val acc = tensorArg(c, vals[0], "logic");
        for (size_t i = 1; i < vals.size(); ++i) {
            Val b = tensorArg(c, vals[i], "logic"); const auto [tok, sub] = ops[i - 1]; const std::string m = strip(sub_text(sub));
            const std::string* h = (i + 1 == vals.size()) ? hint : nullptr;
            if (tok == P::LAND) acc = make("LukasiewiczAnd", {acc.node, b.node}, {}, acc.labels, h);
            else if (tok == P::LOR) { OpParams p; if (!m.empty()) { try { p.set("eps", std::stod(m)); } catch (...) { fail(c, "⊕_ε: ε must be a number"); } } acc = make("LukasiewiczOr", {acc.node, b.node}, p, acc.labels, h); }
            else if (tok == P::TAND || tok == P::TOR) acc = make("AlternativeFuzzy", {acc.node, b.node}, {{"t_norm", m == "G" ? "Goedel" : "Product"}, {"op_type", is_or ? "OR" : "AND"}}, acc.labels, h);
            else if (m == "P") acc = make(is_or ? "ProductOr" : "ProductAnd", {acc.node, b.node}, {}, acc.labels, h);
            else if (m == "G") acc = make(is_or ? "GoedelOr" : "GoedelAnd", {acc.node, b.node}, {}, acc.labels, h);
            else if (m.empty()) acc = make("Logical", {acc.node, b.node}, {{"mode", is_or ? "or" : "and"}}, acc.labels, h);
            else fail(c, std::format("unknown subscript '{}' (P: product, G: Gödel)", m));
        }
        return acc;
    }
    Val orE(P::OrExprContext* c, const std::string* hint) {
        if (c->andExpr().size() == 1) return andE(c->andExpr(0), hint);
        auto ch = chain<P::AndExprContext>(c); std::vector<Val> v; for (auto* o : ch.operands) v.push_back(andE(o, nullptr));
        return binary_logic(c, v, ch.ops, true, hint);
    }
    Val andE(P::AndExprContext* c, const std::string* hint) {
        if (c->cmpExpr().size() == 1) return cmp(c->cmpExpr(0), hint);
        auto ch = chain<P::CmpExprContext>(c); std::vector<Val> v; for (auto* o : ch.operands) v.push_back(cmp(o, nullptr));
        return binary_logic(c, v, ch.ops, false, hint);
    }
    Val cmp(P::CmpExprContext* c, const std::string* hint) {
        if (!c->cmpOp()) return add(c->addExpr(0), hint);
        Val a = add(c->addExpr(0), nullptr), b = add(c->addExpr(1), nullptr);
        std::string mode = c->cmpOp()->getText();
        static const std::map<std::string, std::string> canon = {{"≥", ">="}, {"\\ge", ">="}, {"≤", "<="}, {"\\le", "<="}, {"≠", "!="}, {"\\ne", "!="}, {"==", "="}};
        if (auto k = canon.find(mode); k != canon.end()) mode = k->second;
        OpParams p; p.set("mode", mode);
        if (c->sub()) { try { p.set("temperature", std::stod(strip(sub_text(c->sub())))); } catch (...) { fail(c, "the temperature must be a number"); } }
        if (a.scalar && b.scalar) fail(c, "a comparison of two numbers is not a tensor");
        if (!a.scalar && b.scalar) { p.set("constant", b.s); return make("Filter", {a.node}, p, a.labels, hint); }
        if (a.scalar && !b.scalar) {                                               // c < T  ==  T > c
            static const std::map<std::string, std::string> flip = {{">", "<"}, {">=", "<="}, {"<", ">"}, {"<=", ">="}, {"=", "="}, {"!=", "!="}};
            p.set("mode", flip.at(mode)); p.set("constant", a.s); return make("Filter", {b.node}, p, b.labels, hint);
        }
        Val neg = scale(b, -1.0, nullptr); Val diff = make("CellWiseSum", {a.node, neg.node}, {}, a.labels, nullptr);   // A > B  ==  A - B > 0
        p.set("constant", 0.0); return make("Filter", {diff.node}, p, a.labels, hint);
    }
    Val add(P::AddExprContext* c, const std::string* hint) {
        if (c->mulExpr().size() == 1) return mul(c->mulExpr(0), hint);
        auto ch = chain<P::MulExprContext>(c); std::vector<Val> terms; std::vector<double> sign{1.0};
        for (auto& o : ch.ops) sign.push_back(o.first == P::MINUS ? -1.0 : 1.0);
        double k = 0; std::vector<Val> tensors; std::vector<double> tsign; bool only_subtracted = true, numbers = false;
        for (size_t i = 0; i < ch.operands.size(); ++i) {
            Val v = mul(ch.operands[i], nullptr);
            if (v.scalar) { k += sign[i] * v.s; numbers = true; only_subtracted = only_subtracted && sign[i] < 0; }
            else { tensors.push_back(v); tsign.push_back(sign[i]); }
        }
        if (tensors.empty()) { Val r; r.scalar = true; r.s = k; return r; }
        if (tensors.size() == 1 && tsign[0] < 0) return numbers ? minus(tensors[0], k, false, hint) : scale(tensors[0], -1.0, hint);   // k - T
        for (size_t i = 0; i < tensors.size(); ++i) if (tsign[i] < 0) tensors[i] = scale(tensors[i], -1.0, nullptr);
        const bool shifted = numbers && k != 0;
        fuse_linear(tensors);
        Val sum = tensors[0];
        if (tensors.size() > 1) sum = make("CellWiseSum", nodes_of(tensors), {}, tensors[0].labels, shifted ? nullptr : hint);
        if (!shifted) return sum;
        return only_subtracted ? minus(sum, -k, true, hint) : shift(sum, k, hint);
    }
    Val mul(P::MulExprContext* c, const std::string* hint) {
        if (c->prodExpr().size() == 1) return prod(c->prodExpr(0), hint, {});
        auto ch = chain<P::ProdExprContext>(c); double k = 1; std::vector<Val> tensors; std::optional<Labels> labels;
        for (size_t i = 0; i < ch.operands.size(); ++i) {
            Val v = prod(ch.operands[i], nullptr, {});
            const bool div = i > 0 && ch.ops[i - 1].first == P::DIV;
            if (v.scalar) { if (div && v.s == 0) fail(c, "division by zero"); k *= div ? 1.0 / v.s : v.s; }
            else { if (div) fail(c, "division by a tensor is not defined: only `tensor / number` is"); if (!labels) labels = v.labels; tensors.push_back(v); }
        }
        if (tensors.empty()) { Val r; r.scalar = true; r.s = k; return r; }
        const bool scaled = k != 1;
        Val h = tensors.size() == 1 ? tensors[0] : make("HadamardProduct", nodes_of(tensors), {}, labels, scaled ? nullptr : hint);
        return scaled ? scale(h, k, hint) : h;
    }

    // ---- products: juxtaposition = matrix / einsum product; Σ over labels turns it into an EinsteinSum
    static char letter(size_t i) { return i < 26 ? static_cast<char>('a' + i) : static_cast<char>('A' + (i - 26)); }
    Val prod(P::ProdExprContext* c, const std::string* hint, const std::set<std::string>& summed) {
        if (c->MINUS()) {
            Val v = prod(c->prodExpr(), nullptr, summed);
            if (v.scalar) { v.s = -v.s; return v; }
            return scale(v, -1.0, hint);
        }
        if (c->unaryExpr().size() == 1 && summed.empty()) return unary(c->unaryExpr(0), hint);     // one factor: it takes the name itself
        std::vector<Val> f; for (auto* u : c->unaryExpr()) f.push_back(unary(u, nullptr));
        return combine(c, std::move(f), hint, summed);
    }
    Val combine(antlr4::ParserRuleContext* c, std::vector<Val> f, const std::string* hint, const std::set<std::string>& summed) {
        double k = 1; std::vector<Val> t;
        for (auto& v : f) { if (v.scalar) k *= v.s; else t.push_back(v); }
        if (t.empty()) { if (!summed.empty()) fail(c, "Σ over a number"); Val r; r.scalar = true; r.s = k; return r; }
        const bool scaled = k != 1;
        const bool trace = t.size() == 1 && repeated(t[0], summed);
        if (t.size() == 1 && !trace) {
            if (!summed.empty()) return t[0];                        // the caller aggregates
            return scaled ? scale(t[0], k, hint) : t[0];
        }
        const auto named = [](const Val& v) { return v.labels && std::none_of(v.labels->begin(), v.labels->end(), [](const std::string& s) { return s.empty(); }); };
        const bool any_indexed = std::any_of(t.begin(), t.end(), [](const Val& v) { return v.indexed; }) || (!summed.empty() && std::all_of(t.begin(), t.end(), named));
        std::vector<Labels> ls; Labels out;
        if (any_indexed) {                                           // index notation: the labels are the contraction pattern
            for (auto& v : t) { if (!v.labels || std::any_of(v.labels->begin(), v.labels->end(), [](const std::string& s) { return s.empty(); })) fail(c, "every factor of an index-notation product needs named axes"); ls.push_back(*v.labels); }
            for (auto& l : ls) for (auto& x : l) if (!summed.count(x) && std::find(out.begin(), out.end(), x) == out.end()) out.push_back(x);
            for (auto& s : summed) if (std::none_of(ls.begin(), ls.end(), [&](const Labels& l) { return std::find(l.begin(), l.end(), s) != l.end(); })) fail(c, std::format("the axis '{}' of Σ is not in the product", s));
        } else {                                                     // plain juxtaposition: a matrix chain, the last axis of a factor meets the first of the next
            if (!summed.empty()) fail(c, "inside Σ_j write the factors with their axes: Σ_j A[i,j] B[j,k]");
            std::vector<std::size_t> ranks;
            for (auto& v : t) {
                if (!v.labels) fail(c, "the rank of a factor is unknown: write the axes (A[i,j] B[j,k]) or call EinsteinSum");
                if (v.labels->empty() || v.labels->size() > 2) fail(c, "plain juxtaposition is the matrix product of vectors and matrices: use index notation for higher ranks");
                ranks.push_back(v.labels->size());
            }
            Labels nl; if (ranks.front() == 2) nl.push_back(t.front().labels->front()); if (ranks.back() == 2) nl.push_back(t.back().labels->back());
            Val e = make("EinsteinSum", nodes_of(t), {{"equation", text(chain_equation(ranks))}}, nl, scaled ? nullptr : hint);
            return scaled ? scale(e, k, hint) : e;
        }
        // one-letter axes keep their letter in the equation, others get a, b, c, ...
        bool letters = true; for (auto& l : ls) for (auto& x : l) letters = letters && x.size() == 1 && std::isalpha(static_cast<unsigned char>(x[0]));
        std::map<std::string, char> code; size_t n = 0;
        auto enc = [&](const std::string& s) { auto it = code.find(s); if (it == code.end()) it = code.emplace(s, letters ? s[0] : letter(n++)).first; return it->second; };
        std::string eq;
        for (size_t i = 0; i < ls.size(); ++i) { if (i) eq += ','; for (auto& x : ls[i]) eq += enc(x); }
        eq += "->"; for (auto& x : out) eq += enc(x);
        Val e = make("EinsteinSum", nodes_of(t), {{"equation", eq}}, out, scaled ? nullptr : hint);
        e.indexed = false;
        return scaled ? scale(e, k, hint) : e;
    }

    static bool repeated(const Val& v, const std::set<std::string>& summed) {
        if (!v.labels) return false;
        for (auto& l : *v.labels) if (summed.count(l) && std::count(v.labels->begin(), v.labels->end(), l) > 1) return true;
        return false;
    }
    void axis_list(P::ReduceContext* c, std::vector<std::string>& names, std::vector<int>& ints) const {
        if (auto* ax = c->axes()) {
            auto take = [&](P::IdentContext* id, TerminalNode* n) { if (id) names.push_back(id->getText()); else ints.push_back(std::stoi(n->getText())); };
            if (ax->axis().empty()) take(ax->ident(), ax->INT()); else for (auto* a : ax->axis()) take(a->ident(), a->INT());
        }
    }
    // `( A[i,k] B[k,l] )` or `( Σ_k ... )`: a parenthesised product whose factors name their axes
    static P::ProdExprContext* grouped(P::UnaryExprContext* u) {
        auto* pw = dynamic_cast<P::PowerContext*>(u); if (!pw) return nullptr;
        auto* p = pw->powExpr(); if (p->SUP2() || p->powArg() || !p->postfix()->indexList().empty()) return nullptr;
        auto* paren = dynamic_cast<P::ParenContext*>(p->postfix()->atom()); if (!paren) return nullptr;
        auto* plain = dynamic_cast<P::PlainContext*>(paren->expr()); if (!plain || plain->implExpr()->IMPL()) return nullptr;
        auto* o = plain->implExpr()->orExpr(); if (o->andExpr().size() != 1 || o->andExpr(0)->cmpExpr().size() != 1) return nullptr;
        auto* cm = o->andExpr(0)->cmpExpr(0); if (cm->cmpOp() || cm->addExpr(0)->mulExpr().size() != 1 || cm->addExpr(0)->mulExpr(0)->prodExpr().size() != 1) return nullptr;
        auto* pe = cm->addExpr(0)->mulExpr(0)->prodExpr(0); auto* inner = pe; while (inner->MINUS()) inner = inner->prodExpr();
        for (auto* f : inner->unaryExpr()) {
            if (auto* r = dynamic_cast<P::ReduceContext*>(f); r && r->reducer()->SUM()) continue;
            if (grouped(f)) continue;
            auto* w = dynamic_cast<P::PowerContext*>(f);
            if (!w || (w->powExpr()->postfix()->indexList().empty() && !dynamic_cast<P::NumContext*>(w->powExpr()->postfix()->atom()))) return nullptr;
        }
        return pe;
    }
    struct Scope { std::vector<std::string> names; std::size_t begin, end; };
    void factors(P::ProdExprContext* pe, std::vector<Val>& f, std::vector<Scope>& scopes, double& sign) {
        while (pe->MINUS()) { sign = -sign; pe = pe->prodExpr(); }
        for (auto* u : pe->unaryExpr()) {
            if (auto* r = dynamic_cast<P::ReduceContext*>(u); r && r->reducer()->SUM()) {
                Scope s; std::vector<int> ints; axis_list(r, s.names, ints);
                if (ints.empty() && !s.names.empty()) {
                    s.begin = f.size(); summed_.insert(s.names.begin(), s.names.end());
                    factors(r->prodExpr(), f, scopes, sign); s.end = f.size(); scopes.push_back(std::move(s)); continue;
                }
            }
            if (auto* g = grouped(u)) { factors(g, f, scopes, sign); continue; }
            f.push_back(unary(u, nullptr));
        }
    }
    // the labels of an inner Σ are bound there: one that also appears outside gets a name of its own
    static std::set<std::string> flatten_names(std::vector<Val>& f, const std::vector<Scope>& scopes, const std::set<std::string>& outer) {
        std::set<std::string> all = outer; int k = 0;
        auto has = [](const Val& v, const std::string& n) { return v.labels && std::find(v.labels->begin(), v.labels->end(), n) != v.labels->end(); };
        for (auto& s : scopes) for (const auto& n : s.names) {
            bool clash = all.count(n) > 0;
            for (std::size_t i = 0; i < f.size(); ++i) clash = clash || ((i < s.begin || i >= s.end) && has(f[i], n));
            if (!clash) { all.insert(n); continue; }
            const std::string fresh_name = std::format("{}'{}", n, ++k); bool used = false;
            for (std::size_t i = s.begin; i < s.end; ++i) if (has(f[i], n)) { std::replace(f[i].labels->begin(), f[i].labels->end(), n, fresh_name); used = true; }
            if (used) all.insert(fresh_name);
        }
        return all;
    }

    Val unary(P::UnaryExprContext* c, const std::string* hint) {
        if (auto* n = dynamic_cast<P::NotContext*>(c)) {
            Val v = tensorArg(c, unary(n->unaryExpr(), nullptr), "¬");
            return make("Logical", {v.node}, {{"mode", "not"}}, v.labels, hint);
        }
        if (auto* r = dynamic_cast<P::ReduceContext*>(c)) return reduce(r, hint);
        return power(dynamic_cast<P::PowerContext*>(c)->powExpr(), hint);
    }
    Val reduce(P::ReduceContext* c, const std::string* hint) {
        auto* rd = c->reducer(); std::vector<std::string> names; std::vector<int> ints;
        axis_list(c, names, ints);
        std::set<std::string> named(names.begin(), names.end());
        const std::set<std::string> enclosing = summed_;
        if (rd->SUM()) summed_.insert(named.begin(), named.end());
        std::vector<Val> f; double sign = 1;
        if (rd->SUM()) {
            std::vector<Scope> scopes;
            factors(c->prodExpr(), f, scopes, sign);
            named = flatten_names(f, scopes, named);
            for (auto& n : named) if (std::find(names.begin(), names.end(), n) == names.end()) names.push_back(n);
        } else {
            auto* pe = c->prodExpr(); while (pe->MINUS()) { sign = -sign; pe = pe->prodExpr(); }
            for (auto* u : pe->unaryExpr()) f.push_back(unary(u, nullptr));
        }
        summed_ = enclosing;
        if (sign < 0) { Val m; m.scalar = true; m.s = -1; f.push_back(m); }
        const size_t tensors = std::count_if(f.begin(), f.end(), [](const Val& v) { return !v.scalar; });
        const bool trace = tensors == 1 && std::any_of(f.begin(), f.end(), [&](const Val& v) { return !v.scalar && repeated(v, named); });
        if (rd->SUM() && (tensors >= 2 || trace) && ints.empty() && !names.empty()) return combine(c, std::move(f), hint, named);     // a contraction: one EinsteinSum
        Val body = combine(c, std::move(f), nullptr, {});
        tensorArg(c, body, "reduction");
        std::set<int> red;
        const bool all_axes = names.empty() && ints.empty();
        if (all_axes && (rd->FORALL() || rd->EXISTS())) { if (!body.labels) fail(c, "the rank of the operand is unknown: name the axes to quantify"); for (size_t i = 0; i < body.labels->size(); ++i) red.insert(static_cast<int>(i)); }
        for (auto& nme : names) {
            if (!body.labels) fail(c, "the axes of the operand are unknown"); auto p = std::find(body.labels->begin(), body.labels->end(), nme);
            if (p == body.labels->end()) fail(c, std::format("the operand has no axis '{}'", nme)); red.insert(static_cast<int>(p - body.labels->begin()));
        }
        for (int i : ints) red.insert(i);
        IntShape keep, drop; std::optional<Labels> out;
        if (body.labels) { out = Labels{}; for (size_t i = 0; i < body.labels->size(); ++i) if (!red.count(static_cast<int>(i))) { keep.push_back(i); out->push_back((*body.labels)[i]); } }
        for (int i : red) drop.push_back(i);
        if (rd->FORALL() || rd->EXISTS())
            return make("LogicalQuantifier", {body.node}, {{"mode", rd->FORALL() ? "AllCount" : "AllExist"}, {"reduce_axes", drop}}, out, hint);
        const char* mode = rd->SUM() ? "SUM" : rd->PROD() ? "PRODUCT" : rd->MAX() ? "MAX" : "MIN";
        if (all_axes) { keep.clear(); out = Labels{}; }                          // every axis: a scalar (the operand's rank is not needed)
        return make("Aggregate", {body.node}, {{"mode", mode}, {"retained_axes", keep}}, out, hint);
    }
    Val power(P::PowExprContext* c, const std::string* hint) {
        auto* post = c->postfix();
        if (c->SUP2()) { Val b = tensorArg(c, postfix(post, nullptr), "x²"); return make("Square", {b.node}, {}, b.labels, hint); }
        if (!c->powArg()) return postfix(post, hint);
        auto* pa = c->powArg();
        // e^x is Exp (e is the base unless a tensor e is declared); 2^x is Exp2
        auto* name = dynamic_cast<P::NameContext*>(post->atom());
        const bool euler = name && post->indexList().empty() && name->getText() == "e" && !env_.count("e");
        auto exponent = [&]() -> Val {
            if (pa->INT() || pa->FLOAT()) { Val v; v.scalar = true; v.s = std::stod((pa->INT() ? pa->INT() : pa->FLOAT())->getText()); return v; }
            if (pa->ident()) return lookup(pa, pa->ident()->getText());
            return expr(pa->expr(), nullptr);
        };
        if (euler) { Val x = tensorArg(c, exponent(), "e^x"); return make("Exp", {x.node}, {}, x.labels, hint); }
        Val b = postfix(post, nullptr); Val x = exponent();
        if (b.scalar && x.scalar) { Val r; r.scalar = true; r.s = std::pow(b.s, x.s); return r; }
        if (b.scalar && !x.scalar) { if (b.s != 2) fail(c, "only e^x and 2^x have a node (Exp, Exp2)"); return make("Exp2", {x.node}, {}, x.labels, hint); }
        if (!b.scalar && x.scalar) {
            if (x.s == 2) return make("Square", {b.node}, {}, b.labels, hint);
            if (x.s == 0.5) return make("Sqrt", {b.node}, {}, b.labels, hint);
            fail(c, "a tensor power is only available for 2 (Square) and 1/2 (Sqrt)");
        }
        fail(c, "a power of two tensors has no node");
    }
    Val lookup(antlr4::ParserRuleContext* c, const std::string& name) {
        auto it = env_.find(name);
        if (it == env_.end()) {                                          // the size of a named axis is a number
            if (auto d = dims_.find(name); d != dims_.end()) { Val n; n.scalar = true; n.s = static_cast<double>(d->second); return n; }
            undefined(c, name);
        }
        Val v = it->second;
        if (v.is_state) {
            if (!loops_.empty()) fail(c, std::format("inside a loop write {0}[t-1] (the previous value) or {0}[t] (the new one)", name));
            auto p = producer_.find(name); if (p != producer_.end()) { v.node = p->second; v.is_state = false; }
        }
        return v;
    }
    Val postfix(P::PostfixContext* c, const std::string* hint) {
        Val v; size_t first = 0; const auto& ils = c->indexList();
        auto* name = dynamic_cast<P::NameContext*>(c->atom());
        if (name && !ils.empty() && is_time(ils[0])) {                               // h[t-1], h[t], x[t]
            const std::string n = name->getText(); auto it = env_.find(n);
            if (it == env_.end()) undefined(c, n);
            if (loops_.empty()) fail(ils[0], "a time index needs an enclosing loop");
            auto* ti = ils[0]->indexItem(0); int off = 0;
            if (ti->INT()) off = (ti->MINUS() ? -1 : 1) * std::stoi(ti->INT()->getText());
            v = it->second;
            if (v.is_state) {
                if (off < 0) {                                                         // the value |off| steps back: the state itself, or a further state when it is read at several delays (close_loop)
                    if (loops_.back().fixpoint && off != -1) fail(ils[0], std::format("a fixpoint loop has only the previous iteration: {}[t-1]", n));
                    reads_[n].insert(-off); v.is_state = false; if (off != -1) v.node = back_name(n, -off);
                    if (rows_.count(n)) rows_.insert(v.node);
                } else if (off == 0) { auto p = producer_.find(n); if (p == producer_.end()) fail(ils[0], std::format("'{0}[t]' is read before it is defined", n)); v.node = p->second; v.is_state = false; }
                else fail(ils[0], std::format("{}[t+{}] is in the future", n, off));
            } else if (sequences_.count(n)) { if (off != 0) fail(ils[0], std::format("a sequence is read at the current step: {}[t]", n)); }
            else fail(ils[0], std::format("'{}' is neither a state nor a sequence: it has no time index", n));
            first = 1;
        } else v = atom(c->atom(), ils.empty() ? hint : nullptr);
        for (size_t i = first; i < ils.size(); ++i) v = index(ils[i], v);
        return v;
    }
    Val index(P::IndexListContext* il, Val v) {
        tensorArg(il, v, "index");
        if (il->sliceSpec()) {                                                      // T[dim; start:end]
            if (il->indexItem().size() != 1 || !il->indexItem(0)->INT()) fail(il, "a slice is T[dim; start:end] with the axis as a number");
            auto* ss = il->sliceSpec(); OpParams p; p.set("dim", static_cast<std::int64_t>(std::stoll(il->indexItem(0)->INT()->getText())));
            auto ints = ss->INT();
            const bool colon_first = ss->children.size() > 0 && ss->children[0]->getText() == ":";
            if (ints.size() == 2) { p.set("start", static_cast<std::int64_t>(std::stoll(ints[0]->getText()))); p.set("end", static_cast<std::int64_t>(std::stoll(ints[1]->getText()))); }
            else if (ints.size() == 1) { if (colon_first) p.set("end", static_cast<std::int64_t>(std::stoll(ints[0]->getText()))); else p.set("start", static_cast<std::int64_t>(std::stoll(ints[0]->getText()))); }
            return make("Slice", {v.node}, p, v.labels, nullptr);
        }
        const auto items = il->indexItem();      // returned by value: one copy, so that begin and end belong together
        const auto values = std::count_if(items.begin(), items.end(), [&](P::IndexItemContext* it) { return is_value(it); });
        if (values) return static_cast<std::size_t>(values) == items.size() ? select(il, v) : mixed(il, v);
        Labels ls;
        for (auto* it : il->indexItem()) ls.push_back(it->ident()->getText());
        if (v.labels && v.labels->size() != ls.size()) fail(il, std::format("{} axis labels for a tensor of {} axes", ls.size(), v.labels->size()));
        v.labels = ls; v.indexed = true; return v;
    }
    Val atom(P::AtomContext* a, const std::string* hint) {
        if (auto* n = dynamic_cast<P::NumContext*>(a)) { Val v; v.scalar = true; v.s = num(n->number()); return v; }
        if (auto* n = dynamic_cast<P::NameContext*>(a)) return lookup(a, n->ident()->getText());
        if (auto* n = dynamic_cast<P::ParenContext*>(a)) return expr(n->expr(), hint);
        if (auto* n = dynamic_cast<P::LiteralContext*>(a)) return literal(n, hint);
        if (auto* n = dynamic_cast<P::MathFnContext*>(a)) {
            Val x = tensorArg(a, atom(n->atom(), nullptr), "function"); auto* f = n->fn();
            return make(f->LN() ? "Log" : f->LOG2() ? "Log2" : f->LOG10() ? "Log10" : "Tanh", {x.node}, {}, x.labels, hint);
        }
        if (auto* n = dynamic_cast<P::SqrtContext*>(a)) {
            Val x = n->atom() ? atom(n->atom(), nullptr) : expr(n->expr(), nullptr);
            if (x.scalar) { x.s = std::sqrt(x.s); return x; }
            return make("Sqrt", {x.node}, {}, x.labels, hint);
        }
        if (auto* n = dynamic_cast<P::AbsContext*>(a)) {
            Val x = expr(n->expr(), nullptr); if (x.scalar) { x.s = std::fabs(x.s); return x; }
            return make("Abs", {x.node}, {}, x.labels, hint);
        }
        if (auto* n = dynamic_cast<P::ClipBracketContext*>(a)) {
            Val x = tensorArg(a, expr(n->expr(), nullptr), "clip");
            return make("Clip", {x.node}, {{"min_val", snum(n->signedNum(0))}, {"max_val", snum(n->signedNum(1))}}, x.labels, hint);
        }
        return call(dynamic_cast<P::CallContext*>(a), hint);
    }
    // Name(T1,...,Tn; param=value, ...): any catalogue operator, its parameters checked against the catalogue
    Val call(P::CallContext* c, const std::string* hint) {
        std::string nm = c->ident()->getText();
        if (auto d = env_.find(nm); d != env_.end() && !by_name_.count(nm)) {       // `W (x + y)`: a declared tensor followed by a parenthesis is a product
            auto* ca = c->callArgs();
            if (!ca || !ca->exprList() || ca->paramList() || ca->exprList()->expr().size() != 1) fail(c, std::format("'{}' is a tensor, not an operator", nm));
            std::vector<Val> f{lookup(c, nm), expr(ca->exprList()->expr(0), nullptr)};
            return combine(c, std::move(f), hint, {});
        }
        static const std::map<std::string, std::string> alias = {{"σ", "Sigmoid"}, {"sigma", "Sigmoid"}, {"sigmoid", "Sigmoid"}, {"exp", "Exp"}, {"abs", "Abs"}, {"sqrt", "Sqrt"}, {"relu", "ReLU"}, {"softmax", "Softmax"}};
        if (!by_name_.count(nm)) if (auto k = alias.find(nm); k != alias.end()) nm = k->second;
        auto e = by_name_.find(nm);
        if (e == by_name_.end() || e->second.kind != CatalogKind::Operator) fail(c, std::format("unknown operator '{}'", nm));
        const CatalogEntry& ent = e->second;
        std::vector<Val> args; OpParams params; std::set<std::string> given;
        if (auto* ca = c->callArgs()) {
            if (ca->exprList()) for (auto* x : ca->exprList()->expr()) args.push_back(tensorArg(c, expr(x, nullptr), "argument"));
            if (ca->paramList()) for (auto* pr : ca->paramList()->param()) {
                const std::string pn = pr->name->getText(); auto pi = std::find_if(ent.params.begin(), ent.params.end(), [&](const ParamInfo& q) { return q.name == pn; });
                if (pi == ent.params.end()) fail(pr, std::format("{} has no parameter '{}'", ent.name, pn));
                given.insert(pn); params.set(pn, param_value(pr, *pi, pr->paramValue()));
            }
        }
        for (auto& pi : ent.params) if (pi.required && !given.count(pi.name)) fail(c, std::format("{}: the parameter '{}' is required", ent.name, pi.name));
        if (args.empty()) fail(c, std::format("{} needs at least one tensor argument", ent.name));
        std::vector<std::optional<std::size_t>> ranks; for (auto& v : args) ranks.push_back(v.labels ? std::optional(v.labels->size()) : std::nullopt);
        std::optional<Labels> labels;
        if (auto r = rank_after(ent.name, params, ranks)) labels = Labels(*r);
        if (args.size() == 1 && unary_elementwise(ent.name)) labels = args[0].labels;          // the same axes, with their names
        return make(ent.name, nodes_of(args), params, labels, hint);
    }
    double named_number(antlr4::ParserRuleContext* at, const std::string& n) {      // a number, the size of an axis, or a constant of one cell
        if (auto e = env_.find(n); e != env_.end()) {
            if (e->second.scalar) return e->second.s;
            if (auto k = consts_.find(e->second.node); k != consts_.end() && k->second.cells.size() == 1) return k->second.cells[0];
        } else if (auto d = dims_.find(n); d != dims_.end()) return static_cast<double>(d->second);
        fail(at, std::format("'{}' is not a number known here", n));
    }
    ParamValue param_value(antlr4::ParserRuleContext* at, const ParamInfo& pi, P::ParamValueContext* v) {
        auto check_choice = [&](const std::string& s) {
            if (pi.choices.empty()) return s;
            for (auto& ch : pi.choices) if (ch.size() == s.size() && std::equal(ch.begin(), ch.end(), s.begin(), [](char a, char b) { return std::tolower(a) == std::tolower(b); })) return s;
            fail(at, std::format("'{}' is not a choice of {} ({})", s, pi.name, [&] { std::string j; for (auto& ch : pi.choices) j += (j.empty() ? "" : ", ") + ch; return j; }()));
        };
        switch (pi.type) {
            case ParamType::Text:
                if (v->STRING()) { std::string t = v->STRING()->getText(); return check_choice(t.substr(1, t.size() - 2)); }
                if (v->paramName()) return check_choice(v->paramName()->getText());
                if (v->cmpOp()) return check_choice(v->cmpOp()->getText());
                fail(at, std::format("{} expects text", pi.name));
            case ParamType::Float: if (v->signedNum()) return snum(v->signedNum()); if (v->paramName()) return named_number(at, v->paramName()->getText()); fail(at, std::format("{} expects a number", pi.name));
            case ParamType::Int: if (v->signedNum()) return static_cast<std::int64_t>(snum(v->signedNum())); if (v->paramName()) return static_cast<std::int64_t>(named_number(at, v->paramName()->getText())); fail(at, std::format("{} expects an integer", pi.name));
            case ParamType::Bool: if (v->TRUE()) return true; if (v->FALSE()) return false; fail(at, std::format("{} expects true or false", pi.name));
            case ParamType::IntList: {
                std::vector<std::int64_t> r;
                if (v->paramName()) {                                    // new_shape=s, with s a constant vector
                    const std::string n = v->paramName()->getText();
                    if (auto e = env_.find(n); e != env_.end() && !e->second.scalar) if (auto k = consts_.find(e->second.node); k != consts_.end()) { for (double x : k->second.cells) r.push_back(static_cast<std::int64_t>(x)); return r; }
                    fail(at, std::format("{}: '{}' is not a vector of numbers known here", pi.name, n));
                }
                if (v->signedNum() || v->STRING() || v->TRUE() || v->FALSE() || v->cmpOp()) fail(at, std::format("{} expects a list", pi.name));
                for (auto* x : v->listItem()) r.push_back(static_cast<std::int64_t>(x->signedNum() ? snum(x->signedNum()) : named_number(at, x->paramName()->getText())));
                return r;
            }
        }
        fail(at, "unsupported parameter");
    }

    // ------------------------------------------------------------------------------------------------------------ out / training
    std::string tensor_name(P::IdentContext* id) {
        const std::string n = id->getText(); auto it = env_.find(n);
        if (it == env_.end()) undefined(id, n);
        if (it->second.scalar) fail(id, std::format("'{}' is a number, not a tensor", n));
        if (it->second.is_state) { auto p = producer_.find(n); if (p != producer_.end()) return p->second; }
        return it->second.node;
    }
    void outSec(P::OutSecContext* o) {
        statement_.clear();
        for (auto* it : o->outItem()) guard([&] {
            if (!it->tensorList()) { cfg_->outputs.push_back(tensor_name(it->ident())); return; }
            const std::string nm = it->paramName()->getText(); auto e = by_name_.find(nm);
            if (e == by_name_.end() || e->second.kind == CatalogKind::Operator) fail(it, std::format("'{}' is neither an optimizer nor a loss", nm));
            std::vector<std::string> ts; for (auto* id : it->tensorList()->ident()) ts.push_back(tensor_name(id));
            std::vector<std::pair<std::string, double>> ps;
            if (it->optParams()) for (auto* p : it->optParams()->optParam()) {
                const std::string pn = p->name->getText(); if (std::none_of(e->second.params.begin(), e->second.params.end(), [&](const ParamInfo& q) { return q.name == pn; })) fail(p, std::format("{} has no parameter '{}'", nm, pn));
                ps.emplace_back(pn, snum(p->signedNum()));
            }
            if (e->second.kind == CatalogKind::Optimizer) {
                if (it->DENSE() || it->COO() || it->STREAM()) fail(it, "dense / coo / stream is the input format of a loss, not of an optimizer");
                for (auto& n : ts) if (!op_named(n)) fail(it, std::format("{} minimises computed tensors: '{}' is declared, not computed", nm, n));
                OptimizerSpec s; s.type = nm; s.minimize = ts; if (it->id && it->id->getText() != nm) s.name = it->id->getText();
                if (std::any_of(cfg_->optimizers.begin(), cfg_->optimizers.end(), [&](const OptimizerSpec& o) { return o.id() == s.id(); })) fail(it, it->id ? std::format("an optimizer called '{}' already exists", s.id()) : std::format("a second {0} needs a name of its own: `slow := {0}(...)`", nm)); for (auto& [k, v] : ps) set_param(s.params, k, v);
                cfg_->optimizers.push_back(s);
            } else {
                if (it->id) fail(it, "only an optimizer has a name of its own here; a loss is identified by its prediction");
                LossSpec l; l.node = ts[0]; l.type = nm; if (ts.size() > 1) l.target = ts[1];
                if (ts.size() > 2) fail(it, "a loss takes a prediction and, optionally, a target");
                for (auto& [k, v] : ps) l.params.set(k, v);
                if (it->DENSE()) l.input = loss_coo::LossInput::Dense; else if (it->COO()) l.input = loss_coo::LossInput::Coo; else if (it->STREAM()) l.input = loss_coo::LossInput::Stream;
                cfg_->losses.push_back(l);
            }
        });
        if (cfg_->optimizers.size() > 1)                       // with several optimizers every loss must say who minimises it
            for (auto& l : cfg_->losses)
                if (std::none_of(cfg_->optimizers.begin(), cfg_->optimizers.end(), [&](const OptimizerSpec& s) { return std::find(s.minimize.begin(), s.minimize.end(), l.node) != s.minimize.end(); }))
                    guard([&] { statement_ = l.node; fail(o, std::format("no optimizer minimises '{}', the prediction of the loss {}: name it in one of them", l.node, l.type)); });
    }
    bool in_cycle(const std::string& n) const {   // computed in the loop: it depends on a state and a producer depends on it
        auto reaches = [&](const std::string& from, auto&& goal) {      // walks the inputs
            std::set<std::string> seen; std::vector<std::string> todo{from};
            while (!todo.empty()) { auto x = todo.back(); todo.pop_back(); if (!seen.insert(x).second) continue; if (goal(x)) return true; if (auto* o = op_named(x)) todo.insert(todo.end(), o->inputs.begin(), o->inputs.end()); }
            return false;
        };
        return op_named(n) && reaches(n, [&](const std::string& x) { return std::any_of(cfg_->states.begin(), cfg_->states.end(), [&](const StateSpec& s) { return s.name == x; }); })
            && std::any_of(cfg_->feedbacks.begin(), cfg_->feedbacks.end(), [&](const FeedbackSpec& f) { return reaches(f.producer, [&](const std::string& x) { return x == n; }); });
    }
    static double grad_value(P::GradValueContext* g) { return (g->OFF() || g->INF()) ? std::numeric_limits<double>::infinity() : num(g->number()); }
    void training(P::TrainingSecContext* t) {
        auto ints = t->INT(); auto steps = t->STEPS(); size_t k = 0;
        // order of appearance: `N steps`, then `logging every N steps`
        const bool has_steps = steps.size() >= 1 && (!t->LOGGING() ? !ints.empty() : ints.size() == 2);
        if (has_steps) cfg_->training.steps = std::stoull(ints[k++]->getText());
        if (t->LOGGING()) cfg_->training.log_every = std::stoull(ints[k++]->getText());
        if (t->MAX()) cfg_->training.max_norm = num(t->number());
        if (auto* g = t->gradClip()) {
            GradClip gc; auto vals = g->gradValue();
            size_t i = 0; if (g->CONTRIBUTION()) gc.contribution = grad_value(vals[i++]); if (g->NODE()) gc.node = grad_value(vals[i++]);
            cfg_->grad_clip = gc;
        }
        if (t->trackSec()) for (auto* id : t->trackSec()->tensorList()->ident()) guard([&] {
            const std::string n = tensor_name(id); cfg_->tracked.push_back(n);
            if (cfg_->loop && cfg_->loop->mode == LoopMode::Recurrence && in_cycle(n)) cfg_->record.push_back(n);      // a tensor of a recurrence is kept at every step
        });
    }
};

struct Collect : antlr4::BaseErrorListener {
    std::vector<Diagnostic>& out;
    explicit Collect(std::vector<Diagnostic>& o) : out(o) {}
    void syntaxError(antlr4::Recognizer*, antlr4::Token* tok, size_t line, size_t col, const std::string& msg, std::exception_ptr) override {
        const bool sub = tok && tok->getText() == "_";
        out.push_back({static_cast<int>(line), static_cast<int>(col), sub ? "a name cannot contain '_': write variablesLikeThis ('_' only starts a subscript, as in Σ_j)" : msg, ""});
    }
};

}  // namespace

namespace {
// \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} -> [ 1 , 2 ; 3 , 4 ], in place: every character keeps its line and column
std::string latex_matrices(std::string_view source) {
    std::string s(source);
    for (std::size_t at = 0; (at = s.find("\\begin{", at)) != std::string::npos; ++at) {
        const auto close = s.find('}', at); if (close == std::string::npos) break;
        const std::string env = s.substr(at + 7, close - at - 7);
        if (env != "matrix" && env != "bmatrix" && env != "pmatrix" && env != "Bmatrix" && env != "vmatrix") continue;
        const std::string tail = "\\end{" + env + "}"; const auto end = s.find(tail, close); if (end == std::string::npos) continue;
        for (std::size_t i = at; i <= close; ++i) s[i] = ' ';
        s[at] = '[';
        for (std::size_t i = close + 1; i < end; ++i) {
            if (s[i] == '&') s[i] = ',';
            else if (s[i] == '\\' && i + 1 < end && s[i + 1] == '\\') {
                const bool last = s.find_first_not_of(" \t\r\n", i + 2) >= end;
                s[i] = last ? ' ' : ';'; s[i + 1] = ' '; ++i;
            }
        }
        for (std::size_t i = end; i < end + tail.size(); ++i) s[i] = ' ';
        s[end] = ']';
    }
    return s;
}
}  // namespace

Program compile(std::string_view source, const std::map<std::string, std::int64_t>& dims, Sizes when) {
    Program prog;
    antlr4::ANTLRInputStream input{latex_matrices(source)};
    Collect listener{prog.diagnostics};
    AGrEeLexer lexer(&input); lexer.removeErrorListeners(); lexer.addErrorListener(&listener);
    antlr4::CommonTokenStream tokens(&lexer);
    AGrEeParser parser(&tokens); parser.removeErrorListeners(); parser.addErrorListener(&listener);
    auto* tree = parser.program();
    if (!prog.diagnostics.empty()) return prog;
    std::set<std::string> written;
    for (auto* t : tokens.getTokens()) if (t->getType() == P::ID) written.insert(t->getText());
    Lowerer low(dims, when, prog, std::move(written));
    low.program(tree);
    prog.name = low.name_; low.cfg()->name = low.name_; low.cfg()->axes = dims;
    if (prog.diagnostics.empty()) prog.config = low.cfg();
    return prog;
}

}  // namespace logds::AGREE::lang
