// FusedScalarAffineOp.hpp - algebraic fusion of  [CellWiseSum] -> ScalarAlgebra -> ... -> ScalarAlgebra.
//
// A run of scalar operations (x + a, x - a, a - x, x * a) is an affine map  y = m*x + c  whatever its length, so the
// scalars are folded together ONCE, when the kernel is built: additions/subtractions are summed, multiplications are
// multiplied, and the two interact through  (m2*(m1*x + c1) + c2) = (m2*m1)*x + (m2*c1 + c2).
// An optional leading CellWiseSum is kept:  y = m * (x_1 + ... + x_n) + c.
// One pass over the data replaces 1 + k passes (and k temporaries).
//
// Forward differs from the un-fused chain only by float rounding (~1 ulp: the coefficients are composed in double).
//
// Backward reproduces the clipping of the un-fused chain EXACTLY. In the chain the gradient goes through k nodes and,
// at each of them, accumulate_grad clips the contribution to +-2 (after the first node it is therefore already <= 2,
// and the first node receives <= 5 from the per-node clip). A product of multipliers can only be folded into a single
// multiplication while no clip can fire in between, i.e. while  bound * |running product| <= 2; the moment it could
// exceed 2 the pending product is applied together with that step's clip. With multipliers of modulus <= 1 (the usual
// case) the whole backward is ONE multiply and ONE clip; with large scalars it degrades gracefully to a few.
#pragma once
#include <cmath>
#include <optional>
#include <cmath>

#include "logds/AGREE/computation_graph/components/nodes/ew_fused.hpp"
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

template <class A>
class FusedScalarAffineOp final : public OpNode<A> {
public:
    using Base = OpNode<A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;
    using OpPtr = std::shared_ptr<OpNode<A>>;

    // `head` is a CellWiseSum or null (the first scalar op then reads the external input directly);
    // `scalars` are ScalarAlgebra operators, in execution order, at least one.
    FusedScalarAffineOp(std::string name, OpPtr head, std::vector<OpPtr> scalars, BackendPtr backend)
        : Base(std::move(name), head ? head->inputs() : scalars.front()->inputs(), std::move(backend),
               scalars.back()->output_shape(), OpParams{}),
          head_(std::move(head)),
          scalars_(std::move(scalars)) {
        for (auto& op : scalars_) {
            const OpParams& p = op->effective_params();
            const std::string mode = p.get_string("mode", "MUL");
            const double s = p.get_double("scalar", 1.0);
            const bool lhs = p.get_bool("lhs", true);
            double step_m = 1.0, step_c = 0.0;
            if (mode == "ADD") step_c = s;
            else if (mode == "MUL") step_m = s;
            else if (lhs) step_c = -s;   // x - s
            else { step_m = -1.0; step_c = s; }  // s - x
            c_ = step_m * c_ + step_c;
            m_ *= step_m;
            multipliers_.push_back(step_m);
        }
        this->params_ = OpParams{{"components", describe()}, {"m", m_}, {"c", c_}};
        type_ = "FusedAffine[" + describe() + "]";
        this->output_ = scalars_.back()->output();
    }

    std::string_view type_name() const override { return type_; }
    double slope() const { return m_; }
    double offset() const { return c_; }

    Shape infer_output_shape(const std::vector<Shape>& s) const override {
        return head_ ? head_->infer_output_shape(s) : scalars_.front()->infer_output_shape(s);
    }

    const TensorPtr& forward() override {
        auto& b = this->b();
        if (b.inplace() && b.supports_unary()) {  // JIT: persistent output, one pass (a head sum is one block-wise pass followed by the in-place affine)
            auto& out_t = *this->output_;
            if (!head_) {
                b.affine_into(out_t.emit(), this->data_of(0), m_, c_);
                return this->output_;
            }
            std::vector<const A*> ins;
            for (std::size_t i = 0; i < this->inputs_.size(); ++i) ins.push_back(&this->data_of(i));
            if (ew::same_shape_raw(b, ins)) {
                ew::nary_forward(b, out_t.emit(), ins, /*product=*/false);
                if (m_ != 1.0) b.muls_(out_t.emit(), m_);
                if (c_ != 0.0) b.adds_(out_t.emit(), c_);
                return this->output_;
            }
        }
        // the first arithmetic step allocates, the following ones overwrite that temporary (rvalue overloads, in-place mode): no copy of input 0
        const A& first = this->data_of(0);
        A acc; bool have = false;
        for (std::size_t i = 1; i < this->inputs_.size(); ++i) { acc = have ? b.add(std::move(acc), this->data_of(i)) : b.add(first, this->data_of(i)); have = true; }
        if (m_ != 1.0) { acc = have ? b.muls(std::move(acc), m_) : b.muls(first, m_); have = true; }
        if (c_ != 0.0) { acc = have ? b.adds(std::move(acc), c_) : b.adds(first, c_); have = true; }
        this->output_->set_data(have ? std::move(acc) : first);
        return this->output_;
    }

    void backward(const A& up) override {
        bool needed = false;
        for (auto& t : this->inputs_) needed = needed || t->requires_grad;
        if (!needed) return;
        auto& b = this->b();
        const A* cur = &up;     // the upstream gradient is only copied when something has to be computed
        A own; bool has_own = false;
        auto scale = [&](double f) { own = has_own ? b.muls(std::move(own), f) : b.muls(*cur, f); has_own = true; };
        auto clip_to = [&](double c) {
            if (std::isinf(c)) return;  // clipping off: nothing to do (no pass over memory)
            own = has_own ? b.clip(std::move(own), -c, c) : b.clip(*cur, -c, c); has_own = true;
        };
        const double c2 = this->clip_.contribution;
        double pending = 1.0, bound = this->clip_.node;  // |up| <= node clip, done by the tape
        for (std::size_t k = multipliers_.size(); k-- > 0;) {
            const double next = pending * multipliers_[k];
            if (bound * std::abs(next) <= c2) {
                pending = next;  // no clip can fire at this step: fold it
            } else {
                if (!(pending == 1.0 && multipliers_[k] == 1.0)) scale(next);
                clip_to(c2);
                pending = 1.0;
                bound = c2;
            }
        }
        if (pending != 1.0 && !has_own && b.inplace() && b.supports_unary()) {  // JIT: grad (+)= clip(up * pending) in ONE pass per input, no temporary
            for (auto& t : this->inputs_) {
                if (!t->requires_grad || this->unary_backward_fast(unary_kind::scale, *t, up, nullptr, nullptr, pending)) continue;
                if (!has_own) { own = b.muls(up, pending); has_own = true; clip_to(c2); }
                this->accumulate_grad(*t, own);
            }
            return;
        }
        if (pending != 1.0) scale(pending);
        clip_to(c2);  // the contribution clip of accumulate_grad at the last (first-executed) node
        const A& g = has_own ? own : *cur;
        for (auto& t : this->inputs_)
            if (t->requires_grad) this->accumulate_grad(*t, g);
    }

    void set_grad_clip(const GradClip& c) override {
        this->clip_ = c;
        if (head_) head_->set_grad_clip(c);
        for (auto& op : scalars_) op->set_grad_clip(c);
    }
    std::vector<const OpNode<A>*> expanded() const override {
        std::vector<const OpNode<A>*> r;
        if (head_) r.push_back(head_.get());
        for (auto& op : scalars_) r.push_back(op.get());
        return r;
    }

private:
    std::string describe() const {
        std::string s = head_ ? std::string(head_->type_name()) : "";
        for (auto& op : scalars_) s += (s.empty() ? "" : "+") + std::string(op->type_name());
        return s;
    }

    OpPtr head_;
    std::vector<OpPtr> scalars_;
    std::vector<double> multipliers_;  // dy/dx of each scalar step, in execution order
    double m_ = 1.0, c_ = 0.0;
    std::string type_;
};

}  // namespace logds::AGREE
