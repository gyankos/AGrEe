// FusedChainOp.hpp - one graph node that executes a small sub-DAG of ORIGINAL operators back to back.
//
// Why this design (and not a hand-written fused formula): the stabilisers of the library (clip of every gradient
// contribution to +-2, clip of every node gradient to +-5, safe_sigmoid, eps floors, ...) are part of the numerical
// contract. The chain therefore runs the very same operator objects, in the same order, with the same per-node gradient
// treatment as GradientTape::run_backward, so a fused tape is BIT-IDENTICAL to the un-fused one. What fusion buys is a
// smaller graph (fewer nodes to schedule, fewer arcs) and, above all, the ability to be the unit on which algebraic
// rewrites are applied (see FusedScalarAffineOp).
//
// Contract (guaranteed by JitCompiler): every member except the last ("exit") has ALL its data consumers inside the
// chain and at least one, so no intermediate result is needed anywhere else; the output tensor of the chain IS the
// output tensor of the exit operator, hence downstream nodes keep pointing at the same Tensor object.
#pragma once
#include <map>
#include <unordered_map>
#include <unordered_set>

#include "logds/AGREE/computation_graph/components/nodes/LinearOp.hpp"
#include "logds/AGREE/computation_graph/components/nodes/op_node.hpp"

namespace logds::AGREE {

template <class A>
class FusedChainOp final : public OpNode<A> {
public:
    using Base = OpNode<A>;
    using typename Base::BackendPtr;
    using typename Base::TensorPtr;
    using OpPtr = std::shared_ptr<OpNode<A>>;

    // `ops` in execution (topological) order; the last one is the exit.
    FusedChainOp(std::string name, std::vector<OpPtr> ops, BackendPtr backend)
        : Base(std::move(name), external_inputs(ops), std::move(backend), ops.back()->output_shape(), OpParams{{"components", describe(ops)}}),
          ops_(std::move(ops)),
          type_("Fused[" + describe(ops_) + "]") {
        this->output_ = ops_.back()->output();  // share the exit's output tensor with the downstream consumers
        // epilogue fusion candidate: Linear followed by an operator that reads exactly its output
        if (ops_.size() >= 2 && ops_[0]->type_name() == "Linear" && ops_[1]->inputs().size() == 1 && ops_[1]->inputs()[0].get() == ops_[0]->output().get())
            lin_ = dynamic_cast<LinearOp<A>*>(ops_[0].get());
        scratch_ok_ = lin_ && (ops_[1]->type_name() == "Sigmoid" || ops_[1]->type_name() == "Tanh");
    }

    std::string_view type_name() const override { return type_; }

    Shape infer_output_shape(const std::vector<Shape>& input_shapes) const override {
        std::unordered_map<const Tensor<A>*, Shape> known;
        for (std::size_t i = 0; i < this->inputs_.size(); ++i) known[this->inputs_[i].get()] = input_shapes.at(i);
        Shape last;
        for (auto& op : ops_) {
            std::vector<Shape> in;
            for (auto& t : op->inputs()) {
                auto it = known.find(t.get());
                in.push_back(it != known.end() ? it->second : t->shape_prototype);
            }
            last = op->infer_output_shape(in);
            known[op->output().get()] = last;
        }
        return last;
    }

    const TensorPtr& forward() override {
        std::size_t first = 0;
        if (lin_ && this->b().inplace() && !fuse_disabled() && epilogue_ok_) {  // GEMM, then act(pre + bias) in a single sweep (bit-identical to Linear.forward + act.forward)
            auto& b = this->b();
            bool done = false;
            if (scratch_ok_) {
                // Sigmoid / Tanh never read the pre-activation again (their backward uses the output only), so the GEMM result lives in a per-thread scratch
                // buffer shared by every chain of the same shape: the working set shrinks by one tensor per layer and stays hot in cache.
                const auto sx = b.shape(lin_->input_value(0)), sw = b.shape(lin_->input_value(1));
                thread_local std::map<std::pair<std::int64_t, std::int64_t>, A> pool;
                auto& slot = pool[{static_cast<std::int64_t>(sx[0]), static_cast<std::int64_t>(sw[1])}];
                A& pre = lin_->gemm_into(slot);
                done = ops_[1]->forward_fused_bias(pre, lin_->bias());
                if (done) { lin_->output()->scratch_shape = b.shape(pre); lin_->output()->release_data(); }
            } else {
                A& pre = lin_->gemm_only();
                done = ops_[1]->forward_fused_bias(pre, lin_->bias());
                if (!done) { lin_->add_bias(); first = 1; }
            }
            if (done) first = 2;
            else if (scratch_ok_) { epilogue_ok_ = false; first = 0; }  // no kernel on this backend: the plain path from now on (one repeated GEMM, once)
        }
        for (std::size_t k = first; k < ops_.size(); ++k) ops_[k]->forward();
        return this->output_;
    }

    // Same per-node procedure as GradientTape::run_backward (D23-corrected): the node gradient is the sum already
    // accumulated on the output tensor by the consumers, clipped to [-5, 5]. The exit receives `up` (already treated
    // by the tape for the fused node, which shares the exit's output tensor).
    void backward(const A& up) override {
        auto& b = this->b();
        for (std::size_t k = 0; k + 1 < ops_.size(); ++k) {
            auto& t = *ops_[k]->output();
            // the pre-activation of a scratch-epilogue chain holds no data (it lives in the shared scratch); its shape is the one of the next member's output
            const auto& nxt = *ops_[k + 1]->output();
            const A* shape_ref = t.has_data() ? &t.data : (scratch_ok_ && k == 0 && nxt.has_data() ? &nxt.data : nullptr);
            if (b.inplace() && t.has_grad() && shape_ref && b.shape(t.grad) == b.shape(*shape_ref)) t.grad_stale = true;  // keep the allocation, logically zero (first contribution overwrites)
            else t.drop_grad();                                                                                // only this call feeds them
        }
        for (std::size_t k = ops_.size(); k-- > 0;) {
            auto& op = ops_[k];
            if (k + 1 == ops_.size()) {
                op->backward(up);
                continue;
            }
            if (b.inplace()) {
                op->backward(op->output()->finish_grad(b, {}, this->clip_.node));
                continue;
            }
            const A& out = value_of(*op->output(), "output del nodo fuso");
            A current = b.zeros_like(out);
            if (op->output()->has_grad()) current = b.add(current, op->output()->grad);
            if (!std::isinf(this->clip_.node)) current = b.clip(current, -this->clip_.node, this->clip_.node);
            op->output()->set_grad(current);
            op->backward(current);
        }
    }

    void set_grad_clip(const GradClip& c) override {
        this->clip_ = c;
        for (auto& op : ops_) op->set_grad_clip(c);
    }
    std::vector<const OpNode<A>*> expanded() const override {
        std::vector<const OpNode<A>*> r;
        for (auto& op : ops_) r.push_back(op.get());
        return r;
    }
    std::vector<TensorPtr> internal_tensors() const override {
        std::vector<TensorPtr> r;
        for (std::size_t k = 0; k + 1 < ops_.size(); ++k) r.push_back(ops_[k]->output());
        return r;
    }
    const std::vector<OpPtr>& members() const { return ops_; }

private:
    static std::vector<TensorPtr> external_inputs(const std::vector<OpPtr>& ops) {
        std::unordered_set<const Tensor<A>*> internal;
        for (auto& op : ops) internal.insert(op->output().get());
        std::vector<TensorPtr> ext;
        std::unordered_set<const Tensor<A>*> seen;
        for (auto& op : ops)
            for (auto& t : op->inputs())
                if (!internal.contains(t.get()) && seen.insert(t.get()).second) ext.push_back(t);
        return ext;
    }
    static std::string describe(const std::vector<OpPtr>& ops) {
        std::string s;
        for (auto& op : ops) s += (s.empty() ? "" : "+") + std::string(op->type_name());
        return s;
    }

    static bool fuse_disabled() {
        static const bool off = [] { const char* v = std::getenv("LOGDS_NO_EPILOGUE"); return v && *v && *v != '0'; }();
        return off;
    }
    std::vector<OpPtr> ops_;
    LinearOp<A>* lin_ = nullptr;
    bool scratch_ok_ = false, epilogue_ok_ = true;
    std::string type_;
};

}  // namespace logds::AGREE
