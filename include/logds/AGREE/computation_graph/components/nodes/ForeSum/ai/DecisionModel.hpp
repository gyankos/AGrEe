// DecisionModel.hpp - the ONE process-wide object that owns the learned models of the decision (experts, student per direction, gateway per direction, boosted experts).
#pragma once
#include <memory>
#include <string>
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/model_common.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/experts.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/students.hpp"
namespace logds::AGREE::coo::routes::experts {
// The decision model: ONE process-wide instance that OWNS the experts and the student (unique_ptr), set up once at initialisation - before any query; the JIT pipeline initialises the infrastructure ahead of the queries,
// so loading is never part of a decision - and only read afterwards, by every auto node whatever its query. A read is a plain pointer load. Precondition: no auto node / pipeline runs while a model is (re)installed;
// between experiments the held model is simply replaced (the old one is destroyed), nobody uses it any more.
class Gateway;
struct GbmModel;   // gbm.hpp
class DecisionModel {
public:
    static DecisionModel& instance() noexcept;
    LoadError init(const std::string& experts_path, const std::string& student_path = "");   // load the experts and (optionally) the student; nothing is installed on an error
    LoadError load_experts(const std::string& path);
    LoadError load_gbm(const std::string& path);                                            // boosted experts (gbm.hpp); nothing is installed on an error
    void clear_gbm() noexcept;
    const GbmModel* gbm() const noexcept { return gb_.get(); }                              // nullptr: none installed
    // the student and the gateway exist PER DIRECTION (0 forward, 1 backward): two independent small models, trained on their own cases (a backward einsum is a different query from any forward one and the
    // two sets are not paired). A direction without its own model has none: it never borrows the other direction's.
    LoadError load_student(const std::string& path, int bwd = 0);
    void clear_experts() noexcept { e_.reset(); }
    void clear_student(int bwd = -1) noexcept { if (bwd < 0) { s_[0].reset(); s_[1].reset(); } else s_[bwd > 0].reset(); }   // -1: both
    const Model* experts() const noexcept { return e_.get(); }                               // nullptr: none installed
    const Student* student(int bwd = 0) const noexcept { return s_[bwd > 0].get(); }
    LoadError load_gateway(const std::string& path, int bwd = 0);
    void clear_gateway(int bwd = -1) noexcept;
    const Gateway* gateway(int bwd = 0) const noexcept { return g_[bwd > 0].get(); }                       // nullptr: none installed (gateway.hpp)
~DecisionModel();
private:
    DecisionModel();
    std::unique_ptr<Model> e_; std::unique_ptr<Student> s_[2]; std::unique_ptr<Gateway> g_[2]; std::unique_ptr<GbmModel> gb_;
};
}  // namespace logds::AGREE::coo::routes::experts
