#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/DecisionModel.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/gateway.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/ai/experts/gbm.hpp"
#include <cmath>
#include <fstream>
#include <sstream>
namespace logds::AGREE::coo::routes::experts {
DecisionModel::DecisionModel() = default;
DecisionModel::~DecisionModel() = default;
void DecisionModel::clear_gateway(int bwd) noexcept { if (bwd < 0) { g_[0].reset(); g_[1].reset(); } else g_[bwd > 0].reset(); }
DecisionModel& DecisionModel::instance() noexcept { static DecisionModel d; return d; }
LoadError DecisionModel::load_gateway(const std::string& path, int bwd) { auto g = std::make_unique<Gateway>(); if (const LoadError e = g->load(path); e != LoadError::Ok) return e; g_[bwd > 0] = std::move(g); return LoadError::Ok; }
LoadError DecisionModel::load_gbm(const std::string& path) { auto m = std::make_unique<GbmModel>(); if (const LoadError e = m->load(path); e != LoadError::Ok) return e; gb_ = std::move(m); return LoadError::Ok; }
void DecisionModel::clear_gbm() noexcept { gb_.reset(); }
LoadError DecisionModel::load_experts(const std::string& path) { auto m = std::make_unique<Model>(); if (const LoadError e = m->load(path); e != LoadError::Ok) return e; e_ = std::move(m); return LoadError::Ok; }
LoadError DecisionModel::load_student(const std::string& path, int bwd) { auto s = std::make_unique<Student>(); if (const LoadError e = s->load(path); e != LoadError::Ok) return e; s_[bwd > 0] = std::move(s); return LoadError::Ok; }
LoadError DecisionModel::init(const std::string& experts_path, const std::string& student_path) {
    auto m = std::make_unique<Model>(); if (const LoadError e = m->load(experts_path); e != LoadError::Ok) return e;
    std::unique_ptr<Student> s; if (!student_path.empty()) { s = std::make_unique<Student>(); if (const LoadError e = s->load(student_path); e != LoadError::Ok) return e; }
    e_ = std::move(m); if (s) s_[0] = std::move(s); return LoadError::Ok;
}

}  // namespace logds::AGREE::coo::routes::experts
