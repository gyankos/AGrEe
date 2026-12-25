// model_config.hpp - plain-data description of an experiment, loaded from YAML (non-template, see src/model_config.cpp).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_coo.hpp"
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "logds/AGREE/data/loop_types.hpp"
#include "logds/AGREE/grad_engine/grad_clip.hpp"
#include "logds/AGREE/utilities/params.hpp"
#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

namespace logds::AGREE {

struct InputSpec {
    std::string name;
    Shape shape;   // sequence: the shape of ONE step
    InputKind kind = InputKind::Static;   // YAML `kind: static | sequence`
    bool requires_grad = false;           // sequence only: the gradient w.r.t. the whole sequence
};
struct InitSpec {
    std::string type = "zeros";  // zeros | randn
    std::optional<std::uint32_t> seed;
    double scale = 1.0;
};
struct ParamSpec {
    std::string name;
    IntShape shape;
    InitSpec init;
    bool requires_grad = true;
};
// cycles (graph_state.hpp): a state is read like an input and refilled from a producer's output of an earlier iteration / step
struct StateSpec {
    std::string name;
    IntShape shape;
    InitSpec init;   // its value at the first iteration / step
    bool requires_grad = false;   // the gradient w.r.t. the initial value (GradientTape::state_grad)
};
struct FeedbackSpec {
    std::string state, producer;
    int delay = -1;       // -1 = the mode of `loop`, 0 = fixed point, d >= 1 = the output of d steps ago (recurrence)
    int steps = -1;       // settings of the component this arc belongs to; -1 = those of `loop`
    double tol = -1;
    int max_iter = -1;
};
struct LoopConfig {
    LoopMode mode = LoopMode::FixedPoint;
    int steps = 1;            // recurrence; <= 0: the length of the sequence inputs
    double tol = 1e-6;
    int max_iter = 200;
    bool throw_if_not_converged = true;
    bool warm_start = false;  // fixed point: start from the previous solution
};
struct OpSpec {
    std::string type, name;
    std::vector<std::string> inputs, parents;
    OpParams params;  // any operator parameter (generic bag, validated by the operator itself)
};
struct LossSpec {
    std::string node, type;
    std::optional<std::string> target;  // absent for target-free losses (semantic_consistency, fuzzy_hinge)
    LossParams params;
    std::optional<loss_coo::LossInput> input;   // declared input format (YAML `input: dense|coo`, parsed once here); absent = the loss's own declaration
};
struct OptimizerSpec {
    std::string name = "AdamW";
    OptimizerParams params;
};
struct TrainingSpec {
    std::size_t steps = 100;
    std::size_t log_every = 0;
    double max_norm = 0.5;
    std::string watch;     // tensor whose sum is printed in the log line
    bool progress = true;  // draw an indicators progress bar (only on a TTY)
};

struct ModelConfig {
    std::string backend = "std";   // the optimised backend; numcpp stays selectable (`backend: numcpp`, --backend numcpp)
    std::vector<InputSpec> inputs;
    std::vector<ParamSpec> parameters;
    std::vector<StateSpec> states;
    std::vector<OpSpec> operations;
    std::vector<FeedbackSpec> feedbacks;
    std::optional<LoopConfig> loop;     // YAML `loop:` (absent = the defaults of LoopConfig)
    std::vector<std::string> record;    // nodes whose output is kept at every step (recurrence)
    std::vector<LossSpec> losses;
    std::vector<std::string> minimize;   // program language `out: AdamW(loss)`: nodes whose value is minimised (the gradient of their sum is 1 at every cell)
    std::vector<std::string> outputs;    // program language `out: name`: tensors returned
    std::vector<std::string> tracked;    // program language `track:`: tensors whose values are logged across steps
    OptimizerSpec optimizer;
    TrainingSpec training;
    std::optional<GradClip> grad_clip;   // YAML `grad_clip`: absent = the tape's default policy (GradClip{}: contribution 2, node 5)
    std::map<std::string, std::vector<std::vector<double>>> data;  // named matrices (inputs and targets)
    std::string save, resume, dot;

    static std::shared_ptr<ModelConfig> from_file(const std::string& path);
};

}  // namespace logds::AGREE
