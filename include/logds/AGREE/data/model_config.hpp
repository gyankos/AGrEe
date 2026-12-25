// model_config.hpp - plain-data description of an experiment, loaded from YAML (non-template, see src/model_config.cpp).
#pragma once
#include "logds/AGREE/computation_graph/components/losses/loss_coo.hpp"
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "logds/AGREE/data/loop_types.hpp"
#include "logds/AGREE/data/tensor_file.hpp"
#include "logds/AGREE/grad_engine/grad_clip.hpp"
#include "logds/AGREE/utilities/params.hpp"
#include "logds/AGREE/computation_graph/operands/structures/shape.hpp"

namespace logds::AGREE {

struct InputSpec {
    std::string name;
    Shape shape;   // sequence: the shape of ONE step
    InputKind kind = InputKind::Static;   // YAML `kind: static | sequence`
    bool requires_grad = false;           // sequence only: the gradient w.r.t. the whole sequence
    Shape declared;                       // the shape as written, with the axis names that `axes` gives a size to (empty: `shape` is what was written)
};
struct InitSpec {
    std::string type = "zeros";  // zeros | randn
    std::optional<std::uint32_t> seed;
    double scale = 1.0;
};
struct ParamSpec {
    std::string name;
    IntShape shape;
    InitSpec init;                 // unless `data` has values under this name: these are then its initial value (how a constant tensor gets its cells)
    bool requires_grad = true;
    Shape declared;                // see InputSpec
};
// cycles (graph_state.hpp): a state is read like an input and refilled from a producer's output of an earlier iteration / step
struct StateSpec {
    std::string name;
    IntShape shape;
    InitSpec init;   // its value at the first iteration / step
    bool requires_grad = false;   // the gradient w.r.t. the initial value (GradientTape::state_grad)
    Shape declared;               // see InputSpec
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
// One optimizer. `name` identifies it (two AdamW with different settings are two optimizers), `type` is its update rule; an optimizer without a name of its own is called by its type.
// `minimize` names the nodes it minimises: a node with a declared loss (LossSpec) is minimised through that loss, any other node directly (its value; dL/dnode = 1 at every cell).
// Several optimizers: each has its own backward pass from its own nodes and updates the parameters these depend on; all the gradients are taken at the same point (before any update).
// Empty `minimize` (only with a single optimizer): every declared loss.
struct OptimizerSpec {
    std::string type = "AdamW";
    OptimizerParams params;
    std::vector<std::string> minimize;
    std::string name;
    const std::string& id() const { return name.empty() ? type : name; }
};
struct TrainingSpec {
    std::size_t steps = 100;
    std::size_t log_every = 0;
    double max_norm = 0.5;
    std::string watch;     // tensor whose sum is printed in the log line
    bool progress = true;  // draw an indicators progress bar (only on a TTY)
    bool train = true;     // false: only the forward pass (testing), with the parameters of `resume` when given: no loss gradient, no optimizer, no parameter changes
    std::size_t save_every = 0;   // YAML `checkpoint: {save, every}`: the model being trained is written to `save` every so many steps (and at the end)
    bool jit = false;      // run the graph the JIT compiled (the nodes named by losses, optimizers, outputs, track and watch are never fused away)
};

// A named size of a parameter or state that `axes` does not give. Now: an error when the model is read. WithTheData: the name is kept (size 0 meanwhile) and GraphLoader binds it from the tensors that are loaded.
enum class Sizes { Now, WithTheData };

struct ModelConfig {
    std::string name;              // YAML `name`, program `program NAME:`
    std::string backend = "std";   // the optimised backend; numcpp stays selectable (`backend: numcpp`, --backend numcpp)
    std::map<std::string, std::int64_t> axes;   // YAML `axes: {h: 4}`: sizes of named axes, usable in every shape; an input may also have an axis without a size (a batch)
    std::vector<InputSpec> inputs;
    std::vector<ParamSpec> parameters;
    std::vector<StateSpec> states;
    std::vector<OpSpec> operations;
    std::vector<FeedbackSpec> feedbacks;
    std::optional<LoopConfig> loop;     // YAML `loop:` (absent = the defaults of LoopConfig)
    std::vector<std::string> record;    // nodes whose output is kept at every step (recurrence)
    std::vector<LossSpec> losses;
    std::vector<std::string> outputs;    // YAML `outputs`, program `out: name`: the tensors a run returns: ANY tensor of the graph, not only the nodes nobody reads
    std::vector<std::string> tracked;    // YAML `track`, program `track:`: tensors whose values are logged across steps
    std::vector<OptimizerSpec> optimizers;   // YAML `optimizer: {...}` (one) or `optimizers: [...]`, each {name: slow, type: AdamW, params, minimize} (or {name: AdamW}: the type is the name); the names are distinct; none and no loss = a forward-only model
    TrainingSpec training;
    std::optional<GradClip> grad_clip;   // YAML `grad_clip`: absent = the tape's default policy (GradClip{}: contribution 2, node 5)
    std::map<std::string, std::vector<std::vector<double>>> data;  // named matrices (inputs and targets)
    // Where the cells of an input (or the first values of a parameter / state) come from, first match wins: `tensors` (given by the calling program), `files` (read when the model is loaded into a
    // tape), `data` (written in the YAML), and for parameters and states `init`.
    std::map<std::string, TensorValue> tensors;    // filled by a C++ caller: cfg->tensors["X"] = {.shape = {8, 2}, .dense = ...}
    std::map<std::string, std::string> files;      // YAML `tensors: {X: path}`: .npy, .csv or a sparse .dims/.vals/.keys set (tensor_file.hpp); relative to the YAML file
    std::string outputs_dir;                       // YAML `outputs_dir`: every tensor of `outputs` is also written there as NAME.npy
    std::string save, resume, dot;

    static std::shared_ptr<ModelConfig> from_file(const std::string& path, Sizes sizes = Sizes::Now);
    static std::shared_ptr<ModelConfig> from_yaml(const std::string& text, Sizes sizes = Sizes::Now);   // the text of a file (JSON is accepted: it is YAML)
    std::string to_yaml() const;   // the serialised model: from_yaml(to_yaml()) is the same configuration
    std::string to_json() const;   // the same keys and values as JSON (what the graph editor reads and sends back)
};

// A test (training.train = false) needs no target: the operations that read an input without values are left out - a loss written as an expression - with the losses and tracked tensors on them. Throws when an
// output needs such an input; does nothing when a cycle would be cut, or when every input has values.
void drop_unavailable(ModelConfig& c);

}  // namespace logds::AGREE
