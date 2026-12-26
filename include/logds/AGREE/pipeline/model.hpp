// model.hpp - a model the way it is used: load, set the hyperparameters, fit, keep / load the weights, call. The same calls exist in Python (logds.AGREE, which binds these classes).
//
//     auto m = pipeline::load("model.agree", {.checkpoint_folder = "run1"});
//     m.hyperparameters["AdamW"]["lr"] = 0.01;                      // one group per optimizer (by name), "training", "loop" (cycles), and one per loss that has settings
//     auto trained = m.fit({{"X", x}, {"target", y}});              // x, y: dense or sparse std tensors; h and the other named sizes come from them
//     trained.save_weights("w.yaml");
//     auto again = m.load_weights("w.yaml");                        // checked against the model
//     const auto& w = trained.weights["W"];
//     auto out = trained({{"X", x}})["y"];                          // forward pass only
//
// Everything runs through the engine's own parts: ModelConfig (with TensorValue for dense / sparse values), GraphLoader (which binds the named sizes), run_from_config and the checkpoint format.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "logds/AGREE/computation_graph/operands/tensor.hpp"
#include "logds/AGREE/data/model_config.hpp"
#include "logds/AGREE/utilities/params.hpp"
#ifdef LOGDS_LANG
#include "logds/AGREE/language/program.hpp"
#endif

namespace logds::AGREE::pipeline {

using StdTensor = Tensor<NdVec>;                      // the std backend's tensor: a dense buffer, or a COO (layout == Coo)
using TensorPtr = std::shared_ptr<StdTensor>;
using Tensors = std::map<std::string, TensorPtr>;
using Sizes_ = std::map<std::string, std::int64_t>;   // values of named sizes (h, ...)
using Hyperparameters = std::map<std::string, std::map<std::string, ParamValue>>;

TensorPtr dense(const IntShape& shape, std::vector<float> cells);                                                   // row-major
TensorPtr sparse(const IntShape& shape, const std::vector<std::int64_t>& coords, const std::vector<float>& values);   // coords: one row of rank() numbers per value
TensorPtr load_tensor(const std::string& path, std::size_t rank = 2);      // .npy, sparse .dims/.vals/.keys, .csv (rank: of a .csv, which has no shape of its own)
IntShape shape_of(const StdTensor& t);
bool is_sparse(const StdTensor& t);
std::vector<float> cells_of(const StdTensor& t);                          // the dense cells of either form

// The trained parameters. weights["W"] is the tensor itself; a name the model does not have throws.
class Weights {
public:
    Weights() = default;
    explicit Weights(Tensors t) : t_(std::move(t)) {}
    const StdTensor& operator[](const std::string& name) const { return *at(name); }
    const TensorPtr& at(const std::string& name) const;
    std::vector<std::string> names() const { std::vector<std::string> r; for (auto& [n, _] : t_) r.push_back(n); return r; }
    const Tensors& all() const { return t_; }
private:
    Tensors t_;
};

// What a call returns: the tensors of `out:`; any other tensor of the graph is computed when it is asked for.
class Results {
public:
    Results(Tensors first, std::function<TensorPtr(const std::string&)> other) : t_(std::move(first)), other_(std::move(other)) {}
    TensorPtr operator[](const std::string& name) const;
    const Tensors& outputs() const { return t_; }
private:
    mutable Tensors t_;
    std::function<TensorPtr(const std::string&)> other_;
};

struct StepInfo {
    std::size_t step = 0;
    std::vector<std::pair<std::string, double>> losses;      // every declared loss, and every node an optimizer minimises directly
    std::vector<std::pair<std::string, double>> norms;       // gradient norm of every optimizer
    Tensors tracked;                                          // the tensors of `track:`
};
using Observer = std::function<bool(const StepInfo&)>;        // false ends the training after this step

struct Summary {
    std::size_t step = 0;                 // training steps done, those of a resumed checkpoint included
    bool stopped = false;
    double ms_per_step = 0;               // median
    std::map<std::string, std::map<std::string, std::string>> routes;      // per sum over products: the route chosen
    std::string log;
};

class Model;
class Fitted {
public:
    Weights weights;
    Summary summary;
    Results operator()(const Tensors& inputs, const Sizes_& sizes = {}) const;
    void save_weights(const std::string& path) const;
    std::vector<std::string> outputs() const;
private:
    friend class Model;
    std::shared_ptr<const ModelConfig> config_;       // as it was fitted: hyperparameters applied
    std::string engine_;
};

struct LoadOptions {
    std::string checkpoint_folder;            // fit writes the model being trained there, and continues from it when it holds one
    Hyperparameters hyperparameters;          // applied over the file's
    Sizes_ sizes;                             // named sizes that no tensor gives
    // How the model is run; both are the hyperparameters training.engine / training.jit and can be changed there later.
    std::string engine;                       // the algorithm of every EinsteinSum: "auto" (the learned route decision) or "legacy"; empty: $LOGDS_EINSUM, else auto. An operation's own `engine` parameter wins.
    std::optional<bool> jit;                  // compile the graph before running it (fit, the trained model, load_weights); default: yes
};

class Model {
public:
    explicit Model(std::shared_ptr<ModelConfig> config, LoadOptions options = {});
    Hyperparameters hyperparameters;          // read, set or change any time; used by the next fit
    void set(const std::string& name, const ParamValue& value);      // "steps", "lr" (every optimizer that has it), "AdamW.lr"

    Fitted fit(const Tensors& data, const Sizes_& sizes = {}, const Observer& observer = {}, const std::function<bool()>& interrupted = {}) const;
    Fitted load_weights(const std::string& path) const;     // a file of save_weights, a checkpoint file or a checkpoint folder

    void set_size(const std::string& name, std::int64_t value);       // a named size that no tensor gives
    std::vector<std::string> size_names() const;
    const ModelConfig& config() const { return *config_; }
    const std::string& checkpoint_folder() const { return folder_; }
    void set_events_file(const std::string& path) { events_ = path; }      // fit reports there what the editor's dashboard shows (ide_on_browser)

private:
    std::shared_ptr<ModelConfig> configured(const Sizes_& sizes) const;
    std::shared_ptr<ModelConfig> config_;
    std::string folder_, events_;
};

#ifdef LOGDS_LANG
// *.agree is a program, anything else YAML; named sizes may be left to the tensors. Link logds_lang.
inline Model load(const std::string& path, LoadOptions options = {}) {
    auto c = lang::load_model(path, options.sizes, Sizes::WithTheData);
    return Model(std::move(c), std::move(options));
}
#endif

// ---- the editor's live view of a model being fitted ----------------------------------------------------------------------------------------------------------------------------------------------
struct IdeOptions {
    std::string python;          // "": $PYTHON, else python3
    std::string server;          // "": $AGREE_GUI, else the source tree's gui/server.py
    std::string service;         // "": $AGREE_SERVICE, else the build's agree_service
    bool open = true;            // open a browser on the page
};
class Ide {
public:
    std::string url;
    void wait();                 // until the server ends (Ctrl-C): to keep the page up after the training
    void stop();
    long pid = -1;
};
// Serves the editor on http://ip:port with the dashboard of m.fit, live. The server ends with this process. Ports that browsers refuse (6665-6669, ...) are rejected.
Ide ide_on_browser(Model& m, const std::string& ip = "127.0.0.1", int port = 8765, IdeOptions options = {});

}  // namespace logds::AGREE::pipeline
