// main.cpp - C++23 port of logds/main.py (same experiments) + YAML/IoC, checkpoint and .dot demos.
//
//   main                                  # the Python __main__ suite on the NumCpp backend
//   main --backend std|numcpp|torch       # same suite on another backend
//   main --config config/model.yaml       # graph + optimiser + training described in YAML, wired via IoC
//   main --config f.agree [--dim h=4 ...] [--data d.yaml]   # the same from a program; the values of the inputs come from the `data` section of a YAML file
//        ... --tensor X=x.npy --tensor A=a.csv --outputs DIR   # or from tensor files (tensor_file.hpp); the tensors named in `out:` are written to DIR as .npy
//        ... --save m.yaml                    # train and save the model;   ... --resume m.yaml --test   # its forward pass only
//   main --resume-demo [--backend ...]    # train / save / load / continue and prove it is bit-identical
//   main --no-progress                    # never draw the indicators progress bar (plain log lines instead)
#include <fstream>
#include <iostream>

#include "logds/AGREE/grad_engine/config.hpp"
#ifdef LOGDS_LANG
#include "logds/AGREE/language/program.hpp"
#endif

using namespace logds::AGREE;

template <class A>
std::shared_ptr<const LossFunction<A>> make_loss(const std::string& name, const LossParams& p = {}) {
    std::shared_ptr<const LossFunction<A>> l = LossRegistry<A>::instance().create(name, p);
    if (!l) throw std::invalid_argument("loss sconosciuta: " + name);
    return l;
}

// Python: the builder chain at the top of run_training_with_optimizer
template <class A>
std::unique_ptr<GradientTape<A>> build_training_tape(const std::shared_ptr<Backend<A>>& b) {
    TapeBuilder<A> builder(b);
    builder.register_input("X_Input", Shape{"B", 2})
        .register_parameter("K_Conv_Hidden", b->muls(b->randn({2, 3}, 42), 0.5))
        .register_parameter("W_Shared", b->muls(b->randn({3, 4}, 42), 0.5))
        .register_parameter("B_Shared", b->zeros({1, 4}))
        .register_parameter("W_Branch1_AND", b->muls(b->randn({4, 2}, 42), 0.5))
        .register_parameter("W_Branch1_OR", b->muls(b->randn({4, 2}, 42), 0.5))
        .register_parameter("W_Sigmoid", b->muls(b->randn({4, 2}, 42), 0.5))
        .register_parameter("W_Leaky", b->muls(b->randn({4, 2}, 42), 0.5))
        .register_parameter("Zero_Bias_2D", b->zeros({1, 2}), {.requires_grad = false});

    return builder
        .add_operation("Conv1D", "Conv_Hidden", {"X_Input", "K_Conv_Hidden"})
        .add_operation("Linear", "Shared_Linear", {"Conv_Hidden", "W_Shared", "B_Shared"}, {.parents = {"Conv_Hidden"}})
        .add_operation("Linear", "Linear_B1_AND", {"Shared_Linear", "W_Branch1_AND", "Zero_Bias_2D"}, {.parents = {"Shared_Linear"}})
        .add_operation("Linear", "Linear_B1_OR", {"Shared_Linear", "W_Branch1_OR", "Zero_Bias_2D"}, {.parents = {"Shared_Linear"}})
        .add_operation("LukasiewiczAnd", "Lukasiewicz_AND", {"Linear_B1_AND", "Linear_B1_AND"}, {.parents = {"Linear_B1_AND"}})
        .add_operation("LukasiewiczOr", "Lukasiewicz_OR", {"Linear_B1_OR", "Linear_B1_OR"}, {.parents = {"Linear_B1_OR"}})
        .add_operation("Linear", "Linear_Branch2", {"Shared_Linear", "W_Sigmoid", "Zero_Bias_2D"}, {.parents = {"Shared_Linear"}})
        .add_operation("Sigmoid", "Sigmoid_Output", {"Linear_Branch2"}, {.parents = {"Linear_Branch2"}})
        .add_operation("Linear", "Linear_Branch3", {"Shared_Linear", "W_Leaky", "Zero_Bias_2D"}, {.parents = {"Shared_Linear"}})
        .add_operation("LeakyReLU", "LeakyReLU_Output", {"Linear_Branch3"}, {.parents = {"Linear_Branch3"}, .params = {{"alpha", 0.01}}})
        .build();
}

template <class A>
struct TrainingData {
    A X, Y_and_kl, Y_or_kl, Y_sigmoid_mae, Y_leaky_mae;
    std::shared_ptr<const LossFunction<A>> kl = make_loss<A>("kl_divergence_logits"), mae = make_loss<A>("mae");
    explicit TrainingData(const Backend<A>& b)
        : X(b.array({{1.2, -0.5}, {0.5, 0.8}, {-0.1, 0.4}})),
          Y_and_kl(b.array({{0.8, 0.2}, {0.3, 0.7}, {0.5, 0.5}})),
          Y_or_kl(b.array({{0.6, 0.4}, {0.2, 0.8}, {0.9, 0.1}})),
          Y_sigmoid_mae(b.array({{0.7, 0.2}, {0.9, 0.1}, {0.3, 0.6}})),
          Y_leaky_mae(b.array({{0.1, 0.9}, {0.4, 0.4}, {0.8, 0.2}})) {}
};

// one optimisation step of the big model; returns the raw gradient norm
template <class A>
double training_step(GradientTape<A>& tape, Optimizer<A>& optimizer, const TrainingData<A>& d) {
    tape.forward({{"X_Input", d.X}});
    tape.add_loss("Lukasiewicz_AND", d.kl, d.Y_and_kl);
    tape.add_loss("Lukasiewicz_OR", d.kl, d.Y_or_kl);
    tape.add_loss("Sigmoid_Output", d.mae, d.Y_sigmoid_mae);
    tape.add_loss("LeakyReLU_Output", d.mae, d.Y_leaky_mae);
    tape.backward();
    return optimizer.clip_grad_and_step(0.5);
}

// Python: run_training_with_optimizer(backend, optimizer_type, **optimizer_kwargs)
template <class A>
void run_training_with_optimizer(const std::shared_ptr<Backend<A>>& b, const std::string& optimizer_type, const OptimizerParams& optimizer_params) {
    std::cout << "\n==================================================\n"
              << " GRAFO ESPLICITO GUIDATO DA STRINGHE E NOMI NODI: " << optimizer_type
              << "\n==================================================\n";
    TrainingData<A> data(*b);
    auto tape = build_training_tape<A>(b);
    tape->check_compliance_before_forward({{"X_Input", data.X}});
    tape->set_verbose(false);  // keep the progress bar clean
    auto optimizer = tape->create_optimizer(optimizer_type, optimizer_params);

    constexpr std::size_t kSteps = 10100;
    Progress bar(optimizer_type, kSteps);  // indicators replaces tqdm
    for (std::size_t step = 0; step < kSteps; ++step) {
        const double raw_norm = training_step(*tape, *optimizer, data);
        if (step % 2000 == 0 || step == kSteps - 1)
            bar.status(std::format("Step {:5d} | Norma L2: {:6.4f} | K_Conv Total Sum: {:.6f}", step, raw_norm,
                                   b->sum_all(tape->tensor("K_Conv_Hidden").data)));
        bar.tick();
    }
    bar.finish();
}

// Python: run_experiment(backend, optimizer_type)
template <class A>
void run_experiment(const std::shared_ptr<Backend<A>>& b, const std::string& optimizer_type) {
    std::cout << std::format("\n--- TEST EXPERIMENT CON OTTIMIZZATORE: {} ---\n", optimizer_type);

    A X_batch_data = b->array({{-2.0, -3.0}, {-1.5, -4.0}});
    A Y_target = b->array({{1.0, 1.0}, {1.0, 1.0}});
    auto mae = make_loss<A>("mae");

    TapeBuilder<A> builder(b);
    builder.register_input("X_Input", Shape{"B", 2})
        .register_parameter("W_Dormant", b->zeros({2, 2}))
        .register_parameter("B_Dormant", b->zeros({1, 2}));

    auto tape = builder
                    .add_operation("Linear", "Linear_Layer", {"X_Input", "W_Dormant", "B_Dormant"})
                    .add_operation("ReLU", "ReLU_Output", {"Linear_Layer"}, {.parents = {"Linear_Layer"}})
                    .build();
    tape->check_compliance_before_forward({{"X_Input", X_batch_data}});
    tape->set_verbose(false);

    std::unique_ptr<Optimizer<A>> optimizer;
    if (optimizer_type == "AdamW") optimizer = tape->create_optimizer("AdamW", {.lr = 0.1, .weight_decay = 0.0});
    else if (optimizer_type == "GradMax")
        optimizer = tape->create_optimizer("GradMax", {.lr = 0.1, .weight_decay = 0.0, .growth_rate = 0.2, .threshold = 1e-3});
    else throw std::invalid_argument("run_experiment: ottimizzatore non gestito: " + optimizer_type);

    auto& w_tensor = tape->tensor("W_Dormant");
    Progress bar(optimizer_type, 10);
    for (int step = 0; step < 10; ++step) {
        tape->forward({{"X_Input", X_batch_data}});
        tape->add_loss("ReLU_Output", mae, Y_target);
        tape->backward();
        (void)optimizer->clip_grad_and_step(0.5);
        const double total_mass = b->sum_all(b->clip(w_tensor.data, -100, 100));
        bar.status(std::format("Step {} | Massa Pesi W_Dormant: {:.6f} | Output Medio: {:.4f}", step, total_mass,
                               b->sum_all(tape->tensor("ReLU_Output").data)));
        bar.tick();
    }
    bar.finish();
}

// Save / load demo: N steps in one go  vs  N/2 + save + load + N/2
template <class A>
bool run_resume_demo(const std::shared_ptr<Backend<A>>& b, const std::string& ckpt, const std::string& dot_path) {
    constexpr int N = 400;
    TrainingData<A> data(*b);
    const OptimizerParams hp{.lr = 0.005, .weight_decay = 0.1};

    auto ref = build_training_tape<A>(b);
    ref->set_verbose(false);
    auto ref_opt = ref->create_optimizer("AdamW", hp);
    for (int s = 0; s < N; ++s) training_step(*ref, *ref_opt, data);

    auto a = build_training_tape<A>(b);
    a->set_verbose(false);
    auto a_opt = a->create_optimizer("AdamW", hp);
    for (int s = 0; s < N / 2; ++s) training_step(*a, *a_opt, data);
    save_checkpoint<A>(ckpt, *a, a_opt.get(), N / 2);
    std::ofstream(dot_path) << a->to_dot();
    std::cout << "Checkpoint: " << ckpt << "   Architettura .dot: " << dot_path << "\n";

    TapeBuilder<A> fresh(b);
    auto loaded = load_checkpoint<A>(ckpt, fresh, *b);
    loaded.tape->set_verbose(false);
    std::cout << std::format("Ripreso al passo {} con ottimizzatore {}\n", loaded.step, loaded.optimizer->type_name());
    for (std::size_t s = loaded.step; s < N; ++s) training_step(*loaded.tape, *loaded.optimizer, data);

    bool identical = true;
    for (const char* name : {"K_Conv_Hidden", "W_Shared", "B_Shared", "W_Branch1_AND", "W_Branch1_OR", "W_Sigmoid", "W_Leaky"})
        identical = identical && b->to_vector(ref->tensor(name).data) == b->to_vector(loaded.tape->tensor(name).data);
    // second path, Python's tape.load_checkpoint(): restore parameters + optimiser state INTO an existing tape
    auto inplace = build_training_tape<A>(b);
    inplace->set_verbose(false);
    auto inplace_opt = inplace->create_optimizer("AdamW", hp);
    const std::size_t resumed_at = restore_checkpoint<A>(ckpt, *inplace, inplace_opt.get());
    for (std::size_t s = resumed_at; s < N; ++s) training_step(*inplace, *inplace_opt, data);
    bool identical_inplace = true;
    for (const char* name : {"K_Conv_Hidden", "W_Shared", "B_Shared", "W_Branch1_AND", "W_Branch1_OR", "W_Sigmoid", "W_Leaky"})
        identical_inplace = identical_inplace && b->to_vector(ref->tensor(name).data) == b->to_vector(inplace->tensor(name).data);
    std::cout << "restore_checkpoint (in-place): " << (identical_inplace ? "IDENTICI (bit a bit)" : "DIVERSI") << "\n";
    identical = identical && identical_inplace;
    std::cout << std::format("K_Conv sum: continuo={:.9f}  ripreso={:.9f}  -> {}\n", b->sum_all(ref->tensor("K_Conv_Hidden").data),
                             b->sum_all(loaded.tape->tensor("K_Conv_Hidden").data), identical ? "IDENTICI (bit a bit)" : "DIVERSI");
    return identical;
}

struct Options {
    std::string backend = "std", config, resume_override, data, ckpt = "model.ckpt.yaml", dot = "model.dot";
    bool resume_demo = false;
    std::map<std::string, std::int64_t> dims;
    std::map<std::string, std::string> files;
    std::string outputs_dir, save;
    bool test = false;
};

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("manca il valore per " + a);
            return argv[++i];
        };
        if (a == "--backend") o.backend = next();
        else if (a == "--config") o.config = next();
        else if (a == "--data") o.data = next();
        else if (a == "--tensor") { const std::string d = next(); const auto e = d.find('='); if (e == std::string::npos) throw std::invalid_argument("--tensor nome=file"); o.files[d.substr(0, e)] = d.substr(e + 1); }
        else if (a == "--test") o.test = true;
        else if (a == "--save") o.save = next();
        else if (a == "--outputs") o.outputs_dir = next();
        else if (a == "--dim") { const std::string d = next(); const auto e = d.find('='); if (e == std::string::npos) throw std::invalid_argument("--dim nome=dimensione"); o.dims[d.substr(0, e)] = std::stoll(d.substr(e + 1)); }
        else if (a == "--resume") o.resume_override = next();
        else if (a == "--checkpoint") o.ckpt = next();
        else if (a == "--dot") o.dot = next();
        else if (a == "--resume-demo") o.resume_demo = true;
        else if (a == "--no-progress") Progress::set_enabled(false);
        else {
            std::cerr << "Uso: main [--backend " << available_backends()
                      << "] [--config f.yaml|f.agree] [--dim h=4] [--data d.yaml] [--tensor X=file] [--outputs DIR] [--save ckpt] [--test] [--resume ckpt] [--resume-demo] [--checkpoint f] [--dot f] [--no-progress]\n";
            return 2;
        }
    }
    try {
        std::shared_ptr<ModelConfig> cfg;
        if (!o.config.empty()) {
#ifdef LOGDS_LANG
            cfg = lang::load_model(o.config, o.dims, Sizes::WithTheData);
#else
            cfg = ModelConfig::from_file(o.config, Sizes::WithTheData);
#endif
            if (!o.data.empty()) for (auto& [k, v] : ModelConfig::from_file(o.data)->data) cfg->data[k] = v;
            for (auto& [k, v] : o.files) cfg->files[k] = v;
            if (!o.outputs_dir.empty()) cfg->outputs_dir = o.outputs_dir;
            if (!o.save.empty()) cfg->save = o.save;
            if (o.test) cfg->training.train = false;
            if (!o.resume_override.empty()) cfg->resume = o.resume_override;
            o.backend = cfg->backend;
        }
        int rc = 0;
        const bool ok = dispatch_backend(o.backend, [&]<class B>() {
            using A = typename B::tensor_type;
            if (cfg) {
                run_from_config<B>(cfg);
                return;
            }
            std::shared_ptr<Backend<A>> current_backend = std::make_shared<B>();
            if (o.resume_demo) {
                rc = run_resume_demo<A>(current_backend, o.ckpt, o.dot) ? 0 : 1;
                return;
            }
            run_training_with_optimizer<A>(current_backend, "AdamW", {.lr = 0.005, .weight_decay = 0.1});
            run_training_with_optimizer<A>(current_backend, "SGDMomentum", {.lr = 0.002, .weight_decay = 0.1, .momentum = 0.8});
            run_training_with_optimizer<A>(current_backend, "AdaGrad", {.lr = 0.01, .weight_decay = 0.1});
            run_experiment<A>(current_backend, "AdamW");
            run_experiment<A>(current_backend, "GradMax");
        });
        if (!ok) {
            std::cerr << "Backend '" << o.backend << "' non disponibile. Compilati: " << available_backends() << "\n";
            return 2;
        }
        return rc;
    } catch (const std::exception& e) {
        std::cerr << "Errore: " << e.what() << "\n";
        return 1;
    }
}
