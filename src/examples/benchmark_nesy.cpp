// benchmark_nesy.cpp - port of benchmark_nesy.py (multi-clause neuro-symbolic benchmark).
//
//   benchmark_nesy [--backend numcpp|std|torch] [--no-progress]
//
// The data are generated with a bit-exact NumPy legacy RNG: np.random.seed(42); randn(256, 8); rand(256, 1) > 0.8.
// NOTE: the NeSy graph has real fan-out (Prob_Predicates feeds three Slice nodes, the atoms feed several clauses) and the
// loop calls transform() without zeroing gradients. The unmodified Python therefore reports different norms
// (DISCREPANCY[D23] graph backward over-count, D37 transform() not zeroing grads). With ONLY those two fixes applied to
// the Python code, its numbers equal these ones (classic 0.0001, NeSy 1.0460). See DISCREPANCIES.md.
#include <chrono>
#include <iostream>

#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/utilities/numpy_random.hpp"

using namespace logds::AGREE;

template <class A>
std::shared_ptr<const LossFunction<A>> make_loss(const std::string& name, const LossParams& p = {}) {
    std::shared_ptr<const LossFunction<A>> l = LossRegistry<A>::instance().create(name, p);
    if (!l) throw std::invalid_argument("loss sconosciuta: " + name);
    return l;
}

template <class B>
void run_synthetic_benchmark(const std::string& model_path) {
    using A = typename B::tensor_type;
    std::cout << "==========================================================\n"
                 "  AVVIO BENCHMARK SINTETICO MULTICLAUSOLA NEURO-SIMBOLICO  \n"
                 "==========================================================\n";
    auto b = std::make_shared<B>();

    constexpr std::int64_t num_samples = 256, feature_dim = 8;
    NumpyLegacyRandn rng;
    rng.seed(42);
    std::vector<float> xs(num_samples * feature_dim), ys(num_samples);
    for (auto& v : xs) v = static_cast<float>(rng.next());       // np.random.randn(256, 8) -> float32
    for (auto& v : ys) v = rng.uniform() > 0.8 ? 1.f : 0.f;       // (np.random.rand(256, 1) > 0.8)
    A X_data = b->from_vector(xs, {num_samples, feature_dim});
    A Y_target = b->from_vector(ys, {num_samples, 1});

    std::cout << std::format("Dataset generato: {} campioni con {} feature.\n", num_samples, feature_dim);
    std::cout << std::format("Densità dei target positivi (Anomalie): {:.2f}%\n\n", b->sum_all(Y_target) / num_samples * 100.0);

    // ---- graph 1: classic pipeline (Lion + Dice loss) ----
    TapeBuilder<A> builder_classic(b);
    builder_classic.register_input("X_Input", Shape{"B", feature_dim})
        .register_parameter("W_Hidden", b->muls(b->randn({feature_dim, 4}, 42), 0.1))
        .register_parameter("W_Output", b->muls(b->randn({4, 1}, 43), 0.1))
        .register_parameter("B_Hidden", b->zeros({1, 4}))
        .register_parameter("B_Output", b->zeros({1, 1}));
    auto tape_classic = builder_classic
                            .add_operation("Linear", "Hidden_Layer", {"X_Input", "W_Hidden", "B_Hidden"})
                            .add_operation("GELU", "GELU_Activation", {"Hidden_Layer"}, {.parents = {"Hidden_Layer"}})
                            .add_operation("Linear", "Output_Logits", {"GELU_Activation", "W_Output", "B_Output"}, {.parents = {"GELU_Activation"}})
                            .add_operation("Sigmoid", "Prob_Predictions", {"Output_Logits"}, {.parents = {"Output_Logits"}})
                            .build();
    tape_classic->set_verbose(false);
    auto optimizer_classic = tape_classic->create_optimizer("Lion", {.lr = 1e-3, .weight_decay = 0.01});

    // ---- graph 2: multi-clause NeSy pipeline (NSLion) ----
    TapeBuilder<A> builder_nesy(b);
    builder_nesy.register_input("X_Input", Shape{"B", feature_dim})
        .register_parameter("W_Shared", b->muls(b->randn({feature_dim, 3}, 44), 0.1))
        .register_parameter("B_Shared", b->zeros({1, 3}));
    auto slice = [](std::int64_t s) { return OpParams{{"dim", 1}, {"start", s}, {"end", s + 1}}; };
    auto tape_nesy = builder_nesy
                         .add_operation("Linear", "Logits_Base", {"X_Input", "W_Shared", "B_Shared"})
                         .add_operation("Sigmoid", "Prob_Predicates", {"Logits_Base"}, {.parents = {"Logits_Base"}})
                         .add_operation("Slice", "Atom_A", {"Prob_Predicates"}, {.parents = {"Prob_Predicates"}, .params = slice(0)})
                         .add_operation("Slice", "Atom_B", {"Prob_Predicates"}, {.parents = {"Prob_Predicates"}, .params = slice(1)})
                         .add_operation("Slice", "Atom_C", {"Prob_Predicates"}, {.parents = {"Prob_Predicates"}, .params = slice(2)})
                         .add_operation("FuzzyImplication", "Clause_1_Impl", {"Atom_A", "Atom_B"},
                                        {.parents = {"Atom_A", "Atom_B"}, .params = {{"mode", "Goedel"}}})
                         .add_operation("ProductAnd", "Clause_2_And", {"Atom_B", "Atom_C"}, {.parents = {"Atom_B", "Atom_C"}})
                         .add_operation("GoedelOr", "Clause_3_Or", {"Atom_A", "Atom_C"}, {.parents = {"Atom_A", "Atom_C"}})
                         .build();
    tape_nesy->set_verbose(false);
    auto optimizer_nesy = tape_nesy->create_optimizer("NSLion", {.lr = 5e-4, .weight_decay = 0.005});

    auto dice = make_loss<A>("dice_f1");
    auto semantic = make_loss<A>("semantic_consistency");
    auto hinge = make_loss<A>("fuzzy_hinge", {{"margin_threshold", 0.85}});

    constexpr int epochs = 100;
    using Clock = std::chrono::steady_clock;

    std::cout << "--- BENCHMARK 1: AVVIO RETE CLASSICA + LION + DICE LOSS ---\n";
    double norm = 0.0;
    auto t0 = Clock::now();
    for (int epoch = 0; epoch < epochs; ++epoch) {
        auto preds = tape_classic->transform({{"X_Input", X_data}});
        A loss_grad = dice->backward(preds.at("Prob_Predictions"), Y_target, *b);
        tape_classic->backward_with_external_grad("Prob_Predictions", loss_grad);
        norm = optimizer_classic->clip_grad_and_step(0.5);
    }
    const double classic_duration = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << std::format("Rete Classica completata in {:.4f} secondi.\nNorma finale dei gradienti stabili accumulati: {:.4f}\n\n", classic_duration, norm);

    std::cout << "--- BENCHMARK 2: AVVIO CIRCUITO NeSy MULTICLAUSOLA + NSLION ---\n";
    double norm_nesy = 0.0;
    t0 = Clock::now();
    for (int epoch = 0; epoch < epochs; ++epoch) {
        auto preds = tape_nesy->transform({{"X_Input", X_data}});
        std::map<std::string, A> pack{
            {"Clause_1_Impl", semantic->backward(preds.at("Clause_1_Impl"), std::nullopt, *b)},
            {"Clause_2_And", semantic->backward(preds.at("Clause_2_And"), std::nullopt, *b)},
            {"Clause_3_Or", hinge->backward(preds.at("Clause_3_Or"), std::nullopt, *b)},
        };
        tape_nesy->backward_with_multiple_external_grads(pack);
        norm_nesy = optimizer_nesy->clip_grad_and_step(0.25);
    }
    const double nesy_duration = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << std::format("Circuito NeSy Multiclausola completato in {:.4f} secondi.\nNorma finale dei gradienti logici cumulati: {:.4f}\n\n", nesy_duration, norm_nesy);

    // NaN guard (the Python text only claims it)
    for (auto* tp : {tape_classic.get(), tape_nesy.get()})
        for (auto& [name, t] : tp->state()->tracked)
            for (float v : b->to_vector(*t->data))
                if (!std::isfinite(v)) throw std::runtime_error("NaN/Inf nel parametro " + name);

    // ---- save the learned model and verify it cold (new revision of benchmark_nesy.py) ----
    // DISCREPANCY[D40]: in Python the "isolated instance" is `builder_nesy.build()`, which hands back the SAME parameter
    // tensors the trained tape owns, so copying the loaded weights onto them proves nothing (the assert can never fail).
    // Here the model is rebuilt from the file by a brand-new TapeBuilder that shares nothing with the trained tape.
    auto last = tape_nesy->transform({{"X_Input", X_data}});
    std::map<std::string, double> metrics{{"C1_mean", b->mean_all(last.at("Clause_1_Impl"))},
                                          {"C2_mean", b->mean_all(last.at("Clause_2_And"))},
                                          {"C3_mean", b->mean_all(last.at("Clause_3_Or"))}};
    save_learned_model<A>(model_path, *tape_nesy, epochs, metrics);
    std::cout << "\n[Verifica] Caricamento del modello salvato su un'istanza isolata...\n";
    TapeBuilder<A> cold(b);
    auto restored = load_learned_model<A>(model_path, cold, *b);
    restored.tape->set_verbose(false);
    auto reloaded = restored.tape->transform({{"X_Input", X_data}});
    double delta = 0.0, max_abs = 0.0;
    {
        const auto o = b->to_vector(last.at("Clause_1_Impl")), r = b->to_vector(reloaded.at("Clause_1_Impl"));
        for (std::size_t i = 0; i < o.size(); ++i) { delta += static_cast<double>(o[i]) - r[i]; max_abs = std::max(max_abs, std::abs(static_cast<double>(o[i]) - r[i])); }
    }
    std::cout << std::format(" -> Deviazione delle uscite logiche post-caricamento: {:.12f} (max |diff| = {:.3g})\n", delta, max_abs);
    if (std::abs(delta) >= 1e-10 || max_abs != 0.0) throw std::runtime_error("Errore critico: I pesi caricati non generano le stesse uscite!");
    std::cout << "[SUCCESSO] Il modello caricato è matematicamente identico al modello originale.\n\n";

    std::cout << "==========================================================\n"
                 "                 METRICHE DI CONVERGENZA                  \n"
                 "==========================================================\n";
    std::cout << std::format("Velocità Rete Classica (GELU + Lion):        {:.2f} epoche/sec\n", epochs / classic_duration);
    std::cout << std::format("Velocità Rete NeSy Multiclausola (NSLion):   {:.2f} epoche/sec\n", epochs / nesy_duration);
    std::cout << "\n[Analisi] Entrambe le architetture hanno completato l'addestramento senza generare NaN.\n"
                 "I canali paralleli confluiscono correttamente sui vettori condivisi a monte.\n"
                 "==========================================================\n";
}

int main(int argc, char** argv) {
    std::string backend = "numcpp", model_path = "modello_multiclausola_finale.yaml";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--model-out" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--no-progress") Progress::set_enabled(false);
    }
    try {
        if (!dispatch_backend(backend, [&]<class B>() { run_synthetic_benchmark<B>(model_path); })) {
            std::cerr << "Backend '" << backend << "' non disponibile. Compilati: " << available_backends() << "\n";
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << "Errore: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
