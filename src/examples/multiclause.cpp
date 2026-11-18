// multiclause.cpp - port of multiclause.py: NeSy multi-clause graph trained with NSLion, indicators progress bar.
//
//   multiclause [--backend numcpp|std|torch] [--no-progress]
#include <chrono>
#include <iostream>

#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/utilities/numpy_random.hpp"

using namespace logds::AGREE;

template <class B>
int test_multiclausola_convergence() {
    using A = typename B::tensor_type;
    std::cout << "==========================================================\n"
                 "   AVVIO TEST: GRAFO NEURO-SIMBOLICO MULTICLAUSOLA (2026) \n"
                 "==========================================================\n";
    auto b = std::make_shared<B>();
    constexpr std::int64_t num_samples = 256, feature_dim = 8;
    constexpr std::size_t epochs = 100;

    NumpyLegacyRandn rng;  // np.random.seed(42); np.random.randn(256, 8)
    rng.seed(42);
    std::vector<float> xs(num_samples * feature_dim);
    for (auto& v : xs) v = static_cast<float>(rng.next());
    A X_data = b->from_vector(xs, {num_samples, feature_dim});
    std::cout << std::format("[INFO] Batch generato con successo: {} campioni, {} feature.\n\n", num_samples, feature_dim);

    TapeBuilder<A> builder(b);
    builder.register_input("X_Input", Shape{"B", feature_dim})
        .register_parameter("W_Shared", b->muls(b->randn({feature_dim, 3}, 42), 0.1))
        .register_parameter("B_Shared", b->zeros({1, 3}));
    auto slice = [](std::int64_t s) { return OpParams{{"dim", 1}, {"start", s}, {"end", s + 1}}; };
    auto tape = builder
                    .add_operation("Linear", "Logits_Base", {"X_Input", "W_Shared", "B_Shared"})
                    .add_operation("Sigmoid", "Prob_Predicates", {"Logits_Base"}, {.parents = {"Logits_Base"}})
                    .add_operation("Slice", "Atom_A", {"Prob_Predicates"}, {.parents = {"Prob_Predicates"}, .params = slice(0)})
                    .add_operation("Slice", "Atom_B", {"Prob_Predicates"}, {.parents = {"Prob_Predicates"}, .params = slice(1)})
                    .add_operation("Slice", "Atom_C", {"Prob_Predicates"}, {.parents = {"Prob_Predicates"}, .params = slice(2)})
                    .add_operation("FuzzyImplication", "Clause_1_Impl", {"Atom_A", "Atom_B"}, {.parents = {"Atom_A", "Atom_B"}, .params = {{"mode", "Goedel"}}})
                    .add_operation("ProductAnd", "Clause_2_And", {"Atom_B", "Atom_C"}, {.parents = {"Atom_B", "Atom_C"}})
                    .add_operation("GoedelOr", "Clause_3_Or", {"Atom_A", "Atom_C"}, {.parents = {"Atom_A", "Atom_C"}})
                    .build();
    tape->set_verbose(false);
    auto optimizer = tape->create_optimizer("NSLion", {.lr = 1e-3, .weight_decay = 0.005});

    std::shared_ptr<const LossFunction<A>> semantic = LossRegistry<A>::instance().create("semantic_consistency", {});
    std::shared_ptr<const LossFunction<A>> hinge = LossRegistry<A>::instance().create("fuzzy_hinge", {{"margin_threshold", 0.85}});

    double norma_gradiente = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    {
        Progress pbar("Training NeSy Multiclausola", epochs);
        for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
            auto outputs = tape->transform({{"X_Input", X_data}});
            const A& c1 = outputs.at("Clause_1_Impl");
            const A& c2 = outputs.at("Clause_2_And");
            const A& c3 = outputs.at("Clause_3_Or");
            std::map<std::string, A> pack{{"Clause_1_Impl", semantic->backward(c1, std::nullopt, *b)},
                                          {"Clause_2_And", semantic->backward(c2, std::nullopt, *b)},
                                          {"Clause_3_Or", hinge->backward(c3, std::nullopt, *b)}};
            tape->backward_with_multiple_external_grads(pack);
            norma_gradiente = optimizer->clip_grad_and_step(0.25);
            if (Progress::bar_visible() || epoch % 20 == 0 || epoch + 1 == epochs)
                pbar.status(std::format("C1_Impl={:.3f} C2_And={:.3f} C3_Or={:.3f} Grad_Norm={:.3f}", b->mean_all(c1), b->mean_all(c2),
                                        b->mean_all(c3), norma_gradiente));
            pbar.tick();
        }
    }
    const double duration = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::format("\n[SUCCESSO] Ottimizzazione completata in {:.4f} secondi ({:.2f} epoche/sec).\n", duration, epochs / duration);
    std::cout << "\n[Fase 3] Verifica di conformità matematica hardware-side...\n";
    if (std::isnan(norma_gradiente)) {
        std::cerr << "Rilevato NaN nella norma dei gradienti! La barriera epsilon o il clipping ha fallito.\n";
        return 1;
    }
    std::cout << " -> Controllo stabilità superato: Nessun NaN o Underflow rilevato nell'ipervolume dei logit.\n"
                 "==========================================================\n";
    return 0;
}

int main(int argc, char** argv) {
    std::string backend = "numcpp";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--no-progress") Progress::set_enabled(false);
    }
    int rc = 0;
    try {
        if (!dispatch_backend(backend, [&]<class B>() { rc = test_multiclausola_convergence<B>(); })) {
            std::cerr << "Backend '" << backend << "' non disponibile. Compilati: " << available_backends() << "\n";
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << "Errore: " << e.what() << "\n";
        return 1;
    }
    return rc;
}
