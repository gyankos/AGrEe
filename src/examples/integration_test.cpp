// integration_test.cpp - port of integration_test.py: Stack -> ScalarAlgebra -> Aggregate(retained_axes) through transform().
// Runs on the std backend because the intermediate tensor is rank 3 (the NumCpp backend is 2-D only).
#include <iostream>

#include "logds/AGREE/grad_engine/config.hpp"

using namespace logds::AGREE;

#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "ASSERT FALLITA: " << msg << "\n"; return 1; } } while (0)

int main() {
    using A = typename StdBackend::tensor_type;
    std::cout << "==========================================================\n"
                 " AVVIO TEST DI INTEGRAZIONE: STACK, SCALAR ALGEBRA & REDUCE\n"
                 "==========================================================\n";
    auto b = std::make_shared<StdBackend>();
    A X_raw = b->array({{0.1, 0.7, 0.4, 0.9}, {0.3, 0.2, 0.8, 0.1}, {0.5, 0.6, 0.2, 0.7}});

    TapeBuilder<A> builder(b);
    builder.register_input("X_Input", Shape{"B", 4})
        .register_parameter("W1", b->muls(b->randn({4, 2}, 42), 0.5))
        .register_parameter("W2", b->muls(b->randn({4, 2}, 43), 0.5))
        .register_parameter("W3", b->muls(b->randn({4, 2}, 44), 0.5))
        .register_parameter("Bias_Shared", b->zeros({1, 2}));
    auto tape = builder
                    .add_operation("Linear", "Branch_1", {"X_Input", "W1", "Bias_Shared"})
                    .add_operation("Linear", "Branch_2", {"X_Input", "W2", "Bias_Shared"})
                    .add_operation("Linear", "Branch_3", {"X_Input", "W3", "Bias_Shared"})
                    .add_operation("Sigmoid", "Sig_1", {"Branch_1"}, {.parents = {"Branch_1"}})
                    .add_operation("Sigmoid", "Sig_2", {"Branch_2"}, {.parents = {"Branch_2"}})
                    .add_operation("Sigmoid", "Sig_3", {"Branch_3"}, {.parents = {"Branch_3"}})
                    .add_operation("Stack", "Stacked_Branches", {"Sig_1", "Sig_2", "Sig_3"}, {.parents = {"Sig_1", "Sig_2", "Sig_3"}, .params = {{"axis", 0}}})
                    .add_operation("ScalarAlgebra", "Logical_Complement", {"Stacked_Branches"},
                                   {.parents = {"Stacked_Branches"}, .params = {{"mode", "SUB"}, {"scalar", 1.0}, {"lhs", false}}})
                    .add_operation("Aggregate", "Final_Reduced_Score", {"Logical_Complement"},
                                   {.parents = {"Logical_Complement"}, .params = {{"mode", "SUM"}, {"retained_axes", std::vector<std::int64_t>{2}}}})
                    .build();

    std::cout << "\n[Fase 1] Esecuzione di `transform` (Innesco automatico del Compliance Check)...\n";
    std::map<std::string, A> preds;
    try {
        preds = tape->transform({{"X_Input", X_raw}});
        std::cout << "[SUCCESSO] Il Preprocessing Geometrico ha validato l'intera catena con successo.\n";
    } catch (const ShapeValidationError& e) {
        std::cout << "[FALLIMENTO] Errore imprevisto di validazione geometrica: " << e.what() << "\n";
        return 1;
    }

    std::cout << "\n[Fase 2] Verifica dell'isolamento dei canali di output...\n -> Nodi restituiti nell'ensemble finale:";
    for (auto& [k, _] : preds) std::cout << " " << k;
    std::cout << "\n";
    CHECK(preds.size() == 1, "il transform deve restituire solo i nodi foglia finali");
    CHECK(preds.begin()->first == "Final_Reduced_Score", "il nodo foglia non e' l'aggregazione terminale");
    std::cout << " -> Controllo Out-Degree superato: i nodi intermedi sono stati filtrati correttamente.\n";

    std::cout << "\n[Fase 3] Ispezione dei vettori fisici generati hardware-side...\n";
    const A& out = preds.at("Final_Reduced_Score");
    const auto shp = b->shape(out);
    std::cout << " -> Forma del tensore di output: " << repr(shp) << "\n -> Valori accumulati per canale di feature:";
    for (float v : b->to_vector(out)) std::cout << " " << v;
    std::cout << "\n";
    CHECK(shp.size() == 1 || (shp.size() == 2 && shp[0] == 1), "l'asse di riduzione non ha collassato correttamente l'ipervolume");
    CHECK(b->to_vector(out).size() == 2, "attesi 2 canali di feature");

    // Independent numeric cross-check: sum over (branch, sample) of 1 - sigmoid(X W_k)
    {
        std::vector<float> ref(2, 0.f);
        const auto xv = b->to_vector(X_raw);
        for (const char* w : {"W1", "W2", "W3"}) {
            const auto wv = b->to_vector(*tape->tensor(w).data);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 2; ++j) {
                    double z = 0;
                    for (int k = 0; k < 4; ++k) z += xv[i * 4 + k] * wv[k * 2 + j];
                    ref[j] += static_cast<float>(1.0 - 1.0 / (1.0 + std::exp(-z)));
                }
        }
        const auto got = b->to_vector(out);
        for (int j = 0; j < 2; ++j) CHECK(std::abs(got[j] - ref[j]) < 1e-4, std::format("canale {}: {} != {}", j, got[j], ref[j]));
        std::cout << " -> Riscontro numerico indipendente (formula chiusa): OK\n";
    }
    std::cout << "\n==========================================================\n INTEGRATION TEST COMPLETATO AL 100% CON SUCCESSO\n"
                 "==========================================================\n";
    return 0;
}
