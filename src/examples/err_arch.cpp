// err_arch.cpp - port of err_arch.py (the file is absent from the newest zip; kept as a negative test).
// A deliberately wrong architecture must be rejected at topology-building time, before any training.
#include <iostream>

#include "logds/AGREE/grad_engine/config.hpp"

using namespace logds::AGREE;

template <class A>
int run(const std::shared_ptr<Backend<A>>& b) {
    std::cout << "--- TENTATIVO DI COMPILAZIONE ARCHITETTURA ERRATA ---\n";
    TapeBuilder<A> builder(b);
    builder.register_input("X_Input", Shape{3, 2})
        .register_parameter("W_Incompatible", b->randn({99, 4}, std::nullopt))  // expects 99 features, the input has 2
        .register_parameter("B_Shared", b->zeros({1, 4}));
    try {
        auto tape = builder.add_operation("Linear", "Linear_Layer_Errato", {"X_Input", "W_Incompatible", "B_Shared"}).build();
        std::cout << "[ERRORE] l'architettura errata e' stata accettata!\n";
        return 1;
    } catch (const ShapeValidationError& e) {
        std::cout << "\n[SUCCESSO] Catturato un errore geometrico prima del training!\nMessaggio d'errore: " << e.what() << "\n";
        return 0;
    }
}

int main() {
    using A = typename NumCppBackend::tensor_type;
    return run<A>(std::make_shared<NumCppBackend>());
}
