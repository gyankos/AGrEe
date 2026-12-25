// program.hpp - the AGrEe program language: text (mathematical expressions) -> ModelConfig.
//
// compile() parses a program with the generated ANTLR parser (src/language/gen, from gui/language/AGrEe.g4) and lowers it to the same ModelConfig that a YAML file gives, so the
// whole pipeline (graph_loader, trainer, JIT, cycles) runs it unchanged. The mapping of every notation to a node is gui/language/NOTATION.md. Errors are diagnostics with
// line and column (never exceptions): the editor underlines them, the log tab lists them.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include "logds/AGREE/data/model_config.hpp"

namespace logds::AGREE::lang {

struct Diagnostic {
    int line = 0, column = 0;    // 1-based line, 0-based column (ANTLR convention)
    std::string message;
    std::string node;            // the tensor the failing statement defines ("" = none): what the graph editor highlights
};
struct Program {
    std::string name;
    std::shared_ptr<ModelConfig> config;        // null when there are errors
    std::vector<Diagnostic> diagnostics;
    std::map<std::string, int> lines;           // operation -> line of the statement it comes from (implicit nodes included)
    bool ok() const { return config != nullptr && diagnostics.empty(); }
};

// `dims`: the sizes of the named axes of parameters and states (`par: rand W [h,m]` needs h and m); an input may keep a symbolic axis (its size is bound with the data).
Program compile(std::string_view source, const std::map<std::string, std::int64_t>& dims = {}, Sizes sizes = Sizes::Now);

// The other direction: a configuration as a program. camel_names first renames every tensor to a name the language accepts (X_Input -> XInput; the YAML then uses the same names) and returns
// old -> new; to_program prints it. compile(to_program(c).source) is the same graph up to the numbering of the implicit nodes. What a program cannot say (backend, data, checkpoint, ordering-only
// parents) stays in the configuration: carry_over copies it from the configuration a program came from to the one it compiles to.
struct Emitted {
    std::string source;
    std::vector<std::string> warnings;          // what of the graph the text does not express
};
std::map<std::string, std::string> camel_names(ModelConfig& c);
// A YAML file has to name every operation; a program does not. fold_names makes implicit every operation that one other operation reads and nothing else mentions (loss, optimizer, output, tracked
// tensor), and calls the producer of a state after it, so that to_program writes `hs[t] := tanh(hs[t-1] W + Xs[t] U)` instead of one statement per node. Applied when a YAML file is opened; the
// graph is unchanged. Returns old -> new names.
std::map<std::string, std::string> fold_names(ModelConfig& c);
Emitted to_program(const ModelConfig& c);
void carry_over(const ModelConfig& from, ModelConfig& to);

// A model file of either kind: *.agree is a program, anything else YAML. Throws std::invalid_argument with the diagnostics of a program that does not compile.
std::shared_ptr<ModelConfig> load_model(const std::string& path, const std::map<std::string, std::int64_t>& dims = {}, Sizes sizes = Sizes::Now);

}  // namespace logds::AGREE::lang
