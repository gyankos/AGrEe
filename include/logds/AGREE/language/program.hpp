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
};
struct Program {
    std::string name;
    std::shared_ptr<ModelConfig> config;        // null when there are errors
    std::vector<Diagnostic> diagnostics;
    bool ok() const { return config != nullptr && diagnostics.empty(); }
};

// `dims`: the sizes of the named axes of parameters and states (`par: rand W [h,m]` needs h and m); an input may keep a symbolic axis (its size is bound with the data).
Program compile(std::string_view source, const std::map<std::string, std::int64_t>& dims = {});

}  // namespace logds::AGREE::lang
