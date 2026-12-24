// dump_catalog - writes the catalog of everything the language can name (operators with aliases, parameters, defaults, closed choices; losses; optimizers) as JSON: the input of the editor's
// drop-down suggestions and of the operator palette. One source: the classes' own declarations, collected by the auto-registrars (utilities/catalog.hpp).
//   dump_catalog [out.json]
#include <fstream>
#include <iostream>
#include <magic_enum/magic_enum.hpp>
#include "logds/AGREE/grad_engine/config.hpp"
#include "logds/AGREE/utilities/catalog.hpp"
using namespace logds::AGREE;

static std::string esc(const std::string& s) {
    std::string o; for (unsigned char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += static_cast<char>(c); } else if (c < 0x20) o += ' '; else o += static_cast<char>(c); } return o;
}
static std::string type_name(ParamType t) { return t == ParamType::Float ? "float" : t == ParamType::Int ? "int" : t == ParamType::Bool ? "bool" : t == ParamType::Text ? "text" : "int_list"; }

int main(int argc, char** argv) {
    std::string out = "{\n \"schema\": \"agree.catalog/1\",\n \"entries\": [";
    bool first = true;
    for (const auto& e : Catalog::instance().entries()) {
        out += first ? "\n  " : ",\n  "; first = false;
        std::string kind = e.kind == CatalogKind::Operator ? "operator" : e.kind == CatalogKind::Loss ? "loss" : "optimizer";
        out += "{\"kind\": \"" + kind + "\", \"name\": \"" + esc(e.name) + "\", \"aliases\": [";
        for (std::size_t i = 0; i < e.aliases.size(); ++i) out += (i ? ", \"" : "\"") + esc(e.aliases[i]) + "\"";
        out += "]";
        if (!e.input.empty()) out += ", \"input\": \"" + e.input + "\"";
        out += ", \"params\": [";
        for (std::size_t i = 0; i < e.params.size(); ++i) {
            const auto& p = e.params[i];
            out += (i ? ", " : "") + std::string("{\"name\": \"") + esc(p.name) + "\", \"type\": \"" + type_name(p.type) + "\", \"required\": " + (p.required ? "true" : "false") + ", \"default\": \"" + esc(p.default_text) + "\", \"choices\": [";
            for (std::size_t j = 0; j < p.choices.size(); ++j) out += (j ? ", \"" : "\"") + esc(p.choices[j]) + "\"";
            out += "]}";
        }
        out += "]}";
    }
    out += "\n ]\n}\n";
    if (argc > 1) { std::ofstream(argv[1]) << out; } else std::cout << out;
}
