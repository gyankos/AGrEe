// calibrate.cpp - one-shot machine calibration of the dispatcher from C++:  calibrate --out profile.txt [--budget 30] [--seed 1]
//                 reads the file back (round trip check) and prints every constant. A second run with --load profile.txt only loads and prints.
#include <cstdio>
#include <iostream>
#include "logds/AGREE/computation_graph/operands/intermediate/csf.hpp"
#include <utility>
#include <vector>
#include <string>

#include "logds/AGREE/hw/calibrate.hpp"
#include "logds/AGREE/hw/machine_profile.hpp"
#include "logds/AGREE/computation_graph/components/nodes/ForeSum/sparse_dispatch.hpp"

using namespace logds::AGREE::coo;
static void dump() { for (const NamedParam& p : dispatch_params()) std::printf("  %-18s %.6g\n", p.name, dispatch_constants().*(p.field)); }
int main(int argc, char** argv) {
    std::string out, load, derive; CalibrateOptions o; o.log = &std::cout;
    std::vector<std::pair<std::string, double>> sets; int precision = -1;
    for (int i = 1; i < argc; ++i) { std::string a = argv[i];
        if (a == "--out") out = argv[++i]; else if (a == "--load") load = argv[++i]; else if (a == "--budget") o.budget_s = std::stod(argv[++i]); else if (a == "--dump") o.dump_csv = argv[++i]; else if (a == "--seed") o.seed = std::stoull(argv[++i]);
        else if (a == "--derive") derive = argv[++i];
        else if (a == "--precision") precision = std::stoi(argv[++i]);
        else if (a == "--set") { const std::string kv = argv[++i]; const auto eq = kv.find('='); sets.emplace_back(kv.substr(0, eq), std::stod(kv.substr(eq + 1))); } }
    std::string why;
    if (!derive.empty()) {   // a valid copy of a profile with edits (the checksum rejects hand-edited files)
        if (!load_profile(derive, &why, /*allow_foreign_machine=*/true)) {   // constants measured on another host are carried over; the saved copy carries THIS host fingerprint
             std::printf("load failed: %s\n", why.c_str()); return 1; }
        for (auto& [name, val] : sets) {
            bool found = false;
            for (const NamedParam& p : dispatch_params()) if (name == p.name) { dispatch_constants().*(p.field) = val; found = true; }
            if (!found) { std::printf("unknown parameter %s\n", name.c_str()); return 1; }
        }
        if (precision >= 0) { logds::AGREE::csf::Tuning t = logds::AGREE::csf::tuning(); t.precision = precision; logds::AGREE::csf::set_tuning(t); }
        if (out.empty() || !save_profile(out, &why)) { std::printf("save failed: %s\n", why.c_str()); return 1; }
        std::printf("derived %s from %s (%zu edits%s)\n", out.c_str(), derive.c_str(), sets.size(), precision >= 0 ? ", precision set" : "");
        return 0;
    }
    if (!load.empty()) { if (!load_profile(load, &why)) { std::printf("load failed: %s\n", why.c_str()); return 1; } std::printf("loaded %s %s\n", load.c_str(), why.c_str()); dump(); return 0; }
    CalibrateReport rep;
    const bool ok = calibrate(o, &rep);
    std::printf("calibration %s in %.1f s (%zu cases) %s\n", ok ? "accepted" : "rejected", rep.seconds, rep.points, rep.note.c_str());
    dump();
    if (!out.empty()) {
        if (!save_profile(out, &why)) { std::printf("save failed: %s\n", why.c_str()); return 1; }
        const DispatchConstants before = dispatch_constants();
        DispatchConstants& K = dispatch_constants(); for (const NamedParam& p : dispatch_params()) K.*(p.field) = -1;   // poison, then read back
        if (!load_profile(out, &why)) { std::printf("round trip failed: %s\n", why.c_str()); return 1; }
        for (const NamedParam& p : dispatch_params()) if (K.*(p.field) != before.*(p.field)) { std::printf("round trip MISMATCH in %s\n", p.name); return 1; }
        std::printf("wrote %s; read back: all %zu parameters identical\n", out.c_str(), dispatch_params().size());
    }
    return ok ? 0 : 2;
}
