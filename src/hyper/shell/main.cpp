// The shared shell of hyper.exe.
//
// One binary carries four self-contained engines. Each engine is a full copy of the
// engine tree compiled inside its own namespace by shell/unity_<arch>.cpp/.cu. This file
// is the only code that knows the four names: it picks the engine for the model and
// forwards the command line unchanged.
//
// Selection order:
//   1. --arch <qwen35|flint|inkling2|qwen4>  (consumed here, not passed to the engine)
//   2. the model's own general.architecture in the GGUF header
#include "prelude.hpp"

#include "dispatch.hpp"
#include "entries.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

// The GGUF strings that belong to one of the four engines. A fine-tune keeps its
// family's string; an unknown string is refused at the door.
using hyper::shell::family_for;

// The four units, in the order a bare --help lists them. This table is the only
// place the shell names an arch.
struct Unit {
    const char* name;
    int (*entry)(int, char**);
};
const Unit kUnits[4] = {
    {"qwen35", hyper_qwen35_entry},
    {"flint", hyper_flint_entry},
    {"inkling2", hyper_inkling2_entry},
    {"qwen4", hyper_qwen4_entry},
};

std::string arch_from_model(const char* model) {
    hyper::GgufFile file(model);
    const hyper::MetaValue* v = file.get("general.architecture");
    if (!v) {
        std::fprintf(stderr, "hyper: %s has no general.architecture\n", model);
        return {};
    }
    return v->s;
}

}  // namespace

int main(int argc, char** argv) {
    std::string arch;
    const char* model = nullptr;
    std::vector<char*> rest;
    rest.reserve((size_t)argc + 1);
    rest.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--arch") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "hyper: --arch needs a value\n");
                return 2;
            }
            arch = argv[++i];
            continue;
        }
        if (a == "--model" && i + 1 < argc) model = argv[i + 1];
        rest.push_back(argv[i]);
    }

    if (arch.empty()) {
        if (!model) {
            // A bare --help or --version is answered before an engine is chosen. The lab probes
            // the binary with --help to learn which flags it may send; refusing here answered
            // with nothing, so it dropped every flag, --max-context among them, and the engine
            // then ran on its own defaults (context 8192).
            bool help = false, version = false, defaults = false;
            for (int i = 1; i < argc; ++i) {
                if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) help = true;
                else if (std::strcmp(argv[i], "--version") == 0) version = true;
                else if (std::strcmp(argv[i], "--defaults") == 0) defaults = true;
            }
            if (help) {
                char* one[3] = {argv[0], const_cast<char*>("--help"), nullptr};
                std::fprintf(stderr,
                             "hyper: one binary, four engines. Each lists its own options; a flag an\n"
                             "hyper: engine does not list is refused by that engine.\n");
                for (const Unit& u : kUnits) {
                    std::fprintf(stderr, "\nhyper: %s\n", u.name);
                    u.entry(2, one);
                }
                return 0;
            }
            if (version) {
                char* one[3] = {argv[0], const_cast<char*>("--version"), nullptr};
                return kUnits[3].entry(2, one);
            }
            // --defaults is the same shape: it asks the engine which flags and values this build
            // expects, so a lab newer than the binary can launch it correctly.  Answered before an
            // arch is chosen, or a lab probing a fresh binary has to guess one.
            if (defaults) {
                char* one[3] = {argv[0], const_cast<char*>("--defaults"), nullptr};
                return kUnits[3].entry(2, one);
            }
            std::fprintf(stderr,
                         "hyper: give --arch <qwen35|flint|inkling2|qwen4> or --model FILE.gguf\n");
            return 2;
        }
        try {
            const std::string raw = arch_from_model(model);
            if (raw.empty()) return 2;
            arch = raw;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "hyper: cannot read %s: %s\n", model, e.what());
            return 2;
        }
    }

    const char* family = family_for(arch);
    if (!family) {
        std::fprintf(stderr,
                     "hyper: '%s' is not one of the four engines (qwen35, flint, inkling2, qwen4)\n",
                     arch.c_str());
        return 2;
    }

    const int n = (int)rest.size();
    char** data = rest.data();
    for (const Unit& u : kUnits)
        if (std::strcmp(family, u.name) == 0) return u.entry(n, data);
    return 2;
}
