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
    if (std::strcmp(family, "qwen35") == 0) return hyper_qwen35_entry(n, data);
    if (std::strcmp(family, "flint") == 0) return hyper_flint_entry(n, data);
    if (std::strcmp(family, "inkling2") == 0) return hyper_inkling2_entry(n, data);
    return hyper_qwen4_entry(n, data);
}
