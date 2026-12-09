// src/hyper/arch/qwen4/runtime/cli/cli.hpp - the command line's one shared set of declarations.
//
// Three units make up the host's command line: main.cpp (the help text, the refusals and the run),
// args.cpp (argv) and env.cpp (the environment twins of the flags).  This header holds only what
// those three share: the two structs the parser fills, the Args that carries them, and the three
// functions.  It carries no arch knowledge, only a name, a count and a default.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cache/cache_policy.hpp"
#include "cache/conversations.hpp"
#include "runtime/engine.hpp"

namespace hyper::cli {

// A request's sampler settings: the defaults are llama.cpp's chain, greedy and unseeded.
struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
};

// What the conversation cache is told on the command line.
struct CacheFlags {
    CacheOptions o;
    long long min_free_mib = 2560;   // parking leaves this much physical RAM free
    bool park_auto = false;          // --conversation-cache-mib auto: park_mib from the RAM free once loaded
    bool after_answer = true;        // a checkpoint at each answer's end; HYPER_CACHE_AFTER_ANSWER=0 is the control
};

// Everything argv fills, in one place.  main() and parse_args() bind local references to these
// fields, so every line that reads them reads the name it always has.
struct Args {
    Options o;
    CacheFlags cache;
    Sampling sampling;
    bool want_serve = false;
    long long max_new = 32;
    int top_probs = 0, ngram_match = 3, mtp_guesses = 3, ngram_guesses = 7, image_pad = -1, check = 0;
    bool mtp_on = true, draft_head_on = false, ngram_on = true;
    std::string images, pinned, cpu_cores, cpu_threads;
    std::vector<int32_t> ids, eos, follow;
};

// parse_args() stops the process itself for --version, --warm and --help, so it returns an exit
// code rather than a bool: kParseContinue when the run goes on, else the code main() returns.
constexpr int kParseContinue = -1;

// One pass over argv, in its order: the same chain, the same messages and the same exit codes.
// `out` is named so that the loop's own `a` (the option text) keeps its name and its meaning.
int parse_args(int argc, char** argv, Args& out);

// The environment twins of the flags, in the order main() read them: after argv, before the
// refusals that follow them.
void apply_env(Args& a);

// The usage text, on stderr.  main.cpp owns the words; the parser and the refusals call it.
void usage();

}  // namespace hyper::cli
