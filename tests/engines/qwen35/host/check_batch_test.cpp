// tests/engines/qwen35/host/check_batch_test.cpp - the --check-batch harness, moved out of the shipping
// binary (QW-17).  K prompts (the --tokens one without its first 0..K-1 tokens) answered greedily one by
// one and then together in their own sequences; returns 1 when batching changes a token.  Needs a card and
// a model file, so it is a manual tool, not a fast-lane test.
//
//   check_batch_test --model FILE.gguf --tokens ID,ID,... --check-batch K [--max-new N]
#include "runtime/engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// --check-batch K: K prompts, the --tokens one without its first 0, 1, ... K-1 tokens, each answered greedily on
// its own and then all of them together in their own sequences (Engine::step()).  Returns 1 when a token differs.
int check_batch(Engine& engine, const std::vector<int32_t>& ids, int k, long long max_new) {
    const auto read = [&](const std::vector<int32_t>& p) {
        engine.reset();
        for (size_t i = 0; i < p.size(); i += (size_t) engine.max_rows()) {
            const int m = (int) std::min(p.size() - i, (size_t) engine.max_rows());
            engine.eval(p.data() + i, m, i + (size_t) m == p.size());
        }
        return (int32_t) hyper::most_likely(engine.logits(), engine.n_vocab());
    };
    std::vector<std::vector<int32_t>> want((size_t) k), got((size_t) k);
    std::vector<int> seqs((size_t) k);
    std::vector<int32_t> next((size_t) k);
    for (int j = 0; j < k; ++j) {
        const std::vector<int32_t> p(ids.begin() + j, ids.end());
        engine.bind(0);
        int32_t t = read(p);
        for (long long n = 0; n < max_new; ++n) {
            want[(size_t) j].push_back(t);
            engine.eval(&t, 1, true);
            t = (int32_t) hyper::most_likely(engine.logits(), engine.n_vocab());
        }
    }
    const Clock::time_point t0 = Clock::now();
    for (int j = 0; j < k; ++j) {
        seqs[(size_t) j] = j + 1;
        engine.bind(j + 1);
        next[(size_t) j] = read(std::vector<int32_t>(ids.begin() + j, ids.end()));
    }
    engine.bind(0);
    const double read_ms = ms_since(t0);
    const Clock::time_point t1 = Clock::now();
    // --batch-mtp: each sequence guesses the token after its next one, a step checks the guesses, and a sequence
    // that has its max_new tokens leaves the steps
    const bool guessing = engine.steps_guesses();
    long long steps = 0, offered = 0, right = 0;
    std::vector<int> live, kept;
    std::vector<int32_t> feed, guess;
    while (true) {
        live.clear();
        feed.clear();
        guess.clear();
        for (int j = 0; j < k; ++j)
            if ((long long) got[(size_t) j].size() < max_new) {
                got[(size_t) j].push_back(next[(size_t) j]);
                live.push_back(j + 1);
                feed.push_back(next[(size_t) j]);
            }
        if (live.empty()) break;
        if (guessing) {
            guess.resize(live.size());
            engine.draft_many(live.data(), feed.data(), (int) live.size(), guess.data());
            for (size_t i = 0; i < live.size(); ++i) {
                if ((long long) got[(size_t) live[i] - 1].size() >= max_new) guess[i] = -1;   // no token wanted after
                offered += guess[i] >= 0;
            }
            engine.step(live.data(), feed.data(), (int) live.size(), guess.data());
        } else {
            engine.step(live.data(), feed.data(), (int) live.size());
        }
        ++steps;
        kept.assign(live.size(), 1);
        for (size_t i = 0, row = 0; i < live.size(); ++i) {
            const size_t j = (size_t) live[i] - 1;
            int32_t t = (int32_t) hyper::most_likely(engine.logits_of((int) row), engine.n_vocab());
            const bool guessed = guessing && guess[i] >= 0;
            if (guessed && t == guess[i]) {
                got[j].push_back(t);
                kept[i] = 2;
                ++right;
                t = (int32_t) hyper::most_likely(engine.logits_of((int) row + 1), engine.n_vocab());
            }
            next[j] = t;
            row += guessed ? 2 : 1;
        }
        if (guessing) engine.keep_step(kept.data());
    }
    for (int j = 0; j < k; ++j) got[(size_t) j].resize((size_t) max_new);
    const double step_ms = ms_since(t1);
    if (guessing)
        std::fprintf(stderr, "check-batch: --batch-mtp: %lld steps, %lld of %lld guesses right\n", steps, right,
                     offered);
    int rc = 0;
    for (int j = 0; j < k; ++j) {
        size_t same = 0;
        while (same < want[(size_t) j].size() && want[(size_t) j][same] == got[(size_t) j][same]) ++same;
        std::fprintf(stderr, "check-batch: sequence %d: the first %zu of %lld tokens as on its own\n", j + 1, same,
                     max_new);
        if (same < want[(size_t) j].size()) rc = 1;
    }
    std::fprintf(stderr, "check-batch: %d prompts read in %.0f ms, %lld steps of %d tokens in %.0f ms (%.1f tok/s "
                         "together)\n",
                 k, read_ms, max_new, k, step_ms, step_ms > 0 ? 1000.0 * (double) (max_new * k) / step_ms : 0.0);
    return rc;
}


int main(int argc, char** argv) {
    hyper::Options o;
    std::vector<int32_t> ids;
    int check = 0;
    long long max_new = 16;
    const auto val = [&](int& i) -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model") o.model = val(i);
        else if (a == "--tokens") {
            const std::string v = val(i);
            for (size_t at = 0; at <= v.size();) {
                const size_t comma = v.find(',', at);
                ids.push_back((int32_t) std::atoi(
                    v.substr(at, comma == std::string::npos ? comma : comma - at).c_str()));
                if (comma == std::string::npos) break;
                at = comma + 1;
            }
        } else if (a == "--check-batch") check = std::atoi(val(i));
        else if (a == "--max-new") max_new = std::atoll(val(i));
        else if (a == "--batch") o.batch = std::atoi(val(i));
    }
    if (o.model.empty() || ids.empty() || check < 1 || max_new < 1 || check > 8 ||
        (int) ids.size() <= check) {
        std::fprintf(stderr,
                     "usage: check_batch_test --model FILE.gguf --tokens ID,ID,... --check-batch K "
                     "[--max-new N]\n");
        return 2;
    }
    o.kv_grow = false;   // their attention rows get VRAM at load instead (the old --check-batch note)
    if (o.batch < check) o.batch = check;
    std::unique_ptr<hyper::Engine> engine;
    try {
        engine = hyper::Engine::open(o);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hyper: %s\n", e.what());
        return 2;
    }
    const int rc = check_batch(*engine, ids, check, max_new);
    engine->save_profile();
    return rc;
}
