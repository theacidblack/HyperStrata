// src/hyper/arch/qwen4/runtime/cli/session.cpp - the sampler, the lookup gate and Session's own body.
//
// These are the members the header declares: the sampling chain, the repeat lookup's verdict, the
// session's construction and its end-of-sequence test.  generate() is a template and lives in the
// header with the class; every non-template body lives here, once.
#include "runtime/cli/session.hpp"
#include "cache/conversations.hpp"
#include "hyper/host/conversation_file.hpp"

#include <filesystem>
#include <fstream>

int Sampler::pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
                  std::mt19937_64& rng) {
    nonfinite_ = false;
    if (penalizes(s)) {
        pen_.assign(logits, logits + n_vocab);
        penalize(s, history);
        logits = pen_.data();
    }
    if (s.temperature <= 0.f) {
        const int id = hyper::most_likely(logits, n_vocab);
        // A NaN or an infinity is not a probability.  The caller ends the answer and drops the state.
        if (n_vocab <= 0 || !std::isfinite(logits[id])) nonfinite_ = true;
        return id;
    }

    // The k best, the best first and of equals the lower id.  A token is a candidate only when it beats the
    // worst of the k so far, which is the heap's first; most of a vocabulary never does.  A NaN or +inf is
    // poison: it is never placed in the heap, whose ordering would not be a strict weak order with a NaN in it
    // (undefined behaviour), and the answer stops after the pass.  A -inf is a banned token, not a candidate.
    auto by_logit = [](const Cand& a, const Cand& b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
    const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
    cand_.clear();
    bool poison = false;
    for (int i = 0; i < n_vocab; ++i) {
        if (hyper::core::logit_unusable(logits[i])) {
            poison = true;
            continue;
        }
        if (!std::isfinite(logits[i])) continue;   // -inf: banned by a bias, never a candidate
        if (cand_.size() == k) {
            if (!(logits[i] > cand_.front().logit)) continue;   // an equal with a higher id is no better
            std::pop_heap(cand_.begin(), cand_.end(), by_logit);
            cand_.back() = {logits[i], i};
        } else {
            cand_.push_back({logits[i], i});
        }
        std::push_heap(cand_.begin(), cand_.end(), by_logit);
    }
    if (poison) {
        nonfinite_ = true;
        return hyper::core::finite_argmax(logits, n_vocab);
    }
    std::sort_heap(cand_.begin(), cand_.end(), by_logit);

    // A list that is empty here cannot be normalised (a row of banned tokens only); report it and leave a
    // finite token behind.  The caller stops the answer instead of drawing from poison.
    sel_logits_.resize(cand_.size());
    for (size_t i = 0; i < cand_.size(); ++i) sel_logits_[i] = cand_[i].logit;
    if (hyper::core::list_unusable(sel_logits_.data(), (int) sel_logits_.size())) {
        nonfinite_ = true;
        return hyper::core::finite_argmax(logits, n_vocab);
    }

    if (s.top_p < 1.f) {
        softmax();
        double cum = 0.0;
        size_t keep = cand_.size();
        for (size_t i = 0; i < cand_.size(); ++i) {
            cum += p_[i];
            if (cum >= s.top_p) {
                keep = i + 1;
                break;
            }
        }
        cand_.resize(keep);
    }
    if (s.min_p > 0.f) {
        const float floor = cand_[0].logit + std::log(s.min_p);
        size_t keep = 1;
        while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
        cand_.resize(keep);
    }
    for (Cand& c : cand_) c.logit /= s.temperature;
    // A very small temperature, or a weight that is already huge, can turn a finite logit into +inf or NaN
    // here, after the check above.  The normaliser would then be NaN and the draw a fixed slot, so the scaled
    // list is checked too.  Temperature 0 was handled above; this guards any positive value the config takes.
    sel_logits_.resize(cand_.size());
    for (size_t i = 0; i < cand_.size(); ++i) sel_logits_[i] = cand_[i].logit;
    if (hyper::core::list_unusable(sel_logits_.data(), (int) sel_logits_.size())) {
        nonfinite_ = true;
        return hyper::core::finite_argmax(logits, n_vocab);
    }
    softmax();
    return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
}

bool Sampler::nonfinite() const { return nonfinite_; }

bool Sampler::penalizes(const Sampling& s) {
    return s.penalty_last_n != 0 &&
           (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
}

// on pen_, the logits' copy
void Sampler::penalize(const Sampling& s, const std::vector<int32_t>& history) {
    const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
    seen_.clear();
    for (size_t i = history.size() - n; i < history.size(); ++i) ++seen_[history[i]];
    for (const auto& [id, count] : seen_) {
        if (id < 0 || (size_t) id >= pen_.size()) continue;   // a picture's placeholder id is not a logit
        float& l = pen_[(size_t) id];
        l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
        l -= (float) count * s.penalty_freq + s.penalty_present;
    }
}

void Sampler::softmax() {
    p_.resize(cand_.size());
    float mx = cand_[0].logit;
    for (const Cand& c : cand_) mx = std::max(mx, c.logit);
    double sum = 0.0;
    for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
    for (double& p : p_) p /= sum;
}

// A request begins: its rounds judge the guesses afresh.
void LookupGate::begin_request() {
    if (!announced || !on) std::fprintf(stderr, "hyper: lookup guesses on\n");
    announced = true;
    clear();
    on = true;
    off_for = 0;
}

// A decode round is about to guess: whether the repeat is asked for its continuation.
bool LookupGate::wants() {
    if (on) return true;
    if (++off_for < kCooldown) return false;
    std::fprintf(stderr, "hyper: lookup guesses on\n");
    clear();
    on = true;
    off_for = 0;
    return true;
}

// A round that verified `n_offered` repeat guesses, `n_accepted` of them taken, in `round_ms`; `one_ms` is a
// token-alone round's measured time.  `timed_round` is false for a round that recorded launches, whose clock
// is many rounds'.
void LookupGate::saw(int n_offered, int n_accepted, double one_ms, double round_ms, bool timed_round) {
    offered -= off_ring_[head];
    accepted -= acc_ring_[head];
    if (timed_ring_[head]) {
        --timed;
        saved -= save_ring_[head];
        spent -= spend_ring_[head];
    }
    const double save = timed_round ? n_accepted * one_ms : 0.0;
    const double spend = timed_round ? std::max(0.0, round_ms - one_ms) : 0.0;
    off_ring_[head] = n_offered;
    acc_ring_[head] = n_accepted;
    timed_ring_[head] = timed_round;
    save_ring_[head] = save;
    spend_ring_[head] = spend;
    offered += n_offered;
    accepted += n_accepted;
    if (timed_round) {
        ++timed;
        saved += save;
        spent += spend;
    }
    if (used < kWindow) ++used;
    head = (head + 1) % kWindow;
    if (on && !fixed && used >= kAtLeast && (accepted < 1 || (timed >= kTimed && saved < spent))) {
        std::fprintf(stderr, "hyper: lookup guesses off: %d accepted of %d in the last %d rounds "
                             "(%.1f ms of passes saved, %.1f ms spent)\n",
                     accepted, offered, used, saved, spent);
        on = false;
        off_for = 0;
    }
}

void LookupGate::clear() {
    head = used = offered = accepted = timed = 0;
    saved = spent = 0.0;
    for (int i = 0; i < kWindow; ++i) {
        off_ring_[i] = acc_ring_[i] = 0;
        timed_ring_[i] = false;
        save_ring_[i] = spend_ring_[i] = 0.0;
    }
}

Session::Session(Engine& e, std::vector<int32_t> eos_ids, const CacheFlags& f, const SpecOpts& s)
    : engine(e), eos(std::move(eos_ids)), flags(f), kept(e, with_floor(f)),
      most((s.ngram || s.block) && e.max_window() > 1
               ? std::min<int>(e.max_window(), hyper::spec::DraftPolicy::kMaxT)
               : 1),
      look(s.ngram && s.ngram_match > 0 && s.ngram_guesses != 0 && most > 1),
      mtp_guesses(s.mtp_guesses < 0 ? hyper::spec::kGearCeil : s.mtp_guesses),   // auto: the gearbox's ceiling, not 4
      ngram_guesses(s.ngram_guesses < 0 ? 4 : s.ngram_guesses),   // -1 (auto) starts at 4, then follows the accept rate
      repeats(std::max(s.ngram_match, 3), 64, (size_t) e.max_context() + 4096),
      policy(most),
      block_on(s.block && e.drafts() && s.mtp_guesses != 0) {
    // The startup line for the repeat lookup: on in every family, no weights loaded.  Off is quiet unless
    // HYPER_SUBSYSTEM_DEBUG=1, and HYPER_SUBSYSTEM_LOG=0 silences both.
    if (hyper::subsystem_log_enabled()) {
        const int g = s.ngram_guesses < 0 ? 4 : s.ngram_guesses;
        const int window = std::min(most, std::max(1, g + 1));
        if (look)
            std::fprintf(stderr, "%s\n",
                         hyper::lookup_start_line(true, s.ngram_match, window, g).c_str());
        else if (hyper::subsystem_debug_enabled())
            std::fprintf(stderr, "%s\n", hyper::lookup_start_line(false, 0, 0, 0).c_str());
    }
}

CacheOptions Session::with_floor(const CacheFlags& f) {
    CacheOptions o = f.o;
    o.log = stderr;
    o.admit = [floor = (uint64_t) f.min_free_mib << 20](size_t bytes) {
        return hyper::core::conversation_memory_admit(hyper::core::available_host_bytes(), bytes, floor);
    };
    return o;
}

bool Session::is_eos(int32_t t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }

namespace {

// A session file (SAVE, RESTORE) starts with this, moves its rows this many bytes at a time, each followed by a
// SESSION line, and a SAVE leaves this much of its disk free.
constexpr char kSessionMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
constexpr size_t kSessionPiece = 16u << 20;
constexpr uint64_t kSessionFreeMib = 4096;
constexpr uint64_t kSessionFrame = sizeof kSessionMagic + 8 + 8;   // around the conversation's bytes: the magic,
                                                                   // what the file is bound to, the hash

// What a session file is bound to: this engine version, the model's files (each one's size, first and last MiB,
// read from where the engine has them mapped) and what decides the bytes of a row and of a state.  A change in
// the middle of a model file that keeps its size is not seen.
uint64_t session_binds(const Engine& engine) {
    hyper::core::SessionIdentityBuilder b(0x504f4c5953455353ull);
    b.str("engine", HYPER_VERSION);
    for (const auto& [data, size] : engine.model_views()) {
        const size_t edge = std::min<size_t>(size, 1u << 20);
        b.u64("size", size);
        b.bytes("head", data, edge);
        b.bytes("tail", data + (size - edge), edge);
    }
    b.i64("kv", engine.kv_format());
    b.i64("kvrot", engine.kv_rotate() ? 1 : 0);
    b.u64("row", engine.row_bytes());
    b.u64("state", engine.state_bytes());
    return b.digest();
}

// A session file's name as the server sends it and a command line gives it: UTF-8.
std::filesystem::path session_path(const std::string& name) {
    std::u8string utf8(name.size(), u8'\0');
    std::memcpy(utf8.data(), name.data(), name.size());
    return std::filesystem::path(utf8);
}

// Whether a file of `total` bytes starts as this engine's session files do: the magic and the binding, read with
// get().  Returns what is wrong with it, or nothing.
template<class Get>
std::string session_starts(uint64_t total, uint64_t binds, Get&& get) {
    char magic[sizeof kSessionMagic];
    uint64_t bound = 0;
    if (total < kSessionFrame || !get(magic, sizeof magic) || std::memcmp(magic, kSessionMagic, sizeof magic) != 0)
        return "not a hyper session file";
    if (!get(&bound, 8) || bound != binds) return "the file was saved with another model, engine version or --kv";
    return {};
}

}  // namespace

// --pinned-session FILE before the first request, and PIN <path> between requests: the file's conversation becomes
// the pinned one (Conversations::pin()), a system prompt that was read once and saved, in place of one pinned
// before.  Returns what is wrong with the file, or nothing; then nothing is pinned.  `io`: it could not be read.
std::string pin_session(Session& ss, const std::string& name, bool& io) {
    namespace fs = std::filesystem;
    using Restored = Conversations<Engine>::Restored;
    const Clock::time_point t0 = Clock::now();
    io = false;
    const auto no = [&](const std::string& why) {
        ss.kept.unpin();
        return why;
    };
    std::error_code ec;
    const fs::path path = session_path(name);
    const uint64_t total = fs::file_size(path, ec);
    io = true;
    if (ec) return no("the file cannot be read: " + ec.message());
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return no("the file cannot be opened");
    io = false;
    hyper::core::SessionHasher hash;
    const auto get = [&](void* p, size_t n) {
        in.read((char*) p, (std::streamsize) n);
        if ((size_t) in.gcount() != n) return false;
        hash.update(p, n);
        return true;
    };
    if (const std::string why = session_starts(total, session_binds(ss.engine), get); !why.empty()) return no(why);
    const Restored r = ss.kept.pin(total - kSessionFrame, ss.engine.max_context(), kSessionPiece, get);
    if (r == Restored::other) return no("the file is not a whole session of this model within --max-context");
    if (r == Restored::memory) return no("no memory for it");
    uint64_t want = 0;
    if (r == Restored::ok) in.read((char*) &want, 8);
    if (r != Restored::ok || in.gcount() != 8 || want != hash.digest()) return no("the file is damaged");
    std::fprintf(stderr, "hyper: pinned session: %lld tokens, %zu MiB of rows and states beside the conversation "
                         "cache, read in %.0f ms; a prompt that starts with them goes on from there\n",
                 (long long) ss.kept.pinned_tokens(), ss.kept.pinned_bytes() >> 20, ms_since(t0));
    return {};
}

// SAVE <path> | RESTORE <path> between requests, answered as the Hyper project's engine answers them
// (docs/DETAILS.md, Session files): SAVED / RESTORED <tokens> <bytes> <ms>, SESSION <done> <total> on the way, and
// SERR <invalid|storage|memory|io> 0 <reason> for a file that is refused or fails, after which the engine goes on.
// The file: kSessionMagic, what it is bound to (session_binds()), Conversations::save()'s bytes, and a hash of all
// that.  It is written beside its name and renamed.  It is not flushed to the disk: a file that a power loss cut
// short fails its hash and is refused.  False: the engine cannot go on, and FATAL was answered.
bool session_file(Session& ss, bool save, const std::string& name, bool batch) {
    namespace fs = std::filesystem;
    using hyper::core::SessionError;
    using Restored = Conversations<Engine>::Restored;
    Engine& engine = ss.engine;
    const Clock::time_point t0 = Clock::now();
    const auto refuse = [&](SessionError kind, std::string why) {
        for (char& c : why)
            if (c == '\n' || c == '\r') c = ' ';
        std::fprintf(stderr, "hyper: session %s %s: %s\n", save ? "save" : "restore", name.c_str(), why.c_str());
        std::printf("SERR %s 0 %s\n", hyper::core::session_error_name(kind), why.c_str());
        std::fflush(stdout);
        return true;
    };
    if (name.empty()) return refuse(SessionError::invalid, "missing path");
    if (batch) return refuse(SessionError::invalid, "session files do not support --batch (parallel requests)");
    const uint64_t binds = session_binds(engine);
    const fs::path path = session_path(name);
    const uint64_t frame = kSessionFrame;
    std::error_code ec;
    hyper::core::SessionHasher hash;
    uint64_t done = 0, said = 0, total = 0;
    const auto moved = [&] {
        std::printf("SESSION %llu %llu\n", (unsigned long long) (said = done), (unsigned long long) total);
        std::fflush(stdout);
    };

    if (save) {
        const uint64_t body = ss.kept.save_bytes();
        if (body == 0 || engine.pos() != (int64_t) ss.kept.seq().size())
            return refuse(SessionError::invalid, "no complete conversation to save");
        total = frame + body;
        const fs::path dir = path.has_parent_path() ? path.parent_path() : fs::path(".");
        const fs::space_info room = fs::space(dir, ec);
        if (ec) return refuse(SessionError::io, "the folder of the file: " + ec.message());
        if (room.available < total + (kSessionFreeMib << 20))
            return refuse(SessionError::storage,
                          "the file takes " + std::to_string(total >> 20) + " MiB and has to leave " +
                              std::to_string(kSessionFreeMib) + " MiB free; the disk has " +
                              std::to_string(room.available >> 20) + " MiB");
        fs::path part = path;
        part += ".part";
        std::ofstream out(part, std::ios::binary | std::ios::trunc);
        // a conversation is its owner's to read (mode 0600)
        fs::permissions(part, fs::perms::owner_read | fs::perms::owner_write, ec);
        const auto put = [&](const void* p, size_t n) {
            out.write((const char*) p, (std::streamsize) n);
            hash.update(p, n);
            done += n;
            if (done - said >= kSessionPiece) moved();
            return out.good();
        };
        std::string why;
        bool ok = out.is_open() && put(kSessionMagic, sizeof kSessionMagic) && put(&binds, 8), no_memory = false;
        try {
            if (ok && !ss.kept.save(kSessionPiece, put)) ok = false, no_memory = out.good();
        } catch (const std::exception& e) {
            ok = false;
            why = e.what();
        }
        const uint64_t h = hash.digest();
        if (ok) out.write((const char*) &h, 8);
        out.close();
        ok = ok && !out.fail();
        if (ok) {
            fs::rename(part, path, ec);
            if (ec) ok = false, why = ec.message();
        }
        if (!ok) {
            fs::remove(part, ec);
            if (no_memory) return refuse(SessionError::memory, "no memory to move the conversation's rows");
            const fs::space_info left = fs::space(dir, ec);
            return refuse(!ec && left.available < total ? SessionError::storage : SessionError::io,
                          why.empty() ? "the file cannot be written" : why);
        }
        done = total;
        moved();
        std::fprintf(stderr, "hyper: session saved: %zu tokens, %llu MiB in %.0f ms\n", ss.kept.seq().size(),
                     (unsigned long long) (total >> 20), ms_since(t0));
        std::printf("SAVED %zu %llu %.1f\n", ss.kept.seq().size(), (unsigned long long) total, ms_since(t0));
        std::fflush(stdout);
        return true;
    }

    total = fs::file_size(path, ec);
    if (ec) return refuse(SessionError::io, "the file cannot be read: " + ec.message());
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return refuse(SessionError::io, "the file cannot be opened");
    const auto get = [&](void* p, size_t n) {
        in.read((char*) p, (std::streamsize) n);
        if ((size_t) in.gcount() != n) return false;
        hash.update(p, n);
        done += n;
        if (done - said >= kSessionPiece) moved();
        return true;
    };
    uint64_t want = 0;
    if (const std::string why = session_starts(total, binds, get); !why.empty())
        return refuse(SessionError::invalid, why);
    Restored r = Restored::other;
    try {
        r = ss.kept.restore(total - frame, engine.max_context(), kSessionPiece, get);
        if (r == Restored::ok) {
            in.read((char*) &want, 8);
            if (in.gcount() != 8 || want != hash.digest()) {
                ss.kept.drop();
                engine.reset();
                r = Restored::cut;
            }
        }
    } catch (const std::exception& e) {
        // the engine's state is unknown now, as after a request that failed
        ss.kept.drop();
        try {
            engine.reset();
        } catch (const std::exception& again) {
            std::printf("FATAL %s\n", again.what());
            std::fflush(stdout);
            return false;
        }
        return refuse(SessionError::io, std::string(e.what()) + "; the engine holds no conversation now");
    }
    if (r == Restored::other)
        return refuse(SessionError::invalid, "the file is not a whole session of this model within --max-context");
    if (r == Restored::memory) return refuse(SessionError::memory, "no memory for the session's checkpoints");
    if (r == Restored::cut)
        return refuse(SessionError::invalid, "the file is damaged; the engine holds no conversation now");
    done = total;
    moved();
    std::fprintf(stderr, "hyper: session restored: %zu tokens, %llu MiB in %.0f ms\n", ss.kept.seq().size(),
                 (unsigned long long) (total >> 20), ms_since(t0));
    std::printf("RESTORED %zu %llu %.1f\n", ss.kept.seq().size(), (unsigned long long) total, ms_since(t0));
    std::fflush(stdout);
    return true;
}
