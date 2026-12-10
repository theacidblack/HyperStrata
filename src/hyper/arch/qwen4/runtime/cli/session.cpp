// src/hyper/arch/qwen4/runtime/cli/session.cpp - the sampler, the lookup gate and Session's own body.
//
// These are the members the header declares: the sampling chain, the repeat lookup's verdict, the
// session's construction and its end-of-sequence test.  generate() is a template and lives in the
// header with the class; every non-template body lives here, once.
#include "runtime/cli/session.hpp"
#include "runtime/cli/defaults.hpp"
#include "cache/conversations.hpp"
#include "cache/kv_host/park_store.hpp"
#include "hyper/host/conversation_file.hpp"

#include <filesystem>
#include <fstream>

namespace {

// The conversation disk tier's two ends: the session that owns the engine and the conversation
// store, and the hook the admit lambda calls.  Both are file-local; no header carries disk state.
struct ConvDiskCtx {
    Engine* engine = nullptr;
    Conversations<Engine>* kept = nullptr;
};
ConvDiskCtx& conv_disk_ctx() {
    static ConvDiskCtx c;
    return c;
}

// Session::with_floor builds the admit lambda before a Session exists, so the disk half is declared
// here and defined below session_binds(), whose identity hash it calls.
void conv_disk_after_admit();
bool conv_disk_armed();
bool conv_disk_try_restore(const std::vector<int32_t>& ids, hyper::DiskRestore& out);

}  // namespace

// HYPER_QWEN4_HOST_PATH=0 restores the heap of the k best, element for element.  The one-pass scan
// below returns the same k list in the same order and under the same tie rule, so the chosen token
// is identical and the arm is a speed change, not a behaviour change; that is why it is on.  The
// compiled default is hyper::cli::kEnvHostPathDefault in runtime/cli/defaults.hpp.

// Read once.  A decode step asks this on every token, and the environment does not change under a run.
// The CLI keeps its own --defaults row; the orchestrator owns that row, so this file does not touch it.
bool host_path_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HOST_PATH");
        if (!v || !*v) return hyper::cli::kEnvHostPathDefault;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
    }();
    return on;
}

bool Sampler::by_logit(const Cand& a, const Cand& b) {
    return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
}

// The k best of a row in one traversal, without a heap and without a copy of the vocabulary: a token
// enters only when it beats the k-th, and the k-th is a float in the loop (`bound`), not a heap root,
// so 248,320 logits leave at one compare each.  The other two passes a step pays for are gone with
// the heap: no push/pop per improvement and no sort_heap at the end, only the k-wide ordering the
// tail reads.  True: the row held a NaN or a +inf, and the caller ends the answer.
bool Sampler::frontier_scan(const float* logits, int n_vocab, std::size_t k) {
    cand_.clear();
    if (k == 0) return false;   // no candidate room: the tail reports the empty list
    if (cand_.capacity() < k) cand_.reserve(k);
    bool poison = false, full = false;
    float bound = 0.f;
    size_t worst = 0;   // the slot a later candidate replaces
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        // A NaN or a +inf is poison (it was never in the heap, whose order it would break); a -inf is a
        // token a bias banned and is no candidate.  Neither may reach the compare below: NaN fails it.
        if (!std::isfinite(v)) {
            if (std::isnan(v) || v > 0.f) poison = true;
            continue;
        }
        if (full && !(v > bound)) continue;   // an equal with a higher id is no better
        if (full) cand_[worst] = {v, i};
        else cand_.push_back({v, i});
        if (!full && cand_.size() < k) continue;
        full = true;
        // The worst slot: the lowest logit, and of equals the highest id, which is the one an equal may
        // not displace.  k is 20 in the default chain, so this costs little and runs only on an entry.
        worst = 0;
        for (size_t j = 1; j < cand_.size(); ++j)
            if (cand_[j].logit < cand_[worst].logit ||
                (cand_[j].logit == cand_[worst].logit && cand_[j].id > cand_[worst].id))
                worst = j;
        bound = cand_[worst].logit;
    }
    std::sort(cand_.begin(), cand_.end(), by_logit);   // the k, at most 20 wide; never the vocabulary
    return poison;
}

// The heap this unit sampled from before the scan: kept as the arm's control.  A token is a candidate
// only when it beats the heap's first; most of a vocabulary never does.
bool Sampler::frontier_heap(const float* logits, int n_vocab, std::size_t k) {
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
    if (!poison) std::sort_heap(cand_.begin(), cand_.end(), by_logit);
    return poison;
}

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

    const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
    const bool poison = host_path_on() ? frontier_scan(logits, n_vocab, k) : frontier_heap(logits, n_vocab, k);
    if (poison) {
        nonfinite_ = true;
        return hyper::core::finite_argmax(logits, n_vocab);
    }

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
      mtp_guesses(s.mtp_guesses < 0 ? 3 : s.mtp_guesses),   // auto: the proven gear (3); deeper gears are earned on the 2s clock, never granted at seed
      ngram_guesses(s.ngram_guesses < 0 ? 4 : s.ngram_guesses),   // -1 (auto) starts at 4, then follows the accept rate
      repeats(std::max(s.ngram_match, 3), 64, (size_t) e.max_context() + 4096),
      policy(most),
      block_on(s.block && e.drafts() && s.mtp_guesses != 0) {
    // The disk tier's plug point: the admit lambda above is built before this object exists, so the
    // engine and the store are handed to it here, once.  Nothing reads these two unless the arm is on.
    conv_disk_ctx().engine = &e;
    conv_disk_ctx().kept = &kept;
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
        const bool room = hyper::core::conversation_memory_admit(hyper::core::available_host_bytes(), bytes, floor);
        // The disk arm rides the same grant: the verdict returned below is unchanged, and this call
        // returns on its first line unless HYPER_QWEN4_CONV_DISK=1 and a directory were given
        // (conv_disk_after_admit, below).  Off, unset or no directory: not one ParkStore call.
        if (room) conv_disk_after_admit();
        return room;
    };
    // The disk restore hook rides the same gate as the disk write's admit half: set only when the
    // arm is on and a directory was given, so an unarmed run's options are today's statement for
    // statement.  The lambda re-reads conv_disk_ctx() at call time, like conv_disk_after_admit.
    if (conv_disk_armed() && !hyper::cli::conv_disk_setting().dir.empty())
        o.disk_restore = [](const std::vector<int32_t>& ids, hyper::DiskRestore& out) {
            return conv_disk_try_restore(ids, out);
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
    // HYPER_QWEN4_KV_SNAPSHOT_PACK=1 changes what a row's bytes mean, and the packed stride is already in
    // "row" above; naming the arm too refuses a packed file under an unpacked run (and the reverse) even
    // for a shape with no saved indexer row to move the stride.  The arm adds its field only when on, so
    // an unpacked run binds exactly as before and its files stay byte-identical.
    if (hyper::qwen4::kv_snapshot_pack_armed(std::getenv("HYPER_QWEN4_KV_SNAPSHOT_PACK")))
        b.u64("kv-snapshot-pack", 1);
    b.u64("state", engine.state_bytes());
    return b.digest();
}

// ---- the conversation disk tier (RAW/ref/qwen4-upstream-2026-12-10/disk-tier-vs-ours.md;
// restore design RAW/ref/qwen4-upstream-2026-12-10/conv-disk-restore-design.md) ----
//
// Armed (HYPER_QWEN4_CONV_DISK=1) with a directory and a budget, a conversation the RAM cache
// admits is ALSO written to one kv_host::ParkStore file (QPS2, 1 MiB pages): the model identity
// first, the token ids, the engine's own row stream (tokens * row_bytes), then the trailing
// checkpoint meta block -- prompt, state_bytes/row_bytes, idx_basis and the last-two-plus-end
// checkpoint states -- and its digest.  The store builds its blob in host RAM before it writes, so
// this is evict-after-the-fact, not a straight-to-disk overflow, and RAM admission is unchanged.
//
// Rows alone cannot resume: load_state() needs the recurrent state at the resume position, and
// re-reading the last token after loading rows does NOT rebuild it -- the state before that token
// is exactly what is missing.  That is what the meta block carries, so the writer below refuses to
// park without marks, and conv_disk_try_restore() (the resume() hook's body) refuses QPS1 files --
// rows with no meta -- by name and falls back to today's re-read from token 0.

bool conv_disk_armed() {
    // Read once: the arm cannot change under a run.  Only the exact word "1" arms it; the compiled
    // default is hyper::cli::kEnvConvDiskDefault (off) in runtime/cli/defaults.hpp.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_CONV_DISK");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// The bytes this process has parked under the arm.  No disk-parked-bytes counter existed, so the
// budget is kept against this one: a write that would cross --conversation-cache-disk-mib is refused
// by name and writes nothing.  Single-threaded, as the conversation store is.
uint64_t conv_disk_written = 0;

// The file's name is the same hash the identity carries, plus the conversation's tokens, so a later
// run computes the same path with no index on disk.
std::string conv_disk_path(const std::string& dir, uint64_t identity, const std::vector<int32_t>& ids) {
    uint64_t h = 0xcbf29ce484222325ull;   // FNV-1a, only to name the file
    for (const int32_t t : ids) {
        h ^= (uint64_t) (uint32_t) t;
        h *= 0x100000001b3ull;
    }
    const std::string sep = dir.back() == '/' || dir.back() == '\\' ? std::string() : std::string("/");
    char name[64];
    std::snprintf(name, sizeof name, "conv-%016llx-%016llx.qps", (unsigned long long) identity,
                  (unsigned long long) h);
    return dir + sep + name;
}

// The resume() hook's body: scan the park directory for this identity's files, probe each one, and
// hand back the best candidate -- the largest checkpoint mark a prompt starting with the file's
// tokens can be taken up from (marked()'s rule), ties by the longest common prefix.  The filename
// hashes the whole parked token list, which a later prompt extends, so the incoming hash never
// matches and only the scan can find a file: the <identity16> prefix in the name filters models
// for free, and peek()'s identity check binds the engine version, model head/tail, KV format and
// rotation, row_bytes and the pack arm before a token is trusted.  Every refusal is one log line
// and installs nothing; no candidate returns false and resume() re-reads from token 0, as today.
// The full read re-verifies the tokens the probe saw, so a file changed under the scan is refused.
bool conv_disk_try_restore(const std::vector<int32_t>& ids, hyper::DiskRestore& out) {
    if (!conv_disk_armed()) return false;
    const hyper::cli::ConvDiskSetting& set = hyper::cli::conv_disk_setting();
    if (set.dir.empty() || set.mib < 1) return false;
    ConvDiskCtx& ctx = conv_disk_ctx();
    if (!ctx.engine) return false;
    Engine& e = *ctx.engine;
    try {
        const uint64_t budget = (uint64_t) set.mib << 20;
        const uint64_t identity = session_binds(e);
        hyper::kv_host::ModelIdentity expect;
        expect.bytes.resize(8);
        for (int i = 0; i < 8; ++i) expect.bytes[(size_t) i] = (uint8_t) (identity >> (8 * i));
        expect.arch = e.arch_name();
        expect.sample = 0;
        char prefix_buf[32];
        std::snprintf(prefix_buf, sizeof prefix_buf, "conv-%016llx-", (unsigned long long) identity);
        const std::string prefix(prefix_buf);

        std::string best_path;
        hyper::kv_host::PeekView best;
        int64_t best_at = 0, best_common = -1;
        std::error_code ec;
        std::filesystem::directory_iterator it(set.dir, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path path = it->path();
            const std::string name = path.filename().string();
            if (name.rfind(prefix, 0) != 0) continue;
            if (name.size() < 4 || name.compare(name.size() - 4, 4, ".qps") != 0) continue;
            const std::string file = path.string();
            const uint64_t file_bytes = it->file_size(ec);
            if (ec || file_bytes == 0) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: file is empty "
                                     "or cannot be sized); the prompt is read again\n",
                             file.c_str());
                ec.clear();
                continue;
            }
            hyper::kv_host::PeekView pk;
            hyper::kv_host::ParkStore probe(0);
            std::string err;
            if (!probe.peek(file, expect, pk, err)) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: %s); the prompt "
                                     "is read again\n",
                             file.c_str(), err.c_str());
                continue;
            }
            if (pk.file_bytes > budget) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: file bytes outside "
                                     "the %lld MiB budget); the prompt is read again\n",
                             file.c_str(), set.mib);
                continue;
            }
            if (pk.version != 2 || !pk.has_meta) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: QPS1 file carries "
                                     "no checkpoint meta; rows alone cannot resume); the prompt is "
                                     "read again\n",
                             file.c_str());
                continue;
            }
            if (pk.tokens.empty() || pk.tokens.size() > (size_t) e.max_context()) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: tokens outside "
                                     "max_context); the prompt is read again\n",
                             file.c_str());
                continue;
            }
            if (pk.row_bytes != (uint64_t) e.row_bytes() ||
                pk.state_bytes != (uint64_t) e.state_bytes()) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: row_bytes/"
                                     "state_bytes do not match this engine); the prompt is read again\n",
                             file.c_str());
                continue;
            }
            if (pk.prompt > pk.tokens.size() || pk.mark_positions.empty() ||
                pk.mark_positions.size() > 64) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: checkpoint meta "
                                     "fields out of range); the prompt is read again\n",
                             file.c_str());
                continue;
            }
            if (pk.idx_basis != (uint32_t) e.indexer_basis()) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: indexer basis %u "
                                     "in the file, %d in this run); the prompt is read again\n",
                             file.c_str(), pk.idx_basis, e.indexer_basis());
                continue;
            }
            if (pk.planes != 1 || pk.bytes_per_token != (uint64_t) e.row_bytes() ||
                pk.payload_bytes != (uint64_t) pk.tokens.size() * e.row_bytes()) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: plane shape is "
                                     "not the one-row-stream shape); the prompt is read again\n",
                             file.c_str());
                continue;
            }
            int64_t common = 0;
            while ((size_t) common < pk.tokens.size() && (size_t) common < ids.size() &&
                   pk.tokens[(size_t) common] == ids[(size_t) common])
                ++common;
            const int64_t limit = ids.empty() ? -1 : std::min(common, (int64_t) ids.size() - 1);
            int64_t at = 0;
            for (const int64_t pos : pk.mark_positions)
                if (pos <= limit) at = pos;
            if (at <= 0) continue;
            if (at > best_at || (at == best_at && common > best_common)) {
                best_at = at;
                best_common = common;
                best_path = file;
                best = pk;
            }
        }
        if (best_at <= 0) return false;

        hyper::kv_host::ConversationView view;
        view.identity = expect;
        hyper::kv_host::ParkStore store(0);
        std::string err;
        if (!store.resume(best_path, view, err)) {
            std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: full read: %s); the "
                                 "prompt is read again\n",
                         best_path.c_str(), err.c_str());
            return false;
        }
        if (view.tokens != best.tokens) {
            std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: file changed between "
                                 "probe and resume); the prompt is read again\n",
                         best_path.c_str());
            return false;
        }
        if (!view.meta.present) {
            std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: QPS1 file carries no "
                                 "checkpoint meta; rows alone cannot resume); the prompt is read again\n",
                         best_path.c_str());
            return false;
        }
        if (view.planes.size() != 1 || view.planes[0].bytes_per_token != (uint64_t) e.row_bytes()) {
            std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: plane shape is not "
                                 "the one-row-stream shape); the prompt is read again\n",
                         best_path.c_str());
            return false;
        }
        bool has_at = false;
        for (const hyper::kv_host::CheckpointState& mark : view.meta.marks) {
            if (mark.bytes.size() != (size_t) view.meta.state_bytes) {
                std::fprintf(stderr, "hyper: conversation disk: restore refused (%s: checkpoint state "
                                     "bytes do not match state_bytes); the prompt is read again\n",
                             best_path.c_str());
                return false;
            }
            has_at = has_at || mark.pos == best_at;
        }
        if (!has_at) return false;
        out.tokens = view.tokens;
        out.prompt = (int64_t) view.meta.prompt;
        out.row_bytes = view.meta.row_bytes;
        out.state_bytes = view.meta.state_bytes;
        out.marks.clear();
        for (const hyper::kv_host::CheckpointState& mark : view.meta.marks)
            out.marks.emplace_back(mark.pos, mark.bytes);
        out.rows = view.planes[0].bytes;
        out.at = best_at;
        std::fprintf(stderr, "hyper: conversation disk: restored %lld tokens from %s at %lld "
                             "(checkpoint meta); %lld tokens re-read\n",
                     (long long) best_at, best_path.c_str(), (long long) best_at,
                     (long long) ids.size() - best_at);
        return true;
    } catch (...) {
        return false;
    }
}

// The admit lambda's disk half: the conversation the RAM cache is about to admit to host memory.  A
// park's admission and the answer-end checkpoint's admission both pass here, and both write a whole
// conversation.  Off, unset or an empty directory returns at the first tests; an armed run with a
// directory and a budget writes one file and logs one line.  Every failure is a line and no file:
// the RAM park goes on either way.
void conv_disk_after_admit() {
    if (!conv_disk_armed()) return;
    const hyper::cli::ConvDiskSetting& set = hyper::cli::conv_disk_setting();
    if (set.dir.empty()) return;
    ConvDiskCtx& ctx = conv_disk_ctx();
    if (!ctx.engine || !ctx.kept) return;
    Engine& e = *ctx.engine;
    Conversations<Engine>& kept = *ctx.kept;
    if (set.mib < 1) {
        static bool said = false;
        if (!said && hyper::subsystem_log_enabled()) {
            said = true;
            std::fprintf(stderr, "hyper: conversation disk: HYPER_QWEN4_CONV_DISK=1 and a directory, but "
                                 "--conversation-cache-disk-mib is 0; nothing is written\n");
        }
        return;
    }
    const uint64_t budget = (uint64_t) set.mib << 20;
    const std::vector<int32_t>& ids = kept.seq();
    const size_t row = e.row_bytes();
    if (ids.empty() || row == 0) return;
    // The rows are copied out of the engine, so it must hold exactly these: the answer-end
    // checkpoint asks only at pos == length, and a park whose last checkpoint is short of the read
    // skips here instead of writing a row stream the conversation does not have.
    if (e.pos() != (int64_t) ids.size()) return;
    try {
        hyper::kv_host::ConversationView view;
        view.tokens = ids;
        const uint64_t identity = session_binds(e);   // the same binding the session files use
        view.identity.bytes.resize(8);
        for (int i = 0; i < 8; ++i) view.identity.bytes[(size_t) i] = (uint8_t) (identity >> (8 * i));
        view.identity.arch = e.arch_name();
        hyper::kv_host::PlaneSpan plane;
        plane.layer = 0;
        plane.plane = 0;
        plane.first_block = 0;
        plane.blocks = 0;   // one tiled row stream: the host tier's block map is not in this file
        plane.bytes_per_token = row;
        plane.bytes.resize((size_t) ids.size() * row);
        e.save_rows(0, (int64_t) ids.size(), plane.bytes.data());
        view.planes.push_back(std::move(plane));
        // QPS2 meta: the checkpoint states save() would keep (the last two marks before the end
        // plus the end mark), the prompt length, and the indexer basis -- a different axis from
        // the header's indexer_pooled flag, stored beside it and never overloading it.  No marks,
        // no file: rows alone cannot resume (see the tier comment above).
        std::vector<std::pair<int64_t, std::vector<uint8_t>>> saved = kept.saved_marks();
        if (saved.empty()) {
            std::fprintf(stderr, "hyper: conversation disk: no checkpoint marks to park with; the "
                                 "conversation is not written\n");
            return;
        }
        const uint64_t state = e.state_bytes();
        for (const auto& mark : saved) {
            if (mark.second.size() != (size_t) state) {
                std::fprintf(stderr, "hyper: conversation disk: checkpoint state bytes do not match "
                                     "state_bytes; the conversation is not written\n");
                return;
            }
        }
        view.meta.present = true;
        view.meta.prompt = (uint64_t) kept.prompt_len();
        view.meta.state_bytes = state;
        view.meta.row_bytes = row;
        view.meta.idx_basis = (uint32_t) e.indexer_basis();
        for (auto& [pos, mark_bytes] : saved)
            view.meta.marks.push_back({pos, std::move(mark_bytes)});
        const uint64_t bytes = (uint64_t) view.planes[0].bytes.size() + (uint64_t) ids.size() * 4 + 128 +
                               (uint64_t) saved.size() * (8 + state) + 72;
        if (bytes > budget || conv_disk_written + bytes > budget) {
            std::fprintf(stderr, "hyper: conversation disk: %llu MiB over the %lld MiB budget "
                                 "(--conversation-cache-disk-mib); the conversation is not written\n",
                         (unsigned long long) (bytes >> 20), set.mib);
            return;
        }
        const std::string path = conv_disk_path(set.dir, identity, ids);
        hyper::kv_host::ParkStore store(0);
        std::string err;
        if (!store.park(path, view, budget, err)) {
            std::fprintf(stderr, "hyper: conversation disk: %s\n", err.c_str());
            return;
        }
        conv_disk_written += store.bytes();
        std::fprintf(stderr, "hyper: conversation disk: parked %lld tokens, %lld MiB to %s "
                             "(QPS2 checkpoint meta; restored by identity scan)\n",
                     (long long) ids.size(), (long long) (store.bytes() >> 20), path.c_str());
    } catch (...) {
        // A park that cannot be built is not an admission failure: RAM keeps the conversation.
    }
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
