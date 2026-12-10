// src/hyper/arch/qwen4/cache/conversations.hpp - the conversations a server has read, kept so that a prompt which starts like one of
// them is not read again from its first token.
//
// The engine holds one sequence at a time.  Coming back to an earlier point of a sequence takes two things: the
// recurrent state at that point, which is a checkpoint, and the rows its tokens left in the attention caches.  The
// rows of the sequence in the engine are there already.  A conversation that makes room for another is parked:
// its rows are copied to host memory, up to its last checkpoint.  What is saved is written once and never changed,
// so conversations that start alike share it, and a parked conversation comes back bit for bit.  Between requests
// it leaves the process for the file cache (release(), spill.hpp).
//
// Nothing here knows the model.  E is the engine:
//     void reset();
//     size_t state_bytes() const;  void save_state(uint8_t*);  void load_state(const uint8_t*, int64_t pos);
//     size_t row_bytes() const;    void save_rows(int64_t first, int64_t n, uint8_t*);
//     void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);
//     size_t snapshot_quantum() const;  // 1: today; above 1: a parked blob's ends round to this boundary
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "spill.hpp"
#include "model/qwen4_layout.hpp"

namespace hyper {

/// What a disk_restore hook (CacheOptions) hands resume() when a parked file on disk can take the
/// prompt up from a checkpoint: the file's tokens, the prompt length and checkpoint states the
/// QPS2 meta carried, the whole row stream, and the mark resume() goes to.  Rows alone are never
/// enough -- without a state at `at` the recurrent history cannot be rebuilt from the last token.
struct DiskRestore {
    std::vector<int32_t> tokens;
    int64_t prompt = 0;
    std::vector<std::pair<int64_t, std::vector<uint8_t>>> marks;
    std::vector<uint8_t> rows;
    uint64_t row_bytes = 0;
    uint64_t state_bytes = 0;
    int64_t at = 0;
};

struct CacheOptions {
    int checkpoints = 6;       ///< kept per conversation; 0: a prompt is reread unless it goes on from the last token
    int64_t every = 2048;      ///< a checkpoint every so many prompt tokens, besides the one at a prompt's end and
                               ///< the one where its last turn begins (turn_at()); 0: none
    int64_t park_mib = 0;      ///< host memory for parked conversations; 0: none is parked
    int park_slots = 4;        ///< parked conversations at most
    int64_t park_min = 1024;   ///< a conversation with fewer tokens before its last checkpoint is not parked
    std::function<bool(size_t)> admit;   ///< whether the host can spare this many bytes; unset: it can
    std::function<bool(const std::vector<int32_t>&, DiskRestore&)> disk_restore;  ///< disk-tier restore probe (session.cpp); unset: no disk restore, resume() re-reads as before
    FILE* log = nullptr;       ///< where parking is reported; the server reads these lines
};

template<class E>
class Conversations {
public:
    Conversations(E& engine, CacheOptions o)
        : e_(engine), o_(std::move(o)), slots_((size_t) std::max(o_.park_slots, 0) + 1) {}

    /// The tokens the engine has read.
    const std::vector<int32_t>& seq() const { return slots_[cur_].seq; }

    /// The first prompt_len() tokens of the conversation are the prompt the client sent.
    int64_t prompt_len() const { return cur().prompt; }

    /// The checkpoints save() would write, as (pos, state bytes): the last two marks before the end
    /// and the end mark, synthesized from the engine when no mark sits there (save()'s selection).
    /// Empty: the engine holds no conversation; the engine must be at its end when the end state is
    /// synthesized, which the disk writer checks before it calls this.
    std::vector<std::pair<int64_t, std::vector<uint8_t>>> saved_marks() {
        const Slot& s = cur();
        std::vector<std::pair<int64_t, std::vector<uint8_t>>> out;
        if (s.seq.empty()) return out;
        const size_t state = e_.state_bytes();
        out.reserve(marks_saved(s));
        for (size_t k = first_saved(s); k < s.marks.size(); ++k) {
            if (!s.marks[k].state) return {};
            const uint8_t* b = s.marks[k].state->data();
            out.emplace_back(s.marks[k].pos, std::vector<uint8_t>(b, b + state));
        }
        if (!at_end(s)) {
            std::vector<uint8_t> b(state);
            e_.save_state(b.data());
            out.emplace_back(len(s), std::move(b));
        }
        return out;
    }

    /// Leaves the engine at the furthest point of `ids` that can be come back to, and returns that position.
    int64_t resume(const std::vector<int32_t>& ids) {
        const int64_t n = (int64_t) ids.size();
        turn_ = -1;
        size_t best = cur_;
        int64_t at = 0, same = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const int64_t c = common(slots_[i].seq, ids), r = reach(i, c, n);
            if (r > at || (r == at && i == cur_)) best = i, at = r, same = c;
        }
        ++clock_;
        // The pinned conversation (pin()) gets the prompt further than any kept one: the engine takes a copy of it.
        if (const int64_t far = marked(pinned_, common(pinned_.seq, ids), n); far > at) return from_pinned(far);
        if (at == 0) {
            // Nothing kept in RAM starts like this.  The disk tier gets its one chance here, before
            // the re-read below: its hook, set only under HYPER_QWEN4_CONV_DISK, scans the park
            // directory and hands back a candidate only when identity, meta and plane gates all
            // pass.  Any refusal, or a candidate disk_prepare() will not take, leaves `at` at 0 and
            // the statement-for-statement re-read runs, so the caller reads `ids` from token 0.
            if (o_.disk_restore) {
                DiskRestore cand;
                bool offered = false;
                try {
                    offered = o_.disk_restore(ids, cand);
                } catch (...) {
                    offered = false;
                }
                Slot built;
                if (offered && disk_prepare(cand, ids, built)) {
                    if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
                    slots_[cur_] = std::move(built);
                    cut(cur(), cand.at);
                    try {
                        e_.load_rows(cur().rows[0].blob->data(), 0, (int64_t) cand.tokens.size(), 0, cand.at);
                        const uint8_t* state = state_at(cur(), cand.at);
                        if (!state) throw std::bad_alloc();
                        e_.load_state(state, cand.at);
                    } catch (...) {
                        // Mid-load truncation, as restore()'s Restored::cut: no conversation is held.
                        slots_[cur_] = Slot{};
                        try {
                            e_.reset();
                        } catch (...) {
                        }
                        return 0;  // mid-load cut: the caller re-reads from token 0
                    }
                    while (cur().marks.size() > (size_t) std::max(o_.checkpoints, 0)) {
                        std::vector<int64_t> pos;
                        for (const Checkpoint& m : cur().marks) pos.push_back(m.pos);
                        cur().marks.erase(cur().marks.begin() + (std::ptrdiff_t) drop_of(pos));
                    }
                    cur().stamp = clock_;
                    return cand.at;
                }
            }
            // nothing kept starts like this
            if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
            slots_[cur_] = Slot{};
            e_.reset();
        } else if (best != cur_ || at < len(cur())) {
            if (best != cur_) enter(best, at);
            // The conversation is left at `at`.  If the prompt the client sent for it went on from there, the
            // client may send that again, so the conversation is parked and this one goes on in a copy.
            if (same >= cur().prompt || !branch(at)) cut(cur(), at);
            e_.load_state(state_at(cur(), at), at);
        }
        cur().stamp = clock_;
        return at;
    }

    /// One more checkpoint of the prompt resume() took up: where its chat's last turn begins, which the server
    /// knows from the template.  The chat's next request renders the conversation up to there as this one does,
    /// but this turn's header and reply not always in the same tokens (a template drops the reply's thinking), so
    /// the checkpoint before the prompt's last token is seldom where it goes on from.  A place the read does not
    /// pass adds none.
    void turn_at(int64_t at) { turn_ = at; }

    /// Of `want` tokens from position `at`, how many to read before the next checkpoint is due.
    int64_t until_checkpoint(int64_t at, int64_t want) const {
        if (o_.checkpoints < 1) return want;
        if (o_.every > 0) want = std::min(want, (at / o_.every + 1) * o_.every - at);
        return turn_ > at ? std::min(want, turn_ - at) : want;
    }

    /// Before the engine reads the token at `at`; `last` says it is the prompt's last.  Takes a checkpoint if one is
    /// due.  One sits before the last token of every prompt, so coming back to it leaves a token to read and the
    /// logits that come with it.
    void before(int64_t at, bool last) {
        if (o_.checkpoints < 1 || at < 1 || (!last && at != turn_ && (o_.every < 1 || at % o_.every != 0))) return;
        if (const BlobPtr b = mark(at)) e_.save_state(b->data());
    }

    /// The answer's last read token is in the engine: take a checkpoint at that place, so that a next turn which
    /// starts with this answer goes on from its end instead of reading the answer again.  It is the same ring as
    /// before()'s and mark()'s, so the checkpoint count and the drop rule bound it; nothing here parks, evicts or
    /// touches the pinned conversation.  False: no checkpoint was taken (the ring is off, the engine is at the
    /// start, one is there already, no memory for the state, or the host cannot spare its bytes).
    bool after_answer() {
        if (o_.checkpoints < 1 || len(cur()) < 1) return false;
        if (o_.admit && !o_.admit(e_.state_bytes())) return false;
        const BlobPtr b = mark(len(cur()));
        if (!b) return false;
        e_.save_state(b->data());
        return true;
    }

    /// For an engine that reads past checkpoints in one go, of n tokens from `at`: the checkpoints due after the
    /// read's first token.  `out` gets, for each, how many of the read's tokens come before it and where its
    /// state_bytes() go; null where no state is wanted, and the engine still breaks its work there as if one
    /// were.  The engine writes a state when it has it.  The checkpoints are the conversation's once read() has
    /// the read's tokens, and not at all when the read is given up (rewind()).
    ///
    /// A state is wanted for the checkpoints the conversation would still have, had each been taken in turn as
    /// before() takes one.  A long prompt has more due than are kept, and a state can be hundreds of MiB.
    void inside(int64_t at, int64_t n, std::vector<std::pair<int64_t, uint8_t*>>& out) {
        out.clear();
        due_.clear();
        after_.clear();
        if (o_.checkpoints < 1) return;
        std::vector<int64_t> due;
        if (o_.every > 0)
            for (int64_t p = (at / o_.every + 1) * o_.every; p < at + n; p += o_.every) due.push_back(p);
        if (turn_ > at && turn_ < at + n && (o_.every < 1 || turn_ % o_.every != 0))
            due.insert(std::upper_bound(due.begin(), due.end(), turn_), turn_);
        if (due.empty()) return;
        for (const Checkpoint& m : cur().marks) after_.push_back(m.pos);
        for (const int64_t p : due) {
            after_.push_back(p);
            while (after_.size() > (size_t) o_.checkpoints) after_.erase(after_.begin() + (std::ptrdiff_t) drop_of(after_));
        }
        for (const int64_t p : due) {
            const bool stays = std::find(after_.begin(), after_.end(), p) != after_.end();
            due_.push_back({p, stays ? blob(e_.state_bytes()) : nullptr});
            out.emplace_back(p - at, due_.back().state ? due_.back().state->data() : nullptr);
        }
    }

    /// The engine has read these tokens.  A read that inside() was asked about is done with them, and its
    /// checkpoints take their places.
    void read(const int32_t* t, int64_t n) {
        Slot& s = cur();
        s.seq.insert(s.seq.end(), t, t + n);
        if (due_.empty()) return;
        const auto stays = [&](const Checkpoint& m) {
            return m.state && std::find(after_.begin(), after_.end(), m.pos) != after_.end();
        };
        std::vector<Checkpoint> marks;
        for (const Checkpoint& m : s.marks)
            if (stays(m)) marks.push_back(m);
        for (const Checkpoint& m : due_)
            if (stays(m)) marks.push_back(m);
        s.marks = std::move(marks);
        due_.clear();
    }

    /// A read was given up part way: what it left in the engine is not the conversation's, and the checkpoints
    /// inside it are not taken.  The conversation goes back to its last checkpoint, which the engine is left
    /// at, or is forgotten when it has none.  Returns where the conversation is then.
    int64_t rewind() {
        due_.clear();
        Slot& s = cur();
        if (s.marks.empty()) {
            slots_[cur_] = Slot{};
            e_.reset();
            return 0;
        }
        const int64_t at = s.marks.back().pos;
        cut(s, at);
        e_.load_state(s.marks.back().state->data(), at);
        return at;
    }
    /// The first n tokens of the conversation are the prompt the client sent.
    void prompt_was(int64_t n) { cur().prompt = std::min(n, len(cur())); }
    /// After an engine error: the conversation being read is lost.  The caller resets the engine.
    void drop() {
        slots_[cur_] = Slot{};
        due_.clear();
    }

    /// After an unrecoverable engine error: the current conversation, every parked copy and every checkpoint are
    /// forgotten, so a retry cannot resume from a state the error came from.  The pinned conversation is a known
    /// good prompt read before the error, so it stays.  The caller resets the engine.
    void drop_all() {
        for (Slot& s : slots_) s = Slot{};
        due_.clear();
        after_.clear();
        turn_ = -1;
    }

    /// The engine's sequence is about to hold another conversation, read elsewhere (a batch slot's copy): the one
    /// it holds is parked, as resume() parks it, or forgotten.  adopt() then says what it holds.
    void leave() {
        if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
        slots_[cur_] = Slot{};
        due_.clear();
    }
    /// The engine holds `seq` now, with the state at its end: a prompt that goes on from there reads none of it.
    void adopt(std::vector<int32_t> seq) {
        Slot& s = cur();
        s = Slot{};
        s.seq = std::move(seq);
        s.prompt = len(s);
        s.stamp = ++clock_;
    }

    // A session file's part of the conversation in the engine, to come back to in another run of the engine
    // (SAVE and RESTORE in main.cpp, which bind the file to the model and hash it).  The bytes, in order: a Saved,
    // the tokens, each checkpoint's position and state with the state at the conversation's end as the last,
    // then the rows in pieces of Saved::piece_rows rows, each as the engine's save_rows() writes it.
    //
    // Of the conversation's checkpoints a file has the last two: where its last turn began and the end of its
    // prompt, which is where its next turn goes on from when not from its end.  A state is 63 MiB,
    // and with all of them the file of a 24K conversation was half states.  An edit before those two is read
    // from the start after a restore.
    struct Saved {
        uint64_t row_bytes, state_bytes, tokens, prompt, marks, piece_rows;
        uint64_t idx_basis;   ///< the indexer cache's basis (QSA: 0 unrotated, 1 rotated); a file without the
                              ///< field is read as 0, which is what the cache was before the rotation arm
    };
    /// What save() writes for the conversation as it stands; 0: the engine holds none.
    uint64_t save_bytes() const {
        const Slot& s = cur();
        const uint64_t n = (uint64_t) len(s);
        return n == 0 ? 0 : sizeof(Saved) + n * 4 + marks_saved(s) * (8 + e_.state_bytes()) + n * e_.row_bytes();
    }
    /// put(data, bytes) gets save_bytes() bytes, the rows in pieces of `piece` bytes at most, and returns false
    /// to stop.  The engine must be at the conversation's end.  The conversation stays as it is.  False: put
    /// stopped, or there was no memory for a piece.
    template<class Put>
    bool save(size_t piece, Put&& put) {
        const Slot& s = cur();
        const int64_t n = len(s);
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
        const Saved head{row, state, (uint64_t) n, (uint64_t) s.prompt, marks_saved(s), (uint64_t) per,
                         (uint64_t) e_.indexer_basis()};
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[std::max((size_t) per * row, state)]);
        if (n < 1 || !buf || !put(&head, sizeof head) || !put(s.seq.data(), (size_t) n * 4)) return false;
        for (size_t k = first_saved(s); k < s.marks.size(); ++k) {
            const Checkpoint& m = s.marks[k];
            if (!m.state->data() || !put(&m.pos, 8) || !put(m.state->data(), state)) return false;
        }
        if (!at_end(s)) {
            e_.save_state(buf.get());
            if (!put(&n, 8) || !put(buf.get(), state)) return false;
        }
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            e_.save_rows(first, m, buf.get());
            if (!put(buf.get(), (size_t) m * row)) return false;
        }
        return true;
    }

    enum class Restored {
        ok,
        other,    ///< not what save() writes for this engine and `bytes`, or longer than `most` tokens; nothing changed
        memory,   ///< no memory for it; nothing changed
        cut,      ///< get() ended inside the rows: the engine holds no conversation now
    };
    /// What save() wrote, `bytes` of it from get(data, bytes), becomes the conversation in the engine, with its
    /// checkpoints.  The one that was there is parked if it can be.  The caller that then finds the bytes were
    /// not the saved ones (a hash) calls drop() and resets the engine.
    template<class Get>
    Restored restore(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
        if (!buf) return Restored::memory;
        // from here the engine holds the file's conversation, or none
        leave();
        e_.reset();
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            if (!get(buf.get(), (size_t) m * row)) {
                e_.reset();
                return Restored::cut;
            }
            e_.load_rows(buf.get(), first, m, first, m);
        }
        e_.load_state(in.marks.back().state->data(), n);
        while (!in.marks.empty() && in.marks.size() > (size_t) std::max(o_.checkpoints, 0)) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
            in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
        }
        in.prompt = (int64_t) head.prompt;
        in.stamp = ++clock_;
        slots_[cur_] = std::move(in);
        return Restored::ok;
    }

    /// What save() wrote becomes the pinned conversation, in place of one pinned before: a system prompt that every
    /// chat starts with, read once.  It is kept beside the others with its rows in memory, as a parked one's, but
    /// outside the budget and the slots, and nothing pushes it out.  A prompt that starts with it goes on from a
    /// copy of it (resume()), so it stays as it was read.  The engine is not touched.  The result is restore()'s;
    /// cut: get() ended inside the rows, and nothing is pinned.  The caller that then finds the bytes were not the
    /// saved ones calls unpin().
    template<class Get>
    Restored pin(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        pinned_ = Slot{};
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            const BlobPtr b = blob((size_t) m * row);
            if (!b) return Restored::memory;
            if (!get(b->data(), (size_t) m * row)) return Restored::cut;
            in.rows.push_back({b, first, m, m});
        }
        in.prompt = n;
        pinned_ = std::move(in);
        return Restored::ok;
    }
    void unpin() { pinned_ = Slot{}; }
    /// The pinned conversation's tokens (0: none), and the bytes its rows and states take.
    int64_t pinned_tokens() const { return len(pinned_); }
    size_t pinned_bytes() const {
        size_t bytes = 0;
        for (const Checkpoint& m : pinned_.marks) bytes += m.state->bytes();
        for (const Rows& r : pinned_.rows) bytes += r.blob->bytes();
        return bytes;
    }

    /// Between requests: what the parked conversations hold leaves the process.  On the laptop four parked
    /// conversations held 1.1 to 1.7 GB, one of 29K tokens 1.05 GB.  The one in the engine keeps its
    /// states in memory: every request saves one (63 MB), and the next request most likely goes on
    /// from it, so written to the disk it would mostly be read back at once.
    void release() const {
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == cur_) continue;
            for (const Checkpoint& m : slots_[i].marks) m.state->release();
            for (const Rows& r : slots_[i].rows) r.blob->release();
        }
        for (const Checkpoint& m : pinned_.marks) m.state->release();
        for (const Rows& r : pinned_.rows) r.blob->release();
    }

    /// The parked conversations, the bytes they hold, and how many were pushed out so far.
    size_t parked() const { return held(slots_.size()).count; }
    size_t parked_bytes() const { return held(slots_.size()).bytes; }
    size_t evictions() const { return evictions_; }

private:
    using Clock = std::chrono::steady_clock;

    using Blob = Spill;
    using BlobPtr = std::shared_ptr<const Blob>;
    struct Checkpoint {
        int64_t pos;
        BlobPtr state;
    };
    // The blob holds `count` rows from row `first`; the first `keep` of them are this conversation's.
    struct Rows {
        BlobPtr blob;
        int64_t first, count, keep;
    };
    struct Slot {
        std::vector<int32_t> seq;
        int64_t prompt = 0;             // seq's first tokens that the client sent
        std::vector<Checkpoint> marks;  // by position
        std::vector<Rows> rows;         // back to back from row 0; a parked conversation has all of its rows
        uint64_t stamp = 0;
    };
    struct Held {
        size_t count = 0, bytes = 0;
    };

    Slot& cur() { return slots_[cur_]; }
    const Slot& cur() const { return slots_[cur_]; }
    static int64_t len(const Slot& s) { return (int64_t) s.seq.size(); }
    static int64_t saved(const Slot& s) { return s.rows.empty() ? 0 : s.rows.back().first + s.rows.back().keep; }
    // The checkpoints save() writes: the last two before the conversation's end, and one at its end, which is
    // the conversation's own when it has one there.
    static bool at_end(const Slot& s) { return !s.marks.empty() && s.marks.back().pos == len(s); }
    static size_t first_saved(const Slot& s) {
        const size_t keep = at_end(s) ? 3 : 2;
        return s.marks.size() > keep ? s.marks.size() - keep : 0;
    }
    static uint64_t marks_saved(const Slot& s) { return s.marks.size() - first_saved(s) + (at_end(s) ? 0 : 1); }

    static int64_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
        return (int64_t) n;
    }

    // How far into a prompt of n tokens slot i gets it, given that they start with `same` tokens alike.
    int64_t reach(size_t i, int64_t same, int64_t n) const {
        const Slot& s = slots_[i];
        if (i == cur_ && same > 0 && same == len(s) && n > same) return same;   // the engine is right there
        return marked(s, same, n);
    }
    // The last checkpoint of s a prompt of n tokens can be taken up from, when they start with `same` tokens alike.
    static int64_t marked(const Slot& s, int64_t same, int64_t n) {
        int64_t at = 0;
        for (const Checkpoint& m : s.marks)
            if (m.pos <= std::min(same, n - 1)) at = m.pos;
        return at;
    }

    // The start of what save() wrote, for restore() and pin(): the sizes checked against this engine and `bytes`,
    // the tokens and the checkpoints with their states.  The checkpoints are taken as a request's are (mark()),
    // without asking CacheOptions::admit: that is for what parking adds, and on a PC whose RAM the model fills
    // the question refused every restore.
    template<class Get>
    Restored read_start(uint64_t bytes, int64_t most, size_t piece, Get&& get, Saved& head, Slot& in) {
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        // A session file's header has carried six fields since it shipped.  The seventh, the indexer cache's
        // basis, came with HYPER_QWEN4_IDX_ROTATE: a file written before it has the six-field header, and the
        // byte total says which form this is (the new header is exactly eight bytes longer).  No field is
        // basis 0, the basis every cache had before the arm existed.
        constexpr size_t kLegacyHead = 6 * sizeof(uint64_t);
        uint64_t f[6] = {};
        head = Saved{};
        if (bytes < kLegacyHead || !get(f, kLegacyHead)) return Restored::other;
        head.row_bytes = f[0], head.state_bytes = f[1], head.tokens = f[2];
        head.prompt = f[3], head.marks = f[4], head.piece_rows = f[5];
        if (head.row_bytes != row || head.state_bytes != state || head.tokens == 0 ||
            head.tokens > (uint64_t) most || head.prompt > head.tokens || head.marks == 0 || head.marks > 64 ||
            head.piece_rows == 0 ||
            head.piece_rows > std::max<uint64_t>(piece / std::max<size_t>(row, 1), 1))
            return Restored::other;
        const uint64_t rest = head.tokens * 4 + head.marks * (8 + state) + head.tokens * row;
        if (bytes == (uint64_t) kLegacyHead + rest) {
            head.idx_basis = 0;   // unversioned: the cache predates the rotation arm
        } else if (bytes != (uint64_t) sizeof head + rest || !get(&head.idx_basis, 8)) {
            return Restored::other;
        }
        // The cache is only read in the basis it was written in.  A file from another basis is not corrupt:
        // it is left unread (nothing of the tokens, states or rows is fetched), one line names both bases, and
        // the prompt is read again from its first token.  Mixing the two bases would score the wrong blocks.
        if ((uint64_t) e_.indexer_basis() != head.idx_basis) {
            FILE* log = o_.log ? o_.log : stderr;
            std::fprintf(log,
                         "hyper: session indexer cache basis %llu (%s) in the file, %d (%s) in this run: "
                         "the cache is not read; the prompt is read again\n",
                         (unsigned long long) head.idx_basis, head.idx_basis == 1 ? "rotated" : "unrotated",
                         e_.indexer_basis(), e_.indexer_basis() == 1 ? "rotated" : "unrotated");
            return Restored::other;
        }
        const int64_t n = (int64_t) head.tokens;
        try {
            in.seq.resize((size_t) n);
        } catch (const std::bad_alloc&) {
            return Restored::memory;
        }
        if (!get(in.seq.data(), (size_t) n * 4)) return Restored::other;
        for (uint64_t k = 0; k < head.marks; ++k) {
            int64_t pos = 0;
            const int64_t after = in.marks.empty() ? 0 : in.marks.back().pos;
            if (!get(&pos, 8) || pos <= after || pos > n || (pos == n) != (k + 1 == head.marks)) return Restored::other;
            const BlobPtr b = blob(state);
            if (!b) return Restored::memory;
            if (!get(b->data(), state)) return Restored::other;
            in.marks.push_back({pos, b});
        }
        return Restored::ok;
    }

    // The engine takes a copy of the pinned conversation's first `at` tokens, a checkpoint of it, and the pinned one
    // stays as it is.  The conversation that leaves is parked if it can be.  The rows it has from the pinned one's
    // blobs are in the caches already: a chat that began as such a copy gives way to the next one without a copy.
    int64_t from_pinned(int64_t at) {
        const Clock::time_point t0 = Clock::now();
        const Slot& p = pinned_;
        int64_t have = 0;
        for (size_t k = 0; k < p.rows.size() && k < cur().rows.size() && p.rows[k].blob == cur().rows[k].blob; ++k) {
            have = p.rows[k].first + std::min(p.rows[k].keep, cur().rows[k].keep);
            if (p.rows[k].keep != cur().rows[k].keep) break;
        }
        if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
        Slot c;
        c.seq.assign(p.seq.begin(), p.seq.begin() + (std::ptrdiff_t) at);
        c.prompt = at;
        for (const Checkpoint& m : p.marks)
            if (m.pos <= at) c.marks.push_back(m);
        for (const Rows& r : p.rows) {
            if (r.first >= at) break;
            c.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
            const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, at);
            if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
        }
        e_.load_state(state_at(p, at), at);
        while (c.marks.size() > (size_t) std::max(o_.checkpoints, 0)) c.marks.erase(c.marks.begin());
        c.stamp = clock_;
        slots_[cur_] = std::move(c);
        say("restored", at, t0, slots_.size(), " (pinned)");
        return at;
    }

    // A disk candidate becomes a Slot without touching the engine or the current conversation:
    // shapes against this engine, the marked() limit for `ids`, and the state at `at` present.
    // False is an ordinary refusal: resume() falls through to today's re-read.  Deliberately no
    // admit check for the states (read_start()'s precedent: admit refused every restore on a full
    // PC); the installed rows count against park_mib through held()/fit() as usual.
    bool disk_prepare(const DiskRestore& cand, const std::vector<int32_t>& ids, Slot& built) {
        const int64_t tokens = (int64_t) cand.tokens.size();
        if (tokens < 1 || cand.at < 1) return false;
        if (cand.row_bytes != (uint64_t) e_.row_bytes() || cand.state_bytes != (uint64_t) e_.state_bytes())
            return false;
        if (cand.prompt < 0 || cand.prompt > tokens) return false;
        const int64_t same = common(cand.tokens, ids);
        const int64_t limit = ids.empty() ? -1 : std::min(same, (int64_t) ids.size() - 1);
        if (cand.at > limit) return false;
        if (cand.marks.empty() || cand.marks.size() > 64) return false;
        if (cand.row_bytes == 0 || cand.rows.size() / (size_t) cand.row_bytes != (size_t) tokens ||
            cand.rows.size() % (size_t) cand.row_bytes != 0)
            return false;
        Slot s;
        s.seq = cand.tokens;
        s.prompt = cand.prompt;
        int64_t after = 0;
        bool has_at = false;
        for (const auto& [pos, bytes] : cand.marks) {
            if (pos <= after || pos > tokens || bytes.size() != (size_t) cand.state_bytes) return false;
            const BlobPtr b = blob((size_t) cand.state_bytes);
            if (!b) return false;
            std::memcpy(b->data(), bytes.data(), bytes.size());
            s.marks.push_back({pos, b});
            after = pos;
            has_at = has_at || pos == cand.at;
        }
        if (!has_at) return false;
        const BlobPtr rb = blob(cand.rows.size());
        if (!rb) return false;
        std::memcpy(rb->data(), cand.rows.data(), cand.rows.size());
        s.rows.push_back({rb, 0, tokens, tokens});
        built = std::move(s);
        return true;
    }

    static const uint8_t* state_at(const Slot& s, int64_t at) {
        for (const Checkpoint& m : s.marks)
            if (m.pos == at) return m.state->data();
        return nullptr;   // resume() only goes to positions reach() found
    }

    static BlobPtr blob(size_t bytes) {
        auto b = std::make_shared<Blob>(bytes);
        return b->data() ? b : nullptr;
    }

    // A checkpoint of the current conversation at `at`, its state still to be written.  Null: there is one there,
    // or no memory for it.
    BlobPtr mark(int64_t at) {
        Slot& s = cur();
        if (!s.marks.empty() && s.marks.back().pos == at) return nullptr;
        const BlobPtr b = blob(e_.state_bytes());
        if (!b) return nullptr;
        s.marks.push_back({at, b});
        while (s.marks.size() > (size_t) o_.checkpoints) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : s.marks) pos.push_back(m.pos);
            s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop_of(pos));
        }
        return b;
    }

    // Of more checkpoints than are kept, the one that goes: the one whose neighbours are closest together.  The
    // last two stay, the end of this prompt and of the one before being where a client most often comes back to.
    static size_t drop_of(const std::vector<int64_t>& pos) {
        size_t drop = 0;
        int64_t gap = INT64_MAX;
        for (size_t k = 0; k + 2 < pos.size(); ++k) {
            const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
            if (g < gap) gap = g, drop = k;
        }
        return drop;
    }

    static void cut(Slot& s, int64_t at) {
        if (at >= len(s)) return;
        s.seq.resize((size_t) at);
        s.prompt = std::min(s.prompt, at);
        while (!s.marks.empty() && s.marks.back().pos > at) s.marks.pop_back();
        while (!s.rows.empty() && s.rows.back().first >= at) s.rows.pop_back();
        if (!s.rows.empty()) s.rows.back().keep = std::min(s.rows.back().keep, at - s.rows.back().first);
    }

    // The parked conversations and what they hold; a blob several of them share counts once.  The current one
    // counts when `with` is its slot.
    Held held(size_t with) const {
        Held h;
        std::vector<const Blob*> seen;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.seq.empty() || (i == cur_ && i != with)) continue;
            ++h.count;
            for (const Checkpoint& m : s.marks) seen.push_back(m.state.get());
            for (const Rows& r : s.rows) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        // what a conversation shares with the pinned one is the pinned one's, outside the budget
        const auto pinned = [this](const Blob* b) {
            for (const Checkpoint& m : pinned_.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : pinned_.rows)
                if (r.blob.get() == b) return true;
            return false;
        };
        for (const Blob* b : seen)
            if (!pinned(b)) h.bytes += b->bytes();
        return h;
    }

    // Makes the parked conversations, the current one among them and `extra` bytes more, fit the budget and the
    // slots.  The least recently used goes first, whatever its length: a long conversation can lose its place to
    // several short ones.  Slot `keep` stays; it is the one about to take the engine, if any, so it frees a slot.
    // False: it does not fit, or the host cannot spare the bytes.
    bool fit(size_t extra, size_t keep) {
        const size_t budget = (size_t) o_.park_mib << 20;
        for (;;) {
            const Held h = held(cur_);
            const size_t leaving = keep < slots_.size() && keep != cur_ && !slots_[keep].seq.empty() ? 1 : 0;
            if (h.bytes + extra <= budget && h.count - leaving <= (size_t) o_.park_slots) break;
            size_t out = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i)
                if (i != cur_ && i != keep && !slots_[i].seq.empty() &&
                    (out == slots_.size() || slots_[i].stamp < slots_[out].stamp))
                    out = i;
            if (out == slots_.size()) return false;
            slots_[out] = Slot{};
            ++evictions_;
        }
        return extra == 0 || !o_.admit || o_.admit(extra);
    }

    // Copies the rows the current conversation still has only in the engine, up to its last checkpoint; what it
    // read after that cannot be come back to and is dropped.  False: it cannot be kept.
    //
    // A packed conversation row carries one pooled share a token (model/attend_store.cpp), so a blob must begin
    // and end on a snapshot-quantum boundary: a block split across two blobs has no resident pooled row to read
    // when the first is written.  When the engine reports a quantum q above 1, park ends at the last checkpoint
    // that is also a boundary (the largest marks[k].pos with marks[k].pos % q == 0) and starts at saved(s)
    // rounded down to one (from -= from % q): no block straddles the blob, and every block in it completed in
    // the resident cache.  A range that is empty, or a conversation with no boundary checkpoint, is not parked.
    // The bytes stay (end - from) * row_bytes, the same constant stride.  Unpacked, q is 1 and the body below is
    // today's byte for byte.
    //
    // `floor` is the lowest place the blob may end at: the copy branch() takes at `at` resumes from the rows and
    // the checkpoint at `at`, and a boundary below it can carry neither, so branch passes `at` and this answers
    // false before any cut (the caller's own cut then keeps the checkpoint, as today).  -1 is no floor; every
    // other caller uses it.
    bool park(size_t keep, int64_t floor = -1) {
        Slot& s = cur();
        if (o_.park_mib < 1 || o_.park_slots < 1 || s.marks.empty() || s.marks.back().pos < o_.park_min) return false;
        const Clock::time_point t0 = Clock::now();
        const int64_t q = (int64_t) e_.snapshot_quantum();
        int64_t end = s.marks.back().pos, from = saved(s);
        if (q > 1) {
            end = -1;
            for (size_t k = s.marks.size(); k-- > 0;)
                if (s.marks[k].pos % q == 0) { end = s.marks[k].pos; break; }
            from -= from % q;
            if (end < 0 || end < floor || from >= end) {
                say("skipped", s.marks.back().pos, t0, slots_.size(),
                    " (a packed blob ends on a snapshot-quantum boundary and none is left to save)");
                return false;
            }
        }
        cut(s, end);
        const size_t bytes = (size_t) (end - from) * e_.row_bytes();
        const BlobPtr b = from < end && fit(bytes, keep) ? blob(bytes) : nullptr;
        if (from < end && !b) {
            say("skipped", end, t0, slots_.size());
            return false;
        }
        if (b) {
            e_.save_rows(from, end - from, b->data());
            s.rows.push_back({b, from, end - from, end - from});
        }
        if (!fit(0, keep)) return false;
        say("parked", end, t0, cur_);
        return true;
    }

    // An empty slot other than `keep`.
    size_t take(size_t keep) {
        size_t out = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == keep) continue;
            if (slots_[i].seq.empty()) return i;
            if (out == slots_.size() || slots_[i].stamp < slots_[out].stamp) out = i;
        }
        slots_[out] = Slot{};   // park() left one empty, so this is not reached
        ++evictions_;
        return out;
    }

    // Slot i takes the engine, with its rows before `need` back in the caches.  The conversation that leaves is
    // parked if it can be.  Rows that both have from the same blob are in the caches already.
    void enter(size_t i, int64_t need) {
        const Clock::time_point t0 = Clock::now();
        const Slot& in = slots_[i];
        int64_t have = 0;
        for (size_t k = 0; k < in.rows.size() && k < cur().rows.size() && in.rows[k].blob == cur().rows[k].blob; ++k) {
            have = in.rows[k].first + std::min(in.rows[k].keep, cur().rows[k].keep);
            if (in.rows[k].keep != cur().rows[k].keep) break;
        }
        if (cur().seq.empty() || !park(i)) slots_[cur_] = Slot{};
        for (const Rows& r : in.rows) {
            const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, need);
            if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
        }
        cur_ = i;
        say("restored", need, t0, slots_.size());
    }

    // Parks the current conversation whole and goes on at `at` in a copy of its start, which shares what is
    // saved.  False: it cannot be parked.
    bool branch(int64_t at) {
        const size_t from = cur_;
        if (!park(slots_.size(), at)) return false;
        const size_t to = take(from);
        const Slot& a = slots_[from];
        Slot b;
        b.seq.assign(a.seq.begin(), a.seq.begin() + (std::ptrdiff_t) at);
        b.prompt = std::min(a.prompt, at);
        for (const Checkpoint& m : a.marks)
            if (m.pos <= at) b.marks.push_back(m);
        for (const Rows& r : a.rows)
            if (r.first < at) b.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
        slots_[to] = std::move(b);
        cur_ = to;
        return true;
    }

    // `with` is the current slot when its conversation is the one just parked.
    void say(const char* what, int64_t tokens, Clock::time_point t0, size_t with, const char* note = "") const {
        if (!o_.log) return;
        const Held h = held(with);
        std::fprintf(o_.log,
                     "hyper: conversation cache: %s %lld tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     what, (long long) tokens, note,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), h.count, h.bytes, evictions_);
    }

    E& e_;
    CacheOptions o_;
    std::vector<Slot> slots_;   // the current conversation and the parked ones
    Slot pinned_;               // pin()'s: beside them, never the engine's own, never pushed out
    size_t cur_ = 0;
    uint64_t clock_ = 0;
    size_t evictions_ = 0;
    std::vector<Checkpoint> due_;   // inside()'s checkpoints, until read() makes them the conversation's
    std::vector<int64_t> after_;    // where the conversation's checkpoints are once that read is done
    int64_t turn_ = -1;             // turn_at()'s place in the prompt being read; -1: none
};

}  // namespace hyper
