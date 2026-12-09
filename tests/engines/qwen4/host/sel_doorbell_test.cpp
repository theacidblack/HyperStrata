// tests/engines/qwen4/host/sel_doorbell_test.cpp - the QSA selection doorbell's gate, bounded poll and give-up.
//
// Pins model/attend.cpp's HYPER_QWEN4_SEL_ASYNC arm without a card: the flag parse, the rule that a selection is
// read only after its event answered, and the give-up that takes today's blocking wait instead of consuming a
// stale row.  The card-side copies need a device, so their contract is modelled here and the three call sites
// are checked in the source, as the doorbell test does for its kernels.  It fails when the arm is reverted: the
// flag, the mapped block, the event and the give-up notes disappear and the source checks below fail.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

int failures = 0;
void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        ++failures;
    }
}

std::string read_source(const char* name) {
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dir = here.parent_path().parent_path().parent_path().parent_path()
                                          .parent_path() / "src" / "hyper" / "arch" / "qwen4";
    std::ifstream in((dir / name).string(), std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "sel_doorbell_test: cannot open %s\n", (dir / name).string().c_str());
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

int count(const std::string& s, const char* part) {
    int n = 0;
    for (size_t at = s.find(part); at != std::string::npos; at = s.find(part, at + 1)) ++n;
    return n;
}

// The flag as sel_async_armed() parses it: on unless an explicit off word; unset, empty and every other word take
// the mapped pinned selection, and 0/off/no keep today's blocking copy.  Modelled on the host so no engine object
// is needed.
bool armed(const char* v) {
    if (v == nullptr || v[0] == '\0') return true;
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
}

// The publish gate and the bounded poll, as the three call sites take them.  `answered` is the event; the host
// may read the mapped block only once it is true.  `waits` counts blocking syncs; a give-up is the only path
// that increments it.
struct FakeDoor {
    bool block_ok = true;
    bool flag = false;
    bool recording = false;
    int rows = 16;
    int answered_after = 0;   // event ticks; 0 means it is ready at once
    unsigned bound = 8;
    int ticks = 0;
    int waits = 0;
    bool readable = false;    // the event has answered (or the blocking wait ran)
    bool take(int n) const {
        return flag && block_ok && n > 0 && n <= rows && !recording;
    }
    bool poll() {
        for (unsigned i = 0; i < bound; ++i) {
            if (ticks >= answered_after) {
                readable = true;
                return true;
            }
            ++ticks;
        }
        return ticks >= answered_after;
    }
    // The call sites' contract: poll, and on a miss take today's blocking wait before reading.  Never read a
    // row the event has not answered.
    bool served() {
        if (!poll()) {
            ++waits;          // give-up: today's blocking wait
            ticks = answered_after;
            readable = true;
        }
        return readable;
    }
};

}  // namespace

int main() {
    // The flag: on unless an explicit off word.  Unset, empty and every value but 0/off/no arm the selection.
    check(armed(nullptr), "unset arms: the fast path is the default");
    check(armed(""), "empty arms: the fast path is the default");
    check(!armed("0"), "0 is off");
    check(!armed("off"), "off is off");
    check(armed("true"), "a word that is not an off word arms");
    check(armed("2"), "a value that is not an off word arms");
    check(armed("1"), "1 arms");

    // The gate: off, a recorded launch, a window above the block and a broken block all keep today's copy.
    FakeDoor d;
    check(!d.take(1), "flag off keeps the blocking copy");
    d.flag = true;
    check(d.take(1), "armed decode row publishes");
    check(!d.take(0), "no rows does not publish");
    check(!d.take(17), "above the block keeps the blocking copy");
    d.recording = true;
    check(!d.take(1), "a recorded launch keeps the blocking copy");
    d.recording = false;
    d.block_ok = false;
    check(!d.take(1), "no mapped block keeps the blocking copy");

    // Ready at once: no blocking wait, and the mapped block is readable.
    FakeDoor ready;
    ready.flag = true;
    ready.answered_after = 0;
    check(ready.served(), "answered event is read");
    check(ready.waits == 0, "an answered event takes no blocking wait");

    // Answered within the bound: still no blocking wait.
    FakeDoor late;
    late.flag = true;
    late.answered_after = 3;
    check(late.served(), "late event is read within the bound");
    check(late.waits == 0, "inside the bound takes no blocking wait");

    // Never answered: the bounded poll gives up and the blocking wait runs before any read, so the row read is
    // the published one and never a stale row the event had not covered.
    FakeDoor never;
    never.flag = true;
    never.answered_after = 100;
    never.bound = 5;
    check(never.served(), "give-up still yields a readable row");
    check(never.waits == 1, "give-up runs exactly one blocking wait");
    check(never.ticks == 100, "the blocking wait answered the event before the read");
    check(never.readable, "a row is read only after an answer");

    // The source arms the three sync sites: the flag, the mapped block, the event, and the give-up note.  Each
    // of the three waits sits behind the gate, so reverting any of them fails here.
    const std::string src = read_source("model/attend.cpp");
    check(!src.empty(), "attend.cpp is readable");
    check(has(src, "HYPER_QWEN4_SEL_ASYNC"), "the flag is named in attend.cpp");
    check(has(src, "sel_async_armed"), "the flag is read once through its predicate");
    check(has(src, "cudaHostAlloc"), "the selection lands in a mapped pinned block");
    check(has(src, "cudaEventRecord"), "the copies are published by an event");
    check(has(src, "sel_giveup_note"), "a give-up is recorded");
    check(count(src, "sel_async_armed() && !recording_") >= 3, "all three waits are gated");
    check(count(src, "sel_giveup_note();") >= 3, "all three sites give up to today's wait");
    // Unset is today's path: the fallback branch keeps the blocking sync on every site.
    check(count(src, "cudaStreamSynchronize") >= 3, "the blocking waits still exist for the off and give-up arms");

    if (failures == 0) {
        std::printf("PASS sel_doorbell: %d checks\n", 30);
        return 0;
    }
    std::fprintf(stderr, "FAIL %d sel_doorbell checks\n", failures);
    return 1;
}
