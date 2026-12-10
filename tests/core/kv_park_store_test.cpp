// tests/core/kv_park_store_test.cpp - a whole conversation parked to disk and read back, host only.
//
// The park store joins the page file with the prefix index and the host LRU.  What these checks pin
// is what would silently give a conversation another conversation's KV: a resume that did not check
// the model identity, a truncation that cut at the wrong byte, a page that came back different from
// what was written, and a failed park that left a half file behind.  Every case uses a temp file
// under the OS temp directory and removes it.
#include "../lib/check.hpp"

#include "cache/disk/park.hpp"
#include "cache/kv_host/park_store.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;

using hyper::kv_host::BlockRange;
using hyper::kv_host::CheckpointState;
using hyper::kv_host::ConversationView;
using hyper::kv_host::ParkStore;
using hyper::kv_host::PeekView;
using hyper::kv_host::PlaneSpan;

std::string temp_path(const char* tag) {
    static int counter = 0;
    const std::string name = std::string("hyper_park_store_") + tag + "_" +
                             std::to_string(counter++) + ".bin";
    return (std::filesystem::temp_directory_path() / name).string();
}

std::vector<std::uint8_t> pattern(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<std::uint8_t>((seed * 37u + static_cast<std::uint32_t>(i) * 11u) & 0xFFu);
    }
    return v;
}

ConversationView make_view(int tokens, int planes, std::uint64_t bytes_per_token,
                           std::uint32_t seed) {
    ConversationView view;
    view.tokens.resize(static_cast<std::size_t>(tokens));
    for (int i = 0; i < tokens; ++i) view.tokens[static_cast<std::size_t>(i)] = 1000 + i;
    view.identity.bytes = {0x51, 0x34, 0xAB, 0xCD};
    view.identity.arch = "qwen4exp";
    view.identity.sample = 0xDEC0DEull;
    view.indexer_pooled = false;
    for (int p = 0; p < planes; ++p) {
        PlaneSpan span;
        span.layer = 0;
        span.plane = p;
        span.first_block = 10 + p * 100;
        span.blocks = (tokens + 3) / 4;
        span.bytes_per_token = bytes_per_token;
        span.bytes = pattern(static_cast<std::size_t>(tokens) *
                                 static_cast<std::size_t>(bytes_per_token),
                             seed + static_cast<std::uint32_t>(p));
        view.planes.push_back(std::move(span));
    }
    return view;
}

// The QPS2 form of make_view: same rows, plus a checkpoint meta block (prompt 40, two marks).
ConversationView make_qps2_view(int tokens, std::uint32_t seed) {
    ConversationView view = make_view(tokens, 1, 128, seed);
    view.meta.present = true;
    view.meta.prompt = 40;
    view.meta.state_bytes = 32;
    view.meta.row_bytes = 128;
    view.meta.idx_basis = 1;
    view.meta.marks.push_back(CheckpointState{30, pattern(32, 11)});
    view.meta.marks.push_back(CheckpointState{tokens, pattern(32, 12)});
    return view;
}

bool exists(const std::string& path) { return std::filesystem::exists(path); }

bool corrupt_at(const std::string& path, long long offset) {
    std::FILE* f = std::fopen(path.c_str(), "r+b");
    if (f == nullptr) return false;
    const long at = static_cast<long>(offset);
    const bool saught = std::fseek(f, at, SEEK_SET) == 0;
    std::uint8_t byte = 0;
    const bool read_ok = saught && std::fread(&byte, 1, 1, f) == 1;
    byte = static_cast<std::uint8_t>(byte ^ 0xFFu);
    const bool seek_back = std::fseek(f, at, SEEK_SET) == 0;
    const bool wrote = read_ok && seek_back && std::fwrite(&byte, 1, 1, f) == 1 && std::fflush(f) == 0;
    std::fclose(f);
    return wrote;
}

// Case 1: a multi-page conversation comes back byte for byte, and every page verifies.
void test_round_trip() {
    const std::string path = temp_path("round");
    ParkStore store(64);
    const ConversationView view = make_view(1200, 2, 1024, 3);
    std::string err;
    check(store.park(path, view, err), "round trip: park lands");
    check(err.empty(), "round trip: park leaves no error");
    check(store.pages() >= 2, "round trip: the conversation spans more than one page");
    check(store.page_length(store.pages() - 1) < static_cast<long long>(hyper::disk::kParkPageBytes),
          "round trip: the final page is short");
    check_eq(static_cast<long long>(store.parked_tokens()), 1200, "round trip: token count remembered");

    for (int page = 0; page < store.pages(); ++page) {
        check(store.verify_page(path, page, err), "round trip: every page verifies");
    }

    ConversationView out;
    out.identity = view.identity;
    check(store.resume(path, out, err), "round trip: resume lands");
    check(out.tokens == view.tokens, "round trip: the tokens are exact");
    check(out.identity.arch == view.identity.arch, "round trip: the arch is exact");
    check(out.identity.bytes == view.identity.bytes, "round trip: the identity bytes are exact");
    check_eq(static_cast<long long>(out.identity.sample),
             static_cast<long long>(view.identity.sample), "round trip: the sample is exact");
    check_eq(static_cast<long long>(out.planes.size()),
             static_cast<long long>(view.planes.size()), "round trip: every plane is back");
    for (std::size_t p = 0; p < out.planes.size() && p < view.planes.size(); ++p) {
        check_eq(out.planes[p].layer, view.planes[p].layer, "round trip: plane layer exact");
        check_eq(out.planes[p].plane, view.planes[p].plane, "round trip: plane id exact");
        check_eq(out.planes[p].first_block, view.planes[p].first_block,
                 "round trip: plane first block exact");
        check_eq(static_cast<long long>(out.planes[p].bytes.size()),
                 static_cast<long long>(view.planes[p].bytes.size()),
                 "round trip: plane byte count exact");
        check(out.planes[p].bytes == view.planes[p].bytes, "round trip: plane bytes exact");
    }

    BlockRange range;
    check(store.prefix().lookup(view.tokens, range), "round trip: the prefix entry is rebuilt");
    long long blocks = 0;
    for (const PlaneSpan& span : view.planes) blocks += span.blocks;
    check_eq(range.count, blocks, "round trip: the prefix covers every block");
    check(store.lru().contains(view.planes[0].first_block),
          "round trip: the first block is in the LRU");

    std::filesystem::remove(path);
}

// Case 2: a different arch, byte set or sample is refused before any conversation byte is loaded.
void test_identity_refused_first() {
    const std::string path = temp_path("ident");
    ParkStore store;
    const ConversationView view = make_view(64, 1, 128, 9);
    std::string err;
    check(store.park(path, view, err), "identity: park lands");

    ConversationView wrong_arch;
    wrong_arch.identity = view.identity;
    wrong_arch.identity.arch = "otherarch";
    check(!store.resume(path, wrong_arch, err), "identity: a different arch is refused");
    check_has(err, "identity", "identity: the arch refusal names the identity");
    check(wrong_arch.tokens.empty(), "identity: nothing was loaded on the arch refusal");

    ConversationView wrong_bytes;
    wrong_bytes.identity = view.identity;
    wrong_bytes.identity.bytes[0] ^= 0xFFu;
    check(!store.resume(path, wrong_bytes, err), "identity: a different byte set is refused");
    check_has(err, "identity", "identity: the bytes refusal names the identity");
    check(wrong_bytes.tokens.empty(), "identity: nothing was loaded on the bytes refusal");

    ConversationView wrong_sample;
    wrong_sample.identity = view.identity;
    wrong_sample.identity.sample += 1;
    check(!store.resume(path, wrong_sample, err), "identity: a different sample is refused");
    check_has(err, "identity", "identity: the sample refusal names the identity");
    check(wrong_sample.tokens.empty(), "identity: nothing was loaded on the sample refusal");

    ConversationView good;
    good.identity = view.identity;
    check(store.resume(path, good, err), "identity: the right identity resumes");

    std::filesystem::remove(path);
}

// Case 3: truncation drops the later pages, keeps the earlier bytes exact, and refuses a bad token.
void test_truncation() {
    const std::string path = temp_path("cut");
    ParkStore store(256);
    const ConversationView view = make_view(1200, 2, 1024, 5);
    std::string err;
    check(store.park(path, view, err), "truncate: park lands");
    const int before = store.pages();

    check(store.drop_after(500, err), "truncate: drop to 500 tokens lands");
    check_eq(static_cast<long long>(store.parked_tokens()), 500, "truncate: token count is 500");
    check(store.pages() <= before, "truncate: no page was added");
    check(store.page_length(store.pages() - 1) < static_cast<long long>(hyper::disk::kParkPageBytes),
          "truncate: the last kept page is short");

    ConversationView out;
    out.identity = view.identity;
    check(store.resume(path, out, err), "truncate: the short conversation resumes");
    check_eq(static_cast<long long>(out.tokens.size()), 500, "truncate: 500 tokens back");
    for (std::size_t p = 0; p < out.planes.size() && p < view.planes.size(); ++p) {
        const std::size_t keep = static_cast<std::size_t>(500) * 1024;
        check_eq(static_cast<long long>(out.planes[p].bytes.size()),
                 static_cast<long long>(keep), "truncate: plane byte count is the kept length");
        check(std::equal(out.planes[p].bytes.begin(), out.planes[p].bytes.end(),
                         view.planes[p].bytes.begin()),
              "truncate: the earlier plane bytes are exact");
    }

    check(!store.drop_after(501, err), "truncate: a token beyond the park is refused");
    check_has(err, "bad token", "truncate: the refusal names the bad token");
    ConversationView again;
    again.identity = view.identity;
    check(store.resume(path, again, err), "truncate: the refused drop left the park intact");
    check_eq(static_cast<long long>(again.tokens.size()), 500,
             "truncate: the park still holds 500 tokens");

    std::filesystem::remove(path);
}

// Case 4: a park that cannot land leaves no file at all.
void test_failed_park_leaves_no_file() {
    ParkStore store;
    std::string err;

    const std::string bad_path = temp_path("bad");
    ConversationView bad = make_view(100, 1, 16, 1);
    bad.planes[0].bytes.pop_back();
    check(!store.park(bad_path, bad, err), "failed park: a bad plane is refused");
    check_has(err, "plane bytes", "failed park: the refusal names the plane bytes");
    check(!exists(bad_path), "failed park: a rejected view leaves no file");

    const std::string cap_path = temp_path("cap");
    const ConversationView view = make_view(100, 1, 64, 1);
    check(!store.park(cap_path, view, 1024, err), "failed park: a cap too small is refused");
    check_has(err, "capacity", "failed park: the refusal names the capacity");
    check(!exists(cap_path), "failed park: a capacity refusal leaves no file");

    std::filesystem::remove(bad_path);
    std::filesystem::remove(cap_path);
}

// Case 5: verify_page catches a byte changed on disk.
void test_verify_page_catches_corruption() {
    const std::string path = temp_path("verify");
    ParkStore store;
    const ConversationView view = make_view(300, 1, 4096, 7);
    std::string err;
    check(store.park(path, view, err), "verify: park lands");
    check(store.pages() >= 2, "verify: the conversation spans two pages");
    check(store.verify_page(path, 0, err), "verify: page 0 matches before the change");

    check(corrupt_at(path, static_cast<long long>(hyper::disk::kParkHeaderBytes) + 100),
          "verify: a byte can be changed on disk");
    check(!store.verify_page(path, 0, err), "verify: a changed page is refused");
    check_has(err, "page", "verify: the refusal names the page");

    std::filesystem::remove(path);
}

// Case 6: QPS2 carries the checkpoint meta -- tokens, planes and meta come back byte for byte;
// peek() reports the meta head without the states; a QPS1 park still resumes generically but
// probes with no meta (the session hook refuses it for restore by name -- rows alone cannot
// resume); a bad digest, a truncated meta, a wrong version and a v2 drop_after are each refused
// by name.
void test_qps2_meta() {
    ParkStore store;
    std::string err;
    const ConversationView view = make_qps2_view(100, 21);
    const std::string path = temp_path("qps2");
    check(store.park(path, view, err), "qps2: park lands");

    ConversationView out;
    out.identity = view.identity;
    check(store.resume(path, out, err), "qps2: resume lands");
    check(out.tokens == view.tokens, "qps2: tokens exact");
    check(out.planes.size() == 1 && out.planes[0].bytes == view.planes[0].bytes, "qps2: plane bytes exact");
    check(out.meta.present, "qps2: the meta is present");
    check_eq(static_cast<long long>(out.meta.prompt), 40, "qps2: prompt exact");
    check_eq(static_cast<long long>(out.meta.state_bytes), 32, "qps2: state_bytes exact");
    check_eq(static_cast<long long>(out.meta.row_bytes), 128, "qps2: row_bytes exact");
    check_eq(static_cast<long long>(out.meta.idx_basis), 1, "qps2: idx_basis exact");
    check_eq(static_cast<long long>(out.meta.marks.size()), 2, "qps2: both marks are back");
    if (out.meta.marks.size() == 2) {
        check_eq(static_cast<long long>(out.meta.marks[0].pos), 30, "qps2: first mark pos exact");
        check(out.meta.marks[0].bytes == view.meta.marks[0].bytes, "qps2: first mark state exact");
        check_eq(static_cast<long long>(out.meta.marks[1].pos), 100, "qps2: end mark pos exact");
        check(out.meta.marks[1].bytes == view.meta.marks[1].bytes, "qps2: end mark state exact");
    }

    PeekView pk;
    check(store.peek(path, view.identity, pk, err), "qps2: peek lands");
    check_eq(static_cast<long long>(pk.version), 2, "qps2: peek reports version 2");
    check(pk.has_meta, "qps2: peek reports the meta");
    check(pk.tokens == view.tokens, "qps2: peek tokens exact");
    check(pk.mark_positions == std::vector<int64_t>{30, 100}, "qps2: peek mark positions exact");
    check_eq(static_cast<long long>(pk.prompt), 40, "qps2: peek prompt exact");
    check_eq(static_cast<long long>(pk.idx_basis), 1, "qps2: peek idx_basis exact");
    check_eq(static_cast<long long>(pk.planes), 1, "qps2: peek plane count exact");
    check_eq(static_cast<long long>(pk.bytes_per_token), 128, "qps2: peek plane shape exact");

    ConversationView wrong;
    wrong.identity = view.identity;
    wrong.identity.arch = "otherarch";
    check(!store.peek(path, wrong.identity, pk, err), "qps2: peek refuses a wrong identity");
    check_has(err, "identity arch", "qps2: the peek refusal names the identity");

    check(!store.drop_after(50, err), "qps2: drop_after on a v2 park is refused");
    check_has(err, "checkpoint meta would be lost", "qps2: the drop_after refusal names the meta loss");

    const std::string v1_path = temp_path("qps1");
    const ConversationView plain = make_view(100, 1, 128, 22);
    check(store.park(v1_path, plain, err), "qps1: park lands");
    ConversationView plain_out;
    plain_out.identity = plain.identity;
    check(store.resume(v1_path, plain_out, err), "qps1: the generic resume still reads a v1 park");
    check(!plain_out.meta.present, "qps1: no meta comes back from a v1 park");
    check(store.peek(v1_path, plain.identity, pk, err), "qps1: peek lands on a v1 park");
    check_eq(static_cast<long long>(pk.version), 1, "qps1: peek reports version 1");
    check(!pk.has_meta, "qps1: peek reports no meta, so restore refuses it by name");

    const std::string digest_path = temp_path("qps2digest");
    check(store.park(digest_path, view, err), "qps2 digest: park lands");
    // The logical blob ends inside the padded page: its last byte is the digest's last byte.
    const long long size = static_cast<long long>(hyper::disk::kParkHeaderBytes) +
                           static_cast<long long>(store.bytes());
    check(corrupt_at(digest_path, size - 1), "qps2 digest: a digest byte can be changed on disk");
    ConversationView damaged;
    damaged.identity = view.identity;
    check(!store.resume(digest_path, damaged, err), "qps2 digest: a changed digest is refused");
    check_has(err, "digest", "qps2 digest: the refusal names the digest");

    const std::string trunc_path = temp_path("qps2trunc");
    check(store.park(trunc_path, view, err), "qps2 trunc: park lands");
    // meta_len's low byte, at logical offset 48: lying about it breaks the exact total check.
    check(corrupt_at(trunc_path, static_cast<long long>(hyper::disk::kParkHeaderBytes) + 48),
          "qps2 trunc: the meta length can be changed on disk");
    ConversationView short_out;
    short_out.identity = view.identity;
    check(!store.resume(trunc_path, short_out, err), "qps2 trunc: a lying meta length is refused");
    check_has(err, "short", "qps2 trunc: the refusal names the short file");

    const std::string ver_path = temp_path("qps2ver");
    check(store.park(ver_path, view, err), "qps2 version: park lands");
    check(corrupt_at(ver_path, static_cast<long long>(hyper::disk::kParkHeaderBytes) + 4),
          "qps2 version: the version byte can be changed on disk");
    ConversationView ver_out;
    ver_out.identity = view.identity;
    check(!store.resume(ver_path, ver_out, err), "qps2 version: a mismatched version is refused");
    check_has(err, "bad header version", "qps2 version: the refusal names the version");
    check(!store.peek(ver_path, view.identity, pk, err), "qps2 version: peek refuses it too");

    std::filesystem::remove(path);
    std::filesystem::remove(v1_path);
    std::filesystem::remove(digest_path);
    std::filesystem::remove(trunc_path);
    std::filesystem::remove(ver_path);
}

}  // namespace

int main() {
    test_round_trip();
    test_identity_refused_first();
    test_truncation();
    test_failed_park_leaves_no_file();
    test_verify_page_catches_corruption();
    test_qps2_meta();
    return hyper::test::report("kv_park_store_test");
}
