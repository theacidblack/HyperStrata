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
using hyper::kv_host::ConversationView;
using hyper::kv_host::ParkStore;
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

}  // namespace

int main() {
    test_round_trip();
    test_identity_refused_first();
    test_truncation();
    test_failed_park_leaves_no_file();
    test_verify_page_catches_corruption();
    return hyper::test::report("kv_park_store_test");
}
