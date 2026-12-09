// tests/core/disk_tier_test.cpp - the disk tier's four host pieces, on temp files only.
//
// The cold expert store, the parked KV file, the shared queue and the bounce buffer all run with
// no card and no NVMe beyond a file in the OS temp directory.  What these checks pin is what would
// corrupt a model silently: an expert read that came back short, a store with the wrong header, a
// park that lists a page the disk refused, a bulk read that jumps ahead of the token, a queue that
// grows past its bound, and a bounce read whose tag never reports done.
#include "../lib/check.hpp"

#include "cache/disk/bounce.hpp"
#include "cache/disk/expert_file.hpp"
#include "cache/disk/park.hpp"
#include "cache/disk/queue.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_has;

using hyper::disk::Bounce;
using hyper::disk::BounceState;
using hyper::disk::ExpertFile;
using hyper::disk::Job;
using hyper::disk::JobKind;
using hyper::disk::Park;
using hyper::disk::Priority;
using hyper::disk::Queue;

std::string temp_path(const char* tag) {
    static int counter = 0;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string name = std::string("hyper_disk_") + tag + "_" + std::to_string(stamp) + "_" +
                             std::to_string(counter++) + ".bin";
    return (std::filesystem::temp_directory_path() / name).string();
}

std::vector<std::uint8_t> pattern(std::size_t n, int seed) {
    std::vector<std::uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<std::uint8_t>((seed * 37 + static_cast<int>(i) * 11) & 0xFF);
    }
    return v;
}

bool same(const void* a, const void* b, std::size_t n) {
    return std::memcmp(a, b, n) == 0;
}

// Overwrite the first four bytes of a file, to make its header magic wrong.
bool corrupt_magic(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "r+b");
    if (f == nullptr) return false;
    const std::uint8_t bad[4] = {0, 0, 0, 0};
    const bool ok = std::fwrite(bad, 1, sizeof(bad), f) == sizeof(bad) && std::fflush(f) == 0;
    std::fclose(f);
    return ok;
}

void expert_file_round_trip() {
    const std::string path = temp_path("expert");
    const std::uint32_t layers = 3;
    const std::uint32_t experts = 4;
    const std::uint64_t block_bytes = 512;
    const std::size_t total = static_cast<std::size_t>(layers * experts * block_bytes);
    const std::vector<std::uint8_t> blocks = pattern(total, 1);

    std::string err;
    check(ExpertFile::create(path, layers, experts, block_bytes, blocks.data(), total, err),
          "expert: create a store");
    check(err.empty(), "expert: create leaves no error");

    ExpertFile ef;
    check(ef.open(path, err), "expert: open a store it wrote");
    check(ef.is_open(), "expert: open leaves the handle open");
    check(ef.layers() == layers && ef.experts() == experts,
          "expert: shape comes back from the header");
    check(ef.block_bytes() == block_bytes, "expert: block bytes come back from the header");
    check(ef.has(0, 0), "expert: the first cell exists");
    check(ef.has(layers - 1, experts - 1), "expert: the last cell exists");
    check(!ef.has(layers, 0), "expert: a layer past the shape does not exist");
    check(!ef.has(0, experts), "expert: an expert past the shape does not exist");

    std::vector<std::uint8_t> got(static_cast<std::size_t>(block_bytes));
    check(ef.read(1, 2, got.data(), got.size(), err), "expert: read one block");
    const std::uint8_t* want = blocks.data() + (1 * experts + 2) * block_bytes;
    check(same(got.data(), want, got.size()), "expert: the block read back byte for byte");

    // A read that starts inside the block follows the same floor and the same copy rule.
    std::vector<std::uint8_t> tail(64);
    check(ef.read_at(2, 1, block_bytes - 64, tail.data(), tail.size(), err),
          "expert: read the tail of a block");
    check(same(tail.data(), blocks.data() + (2 * experts + 1) * block_bytes + block_bytes - 64,
               tail.size()),
          "expert: the tail read back byte for byte");
    ef.close();
    std::filesystem::remove(path);
}

void expert_short_read_is_refused() {
    const std::string path = temp_path("expert_short");
    const std::uint64_t block_bytes = 128;
    const std::size_t total = 2 * 2 * static_cast<std::size_t>(block_bytes);
    const std::vector<std::uint8_t> blocks = pattern(total, 2);
    std::string err;
    check(ExpertFile::create(path, 2, 2, block_bytes, blocks.data(), total, err),
          "expert short: create the store");

    ExpertFile ef;
    check(ef.open(path, err), "expert short: open the store");
    std::vector<std::uint8_t> dst(block_bytes + 1);
    check(!ef.read(0, 0, dst.data(), dst.size(), err),
          "expert short: a read larger than a block is refused");
    check_has(err, "refused", "expert short: the refusal names itself");
    ef.close();

    // A file truncated after it was written is shorter than its header promises; open must refuse
    // rather than serve a short read.
    std::filesystem::resize_file(path, total + 40 + 2 * 2 * 8 - 1);
    ExpertFile broken;
    check(!broken.open(path, err), "expert short: a file shorter than its header is refused");
    check_has(err, "shorter", "expert short: the refusal names the short file");
    std::filesystem::remove(path);
}

void expert_bad_magic_is_refused() {
    const std::string path = temp_path("expert_magic");
    const std::size_t total = 32;
    const std::vector<std::uint8_t> blocks = pattern(total, 3);
    std::string err;
    check(ExpertFile::create(path, 1, 1, total, blocks.data(), total, err),
          "expert magic: create the store");
    check(corrupt_magic(path), "expert magic: write a wrong magic");

    ExpertFile ef;
    check(!ef.open(path, err), "expert magic: a store with the wrong magic is refused");
    check_has(err, "magic", "expert magic: the refusal names the magic");
    std::filesystem::remove(path);
}

void park_round_trip() {
    const std::string path = temp_path("park");
    const std::size_t half = hyper::disk::kParkPageBytes / 2;
    const std::vector<std::uint8_t> first = pattern(half * 3, 4);  // one and a half pages
    const std::vector<std::uint8_t> second = pattern(half, 5);

    std::string err;
    Park writer;
    check(writer.open_write(path, 0, err), "park: open a writer");
    check(writer.append(first.data(), first.size(), err), "park: append one and a half pages");
    check(writer.append(second.data(), second.size(), err), "park: append the last half page");
    check(writer.pages() == 3, "park: three pages were listed");
    check(writer.bytes() == first.size() + second.size(), "park: parked byte count is exact");
    check(writer.page_offset(0) == hyper::disk::kParkHeaderBytes,
          "park: the first page follows the header");
    check(writer.page_offset(1) == hyper::disk::kParkHeaderBytes + hyper::disk::kParkPageBytes,
          "park: the page list steps by one page");
    check(writer.flush(err), "park: flush the writer");
    writer.close();

    Park reader;
    check(reader.open_read(path, err), "park: open the file for reading");
    check(reader.pages() == 3, "park: the page count survives the round trip");
    check(reader.bytes() == first.size() + second.size(), "park: the byte count survives");

    std::vector<std::uint8_t> got(first.size() + second.size());
    check(reader.read(0, got.data(), got.size(), err), "park: read the whole region back");
    check(same(got.data(), first.data(), first.size()), "park: the first append reads back");
    check(same(got.data() + first.size(), second.data(), second.size()),
          "park: the second append reads back");

    std::vector<std::uint8_t> cross(half);
    check(reader.read(half + half / 2, cross.data(), cross.size(), err),
          "park: read across a page boundary");
    std::size_t match = 0;
    while (match < cross.size() && cross[match] == first[half + half / 2 + match]) ++match;
    check(match == cross.size(), "park: the cross-page bytes match");

    check(!reader.read(reader.bytes(), cross.data(), 1, err),
          "park: a read past the parked bytes is refused");
    check_has(err, "outside", "park: the refusal names the range");
    reader.close();
    std::filesystem::remove(path);
}

void park_refuses_when_capacity_cannot_take_it() {
    const std::string path = temp_path("park_full");
    const std::vector<std::uint8_t> page = pattern(hyper::disk::kParkPageBytes, 6);

    std::string err;
    Park writer;
    check(writer.open_write(path, hyper::disk::kParkPageBytes, err),
          "park full: open a writer with a one-page cap");
    check(writer.append(page.data(), page.size(), err), "park full: the first page fits");
    const int pages_before = writer.pages();
    const std::uint64_t bytes_before = writer.bytes();

    check(!writer.append(page.data(), page.size(), err),
          "park full: a page past the cap is refused");
    check_has(err, "capacity", "park full: the refusal names the capacity");
    check(writer.pages() == pages_before, "park full: no page is listed on a refusal");
    check(writer.bytes() == bytes_before, "park full: no byte is counted on a refusal");
    writer.close();

    Park reader;
    check(reader.open_read(path, err), "park full: the file still opens");
    check(reader.pages() == pages_before, "park full: the refused page was never committed");
    reader.close();
    std::filesystem::remove(path);
}

void queue_puts_the_token_first() {
    Queue q(8);
    Job bulk;
    bulk.id = 1;
    bulk.priority = Priority::Bulk;
    bulk.kind = JobKind::Expert;
    Job token;
    token.id = 2;
    token.priority = Priority::Token;
    token.kind = JobKind::Ple;

    check(q.issue(bulk), "queue: a bulk job is accepted");
    check(q.issue(token), "queue: a token job is accepted");
    Job out;
    check(q.take(out), "queue: a job is waiting");
    check(out.id == 2, "queue: the per-token job runs before the bulk job");
    check(q.take(out), "queue: the second job is waiting");
    check(out.id == 1, "queue: the bulk job runs after it");
    check(!q.take(out), "queue: the queue is empty");

    // Same priority keeps issue order.
    Job a;
    a.id = 3;
    a.priority = Priority::Token;
    Job b;
    b.id = 4;
    b.priority = Priority::Token;
    check(q.issue(a) && q.issue(b), "queue: two equal-priority jobs are accepted");
    check(q.take(out) && out.id == 3, "queue: equal priority keeps the first issue first");
    check(q.take(out) && out.id == 4, "queue: equal priority keeps the second issue second");

    check(q.complete(3), "queue: complete a taken job");
    check(q.complete(4), "queue: complete the other taken job");
    check(q.drain(out) && out.id == 3, "queue: the first completion drains first");
    check(q.drain(out) && out.id == 4, "queue: the second completion drains second");
    check(!q.drain(out), "queue: the completion list is empty");
}

void queue_refuses_past_the_bound() {
    Queue q(1);
    Job one;
    one.id = 1;
    one.priority = Priority::Token;
    Job two;
    two.id = 2;
    two.priority = Priority::Token;

    check(q.issue(one), "queue bound: the first job fits");
    check(!q.issue(two), "queue bound: a second job is refused at the bound");
    check(q.in_flight() == 1, "queue bound: one job is in flight");
    check(q.complete(1), "queue bound: complete the in-flight job");
    check(q.issue(two), "queue bound: room opens after a completion");
    check(q.in_flight() == 1, "queue bound: the replacement is in flight");
}

void bounce_reports_completion() {
    const std::string path = temp_path("bounce");
    const std::vector<std::uint8_t> bytes = pattern(4096, 7);
    std::FILE* f = std::fopen(path.c_str(), "wb+");
    check(f != nullptr, "bounce: create the temp file");
    if (f == nullptr) return;
    check(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size(),
          "bounce: write the temp file");
    check(std::fflush(f) == 0, "bounce: flush the temp file");

    Bounce bounce(1024);
    check(bounce.aligned(), "bounce: the stub buffer is aligned");
    check(bounce.begin_read(f, 128, 512, 7), "bounce: begin a read");
    check(bounce.poll(7) == BounceState::Done, "bounce: the tag reports done");
    check(bounce.done(7), "bounce: done() agrees with poll()");
    check(bounce.bytes_read(7) == 512, "bounce: the completion reports the bytes read");
    check(same(bounce.data(), bytes.data() + 128, 512), "bounce: the bytes landed in the buffer");

    check(!bounce.begin_read(f, 0, 2048, 8), "bounce: a read larger than the buffer is refused");
    check(bounce.poll(8) == BounceState::Failed, "bounce: the refused read is marked failed");
    check_has(bounce.last_error(), "larger", "bounce: the refusal names the buffer");

    std::fclose(f);
    std::filesystem::remove(path);
}

}  // namespace

int main() {
    expert_file_round_trip();
    expert_short_read_is_refused();
    expert_bad_magic_is_refused();
    park_round_trip();
    park_refuses_when_capacity_cannot_take_it();
    queue_puts_the_token_first();
    queue_refuses_past_the_bound();
    bounce_reports_completion();
    return hyper::test::report("disk_tier_test");
}
