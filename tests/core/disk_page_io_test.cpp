// tests/core/disk_page_io_test.cpp - the fixed-page file behind the raw key store's cold tier.
//
// The store writes whole arena pages and reads them back by page id, so what this pins is the disk
// contract under it: every page is exactly page_bytes, a page is never listed until all of its bytes
// are on disk, a read of a page the file does not list fails by name, and a file whose header
// disagrees with its length is refused instead of trusted.  Temp files only; no card, no model.
#include "../lib/check.hpp"

#include "cache/disk/page_io.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

using hyper::qwen4::DiskPageIo;
using hyper::qwen4::PageIoStats;
using hyper::qwen4::kPageIoHeaderBytes;
using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;

constexpr std::int64_t kPageBytes = 256;
constexpr std::int64_t kMaxPages = 16;

std::string temp_path(const char* tag) {
    static int counter = 0;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string name = std::string("hyper_page_io_") + tag + "_" + std::to_string(stamp) + "_" +
                             std::to_string(counter++) + ".bin";
    return (std::filesystem::temp_directory_path() / name).string();
}

std::vector<std::uint8_t> page_pattern(std::int64_t page, std::int64_t n) {
    std::vector<std::uint8_t> v(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        v[static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>((page * 37 + i * 11 + 5) & 0xFF);
    }
    return v;
}

bool same(const void* a, const void* b, std::size_t n) { return std::memcmp(a, b, n) == 0; }

bool truncate_file(const std::string& path, std::uint64_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "r+b");
    if (f == nullptr) return false;
    const bool ok = std::fflush(f) == 0;
#ifdef _WIN32
    const bool done = ok && _chsize_s(_fileno(f), static_cast<__int64>(bytes)) == 0;
#else
    const bool done = ok && ftruncate(fileno(f), static_cast<off_t>(bytes)) == 0;
#endif
    std::fclose(f);
    return done;
}

// Case 1: eight pages go out and come back byte for byte, and stats count exactly.
void test_round_trip_and_stats() {
    const std::string path = temp_path("round");
    std::string err;

    DiskPageIo writer;
    check(writer.open_write(path, kPageBytes, kMaxPages, err), "round: open a writer");
    check(err.empty(), "round: open_write leaves no error");
    check(writer.is_open() && writer.writable(), "round: the writer is open and writable");
    check_eq(writer.page_bytes(), kPageBytes, "round: page bytes come back");
    check_eq(writer.max_pages(), kMaxPages, "round: max pages come back");

    for (std::int64_t p = 0; p < 8; ++p) {
        const std::vector<std::uint8_t> src = page_pattern(p, kPageBytes);
        check(writer.write_page(p, src.data(), src.size()), "round: write page");
        check(writer.last_error() == nullptr, "round: a good write names no error");
    }
    {
        const PageIoStats s = writer.stats();
        check_eq(s.pages_written, 8, "round: eight pages written");
        check_eq(s.pages_read, 0, "round: no pages read on the writer");
        check_eq(s.bytes_written, 8 * kPageBytes, "round: bytes written are the pages");
        check_eq(s.bytes_read, 0, "round: no bytes read on the writer");
    }
    check_eq(writer.pages(), 8, "round: the page count is eight");
    writer.close();
    check(!writer.is_open(), "round: close leaves the writer closed");

    DiskPageIo reader;
    check(reader.open_read(path, err), "round: open the file for reading");
    check_eq(reader.pages(), 8, "round: the header's page count is eight");
    check_eq(reader.max_pages(), kMaxPages, "round: the header's capacity is sixteen");
    check_eq(reader.page_bytes(), kPageBytes, "round: the header's page size is 256");

    for (std::int64_t p = 0; p < 8; ++p) {
        std::vector<std::uint8_t> got(static_cast<std::size_t>(kPageBytes));
        check(reader.read_page(p, got.data(), got.size()), "round: read page back");
        const std::vector<std::uint8_t> want = page_pattern(p, kPageBytes);
        check(same(got.data(), want.data(), want.size()), "round: the page is byte for byte");
    }
    {
        const PageIoStats s = reader.stats();
        check_eq(s.pages_read, 8, "round: eight pages read");
        check_eq(s.bytes_read, 8 * kPageBytes, "round: bytes read are the pages");
        check_eq(s.pages_written, 0, "round: the reader wrote nothing");
        check_eq(s.bytes_written, 0, "round: the reader wrote no bytes");
    }
    reader.close();
    std::filesystem::remove(path);
}

// Case 2: a read of page 8 (the count) and of a page past max_pages fails by name.
void test_read_past_count() {
    const std::string path = temp_path("past");
    std::string err;
    DiskPageIo writer;
    check(writer.open_write(path, kPageBytes, kMaxPages, err), "past: open a writer");
    for (std::int64_t p = 0; p < 8; ++p) {
        const std::vector<std::uint8_t> src = page_pattern(p, kPageBytes);
        check(writer.write_page(p, src.data(), src.size()), "past: write page");
    }

    DiskPageIo reader;
    check(reader.open_read(path, err), "past: open the file for reading");
    std::vector<std::uint8_t> dst(static_cast<std::size_t>(kPageBytes));
    check(!reader.read_page(8, dst.data(), dst.size()), "past: page 8 was never written");
    check(reader.last_error() != nullptr &&
              std::string(reader.last_error()).find("never written") != std::string::npos,
          "past: the refusal names the unwritten page");
    check(!reader.read_page(99, dst.data(), dst.size()), "past: a page past max_pages fails");
    check(reader.last_error() != nullptr, "past: the refusal is named");
    check(!reader.read_page(-1, dst.data(), dst.size()), "past: a negative page fails");
    {
        const PageIoStats s = reader.stats();
        check_eq(s.pages_read, 0, "past: a refused read is not counted");
        check_eq(s.bytes_read, 0, "past: refused bytes are not counted");
    }
    writer.close();
    reader.close();
    std::filesystem::remove(path);
}

// Case 3: a write that does not fill the page, or jumps the page id, is refused by name.
void test_short_write() {
    const std::string path = temp_path("short");
    std::string err;
    DiskPageIo writer;
    check(writer.open_write(path, kPageBytes, kMaxPages, err), "short: open a writer");
    const std::vector<std::uint8_t> src = page_pattern(0, kPageBytes);

    check(!writer.write_page(0, src.data(), static_cast<std::size_t>(kPageBytes - 1)),
          "short: one byte short of a page is refused");
    check_has(std::string(writer.last_error() ? writer.last_error() : ""), "do not fill one page",
              "short: the refusal names the fill rule");
    check(!writer.write_page(0, src.data(), static_cast<std::size_t>(kPageBytes + 1)),
          "short: one byte over a page is refused");
    check_eq(writer.pages(), 0, "short: a refused write lists no page");
    check(!writer.write_page(1, src.data(), src.size()), "short: a page id out of order is refused");
    check_has(std::string(writer.last_error() ? writer.last_error() : ""), "leave a gap",
              "short: the refusal names the order rule");
    check(!writer.write_page(kMaxPages, src.data(), src.size()), "short: a page past max_pages is refused");
    check_has(std::string(writer.last_error() ? writer.last_error() : ""), "max_pages",
              "short: the refusal names the capacity");
    check_eq(writer.stats().pages_written, 0, "short: no refused write is counted");

    check(writer.write_page(0, src.data(), src.size()), "short: a full page is accepted after refusals");
    check_eq(writer.pages(), 1, "short: the accepted page is listed");
    const std::vector<std::uint8_t> again = page_pattern(7, kPageBytes);
    check(writer.write_page(0, again.data(), again.size()), "short: a listed page may be rewritten");
    check_eq(writer.pages(), 1, "short: a rewrite does not grow the count");
    check_eq(writer.stats().pages_written, 2, "short: the rewrite is counted as a write");
    writer.close();
    std::filesystem::remove(path);
}

// Case 4: a truncated file is refused on open, naming truncation; a good file still opens.
void test_truncated_open() {
    const std::string path = temp_path("trunc");
    std::string err;
    DiskPageIo writer;
    check(writer.open_write(path, kPageBytes, kMaxPages, err), "trunc: open a writer");
    for (std::int64_t p = 0; p < 4; ++p) {
        const std::vector<std::uint8_t> src = page_pattern(p, kPageBytes);
        check(writer.write_page(p, src.data(), src.size()), "trunc: write page");
    }
    writer.close();

    DiskPageIo good;
    check(good.open_read(path, err), "trunc: the complete file opens");
    good.close();

    check(truncate_file(path, static_cast<std::uint64_t>(kPageIoHeaderBytes + 2 * kPageBytes)),
          "trunc: cut the file to two pages of data");
    DiskPageIo bad;
    err.clear();
    check(!bad.open_read(path, err), "trunc: the truncated file is refused");
    check_has(err, "truncated", "trunc: the refusal names truncation");
    check(!bad.is_open(), "trunc: a refused open leaves no handle");
    std::filesystem::remove(path);
}

// Case 5: a zero page size is refused by name, on both the writer and the reader.
void test_zero_page_size() {
    const std::string path = temp_path("zero");
    std::string err;
    DiskPageIo writer;
    check(!writer.open_write(path, 0, kMaxPages, err), "zero: a zero page size is refused");
    check_has(err, "zero page size", "zero: the refusal names the page size");
    err.clear();
    check(!writer.open_write(path, kPageBytes, 0, err), "zero: a zero page capacity is refused");
    check_has(err, "zero page capacity", "zero: the refusal names the capacity");
    check(!writer.is_open(), "zero: no refused open leaves a handle");
    std::filesystem::remove(path);
}

// Case 6: two objects on the same path keep their own page lists and their own counters.
void test_two_objects() {
    const std::string path = temp_path("two");
    std::string err;
    DiskPageIo writer;
    check(writer.open_write(path, kPageBytes, kMaxPages, err), "two: open the first object");
    for (std::int64_t p = 0; p < 8; ++p) {
        const std::vector<std::uint8_t> src = page_pattern(p, kPageBytes);
        check(writer.write_page(p, src.data(), src.size()), "two: write page");
    }

    // The writer flushes every page, so a second handle sees the committed count and nothing else.
    DiskPageIo reader;
    check(reader.open_read(path, err), "two: open a second object on the same path");
    check_eq(reader.pages(), 8, "two: the second object sees eight pages");
    check_eq(reader.stats().pages_read, 0, "two: the second object starts with no reads");
    check_eq(writer.stats().pages_read, 0, "two: the writer has no reads");

    std::vector<std::uint8_t> got(static_cast<std::size_t>(kPageBytes));
    check(reader.read_page(3, got.data(), got.size()), "two: the second object reads a page");
    const std::vector<std::uint8_t> want = page_pattern(3, kPageBytes);
    check(same(got.data(), want.data(), want.size()), "two: the page crosses the handles intact");
    check_eq(reader.stats().pages_read, 1, "two: the read landed on the reader");
    check_eq(writer.stats().pages_read, 0, "two: the writer's counters did not move");
    check_eq(writer.stats().pages_written, 8, "two: the writer still counts its eight writes");
    check_eq(reader.stats().pages_written, 0, "two: the reader counts no writes");

    reader.close();
    writer.close();
    std::filesystem::remove(path);
}

}  // namespace

int main() {
    test_round_trip_and_stats();
    test_read_past_count();
    test_short_write();
    test_truncated_open();
    test_zero_page_size();
    test_two_objects();
    return hyper::test::report("disk_page_io_test");
}
