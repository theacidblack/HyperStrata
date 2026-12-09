// src/hyper/arch/qwen4/cache/disk/page_io.hpp - a fixed-page file behind the raw key store's PageIo.
//
// The Qwen4 indexer's cold tier writes whole arena pages and reads them back by page id.  This is the
// real backing for that: one file, one fixed page size, page `p` at `header + p * page_bytes`, so a
// read costs one seek and one read and no lookup.  A page is never listed until every one of its
// bytes is on disk: the header's page count moves only after the page write and its flush succeed,
// and a failed write is truncated back and leaves the count alone.
//
// A read of a page the file does not list fails by name rather than returning zeros, and a file
// whose length disagrees with its header is refused on open.  Page ids are dense from zero: a write
// may fill the next page or rewrite a page already listed, and an id that would leave a gap in the
// list is refused by name.  A listed page is therefore always one that was fully written.
//
// Host only: stdio and explicit 64-bit offsets.  No card, no model.
#ifndef CACHE_DISK_PAGE_IO_HPP
#define CACHE_DISK_PAGE_IO_HPP

#include "../../attention/qsa/raw_store.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace hyper {
namespace qwen4 {

// "QPI1" as little-endian bytes, plus the header layout version.
inline constexpr std::uint32_t kPageIoMagic = 0x31504951u;
inline constexpr std::uint32_t kPageIoVersion = 1;

// 40-byte header: magic, version, page bytes, page count, page capacity, reserved.
inline constexpr std::int64_t kPageIoHeaderBytes = 40;

// Pages written and read through one object.  Two objects on the same path keep their own counters.
struct PageIoStats {
    std::int64_t pages_written = 0;
    std::int64_t pages_read = 0;
    std::int64_t bytes_written = 0;
    std::int64_t bytes_read = 0;
};

class DiskPageIo : public PageIo {
public:
    DiskPageIo() = default;
    ~DiskPageIo() override;
    DiskPageIo(const DiskPageIo&) = delete;
    DiskPageIo& operator=(const DiskPageIo&) = delete;

    // Create or truncate a writer.  A zero page size, a zero page capacity, an offset overflow or a
    // file that cannot be opened is refused by name.
    bool open_write(const std::string& path, std::int64_t page_bytes, std::int64_t max_pages,
                    std::string& err);

    // Open an existing file for reading.  A bad magic or version, a zero page size, a page count past
    // the capacity, or a file whose length disagrees with its header is refused by name.
    bool open_read(const std::string& path, std::string& err);

    void close();
    bool is_open() const { return file_ != nullptr; }
    bool writable() const { return writable_; }

    // Write one whole page.  The id must be the next page or one already listed, and `bytes` must
    // fill the page exactly; anything else is refused by name and the page count never moves on a
    // failed write.
    bool write_page(std::int64_t page, const void* src, std::size_t bytes) override;

    // Read one whole page.  `bytes` must fill the page exactly.  A page that was never written, or
    // one past the page count, is refused by name.
    bool read_page(std::int64_t page, void* dst, std::size_t bytes) override;

    std::int64_t page_bytes() const { return page_bytes_; }
    std::int64_t pages() const { return pages_; }
    std::int64_t max_pages() const { return max_pages_; }
    PageIoStats stats() const { return stats_; }

    // Why the last write_page or read_page was refused, or null after a success.
    const char* last_error() const { return last_error_; }

private:
    std::FILE* file_ = nullptr;
    bool writable_ = false;
    std::int64_t page_bytes_ = 0;
    std::int64_t pages_ = 0;
    std::int64_t max_pages_ = 0;
    PageIoStats stats_;
    const char* last_error_ = nullptr;
};

}  // namespace qwen4
}  // namespace hyper

#endif  // CACHE_DISK_PAGE_IO_HPP
