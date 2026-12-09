// src/hyper/arch/qwen4/cache/disk/park.hpp - a parked KV region on disk, page by page.
//
// When the host cannot keep every KV block, a block that will not be used soon is parked here: its
// bytes are appended to a file as whole 1 MiB pages, and the page list says where each page lives.
// The engine never reads a parked block through a pointer that just vanished; it reads the pages
// back explicitly.
//
// Two rules protect the KV.  An append is atomic at the page list: pages are written and flushed
// first, and only then does the file's page count advance.  If the disk refuses the bytes, the
// count is left as it was and the file is truncated back, so a page that was not written is never
// listed - a listed page always has its bytes.  And a refusal names the cause (capacity, write,
// page range) rather than returning a bare false.
//
// Host only: stdio and explicit 64-bit offsets.  The file can live in the OS temp directory, which
// is what the host test uses.  `max_bytes` on a writer is a test hook and a real cap: an append
// that would cross it is refused before a byte is written.
#ifndef CACHE_DISK_PARK_HPP
#define CACHE_DISK_PARK_HPP

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace hyper {
namespace disk {

// One parked page is 1 MiB, so a page list entry is a seek, not a copy of a stride.
inline constexpr std::size_t kParkPageBytes = 1024 * 1024;

// "QXKV" as bytes, plus a version for the header layout.
inline constexpr std::uint32_t kParkMagic = 0x564b5851u;
inline constexpr std::uint32_t kParkVersion = 1;

// 40-byte header: magic, version, page bytes, reserved, page count, parked bytes, data offset.
inline constexpr std::size_t kParkHeaderBytes = 40;

class Park {
public:
    Park() = default;
    ~Park();
    Park(const Park&) = delete;
    Park& operator=(const Park&) = delete;
    Park(Park&& other) noexcept;
    Park& operator=(Park&& other) noexcept;

    // Create or truncate a writer.  `max_bytes` caps the parked bytes (0 means no cap); a page
    // append that would cross it is refused by name.
    bool open_write(const std::string& path, std::uint64_t max_bytes, std::string& err);

    // Open an existing park for reading.  A bad magic or version, or a file shorter than its page
    // count promises, is refused by name.
    bool open_read(const std::string& path, std::string& err);
    void close();
    bool is_open() const { return file_ != nullptr; }
    bool writable() const { return writable_; }

    // Append `bytes` from `src` as whole pages (the last page padded with zeros).  Returns true
    // with the page count advanced only after every page and the new header are on disk.  A null
    // src, a zero byte count, a capacity overflow or a short write is refused by name and leaves
    // the page count and the page list exactly as they were.
    bool append(const void* src, std::size_t bytes, std::string& err);

    // Flush the writer.  false names the reason when the flush fails.
    bool flush(std::string& err);

    int pages() const { return static_cast<int>(page_offsets_.size()); }
    std::uint64_t bytes() const { return bytes_; }
    std::uint64_t capacity() const { return max_bytes_; }

    // The page list: the absolute byte offset of page i, empty when i is out of range.
    std::uint64_t page_offset(int page) const;

    // Read one whole page (padded) into dst.  `n` is how many bytes of it the caller wants; it
    // must be at most kParkPageBytes.  A bad page or a short read is refused by name.
    bool read_page(int page, void* dst, std::size_t n, std::string& err) const;

    // Read `n` bytes starting at logical offset `off` in the parked region, across pages.  A range
    // past the parked bytes is refused by name and copies nothing.
    bool read(std::uint64_t off, void* dst, std::size_t n, std::string& err) const;

private:
    bool read_at(std::uint64_t file_offset, void* dst, std::size_t n, std::string& err) const;

    std::FILE* file_ = nullptr;
    bool writable_ = false;
    std::uint64_t bytes_ = 0;
    std::uint64_t max_bytes_ = 0;
    std::uint64_t data_offset_ = kParkHeaderBytes;
    std::vector<std::uint64_t> page_offsets_;
};

}  // namespace disk
}  // namespace hyper

#endif  // CACHE_DISK_PARK_HPP
