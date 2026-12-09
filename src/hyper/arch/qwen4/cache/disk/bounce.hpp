// src/hyper/arch/qwen4/cache/disk/bounce.hpp - a pinned bounce buffer with an overlapped-I/O shape.
//
// A cold read must land in memory the device can write without a second copy.  That memory is
// pinned (page-locked), and on the real path the transfer is overlapped: the caller starts a read,
// keeps working, and polls the tag later.  This header fixes the shape the engine codes against and
// ships a host stub that performs the read synchronously and records the tag as done, so the same
// call sites run with no card and no NVMe beyond a temp file.
//
// The seam for the real path is begin_read()/poll(): a platform layer replaces the synchronous
// fread in bounce.cpp with an overlapped ReadFile (Windows) or io_uring / aio (Linux), returns
// Pending, and completes the tag from its own completion path.  Pinned memory comes from
// cuMemHostAlloc or VirtualAlloc(MEM_LARGE_PAGES); the stub allocates page-aligned host memory so
// alignment-sensitive callers behave the same.
//
// Host only: no CUDA header, no device type, no global state.  One banner: this stub never claims
// to be the real overlapped path.
#ifndef CACHE_DISK_BOUNCE_HPP
#define CACHE_DISK_BOUNCE_HPP

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace hyper {
namespace disk {

enum class BounceState { Idle = 0, Pending = 1, Done = 2, Failed = 3 };

class Bounce {
public:
    // bytes is the bounce buffer's size; it must hold the largest read the caller will start.
    explicit Bounce(std::size_t bytes);
    ~Bounce();
    Bounce(const Bounce&) = delete;
    Bounce& operator=(const Bounce&) = delete;
    Bounce(Bounce&& other) noexcept;
    Bounce& operator=(Bounce&& other) noexcept;

    std::uint8_t* data() { return data_; }
    const std::uint8_t* data() const { return data_; }
    std::size_t bytes() const { return bytes_; }

    // Start one read into the buffer.  `file` is an open stdio handle, `offset` an absolute byte
    // offset in it, `bytes` the read length (at most bytes()).  The host stub reads synchronously
    // and records `tag` as Done, or Failed on a short read or a seek error.  The real platform
    // layer returns with the tag Pending and does the same work on its completion path.
    bool begin_read(std::FILE* file, std::uint64_t offset, std::size_t bytes, std::uint64_t tag);

    // The state of a tag.  Idle when the tag was never started.
    BounceState poll(std::uint64_t tag) const;
    bool done(std::uint64_t tag) const { return poll(tag) == BounceState::Done; }

    // Bytes actually transferred for the tag, 0 when idle or still pending.
    std::size_t bytes_read(std::uint64_t tag) const;

    const std::string& last_error() const { return error_; }

    // True when the buffer is page aligned (the stub always is).  A caller may use it to decide
    // whether an aligned device path is available.
    bool aligned() const;

private:
    struct Record {
        std::uint64_t tag = 0;
        BounceState state = BounceState::Idle;
        std::size_t bytes_read = 0;
    };

    Record* find(std::uint64_t tag);
    const Record* find(std::uint64_t tag) const;
    void release();

    std::uint8_t* data_ = nullptr;
    std::size_t bytes_ = 0;
    std::vector<Record> records_;
    std::string error_;
};

}  // namespace disk
}  // namespace hyper

#endif  // CACHE_DISK_BOUNCE_HPP
