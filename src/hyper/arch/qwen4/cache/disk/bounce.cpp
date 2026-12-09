#include "bounce.hpp"

#include <cstring>

#ifdef _WIN32
#include <malloc.h>
#else
#include <cstdlib>
#endif

namespace hyper {
namespace disk {
namespace {

#if defined(_WIN32)
constexpr std::size_t kAlign = 4096;

std::uint8_t* aligned_alloc_bytes(std::size_t bytes) {
    return static_cast<std::uint8_t*>(_aligned_malloc(bytes, kAlign));
}

void aligned_free_bytes(std::uint8_t* p) { _aligned_free(p); }
#else
constexpr std::size_t kAlign = 4096;

std::uint8_t* aligned_alloc_bytes(std::size_t bytes) {
    const std::size_t rounded = (bytes + kAlign - 1) / kAlign * kAlign;
    void* p = std::aligned_alloc(kAlign, rounded == 0 ? kAlign : rounded);
    return static_cast<std::uint8_t*>(p);
}

void aligned_free_bytes(std::uint8_t* p) { std::free(p); }
#endif

bool seek_to(std::FILE* f, std::uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(f, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

}  // namespace

Bounce::Bounce(std::size_t bytes) : bytes_(bytes) {
    data_ = aligned_alloc_bytes(bytes_ == 0 ? 1 : bytes_);
}

Bounce::~Bounce() { release(); }

Bounce::Bounce(Bounce&& other) noexcept
    : data_(other.data_),
      bytes_(other.bytes_),
      records_(std::move(other.records_)),
      error_(std::move(other.error_)) {
    other.data_ = nullptr;
    other.bytes_ = 0;
    other.records_.clear();
    other.error_.clear();
}

Bounce& Bounce::operator=(Bounce&& other) noexcept {
    if (this != &other) {
        release();
        data_ = other.data_;
        bytes_ = other.bytes_;
        records_ = std::move(other.records_);
        error_ = std::move(other.error_);
        other.data_ = nullptr;
        other.bytes_ = 0;
        other.records_.clear();
        other.error_.clear();
    }
    return *this;
}

void Bounce::release() {
    if (data_ != nullptr) {
        aligned_free_bytes(data_);
        data_ = nullptr;
    }
    bytes_ = 0;
    records_.clear();
    error_.clear();
}

bool Bounce::aligned() const { return data_ != nullptr; }

Bounce::Record* Bounce::find(std::uint64_t tag) {
    for (Record& r : records_) {
        if (r.tag == tag) return &r;
    }
    return nullptr;
}

const Bounce::Record* Bounce::find(std::uint64_t tag) const {
    for (const Record& r : records_) {
        if (r.tag == tag) return &r;
    }
    return nullptr;
}

bool Bounce::begin_read(std::FILE* file, std::uint64_t offset, std::size_t bytes,
                        std::uint64_t tag) {
    error_.clear();
    Record* r = find(tag);
    if (r == nullptr) {
        records_.push_back(Record{});
        r = &records_.back();
        r->tag = tag;
    }
    r->state = BounceState::Idle;
    r->bytes_read = 0;

    if (data_ == nullptr) {
        r->state = BounceState::Failed;
        error_ = "bounce: read refused (no bounce buffer)";
        return false;
    }
    if (file == nullptr) {
        r->state = BounceState::Failed;
        error_ = "bounce: read refused (no file)";
        return false;
    }
    if (bytes == 0) {
        r->state = BounceState::Failed;
        error_ = "bounce: read refused (zero bytes asked)";
        return false;
    }
    if (bytes > bytes_) {
        r->state = BounceState::Failed;
        error_ = "bounce: read refused (request is larger than the buffer)";
        return false;
    }

    // Host stub: the real platform layer replaces this block with an overlapped ReadFile / aio
    // start, sets r->state = Pending, and returns true.  Completion then sets Done or Failed and
    // r->bytes_read from the platform's own completion routine.
    if (!seek_to(file, offset)) {
        r->state = BounceState::Failed;
        error_ = "bounce: read refused (cannot seek)";
        return false;
    }
    const std::size_t got = std::fread(data_, 1, bytes, file);
    r->bytes_read = got;
    if (got != bytes) {
        r->state = BounceState::Failed;
        error_ = "bounce: short read refused (read came back short)";
        return false;
    }
    r->state = BounceState::Done;
    return true;
}

BounceState Bounce::poll(std::uint64_t tag) const {
    const Record* r = find(tag);
    return r == nullptr ? BounceState::Idle : r->state;
}

std::size_t Bounce::bytes_read(std::uint64_t tag) const {
    const Record* r = find(tag);
    return r == nullptr ? 0 : r->bytes_read;
}

}  // namespace disk
}  // namespace hyper
