#include "park.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace hyper {
namespace disk {
namespace {

void put32(std::uint8_t* p, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
}

void put64(std::uint8_t* p, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
}

std::uint32_t get32(const std::uint8_t* p) {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(p[i]) << (8 * i);
    return v;
}

std::uint64_t get64(const std::uint8_t* p) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
    return v;
}

bool seek_to(std::FILE* f, std::uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(f, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

bool size_of(std::FILE* f, std::uint64_t& out) {
    std::uint64_t pos = 0;
#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) return false;
    const __int64 n = _ftelli64(f);
    if (n < 0) return false;
    pos = static_cast<std::uint64_t>(n);
#else
    if (fseeko(f, 0, SEEK_END) != 0) return false;
    const off_t n = ftello(f);
    if (n < 0) return false;
    pos = static_cast<std::uint64_t>(n);
#endif
    out = pos;
    return true;
}

bool truncate_to(std::FILE* f, std::uint64_t off) {
    if (std::fflush(f) != 0) return false;
#ifdef _WIN32
    return _chsize_s(_fileno(f), static_cast<__int64>(off)) == 0;
#else
    return ftruncate(fileno(f), static_cast<off_t>(off)) == 0;
#endif
}

void write_header(std::uint8_t* h, std::uint64_t pages, std::uint64_t bytes) {
    put32(h + 0, kParkMagic);
    put32(h + 4, kParkVersion);
    put32(h + 8, static_cast<std::uint32_t>(kParkPageBytes));
    put32(h + 12, 0);
    put64(h + 16, pages);
    put64(h + 24, bytes);
    put64(h + 32, kParkHeaderBytes);
}

}  // namespace

Park::~Park() { close(); }

Park::Park(Park&& other) noexcept
    : file_(other.file_),
      writable_(other.writable_),
      bytes_(other.bytes_),
      max_bytes_(other.max_bytes_),
      data_offset_(other.data_offset_),
      page_offsets_(std::move(other.page_offsets_)) {
    other.file_ = nullptr;
    other.writable_ = false;
    other.bytes_ = 0;
    other.max_bytes_ = 0;
    other.page_offsets_.clear();
}

Park& Park::operator=(Park&& other) noexcept {
    if (this != &other) {
        close();
        file_ = other.file_;
        writable_ = other.writable_;
        bytes_ = other.bytes_;
        max_bytes_ = other.max_bytes_;
        data_offset_ = other.data_offset_;
        page_offsets_ = std::move(other.page_offsets_);
        other.file_ = nullptr;
        other.writable_ = false;
        other.bytes_ = 0;
        other.max_bytes_ = 0;
        other.page_offsets_.clear();
    }
    return *this;
}

void Park::close() {
    if (file_ != nullptr) {
        std::fclose(file_);
        file_ = nullptr;
    }
    writable_ = false;
    bytes_ = 0;
    max_bytes_ = 0;
    data_offset_ = kParkHeaderBytes;
    page_offsets_.clear();
}

bool Park::open_write(const std::string& path, std::uint64_t max_bytes, std::string& err) {
    err.clear();
    close();
    std::FILE* f = std::fopen(path.c_str(), "wb+");
    if (f == nullptr) {
        err = "park: open_write refused (cannot open the file for writing)";
        return false;
    }
    std::uint8_t header[kParkHeaderBytes];
    write_header(header, 0, 0);
    if (std::fwrite(header, 1, sizeof(header), f) != sizeof(header) || std::fflush(f) != 0) {
        std::fclose(f);
        std::remove(path.c_str());
        err = "park: open_write refused (header write came short)";
        return false;
    }
    file_ = f;
    writable_ = true;
    bytes_ = 0;
    max_bytes_ = max_bytes;
    data_offset_ = kParkHeaderBytes;
    page_offsets_.clear();
    return true;
}

bool Park::open_read(const std::string& path, std::string& err) {
    err.clear();
    close();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "park: open_read refused (cannot open the file for reading)";
        return false;
    }
    std::uint8_t header[kParkHeaderBytes];
    if (std::fread(header, 1, sizeof(header), f) != sizeof(header)) {
        std::fclose(f);
        err = "park: open_read refused (header is short)";
        return false;
    }
    if (get32(header + 0) != kParkMagic) {
        std::fclose(f);
        err = "park: open_read refused (bad header magic)";
        return false;
    }
    if (get32(header + 4) != kParkVersion) {
        std::fclose(f);
        err = "park: open_read refused (bad header version)";
        return false;
    }
    if (get32(header + 8) != kParkPageBytes) {
        std::fclose(f);
        err = "park: open_read refused (bad page size)";
        return false;
    }
    const std::uint64_t pages = get64(header + 16);
    const std::uint64_t bytes = get64(header + 24);
    const std::uint64_t data_offset = get64(header + 32);
    if (data_offset != kParkHeaderBytes) {
        std::fclose(f);
        err = "park: open_read refused (header data offset is wrong)";
        return false;
    }
    if (pages > static_cast<std::uint64_t>(SIZE_MAX) / kParkPageBytes || bytes > pages * kParkPageBytes) {
        std::fclose(f);
        err = "park: open_read refused (page count and bytes disagree)";
        return false;
    }
    std::uint64_t size = 0;
    if (!size_of(f, size)) {
        std::fclose(f);
        err = "park: open_read refused (cannot size the file)";
        return false;
    }
    if (size < data_offset + pages * kParkPageBytes) {
        std::fclose(f);
        err = "park: open_read refused (file is shorter than its page count promises)";
        return false;
    }
    std::vector<std::uint64_t> offsets(static_cast<std::size_t>(pages));
    for (std::uint64_t i = 0; i < pages; ++i) {
        offsets[static_cast<std::size_t>(i)] = data_offset + i * kParkPageBytes;
    }
    file_ = f;
    writable_ = false;
    bytes_ = bytes;
    max_bytes_ = 0;
    data_offset_ = data_offset;
    page_offsets_ = std::move(offsets);
    return true;
}

bool Park::append(const void* src, std::size_t bytes, std::string& err) {
    err.clear();
    if (file_ == nullptr || !writable_) {
        err = "park: append refused (file is not open for writing)";
        return false;
    }
    if (src == nullptr) {
        err = "park: append refused (no source bytes)";
        return false;
    }
    if (bytes == 0) {
        err = "park: append refused (zero bytes asked)";
        return false;
    }
    const std::uint64_t old_bytes = bytes_;
    if (static_cast<std::uint64_t>(bytes) > UINT64_MAX - old_bytes) {
        err = "park: append refused (byte count overflows)";
        return false;
    }
    const std::uint64_t new_bytes = old_bytes + static_cast<std::uint64_t>(bytes);
    if (max_bytes_ != 0 && new_bytes > max_bytes_) {
        err = "park: append refused (capacity cannot take the page)";
        return false;
    }

    const std::size_t old_pages = page_offsets_.size();
    const std::uint64_t old_end = data_offset_ + static_cast<std::uint64_t>(old_pages) * kParkPageBytes;
    const std::size_t new_pages = (bytes + kParkPageBytes - 1) / kParkPageBytes;
    const std::uint8_t* in = static_cast<const std::uint8_t*>(src);
    std::vector<std::uint8_t> page(kParkPageBytes);

    if (!seek_to(file_, old_end)) {
        err = "park: append refused (cannot seek to the end)";
        return false;
    }

    std::size_t at = 0;
    for (std::size_t p = 0; p < new_pages; ++p) {
        const std::size_t take = std::min(kParkPageBytes, bytes - at);
        std::memset(page.data(), 0, page.size());
        std::memcpy(page.data(), in + at, take);
        if (std::fwrite(page.data(), 1, page.size(), file_) != page.size()) {
            truncate_to(file_, old_end);
            err = "park: append refused (a page write came short)";
            return false;
        }
        at += take;
    }
    if (std::fflush(file_) != 0) {
        truncate_to(file_, old_end);
        err = "park: append refused (page flush failed)";
        return false;
    }

    // The commit: the page count moves only after every page is on disk and the page list is
    // still the old one.  A failure here truncates back and leaves the list unchanged.
    std::uint8_t header[kParkHeaderBytes];
    write_header(header, static_cast<std::uint64_t>(old_pages + new_pages), new_bytes);
    if (!seek_to(file_, 0) || std::fwrite(header, 1, sizeof(header), file_) != sizeof(header) ||
        std::fflush(file_) != 0) {
        truncate_to(file_, old_end);
        err = "park: append refused (header commit failed)";
        return false;
    }

    for (std::size_t p = 0; p < new_pages; ++p) {
        page_offsets_.push_back(old_end + static_cast<std::uint64_t>(p) * kParkPageBytes);
    }
    bytes_ = new_bytes;
    return true;
}

bool Park::flush(std::string& err) {
    err.clear();
    if (file_ == nullptr) {
        err = "park: flush refused (file is not open)";
        return false;
    }
    if (std::fflush(file_) != 0) {
        err = "park: flush failed";
        return false;
    }
    return true;
}

std::uint64_t Park::page_offset(int page) const {
    if (page < 0 || static_cast<std::size_t>(page) >= page_offsets_.size()) return 0;
    return page_offsets_[static_cast<std::size_t>(page)];
}

bool Park::read_at(std::uint64_t file_offset, void* dst, std::size_t n, std::string& err) const {
    if (file_ == nullptr) {
        err = "park: read refused (file is not open)";
        return false;
    }
    if (!seek_to(file_, file_offset)) {
        err = "park: read refused (cannot seek)";
        return false;
    }
    if (std::fread(dst, 1, n, file_) != n) {
        err = "park: short read refused (read came back short)";
        return false;
    }
    return true;
}

bool Park::read_page(int page, void* dst, std::size_t n, std::string& err) const {
    err.clear();
    if (dst == nullptr) {
        err = "park: read_page refused (no destination buffer)";
        return false;
    }
    if (n == 0 || n > kParkPageBytes) {
        err = "park: read_page refused (byte count is outside one page)";
        return false;
    }
    if (page < 0 || static_cast<std::size_t>(page) >= page_offsets_.size()) {
        err = "park: read_page refused (page out of range)";
        return false;
    }
    return read_at(page_offsets_[static_cast<std::size_t>(page)], dst, n, err);
}

bool Park::read(std::uint64_t off, void* dst, std::size_t n, std::string& err) const {
    err.clear();
    if (file_ == nullptr) {
        err = "park: read refused (file is not open)";
        return false;
    }
    if (dst == nullptr) {
        err = "park: read refused (no destination buffer)";
        return false;
    }
    if (n == 0) {
        err = "park: read refused (zero bytes asked)";
        return false;
    }
    if (off > bytes_ || static_cast<std::uint64_t>(n) > bytes_ - off) {
        err = "park: read refused (range is outside the parked bytes)";
        return false;
    }
    std::vector<std::uint8_t> tmp(n);
    std::size_t at = 0;
    std::uint64_t pos = off;
    while (at < n) {
        const std::size_t page = static_cast<std::size_t>(pos / kParkPageBytes);
        const std::size_t within = static_cast<std::size_t>(pos % kParkPageBytes);
        const std::size_t take = std::min(n - at, kParkPageBytes - within);
        if (!read_at(page_offsets_[page] + within, tmp.data() + at, take, err)) return false;
        at += take;
        pos += take;
    }
    std::memcpy(dst, tmp.data(), n);
    return true;
}

}  // namespace disk
}  // namespace hyper
