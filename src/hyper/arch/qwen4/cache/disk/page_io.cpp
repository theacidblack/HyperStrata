#include "page_io.hpp"

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace hyper {
namespace qwen4 {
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

std::uint64_t page_offset(std::uint64_t page, std::uint64_t page_bytes) {
    return static_cast<std::uint64_t>(kPageIoHeaderBytes) + page * page_bytes;
}

void write_header(std::uint8_t* h, std::uint64_t page_bytes, std::uint64_t pages,
                  std::uint64_t max_pages) {
    put32(h + 0, kPageIoMagic);
    put32(h + 4, kPageIoVersion);
    put64(h + 8, page_bytes);
    put64(h + 16, pages);
    put64(h + 24, max_pages);
    put64(h + 32, 0);
}

}  // namespace

DiskPageIo::~DiskPageIo() { close(); }

void DiskPageIo::close() {
    if (file_ != nullptr) {
        std::fclose(file_);
        file_ = nullptr;
    }
    writable_ = false;
    page_bytes_ = 0;
    pages_ = 0;
    max_pages_ = 0;
    last_error_ = nullptr;
}

bool DiskPageIo::open_write(const std::string& path, std::int64_t page_bytes,
                            std::int64_t max_pages, std::string& err) {
    err.clear();
    close();
    if (page_bytes <= 0) {
        err = "page_io: open_write refused (zero page size)";
        return false;
    }
    if (max_pages <= 0) {
        err = "page_io: open_write refused (zero page capacity)";
        return false;
    }
    const std::uint64_t page_bytes_u = static_cast<std::uint64_t>(page_bytes);
    const std::uint64_t max_pages_u = static_cast<std::uint64_t>(max_pages);
    if (max_pages_u > (UINT64_MAX - static_cast<std::uint64_t>(kPageIoHeaderBytes)) / page_bytes_u) {
        err = "page_io: open_write refused (page offsets overflow)";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "wb+");
    if (f == nullptr) {
        err = "page_io: open_write refused (cannot open the file for writing)";
        return false;
    }
    std::uint8_t header[static_cast<std::size_t>(kPageIoHeaderBytes)];
    write_header(header, page_bytes_u, 0, max_pages_u);
    if (std::fwrite(header, 1, sizeof(header), f) != sizeof(header) || std::fflush(f) != 0) {
        std::fclose(f);
        std::remove(path.c_str());
        err = "page_io: open_write refused (header write came short)";
        return false;
    }
    file_ = f;
    writable_ = true;
    page_bytes_ = page_bytes;
    pages_ = 0;
    max_pages_ = max_pages;
    stats_ = PageIoStats{};
    return true;
}

bool DiskPageIo::open_read(const std::string& path, std::string& err) {
    err.clear();
    close();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "page_io: open_read refused (cannot open the file for reading)";
        return false;
    }
    std::uint8_t header[static_cast<std::size_t>(kPageIoHeaderBytes)];
    if (std::fread(header, 1, sizeof(header), f) != sizeof(header)) {
        std::fclose(f);
        err = "page_io: open_read refused (header is short)";
        return false;
    }
    if (get32(header + 0) != kPageIoMagic) {
        std::fclose(f);
        err = "page_io: open_read refused (bad header magic)";
        return false;
    }
    if (get32(header + 4) != kPageIoVersion) {
        std::fclose(f);
        err = "page_io: open_read refused (bad header version)";
        return false;
    }
    const std::uint64_t page_bytes = get64(header + 8);
    const std::uint64_t pages = get64(header + 16);
    const std::uint64_t max_pages = get64(header + 24);
    if (page_bytes == 0) {
        std::fclose(f);
        err = "page_io: open_read refused (zero page size)";
        return false;
    }
    if (max_pages == 0) {
        std::fclose(f);
        err = "page_io: open_read refused (zero page capacity)";
        return false;
    }
    if (pages > max_pages) {
        std::fclose(f);
        err = "page_io: open_read refused (page count is past the capacity)";
        return false;
    }
    if (max_pages > (UINT64_MAX - static_cast<std::uint64_t>(kPageIoHeaderBytes)) / page_bytes) {
        std::fclose(f);
        err = "page_io: open_read refused (page offsets overflow)";
        return false;
    }
    const std::uint64_t expected = page_offset(pages, page_bytes);
    std::uint64_t size = 0;
    if (!size_of(f, size)) {
        std::fclose(f);
        err = "page_io: open_read refused (cannot size the file)";
        return false;
    }
    if (size < expected) {
        std::fclose(f);
        err = "page_io: open_read refused (truncated: file is shorter than its page count promises)";
        return false;
    }
    if (size != expected) {
        std::fclose(f);
        err = "page_io: open_read refused (file length does not match its page count)";
        return false;
    }
    file_ = f;
    writable_ = false;
    page_bytes_ = static_cast<std::int64_t>(page_bytes);
    pages_ = static_cast<std::int64_t>(pages);
    max_pages_ = static_cast<std::int64_t>(max_pages);
    stats_ = PageIoStats{};
    return true;
}

bool DiskPageIo::write_page(std::int64_t page, const void* src, std::size_t bytes) {
    last_error_ = nullptr;
    if (file_ == nullptr || !writable_ || page_bytes_ <= 0) {
        last_error_ = "page_io: write_page refused (file is not open for writing)";
        return false;
    }
    if (src == nullptr) {
        last_error_ = "page_io: write_page refused (no source bytes)";
        return false;
    }
    if (bytes != static_cast<std::size_t>(page_bytes_)) {
        last_error_ = "page_io: write_page refused (bytes do not fill one page)";
        return false;
    }
    if (page < 0 || page >= max_pages_) {
        last_error_ = "page_io: write_page refused (page id is past max_pages)";
        return false;
    }
    if (page > pages_) {
        last_error_ = "page_io: write_page refused (page id would leave a gap)";
        return false;
    }
    const std::uint64_t old_end = page_offset(static_cast<std::uint64_t>(pages_),
                                              static_cast<std::uint64_t>(page_bytes_));
    const std::uint64_t at = page_offset(static_cast<std::uint64_t>(page),
                                         static_cast<std::uint64_t>(page_bytes_));
    const std::int64_t new_pages = (page == pages_) ? pages_ + 1 : pages_;
    if (!seek_to(file_, at)) {
        last_error_ = "page_io: write_page refused (cannot seek to the page)";
        return false;
    }
    if (std::fwrite(src, 1, bytes, file_) != bytes) {
        truncate_to(file_, old_end);
        last_error_ = "page_io: write_page refused (page write came short)";
        return false;
    }
    if (std::fflush(file_) != 0) {
        truncate_to(file_, old_end);
        last_error_ = "page_io: write_page refused (page flush failed)";
        return false;
    }

    // The commit: the count moves only after every byte of the page is on disk.  A failed header
    // write truncates the page away, so a listed page always has its bytes.
    std::uint8_t header[static_cast<std::size_t>(kPageIoHeaderBytes)];
    write_header(header, static_cast<std::uint64_t>(page_bytes_),
                 static_cast<std::uint64_t>(new_pages), static_cast<std::uint64_t>(max_pages_));
    if (!seek_to(file_, 0) || std::fwrite(header, 1, sizeof(header), file_) != sizeof(header) ||
        std::fflush(file_) != 0) {
        truncate_to(file_, old_end);
        last_error_ = "page_io: write_page refused (header commit failed)";
        return false;
    }

    pages_ = new_pages;
    ++stats_.pages_written;
    stats_.bytes_written += static_cast<std::int64_t>(bytes);
    return true;
}

bool DiskPageIo::read_page(std::int64_t page, void* dst, std::size_t bytes) {
    last_error_ = nullptr;
    if (file_ == nullptr || page_bytes_ <= 0) {
        last_error_ = "page_io: read_page refused (file is not open)";
        return false;
    }
    if (dst == nullptr) {
        last_error_ = "page_io: read_page refused (no destination buffer)";
        return false;
    }
    if (bytes != static_cast<std::size_t>(page_bytes_)) {
        last_error_ = "page_io: read_page refused (bytes do not fill one page)";
        return false;
    }
    if (page < 0 || page >= pages_) {
        last_error_ = "page_io: read_page refused (page was never written)";
        return false;
    }
    const std::uint64_t at = page_offset(static_cast<std::uint64_t>(page),
                                         static_cast<std::uint64_t>(page_bytes_));
    if (!seek_to(file_, at)) {
        last_error_ = "page_io: read_page refused (cannot seek to the page)";
        return false;
    }
    if (std::fread(dst, 1, bytes, file_) != bytes) {
        last_error_ = "page_io: read_page refused (read came short)";
        return false;
    }
    ++stats_.pages_read;
    stats_.bytes_read += static_cast<std::int64_t>(bytes);
    return true;
}

}  // namespace qwen4
}  // namespace hyper
