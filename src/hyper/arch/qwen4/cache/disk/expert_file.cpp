#include "expert_file.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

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

bool file_size(std::FILE* f, std::uint64_t& out) {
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

bool mul_ok(std::uint64_t a, std::uint64_t b, std::uint64_t& out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

}  // namespace

ExpertFile::~ExpertFile() { close(); }

ExpertFile::ExpertFile(ExpertFile&& other) noexcept
    : file_(other.file_),
      layers_(other.layers_),
      experts_(other.experts_),
      block_bytes_(other.block_bytes_),
      file_bytes_(other.file_bytes_),
      data_offset_(other.data_offset_),
      index_(std::move(other.index_)) {
    other.file_ = nullptr;
    other.layers_ = 0;
    other.experts_ = 0;
    other.block_bytes_ = 0;
    other.file_bytes_ = 0;
    other.data_offset_ = 0;
    other.index_.clear();
}

ExpertFile& ExpertFile::operator=(ExpertFile&& other) noexcept {
    if (this != &other) {
        close();
        file_ = other.file_;
        layers_ = other.layers_;
        experts_ = other.experts_;
        block_bytes_ = other.block_bytes_;
        file_bytes_ = other.file_bytes_;
        data_offset_ = other.data_offset_;
        index_ = std::move(other.index_);
        other.file_ = nullptr;
        other.layers_ = 0;
        other.experts_ = 0;
        other.block_bytes_ = 0;
        other.file_bytes_ = 0;
        other.data_offset_ = 0;
        other.index_.clear();
    }
    return *this;
}

void ExpertFile::close() {
    if (file_ != nullptr) {
        std::fclose(file_);
        file_ = nullptr;
    }
    layers_ = 0;
    experts_ = 0;
    block_bytes_ = 0;
    file_bytes_ = 0;
    data_offset_ = 0;
    index_.clear();
}

bool ExpertFile::create(const std::string& path, std::uint32_t layers, std::uint32_t experts,
                        std::uint64_t block_bytes, const void* blocks, std::size_t blocks_bytes,
                        std::string& err) {
    err.clear();
    if (layers == 0 || experts == 0) {
        err = "expert_file: create refused (layer or expert count is zero)";
        return false;
    }
    if (block_bytes == 0) {
        err = "expert_file: create refused (block bytes is zero)";
        return false;
    }
    std::uint64_t cells = 0;
    std::uint64_t expected = 0;
    if (!mul_ok(layers, experts, cells) || !mul_ok(cells, block_bytes, expected) ||
        expected > static_cast<std::uint64_t>(SIZE_MAX)) {
        err = "expert_file: create refused (shape overflows a byte count)";
        return false;
    }
    if (blocks_bytes != static_cast<std::size_t>(expected)) {
        err = "expert_file: create refused (blocks bytes does not match the shape)";
        return false;
    }
    if (blocks == nullptr) {
        err = "expert_file: create refused (no blocks given)";
        return false;
    }

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        err = "expert_file: create refused (cannot open the file for writing)";
        return false;
    }

    const std::uint64_t data_offset = kExpertHeaderBytes + cells * 8;
    std::uint8_t header[kExpertHeaderBytes];
    put32(header + 0, kExpertFileMagic);
    put32(header + 4, kExpertFileVersion);
    put32(header + 8, layers);
    put32(header + 12, experts);
    put64(header + 16, block_bytes);
    put64(header + 24, kExpertHeaderBytes);
    put64(header + 32, data_offset);

    bool ok = std::fwrite(header, 1, sizeof(header), f) == sizeof(header);
    if (ok) {
        std::vector<std::uint8_t> table(static_cast<std::size_t>(cells * 8));
        for (std::uint64_t i = 0; i < cells; ++i) {
            put64(table.data() + static_cast<std::size_t>(i * 8), data_offset + i * block_bytes);
        }
        ok = cells == 0 || std::fwrite(table.data(), 1, table.size(), f) == table.size();
    }
    if (ok) ok = std::fwrite(blocks, 1, blocks_bytes, f) == blocks_bytes;
    if (ok) ok = std::fflush(f) == 0;

    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::remove(path.c_str());
        err = "expert_file: create refused (write came short)";
        return false;
    }
    return true;
}

bool ExpertFile::open(const std::string& path, std::string& err) {
    err.clear();
    close();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "expert_file: open refused (cannot open the file for reading)";
        return false;
    }

    std::uint8_t header[kExpertHeaderBytes];
    if (std::fread(header, 1, sizeof(header), f) != sizeof(header)) {
        std::fclose(f);
        err = "expert_file: open refused (header is short)";
        return false;
    }
    if (get32(header + 0) != kExpertFileMagic) {
        std::fclose(f);
        err = "expert_file: open refused (bad header magic)";
        return false;
    }
    if (get32(header + 4) != kExpertFileVersion) {
        std::fclose(f);
        err = "expert_file: open refused (bad header version)";
        return false;
    }

    const std::uint32_t layers = get32(header + 8);
    const std::uint32_t experts = get32(header + 12);
    const std::uint64_t block_bytes = get64(header + 16);
    const std::uint64_t index_offset = get64(header + 24);
    const std::uint64_t data_offset = get64(header + 32);
    if (layers == 0 || experts == 0 || block_bytes == 0) {
        std::fclose(f);
        err = "expert_file: open refused (header shape is zero)";
        return false;
    }

    std::uint64_t cells = 0;
    std::uint64_t expected = 0;
    if (!mul_ok(layers, experts, cells) || !mul_ok(cells, block_bytes, expected)) {
        std::fclose(f);
        err = "expert_file: open refused (header shape overflows a byte count)";
        return false;
    }
    if (index_offset != kExpertHeaderBytes || data_offset != kExpertHeaderBytes + cells * 8) {
        std::fclose(f);
        err = "expert_file: open refused (header offsets do not match the shape)";
        return false;
    }

    std::uint64_t size = 0;
    if (!file_size(f, size)) {
        std::fclose(f);
        err = "expert_file: open refused (cannot size the file)";
        return false;
    }
    if (size < data_offset + expected) {
        std::fclose(f);
        err = "expert_file: open refused (file is shorter than its header promises)";
        return false;
    }

    std::vector<std::uint8_t> table(static_cast<std::size_t>(cells * 8));
    if (!seek_to(f, index_offset) ||
        (!table.empty() && std::fread(table.data(), 1, table.size(), f) != table.size())) {
        std::fclose(f);
        err = "expert_file: open refused (index is short)";
        return false;
    }

    std::vector<std::uint64_t> index(static_cast<std::size_t>(cells));
    for (std::uint64_t i = 0; i < cells; ++i) {
        const std::uint64_t off = get64(table.data() + static_cast<std::size_t>(i * 8));
        if (off < data_offset || off > size || block_bytes > size - off) {
            std::fclose(f);
            err = "expert_file: open refused (index points outside the file)";
            return false;
        }
        index[static_cast<std::size_t>(i)] = off;
    }

    file_ = f;
    layers_ = layers;
    experts_ = experts;
    block_bytes_ = block_bytes;
    file_bytes_ = size;
    data_offset_ = data_offset;
    index_ = std::move(index);
    return true;
}

bool ExpertFile::has(std::uint32_t layer, std::uint32_t expert) const {
    if (file_ == nullptr || layer >= layers_ || expert >= experts_) return false;
    const std::size_t i = static_cast<std::size_t>(layer) * experts_ + expert;
    if (i >= index_.size()) return false;
    const std::uint64_t off = index_[i];
    return off >= data_offset_ && off <= file_bytes_ && block_bytes_ <= file_bytes_ - off;
}

bool ExpertFile::read(std::uint32_t layer, std::uint32_t expert, void* dst, std::size_t n,
                      std::string& err) const {
    return read_at(layer, expert, 0, dst, n, err);
}

bool ExpertFile::read_at(std::uint32_t layer, std::uint32_t expert, std::uint64_t offset,
                         void* dst, std::size_t n, std::string& err) const {
    err.clear();
    if (!has(layer, expert)) {
        err = "expert_file: read refused (layer or expert out of range)";
        return false;
    }
    if (dst == nullptr) {
        err = "expert_file: read refused (no destination buffer)";
        return false;
    }
    if (n == 0) {
        err = "expert_file: read refused (zero bytes asked)";
        return false;
    }
    if (offset > block_bytes_ || n > block_bytes_ - offset) {
        err = "expert_file: read refused (range is outside the block)";
        return false;
    }

    const std::uint64_t base = index_[static_cast<std::size_t>(layer) * experts_ + expert] + offset;
    if (base + n > file_bytes_) {
        err = "expert_file: short read refused (block ends before the file does)";
        return false;
    }
    // The floor: never issue a physical request under 256 KiB.  Clamped to the file's end so the
    // coalesced tail read is not itself a short read.
    const std::uint64_t available = file_bytes_ - base;
    const std::uint64_t want = std::max<std::uint64_t>(n, kMinReadBytes);
    const std::size_t physical = static_cast<std::size_t>(std::min(want, available));
    return read_bytes(base, n, physical, dst, err);
}

bool ExpertFile::read_bytes(std::uint64_t offset, std::size_t n, std::size_t physical, void* dst,
                            std::string& err) const {
    if (file_ == nullptr) {
        err = "expert_file: read refused (file is not open)";
        return false;
    }
    if (!seek_to(file_, offset)) {
        err = "expert_file: read refused (cannot seek)";
        return false;
    }
    if (physical == n) {
        if (std::fread(dst, 1, n, file_) != n) {
            err = "expert_file: short read refused (read came back short)";
            return false;
        }
        return true;
    }
    std::vector<std::uint8_t> scratch(physical);
    if (std::fread(scratch.data(), 1, physical, file_) != physical) {
        err = "expert_file: short read refused (read came back short)";
        return false;
    }
    std::memcpy(dst, scratch.data(), n);
    return true;
}

}  // namespace disk
}  // namespace hyper
