// src/hyper/arch/qwen4/cache/disk/expert_file.hpp - the cold expert store on disk.
//
// One file holds every expert block of the model: a fixed header, an index that maps
// (layer, expert) to a byte offset, then the blocks themselves, layer-major.  A block that is not
// in VRAM or host RAM is read from here, so the reader is on the hot path of a cold expert miss.
//
// Two rules shape it.  Every physical read is at least 256 KiB (kMinReadBytes): a cold expert is
// larger than that anyway, and the smaller reads the PLE makes are served by the same floor so the
// device never sees a sub-256-KiB request.  And a read that comes back short, or a file whose
// header is not this store's, is refused by name: a caller that got a prefix of an expert and ran
// with it would load garbage into the MoE without a word.  The class trusts the header it wrote
// and re-checks the shape on open; it never reads beyond the bytes the header promises.
//
// Host only: plain stdio, no CUDA, no device type, no global state.  The file can live anywhere,
// including the OS temp directory, which is what the host test uses.
#ifndef CACHE_DISK_EXPERT_FILE_HPP
#define CACHE_DISK_EXPERT_FILE_HPP

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace hyper {
namespace disk {

// The floor for one physical read.  Expert blocks are larger, so this only coalesces the small
// requests; a logical read of n bytes still copies n bytes to the caller.
inline constexpr std::size_t kMinReadBytes = 256 * 1024;

// The one magic this store accepts.  "HXEX" as bytes, so a hex dump is readable.
inline constexpr std::uint32_t kExpertFileMagic = 0x58455848u;

// Bumped when the on-disk layout changes.  A file from another version is refused, never guessed.
inline constexpr std::uint32_t kExpertFileVersion = 1;

// The header is 40 bytes, written field by field so it carries no padding.
inline constexpr std::size_t kExpertHeaderBytes = 40;

class ExpertFile {
public:
    ExpertFile() = default;
    ~ExpertFile();
    ExpertFile(const ExpertFile&) = delete;
    ExpertFile& operator=(const ExpertFile&) = delete;
    ExpertFile(ExpertFile&& other) noexcept;
    ExpertFile& operator=(ExpertFile&& other) noexcept;

    // Create a store at `path`.  `blocks` holds layers * experts * block_bytes bytes, laid out
    // [layer][expert][block_bytes].  A wrong size, a zero dimension or a write that comes short is
    // refused by name and leaves no usable file behind.  This is the writer the builder and the
    // test use; the engine reads a store it did not build in the same file.
    static bool create(const std::string& path, std::uint32_t layers, std::uint32_t experts,
                       std::uint64_t block_bytes, const void* blocks, std::size_t blocks_bytes,
                       std::string& err);

    // Open an existing store for reading.  A bad magic, a bad version, a zero dimension or an
    // index that points outside the file is refused by name and leaves the handle closed.
    bool open(const std::string& path, std::string& err);
    void close();
    bool is_open() const { return file_ != nullptr; }

    // The shape the header promised.
    std::uint32_t layers() const { return layers_; }
    std::uint32_t experts() const { return experts_; }
    std::uint64_t block_bytes() const { return block_bytes_; }
    std::uint64_t file_bytes() const { return file_bytes_; }

    // True when (layer, expert) is inside the shape and its index entry is inside the file.
    bool has(std::uint32_t layer, std::uint32_t expert) const;

    // Read the start of one block into `dst`.  `n` is how many bytes the caller wants; it must be
    // at most block_bytes().  The physical read is at least kMinReadBytes (clamped to the end of
    // the file), but only n bytes are copied.  A bad (layer, expert), a null dst, a zero or
    // oversized n, or a physical read that comes back short is refused by name and copies nothing.
    bool read(std::uint32_t layer, std::uint32_t expert, void* dst, std::size_t n,
              std::string& err) const;

    // Read `n` bytes starting `offset` bytes into the block, same floor and same refusal rules.
    bool read_at(std::uint32_t layer, std::uint32_t expert, std::uint64_t offset, void* dst,
                 std::size_t n, std::string& err) const;

private:
    bool read_bytes(std::uint64_t offset, std::size_t n, std::size_t physical, void* dst,
                    std::string& err) const;

    std::FILE* file_ = nullptr;
    std::uint32_t layers_ = 0;
    std::uint32_t experts_ = 0;
    std::uint64_t block_bytes_ = 0;
    std::uint64_t file_bytes_ = 0;
    std::uint64_t data_offset_ = 0;
    std::vector<std::uint64_t> index_;  // layer * experts entries, absolute byte offsets
};

}  // namespace disk
}  // namespace hyper

#endif  // CACHE_DISK_EXPERT_FILE_HPP
