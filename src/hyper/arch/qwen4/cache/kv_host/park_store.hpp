// src/hyper/arch/qwen4/cache/kv_host/park_store.hpp - a whole conversation's KV, parked and read back.
//
// disk::Park writes a byte stream (the pages) and kv_host::PrefixIndex and kv_host::LruSet keep the
// host tier's bookkeeping.  This class joins the three: park() writes one conversation - its model
// identity, token ids, plane table and the bytes of every plane - as a page file, and resume() reads
// it back exactly, verifying the model identity before a single conversation byte is loaded.
//
// Rules the type keeps:
//   - identity is checked first: a different arch, byte set or sample is refused by name and the
//     caller's view is left untouched;
//   - a conversation whose bytes are not a whole number of 1 MiB pages writes a final partial page
//     and records its true length (the page file does this: its header carries the true byte count);
//   - a park either lands whole or leaves no file: any failure removes the partial file;
//   - drop_after() removes the pages that hold only later tokens and rewrites the last kept page
//     short, refusing a token beyond what is parked by name;
//   - verify_page() re-reads a page from the file and compares it to a hash of what was written;
//   - resume() rebuilds the prefix entry and the LRU membership of the parked conversation.
//
// Host only: stdio through disk::Park, explicit offsets, no device and no model.  A plane's bytes
// are bytes_per_token per token, so a truncation is an exact byte cut, not a guess.
#ifndef KV_HOST_PARK_STORE_HPP
#define KV_HOST_PARK_STORE_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cache/kv_host/lru.hpp"
#include "cache/kv_host/prefix.hpp"

namespace hyper {
namespace kv_host {

// The model a park belongs to.  bytes is the model file's identity (a hash or a prefix), arch is the
// file's architecture string, sample is a caller sample marker (a seed, a run id).  All three must
// match on resume; a park from another model is never loaded.
struct ModelIdentity {
    std::vector<std::uint8_t> bytes;
    std::string arch;
    std::uint64_t sample = 0;
};

// One layer's plane: the host arena blocks that hold the conversation's tokens, and their bytes.
// plane is the kv_host plane id (0 = kq, 1 = ks, 2 = vq, 3 = vs).  bytes holds exactly
// tokens.size() * bytes_per_token bytes, the token-ordered payload of this plane.
struct PlaneSpan {
    int layer = 0;
    int plane = 0;
    int first_block = -1;
    int blocks = 0;
    std::uint64_t bytes_per_token = 0;
    std::vector<std::uint8_t> bytes;
};

// A conversation as a park sees it: the tokens, the model it belongs to, every layer's plane bytes,
// and whether the indexer cache is the raw or the pooled form.  resume() fills one of these back.
struct ConversationView {
    std::vector<int32_t> tokens;
    ModelIdentity identity;
    std::vector<PlaneSpan> planes;
    bool indexer_pooled = false;
};

// The page file's own layout, on top of disk::Park's page stream.  Fixed header (48 bytes), then the
// identity bytes, the arch string, the token ids, one 40-byte row a plane, then the plane payloads
// back to back.  A plane row is layer/plane/first_block/blocks (4 x i32) and
// bytes_per_token/bytes/offset (3 x u64).
class ParkStore {
public:
    // lru_capacity: how many host blocks the LRU membership may hold (0: membership is not kept).
    explicit ParkStore(int lru_capacity = 0);
    ~ParkStore();
    ParkStore(const ParkStore&) = delete;
    ParkStore& operator=(const ParkStore&) = delete;

    // Write view to path as one park.  A bad view is refused by name before a byte is written; a
    // write failure removes the partial file.  max_bytes caps the parked bytes (0 means no cap) and
    // an append that would cross it is refused as a capacity error.
    bool park(const std::string& path, const ConversationView& view, std::string& err);
    bool park(const std::string& path, const ConversationView& view, std::uint64_t max_bytes,
              std::string& err);

    // Read path back.  The model identity is verified first; a mismatch is refused by name and view
    // is left exactly as it was.  On success view holds the parked conversation and the prefix
    // entry and LRU membership are rebuilt.
    bool resume(const std::string& path, ConversationView& view, std::string& err);

    // Truncate the parked conversation to `token` tokens.  The pages that hold only later tokens are
    // removed and the last kept page is rewritten short; a token beyond the parked count or below
    // zero is refused by name as a bad token.
    bool drop_after(int64_t token, std::string& err);

    // Re-read one page of path and compare it to the hash of what this store wrote.  page is
    // zero-based; a corrupted byte, a short page or an unknown page is refused by name.
    bool verify_page(const std::string& path, int page, std::string& err) const;

    // Forget the remembered file and page hashes.  The file itself is left alone.
    void close();

    bool is_open() const { return !path_.empty(); }
    const std::string& path() const { return path_; }
    int pages() const { return static_cast<int>(page_lengths_.size()); }
    std::uint64_t bytes() const { return blob_bytes_; }
    std::uint64_t page_length(int page) const;
    std::uint64_t parked_tokens() const { return parked_tokens_; }
    bool indexer_pooled() const { return indexer_pooled_; }

    PrefixIndex& prefix() { return prefix_; }
    LruSet& lru() { return lru_; }

private:
    struct PlaneMeta {
        int layer = 0;
        int plane = 0;
        int first_block = -1;
        int blocks = 0;
        std::uint64_t bytes_per_token = 0;
        std::uint64_t bytes = 0;
        std::uint64_t offset = 0;
    };
    struct Meta {
        std::uint64_t tokens = 0;
        std::vector<int32_t> ids;
        ModelIdentity identity;
        std::vector<PlaneMeta> planes;
        bool indexer_pooled = false;
        std::uint64_t payload_bytes = 0;
    };

    bool read_all(const std::string& path, Meta& meta, std::vector<std::uint8_t>& blob,
                  std::string& err) const;
    bool load_meta(const std::vector<std::uint8_t>& blob, Meta& meta, std::string& err) const;
    bool remember(const std::vector<std::uint8_t>& blob, const Meta& meta, const std::string& path);
    void rebuild_membership(const Meta& meta);

    PrefixIndex prefix_;
    LruSet lru_;
    std::string path_;
    std::uint64_t parked_tokens_ = 0;
    bool indexer_pooled_ = false;
    std::uint64_t blob_bytes_ = 0;
    std::vector<std::uint64_t> page_lengths_;
    std::vector<std::uint64_t> page_hashes_;
    PrefixKey last_key_;
};

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_PARK_STORE_HPP
