#include "park_store.hpp"

#include "cache/disk/park.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace hyper {
namespace kv_host {
namespace {

inline constexpr std::uint32_t kStoreMagic = 0x31535051u;  // "QPS1"
inline constexpr std::uint32_t kStoreVersion = 1;
inline constexpr std::size_t kStoreFixedBytes = 48;
inline constexpr std::size_t kPlaneEntryBytes = 40;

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

std::uint64_t hash_bytes(const std::uint8_t* p, std::size_t n) {
    std::uint64_t h = 1469598103934665603ull;  // FNV-1a 64
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

bool add_overflows(std::uint64_t a, std::uint64_t b) { return a > std::numeric_limits<std::uint64_t>::max() - b; }

bool mul_overflows(std::uint64_t a, std::uint64_t b) {
    return a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a;
}

std::string wrap(const char* what, const std::string& inner) {
    std::string s = "park_store: ";
    s += what;
    s += " refused (";
    s += inner;
    s += ")";
    return s;
}

// Build the page-file payload: fixed header, identity, arch, token ids, plane table, plane bytes.
bool build_blob(const ConversationView& view, std::vector<std::uint8_t>& blob, std::string& err) {
    if (view.tokens.empty()) {
        err = "park_store: park refused (conversation has no tokens)";
        return false;
    }
    if (view.planes.empty()) {
        err = "park_store: park refused (conversation has no planes)";
        return false;
    }
    if (view.identity.arch.size() > std::numeric_limits<std::uint32_t>::max() ||
        view.identity.bytes.size() > std::numeric_limits<std::uint32_t>::max()) {
        err = "park_store: park refused (identity is too large)";
        return false;
    }

    const std::uint64_t tokens = static_cast<std::uint64_t>(view.tokens.size());
    const std::uint64_t planes = static_cast<std::uint64_t>(view.planes.size());
    std::uint64_t payload = 0;
    for (const PlaneSpan& p : view.planes) {
        if (p.layer < 0) {
            err = "park_store: park refused (plane has a bad layer)";
            return false;
        }
        if (p.plane < 0 || p.plane > 3) {
            err = "park_store: park refused (plane id is outside 0..3)";
            return false;
        }
        if (p.bytes_per_token == 0) {
            err = "park_store: park refused (plane has no bytes a token)";
            return false;
        }
        if (mul_overflows(tokens, p.bytes_per_token)) {
            err = "park_store: park refused (plane byte count overflows)";
            return false;
        }
        if (static_cast<std::uint64_t>(p.bytes.size()) != tokens * p.bytes_per_token) {
            err = "park_store: park refused (plane bytes do not match the token count)";
            return false;
        }
        if (add_overflows(payload, static_cast<std::uint64_t>(p.bytes.size()))) {
            err = "park_store: park refused (payload byte count overflows)";
            return false;
        }
        payload += static_cast<std::uint64_t>(p.bytes.size());
    }

    std::uint64_t base = kStoreFixedBytes;
    if (add_overflows(base, static_cast<std::uint64_t>(view.identity.bytes.size())) ||
        add_overflows(base + view.identity.bytes.size(), static_cast<std::uint64_t>(view.identity.arch.size())) ||
        mul_overflows(tokens, 4) || mul_overflows(planes, kPlaneEntryBytes)) {
        err = "park_store: park refused (layout byte count overflows)";
        return false;
    }
    base += static_cast<std::uint64_t>(view.identity.bytes.size()) +
            static_cast<std::uint64_t>(view.identity.arch.size()) + tokens * 4 + planes * kPlaneEntryBytes;
    if (add_overflows(base, payload)) {
        err = "park_store: park refused (file byte count overflows)";
        return false;
    }
    const std::uint64_t total = base + payload;

    blob.clear();
    blob.reserve(static_cast<std::size_t>(total));

    std::uint8_t header[kStoreFixedBytes];
    put32(header + 0, kStoreMagic);
    put32(header + 4, kStoreVersion);
    put64(header + 8, tokens);
    put32(header + 16, static_cast<std::uint32_t>(planes));
    header[20] = view.indexer_pooled ? 1u : 0u;
    header[21] = 0;
    header[22] = 0;
    header[23] = 0;
    put32(header + 24, static_cast<std::uint32_t>(view.identity.bytes.size()));
    put32(header + 28, static_cast<std::uint32_t>(view.identity.arch.size()));
    put64(header + 32, view.identity.sample);
    put64(header + 40, payload);
    blob.insert(blob.end(), header, header + sizeof(header));
    blob.insert(blob.end(), view.identity.bytes.begin(), view.identity.bytes.end());
    blob.insert(blob.end(), view.identity.arch.begin(), view.identity.arch.end());

    for (const int32_t t : view.tokens) {
        std::uint8_t t4[4];
        put32(t4, static_cast<std::uint32_t>(t));
        blob.insert(blob.end(), t4, t4 + 4);
    }

    std::uint64_t offset = base;
    for (const PlaneSpan& p : view.planes) {
        std::uint8_t row[kPlaneEntryBytes];
        put32(row + 0, static_cast<std::uint32_t>(p.layer));
        put32(row + 4, static_cast<std::uint32_t>(p.plane));
        put32(row + 8, static_cast<std::uint32_t>(p.first_block));
        put32(row + 12, static_cast<std::uint32_t>(p.blocks));
        put64(row + 16, p.bytes_per_token);
        put64(row + 24, static_cast<std::uint64_t>(p.bytes.size()));
        put64(row + 32, offset);
        blob.insert(blob.end(), row, row + sizeof(row));
        offset += static_cast<std::uint64_t>(p.bytes.size());
    }

    for (const PlaneSpan& p : view.planes) {
        blob.insert(blob.end(), p.bytes.begin(), p.bytes.end());
    }
    return true;
}

// Parse the payload back.  Every field is checked against the bytes present before it is used.
bool parse_blob(const std::vector<std::uint8_t>& blob, std::vector<int32_t>& ids,
                ModelIdentity& identity, std::vector<int32_t>& layers,
                std::vector<int32_t>& plane_ids, std::vector<int32_t>& first_blocks,
                std::vector<int32_t>& blocks, std::vector<std::uint64_t>& per_token,
                std::vector<std::uint64_t>& plane_bytes, std::vector<std::uint64_t>& plane_offsets,
                bool& indexer_pooled, std::uint64_t& payload, std::uint64_t& tokens,
                std::string& err) {
    if (blob.size() < kStoreFixedBytes) {
        err = "park_store: header is short";
        return false;
    }
    const std::uint8_t* b = blob.data();
    if (get32(b + 0) != kStoreMagic) {
        err = "park_store: bad header magic";
        return false;
    }
    if (get32(b + 4) != kStoreVersion) {
        err = "park_store: bad header version";
        return false;
    }
    tokens = get64(b + 8);
    const std::uint32_t planes = get32(b + 16);
    indexer_pooled = b[20] != 0;
    const std::uint32_t id_len = get32(b + 24);
    const std::uint32_t arch_len = get32(b + 28);
    identity.sample = get64(b + 32);
    payload = get64(b + 40);

    if (tokens == 0) {
        err = "park_store: no tokens in the header";
        return false;
    }
    if (tokens > 100000000ull) {
        err = "park_store: token count is unreasonable";
        return false;
    }
    if (planes == 0 || planes > 4096) {
        err = "park_store: plane count is unreasonable";
        return false;
    }

    std::uint64_t need = kStoreFixedBytes;
    if (add_overflows(need, id_len) || add_overflows(need + id_len, arch_len) ||
        mul_overflows(tokens, 4) || add_overflows(need + id_len + arch_len, tokens * 4) ||
        mul_overflows(planes, kPlaneEntryBytes) ||
        add_overflows(need + id_len + arch_len + tokens * 4, planes * kPlaneEntryBytes)) {
        err = "park_store: layout byte count overflows";
        return false;
    }
    need += id_len + arch_len + tokens * 4 + static_cast<std::uint64_t>(planes) * kPlaneEntryBytes;
    if (add_overflows(need, payload)) {
        err = "park_store: layout byte count overflows";
        return false;
    }
    if (need > static_cast<std::uint64_t>(blob.size())) {
        err = "park_store: short page (file is shorter than the layout promises)";
        return false;
    }
    if (need < static_cast<std::uint64_t>(blob.size())) {
        err = "park_store: layout is longer than the header says";
        return false;
    }

    std::size_t at = kStoreFixedBytes;
    identity.bytes.assign(blob.begin() + static_cast<std::ptrdiff_t>(at),
                          blob.begin() + static_cast<std::ptrdiff_t>(at + id_len));
    at += id_len;
    identity.arch.assign(reinterpret_cast<const char*>(blob.data() + at), arch_len);
    at += arch_len;

    ids.resize(static_cast<std::size_t>(tokens));
    for (std::uint64_t i = 0; i < tokens; ++i) {
        ids[static_cast<std::size_t>(i)] = static_cast<int32_t>(get32(blob.data() + at));
        at += 4;
    }

    layers.resize(planes);
    plane_ids.resize(planes);
    first_blocks.resize(planes);
    blocks.resize(planes);
    per_token.resize(planes);
    plane_bytes.resize(planes);
    plane_offsets.resize(planes);
    std::uint64_t cursor = static_cast<std::uint64_t>(at) + static_cast<std::uint64_t>(planes) * kPlaneEntryBytes;
    for (std::uint32_t i = 0; i < planes; ++i) {
        const std::uint8_t* row = blob.data() + at;
        layers[i] = static_cast<int32_t>(get32(row + 0));
        plane_ids[i] = static_cast<int32_t>(get32(row + 4));
        first_blocks[i] = static_cast<int32_t>(get32(row + 8));
        blocks[i] = static_cast<int32_t>(get32(row + 12));
        per_token[i] = get64(row + 16);
        plane_bytes[i] = get64(row + 24);
        plane_offsets[i] = get64(row + 32);
        at += kPlaneEntryBytes;

        if (layers[i] < 0 || plane_ids[i] < 0 || plane_ids[i] > 3 || blocks[i] < 0) {
            err = "park_store: plane table has a bad row";
            return false;
        }
        if (per_token[i] == 0 || mul_overflows(tokens, per_token[i]) ||
            plane_bytes[i] != tokens * per_token[i]) {
            err = "park_store: plane bytes do not match the token count";
            return false;
        }
        if (plane_offsets[i] != cursor) {
            err = "park_store: plane offset does not follow the table";
            return false;
        }
        if (add_overflows(cursor, plane_bytes[i])) {
            err = "park_store: plane byte count overflows";
            return false;
        }
        cursor += plane_bytes[i];
    }
    if (cursor != static_cast<std::uint64_t>(blob.size())) {
        err = "park_store: payload does not end at the file end";
        return false;
    }
    return true;
}

bool write_blob(const std::string& path, const std::vector<std::uint8_t>& blob,
                std::uint64_t max_bytes, std::string& err) {
    if (blob.empty()) {
        err = "park_store: park refused (no bytes to write)";
        return false;
    }
    disk::Park writer;
    if (!writer.open_write(path, max_bytes, err)) {
        std::remove(path.c_str());
        err = wrap("park", err);
        return false;
    }
    if (!writer.append(blob.data(), blob.size(), err)) {
        writer.close();
        std::remove(path.c_str());
        err = wrap("park", err);
        return false;
    }
    if (!writer.flush(err)) {
        writer.close();
        std::remove(path.c_str());
        err = wrap("park", err);
        return false;
    }
    writer.close();
    return true;
}

}  // namespace

ParkStore::ParkStore(int lru_capacity) : lru_(lru_capacity) {}

ParkStore::~ParkStore() = default;

bool ParkStore::park(const std::string& path, const ConversationView& view, std::string& err) {
    return park(path, view, 0, err);
}

bool ParkStore::park(const std::string& path, const ConversationView& view, std::uint64_t max_bytes,
                     std::string& err) {
    err.clear();
    std::vector<std::uint8_t> blob;
    if (!build_blob(view, blob, err)) return false;
    if (!write_blob(path, blob, max_bytes, err)) return false;

    // The file was just written from `blob`, so parse that and skip a second full read.
    Meta meta;
    if (!load_meta(blob, meta, err)) {
        std::remove(path.c_str());
        err = wrap("park", err);
        return false;
    }
    if (!remember(blob, meta, path)) {
        std::remove(path.c_str());
        err = "park_store: park refused (no memory for the page hashes)";
        return false;
    }
    rebuild_membership(meta);
    return true;
}

bool ParkStore::resume(const std::string& path, ConversationView& view, std::string& err) {
    err.clear();

    // Identity first: read only the fixed header and the identity region, and refuse before any
    // conversation byte reaches the caller's view.
    {
        disk::Park probe;
        if (!probe.open_read(path, err)) {
            err = wrap("resume", err);
            return false;
        }
        if (probe.bytes() < kStoreFixedBytes) {
            err = "park_store: resume refused (header is short)";
            return false;
        }
        std::uint8_t header[kStoreFixedBytes];
        if (!probe.read(0, header, sizeof(header), err)) {
            err = wrap("resume", err);
            return false;
        }
        if (get32(header + 0) != kStoreMagic) {
            err = "park_store: resume refused (bad header magic)";
            return false;
        }
        if (get32(header + 4) != kStoreVersion) {
            err = "park_store: resume refused (bad header version)";
            return false;
        }
        const std::uint32_t id_len = get32(header + 24);
        const std::uint32_t arch_len = get32(header + 28);
        const std::uint64_t sample = get64(header + 32);
        if (static_cast<std::uint64_t>(id_len) + arch_len + kStoreFixedBytes > probe.bytes()) {
            err = "park_store: resume refused (identity region is short)";
            return false;
        }
        std::vector<std::uint8_t> ident(static_cast<std::size_t>(id_len) + arch_len);
        if (!ident.empty() &&
            !probe.read(kStoreFixedBytes, ident.data(), ident.size(), err)) {
            err = wrap("resume", err);
            return false;
        }
        const std::string arch = arch_len == 0
                                     ? std::string()
                                     : std::string(reinterpret_cast<const char*>(ident.data() + id_len),
                                                   arch_len);
        const std::vector<std::uint8_t> bytes(ident.begin(),
                                              ident.begin() + static_cast<std::ptrdiff_t>(id_len));
        if (arch != view.identity.arch) {
            err = "park_store: resume refused (identity arch mismatch)";
            return false;
        }
        if (bytes != view.identity.bytes) {
            err = "park_store: resume refused (identity bytes mismatch)";
            return false;
        }
        if (sample != view.identity.sample) {
            err = "park_store: resume refused (identity sample mismatch)";
            return false;
        }
    }

    Meta meta;
    std::vector<std::uint8_t> blob;
    if (!read_all(path, meta, blob, err)) {
        err = wrap("resume", err);
        return false;
    }

    ConversationView out;
    out.tokens = meta.ids;
    out.identity = meta.identity;
    out.indexer_pooled = meta.indexer_pooled;
    out.planes.resize(meta.planes.size());
    for (std::size_t i = 0; i < meta.planes.size(); ++i) {
        const PlaneMeta& pm = meta.planes[i];
        PlaneSpan& ps = out.planes[i];
        ps.layer = pm.layer;
        ps.plane = pm.plane;
        ps.first_block = pm.first_block;
        ps.blocks = pm.blocks;
        ps.bytes_per_token = pm.bytes_per_token;
        ps.bytes.assign(blob.begin() + static_cast<std::ptrdiff_t>(pm.offset),
                        blob.begin() + static_cast<std::ptrdiff_t>(pm.offset + pm.bytes));
    }
    if (!remember(blob, meta, path)) {
        err = "park_store: resume refused (no memory for the page hashes)";
        return false;
    }
    view = std::move(out);
    rebuild_membership(meta);
    return true;
}

bool ParkStore::drop_after(int64_t token, std::string& err) {
    err.clear();
    if (path_.empty()) {
        err = "park_store: drop_after refused (no parked conversation)";
        return false;
    }
    if (token < 1) {
        err = "park_store: drop_after refused (bad token: a park needs at least one token)";
        return false;
    }
    Meta old;
    std::vector<std::uint8_t> blob;
    if (!read_all(path_, old, blob, err)) {
        err = wrap("drop_after", err);
        return false;
    }
    if (static_cast<std::uint64_t>(token) > old.tokens) {
        err = "park_store: drop_after refused (bad token: beyond the parked token count)";
        return false;
    }
    if (static_cast<std::uint64_t>(token) == old.tokens) return true;

    ConversationView cut;
    cut.tokens.assign(old.ids.begin(), old.ids.begin() + static_cast<std::ptrdiff_t>(token));
    cut.identity = old.identity;
    cut.indexer_pooled = old.indexer_pooled;
    cut.planes.resize(old.planes.size());
    for (std::size_t i = 0; i < old.planes.size(); ++i) {
        const PlaneMeta& pm = old.planes[i];
        const std::uint64_t keep = static_cast<std::uint64_t>(token) * pm.bytes_per_token;
        PlaneSpan& ps = cut.planes[i];
        ps.layer = pm.layer;
        ps.plane = pm.plane;
        ps.first_block = pm.first_block;
        ps.blocks = pm.blocks;
        ps.bytes_per_token = pm.bytes_per_token;
        ps.bytes.assign(blob.begin() + static_cast<std::ptrdiff_t>(pm.offset),
                        blob.begin() + static_cast<std::ptrdiff_t>(pm.offset + keep));
    }
    std::vector<std::uint8_t> fresh;
    if (!build_blob(cut, fresh, err)) return false;

    const std::string tmp = path_ + ".tmp";
    if (!write_blob(tmp, fresh, 0, err)) {
        std::remove(tmp.c_str());
        return false;
    }
    const std::string bak = path_ + ".old";
    std::remove(bak.c_str());
    if (std::rename(path_.c_str(), bak.c_str()) != 0) {
        std::remove(tmp.c_str());
        err = "park_store: drop_after refused (cannot set the parked file aside)";
        return false;
    }
    if (std::rename(tmp.c_str(), path_.c_str()) != 0) {
        std::rename(bak.c_str(), path_.c_str());
        std::remove(tmp.c_str());
        err = "park_store: drop_after refused (cannot install the truncated file)";
        return false;
    }
    std::remove(bak.c_str());

    Meta meta;
    std::vector<std::uint8_t> check;
    if (!read_all(path_, meta, check, err) || !remember(fresh, meta, path_)) {
        err = wrap("drop_after", err);
        return false;
    }
    // The truncated conversation keeps a different key; the old one must not answer for it.
    if (!old.ids.empty()) prefix_.erase(key_for(old.ids.front(), old.ids.back(), old.ids));
    rebuild_membership(meta);
    return true;
}

bool ParkStore::verify_page(const std::string& path, int page, std::string& err) const {
    err.clear();
    if (path_.empty() || path != path_) {
        err = "park_store: verify_page refused (file does not match the bytes written)";
        return false;
    }
    if (page < 0 || static_cast<std::size_t>(page) >= page_lengths_.size()) {
        err = "park_store: verify_page refused (page out of range)";
        return false;
    }
    disk::Park reader;
    if (!reader.open_read(path, err)) {
        err = wrap("verify_page", err);
        return false;
    }
    if (reader.bytes() != blob_bytes_) {
        err = "park_store: verify_page refused (short page: file length moved)";
        return false;
    }
    const std::uint64_t len = page_lengths_[static_cast<std::size_t>(page)];
    std::vector<std::uint8_t> got(static_cast<std::size_t>(len));
    if (!reader.read(static_cast<std::uint64_t>(page) * disk::kParkPageBytes, got.data(),
                     got.size(), err)) {
        err = wrap("verify_page", err);
        return false;
    }
    if (hash_bytes(got.data(), got.size()) != page_hashes_[static_cast<std::size_t>(page)]) {
        err = "park_store: verify_page refused (page differs from what was written)";
        return false;
    }
    return true;
}

void ParkStore::close() {
    path_.clear();
    parked_tokens_ = 0;
    indexer_pooled_ = false;
    blob_bytes_ = 0;
    page_lengths_.clear();
    page_hashes_.clear();
    last_key_ = PrefixKey{};
    prefix_.clear();
    lru_.clear();
}

std::uint64_t ParkStore::page_length(int page) const {
    if (page < 0 || static_cast<std::size_t>(page) >= page_lengths_.size()) return 0;
    return page_lengths_[static_cast<std::size_t>(page)];
}

bool ParkStore::read_all(const std::string& path, Meta& meta, std::vector<std::uint8_t>& blob,
                         std::string& err) const {
    disk::Park reader;
    if (!reader.open_read(path, err)) return false;
    const std::uint64_t size = reader.bytes();
    if (size == 0 || size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        err = "park_store: file size is out of range";
        return false;
    }
    blob.resize(static_cast<std::size_t>(size));
    if (!reader.read(0, blob.data(), blob.size(), err)) return false;
    return load_meta(blob, meta, err);
}

bool ParkStore::load_meta(const std::vector<std::uint8_t>& blob, Meta& meta,
                          std::string& err) const {
    std::vector<int32_t> layers;
    std::vector<int32_t> plane_ids;
    std::vector<int32_t> first_blocks;
    std::vector<int32_t> blocks;
    std::vector<std::uint64_t> per_token;
    std::vector<std::uint64_t> plane_bytes;
    std::vector<std::uint64_t> offsets;
    if (!parse_blob(blob, meta.ids, meta.identity, layers, plane_ids, first_blocks, blocks,
                    per_token, plane_bytes, offsets, meta.indexer_pooled, meta.payload_bytes,
                    meta.tokens, err)) {
        return false;
    }
    meta.planes.resize(layers.size());
    for (std::size_t i = 0; i < layers.size(); ++i) {
        PlaneMeta& pm = meta.planes[i];
        pm.layer = layers[i];
        pm.plane = plane_ids[i];
        pm.first_block = first_blocks[i];
        pm.blocks = blocks[i];
        pm.bytes_per_token = per_token[i];
        pm.bytes = plane_bytes[i];
        pm.offset = offsets[i];
    }
    return true;
}

bool ParkStore::remember(const std::vector<std::uint8_t>& blob, const Meta& meta,
                         const std::string& path) {
    std::vector<std::uint64_t> lengths;
    std::vector<std::uint64_t> hashes;
    try {
        const std::size_t pages = (blob.size() + disk::kParkPageBytes - 1) / disk::kParkPageBytes;
        lengths.reserve(pages);
        hashes.reserve(pages);
    } catch (...) {
        return false;
    }
    for (std::size_t off = 0; off < blob.size(); off += disk::kParkPageBytes) {
        const std::size_t len = std::min(disk::kParkPageBytes, blob.size() - off);
        lengths.push_back(static_cast<std::uint64_t>(len));
        hashes.push_back(hash_bytes(blob.data() + off, len));
    }
    page_lengths_ = std::move(lengths);
    page_hashes_ = std::move(hashes);
    blob_bytes_ = static_cast<std::uint64_t>(blob.size());
    parked_tokens_ = meta.tokens;
    indexer_pooled_ = meta.indexer_pooled;
    path_ = path;
    return true;
}

void ParkStore::rebuild_membership(const Meta& meta) {
    if (meta.ids.empty()) {
        last_key_ = PrefixKey{};
        return;
    }
    BlockRange range;
    range.first_block = meta.planes.empty() ? -1 : meta.planes[0].first_block;
    range.count = 0;
    for (const PlaneMeta& pm : meta.planes) range.count += pm.blocks;
    const PrefixKey key = key_for(meta.ids.front(), meta.ids.back(), meta.ids);
    std::string ignored;
    prefix_.insert(key, range, ignored);
    last_key_ = key;
    for (const PlaneMeta& pm : meta.planes) {
        for (int i = 0; i < pm.blocks; ++i) {
            const int id = pm.first_block + i;
            if (id >= 0) lru_.insert(id);
        }
    }
}

}  // namespace kv_host
}  // namespace hyper
