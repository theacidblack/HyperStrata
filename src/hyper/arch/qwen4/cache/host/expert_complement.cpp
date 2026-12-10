// src/hyper/arch/qwen4/cache/host/expert_complement.cpp - the pinned host complement: one arena, one flat index.
//
// See the header for the contract.  This file owns the three platform calls the complement needs (a page-aligned
// allocation, a working-set lock, a read-ahead hint) and nothing else; the shape, the resident map and the model
// bytes all arrive through ComplementParams and ComplementSource.
#include "cache/host/expert_complement.hpp"

#include "platform/memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hyper::qwen4::host {
namespace {

// The page size the allocation and the lock are aligned to.  Read once.
std::size_t page_size() {
    static const std::size_t page = [] {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return static_cast<std::size_t>(si.dwPageSize);
#else
        return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
#endif
    }();
    return page;
}

void* alloc_pages(std::size_t bytes) {
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return _aligned_malloc(bytes, page_size());
#else
    void* p = nullptr;
    if (posix_memalign(&p, page_size(), bytes) != 0) return nullptr;
    return p;
#endif
}

void free_pages(void* p) {
    if (p == nullptr) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// The platform's own lock, adapted to PinResult.  A partial lock is reported (ok false for the whole request).
PinResult platform_pin(void* p, std::uint64_t bytes) {
    const hyper::platform::LockResult r = hyper::platform::lock_resident(p, bytes);
    PinResult out;
    out.ok = r.ok && r.locked_bytes == bytes;
    out.locked_bytes = r.locked_bytes;
    out.note = r.note;
    return out;
}

// A hint asks the OS to bring the span into the working set.  It copies nothing through this module.  A platform
// with no hint API (or a call the OS refuses) is silent: a refused hint is not an error.
void platform_hint(const void* p, std::size_t bytes) {
    if (p == nullptr || bytes == 0) return;
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY e{};
    e.VirtualAddress = const_cast<void*>(p);
    e.NumberOfBytes = bytes;
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0);
#else
    hyper::platform::advise_willneed(p, bytes);
#endif
}

}  // namespace

ExpertComplement::~ExpertComplement() { release(); }

void ExpertComplement::release() {
    if (arena_ != nullptr) {
        free_pages(arena_);
        arena_ = nullptr;
    }
    arena_bytes_ = 0;
    offset_.clear();
    len_.clear();
    layers_ = 0;
    experts_ = 0;
    active_ = false;
    hint_ = HintFn{};
    copies_ = 0;
    hints_ = 0;
    file_reads_ = 0;
}

std::uint64_t ExpertComplement::index_of(int layer, int expert) const {
    if (layer < 0 || expert < 0 || layer >= layers_ || expert >= experts_) return kNoEntry;
    return static_cast<std::uint64_t>(layer) * static_cast<std::uint64_t>(experts_) +
           static_cast<std::uint64_t>(expert);
}

bool ExpertComplement::build(const ComplementParams& params, const ComplementSource& src) {
    release();
    report_ = ComplementReport{};
    hint_ = params.hint;

    const auto fail = [&](std::string why) -> bool {
        if (arena_ != nullptr) {
            free_pages(arena_);
            arena_ = nullptr;
        }
        arena_bytes_ = 0;
        offset_.clear();
        len_.clear();
        active_ = false;
        layers_ = 0;
        experts_ = 0;
        report_.active = false;
        report_.why = std::move(why);
        if (params.log) std::fprintf(stderr, "%s\n", report_line().c_str());
        return false;
    };

    if (params.layers <= 0 || params.experts <= 0) return fail("no expert shape");
    if (params.span == nullptr) return fail("no layer span table");
    if (params.resident == nullptr) return fail("no resident map");

    layers_ = params.layers;
    experts_ = params.experts;
    const std::size_t cells = static_cast<std::size_t>(layers_) * static_cast<std::size_t>(experts_);
    offset_.assign(cells, kNoEntry);
    len_.assign(cells, 0);

    // The account: every MoE cell is total bytes; the resident bits are what the VRAM fill holds.
    for (int il = 0; il < layers_; ++il) {
        const std::uint32_t slot = params.span[il].slot_bytes;
        if (slot == 0) continue;
        for (int e = 0; e < experts_; ++e) {
            const std::size_t i = static_cast<std::size_t>(il) * static_cast<std::size_t>(experts_) +
                                  static_cast<std::size_t>(e);
            ++report_.total_experts;
            report_.total_bytes += slot;
            if (params.resident[i] != 0) {
                ++report_.resident_experts;
                report_.resident_bytes += slot;
            }
        }
    }
    report_.complement_experts = report_.total_experts - report_.resident_experts;
    report_.complement_bytes = report_.total_bytes - report_.resident_bytes;

    // The named cap: the constant, tightened by the free RAM above the floor when the caller knows it.
    std::uint64_t cap = params.cap_bytes;
    bool ram_binding = false;
    if (params.ram_available > 0 && params.floor_bytes > 0) {
        const std::uint64_t room =
            params.ram_available > params.floor_bytes ? params.ram_available - params.floor_bytes : 0;
        if (room < cap) {
            cap = room;
            ram_binding = true;
        }
    }
    if (report_.complement_bytes > cap) {
        char why[192];
        std::snprintf(why, sizeof why,
                      "complement %llu MiB exceeds the cap %llu MiB%s; today's path serves the misses",
                      (unsigned long long) (report_.complement_bytes >> 20), (unsigned long long) (cap >> 20),
                      ram_binding ? " (free RAM above the floor is the binding cap)" : "");
        return fail(why);
    }

    // One contiguous arena.  A failed allocation frees nothing and is never an OOM kill.
    arena_bytes_ = static_cast<std::size_t>(report_.complement_bytes);
    if (arena_bytes_ > 0) {
        arena_ = static_cast<std::uint8_t*>(alloc_pages(arena_bytes_));
        if (arena_ == nullptr) return fail("the complement arena could not be allocated");
    }

    // Fill once, per layer, in the slots' order.  A non-resident expert is read exactly once and written straight
    // into its arena offset; the miss path never reads the file again.
    std::uint64_t at = 0;
    for (int il = 0; il < layers_; ++il) {
        const std::uint32_t slot = params.span[il].slot_bytes;
        if (slot == 0) continue;
        for (int e = 0; e < experts_; ++e) {
            const std::size_t i = static_cast<std::size_t>(il) * static_cast<std::size_t>(experts_) +
                                  static_cast<std::size_t>(e);
            if (params.resident[i] != 0) continue;
            std::string err;
            if (!src.read(il, e, arena_ + at, slot, err)) {
                char why[224];
                std::snprintf(why, sizeof why, "reading layer %d expert %d failed: %s", il, e,
                              err.empty() ? "short read" : err.c_str());
                return fail(why);
            }
            offset_[i] = at;
            len_[i] = slot;
            ++file_reads_;
            at += slot;
        }
    }
    if (at != static_cast<std::uint64_t>(arena_bytes_)) return fail("the fill did not cover the complement");

    // Pin it.  Nothing is active until the whole arena is held: a partial lock falls back to today's path.
    if (arena_bytes_ == 0) {
        report_.pin_note = "nothing to pin (every expert resident)";
        report_.pinned_bytes = 0;
    } else {
        const PinResult pr = params.pin ? params.pin(arena_, static_cast<std::uint64_t>(arena_bytes_))
                                        : platform_pin(arena_, static_cast<std::uint64_t>(arena_bytes_));
        report_.pinned_bytes = pr.locked_bytes;
        report_.pin_note = pr.note.empty() ? (pr.ok ? "locked" : "refused") : pr.note;
        if (!pr.ok || pr.locked_bytes < static_cast<std::uint64_t>(arena_bytes_)) {
            char why[288];
            std::snprintf(why, sizeof why, "the pin did not hold the arena (%llu of %llu MiB): %s; today's path "
                                           "serves the misses",
                          (unsigned long long) (pr.locked_bytes >> 20), (unsigned long long) (arena_bytes_ >> 20),
                          report_.pin_note.c_str());
            return fail(why);
        }
    }

    active_ = true;
    report_.active = true;
    report_.why.clear();
    if (params.log) std::fprintf(stderr, "%s\n", report_line().c_str());
    return true;
}

std::string ExpertComplement::report_line() const {
    char line[512];
    const unsigned long long total = (unsigned long long) (report_.total_bytes >> 20);
    const unsigned long long resident = (unsigned long long) (report_.resident_bytes >> 20);
    const unsigned long long complement = (unsigned long long) (report_.complement_bytes >> 20);
    if (report_.active) {
        const unsigned long long pinned = (unsigned long long) (report_.pinned_bytes >> 20);
        std::snprintf(line, sizeof line,
                      "hyper: expert complement: total %llu MiB, resident %llu MiB, complement %llu MiB, pinned "
                      "%llu MiB, pin %s",
                      total, resident, complement, pinned,
                      report_.pin_note.empty() ? "ok" : report_.pin_note.c_str());
    } else {
        std::snprintf(line, sizeof line,
                      "hyper: expert complement: total %llu MiB, resident %llu MiB, complement %llu MiB, pinned "
                      "0 MiB; off, %s",
                      total, resident, complement, report_.why.empty() ? "not armed" : report_.why.c_str());
    }
    return std::string(line);
}

const void* ExpertComplement::blob(int layer, int expert) const {
    const std::uint64_t i = index_of(layer, expert);
    if (i == kNoEntry || i >= offset_.size()) return nullptr;
    const std::uint64_t off = offset_[i];
    if (off == kNoEntry || arena_ == nullptr) return nullptr;
    if (len_[i] == 0) return nullptr;
    return arena_ + off;
}

std::size_t ExpertComplement::bytes(int layer, int expert) const {
    const std::uint64_t i = index_of(layer, expert);
    if (i == kNoEntry || i >= len_.size()) return 0;
    if (offset_[i] == kNoEntry || arena_ == nullptr) return 0;
    return static_cast<std::size_t>(len_[i]);
}

bool ExpertComplement::hint(int layer, int expert) const {
    if (!active_) return false;   // copies_ is never touched here: a hint copies nothing through this module
    const std::uint64_t i = index_of(layer, expert);
    if (i == kNoEntry || i >= offset_.size()) return false;
    const std::uint64_t off = offset_[i];
    if (off == kNoEntry || arena_ == nullptr || len_[i] == 0) return false;
    const std::uint8_t* p = arena_ + off;
    if (hint_) hint_(p, static_cast<std::size_t>(len_[i]));
    else platform_hint(p, static_cast<std::size_t>(len_[i]));
    ++hints_;
    return true;
}

int ExpertComplement::hint_many(const int* pairs, int n) const {
    if (pairs == nullptr || n <= 0) return 0;
    int delivered = 0;
    for (int k = 0; k < n; ++k)
        if (hint(pairs[2 * k], pairs[2 * k + 1])) ++delivered;
    return delivered;
}

}  // namespace hyper::qwen4::host
