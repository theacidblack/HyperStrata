// src/hyper/arch/qwen35/platform/page_lock.hpp - the platform page helpers the engine's RAM hold and
// file-drop paths use (extracted from runtime/engine.cpp, QW-22a): page size, whole-page locking,
// dropping mapped pages and the cuBLAS images, free-RAM sampling and the hold's privilege raise.
// Windows and Linux in one place; no engine state here.
#pragma once

#include <cstddef>
#include <cstdint>

namespace hyper::core {

size_t page_bytes();
void drop_pages(const uint8_t* p, size_t n);

/// What the load's one privilege raise found (see the .cpp).  Windows only; zero on Linux.
struct HoldPrivileges {
    bool quota = false;              ///< SeIncreaseQuotaPrivilege is now enabled in this token
    bool lockmem = false;            ///< SeLockMemoryPrivilege is now enabled in this token
    unsigned long quota_error = 0;   ///< why it was not: ERROR_NOT_ALL_ASSIGNED when the token does not hold it
};
const HoldPrivileges& enable_hold_privileges();

/// A span's pages locked into RAM (or out, whole pages only); false when the system refuses.
bool lock_pages(const uint8_t* p, size_t n, bool lock);
/// cuBLAS's loaded libraries leave the working set (their pages return from the file cache on use).
void drop_images();
/// The RAM free for the model's file, or 0 when it cannot tell (under a cgroup limit, what it leaves).
size_t ram_available();

}  // namespace hyper::core
