// include/hyper/platform/utf8_path.hpp - open a path that arrives as UTF-8.
//
// std::fopen takes the ANSI code page on Windows, so a pack under a user directory with a non-ASCII name does not
// open even though the conversation store widens with MultiByteToWideChar(CP_UTF8).  One helper for every pack
// path, so the two halves agree.  Reading and seeking stay the caller's: _fseeki64 on Windows, fseeko elsewhere.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#include <fcntl.h>
#include <io.h>
#endif

namespace hyper::platform {

#if defined(_WIN32)
/// UTF-8 to UTF-16 for the wide Win32 calls.  False when the bytes are not valid UTF-8.  One helper, so a path
/// that reaches CreateFileW or MoveFileExW is the same UTF-8 the rest of the engine built.
inline bool widen_utf8(const std::string& s, std::wstring& w) {
    w.clear();
    if (s.empty()) return true;
    if (s.size() > 0x7fffffffu) return false;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    w.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), w.data(), n) == n;
}

/// UTF-8 path -> the wide path a wide Win32 file call takes.  An absolute path at or past MAX_PATH is
/// turned into the extended-length form (\\?\C:\... or \\?\UNC\server\share\...), which opens with the
/// Windows long-path policy off and is otherwise unreachable through the ANSI calls; a relative path is
/// left as it is, because only a fully qualified path can carry the prefix.  False when the bytes are not
/// valid UTF-8.  One helper, so every wide open in the engine sees the same path.
inline bool path_wide_utf8(const std::string& s, std::wstring& w) {
    if (!widen_utf8(s, w)) return false;
    if (w.size() < MAX_PATH) return true;
    if (w.compare(0, 4, L"\\\\?\\") == 0) return true;   // already extended
    std::wstring ext;
    if (w.compare(0, 2, L"\\\\") == 0)
        ext = L"\\\\?\\UNC\\" + w.substr(2);
    else if (w.size() >= 3 && w[1] == L':' && (w[2] == L'\\' || w[2] == L'/'))
        ext = L"\\\\?\\" + w;
    else
        return true;   // relative: no prefix is possible
    // the extended-length form skips path normalization, so a forward slash is not a separator there
    for (wchar_t& c : ext)
        if (c == L'/') c = L'\\';
    w.swap(ext);
    return true;
}
#endif

/// std::fopen for a UTF-8 path.  Windows: CreateFileW + _open_osfhandle + _fdopen, so the bytes are the UTF-8 the
/// caller built and not the ANSI code page; elsewhere the path already is UTF-8 and this is std::fopen.
/// Returns nullptr on failure.  The mode is the C library's ("rb" is what the pack loaders use).
inline std::FILE* fopen_utf8(const char* path, const char* mode) {
#if defined(_WIN32)
    if (path == nullptr || mode == nullptr || mode[0] == '\0') return nullptr;
    const bool plus = std::strchr(mode, '+') != nullptr;
    DWORD access = 0, disposition = OPEN_EXISTING;
    switch (mode[0]) {
        case 'r': access = plus ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ; break;
        case 'w': access = plus ? GENERIC_READ | GENERIC_WRITE : GENERIC_WRITE; disposition = CREATE_ALWAYS; break;
        case 'a': access = plus ? GENERIC_READ | GENERIC_WRITE : GENERIC_WRITE; disposition = OPEN_ALWAYS; break;
        default: return nullptr;
    }
    std::wstring w;
    if (!path_wide_utf8(path, w) || w.empty()) return nullptr;
    HANDLE h = CreateFileW(w.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, disposition,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return nullptr;
    int flags = plus ? _O_RDWR : (mode[0] == 'r' ? _O_RDONLY : _O_WRONLY);
    flags |= std::strchr(mode, 'b') != nullptr ? _O_BINARY : _O_TEXT;
    const int fd = _open_osfhandle((intptr_t) h, flags);
    if (fd < 0) { CloseHandle(h); return nullptr; }
    std::FILE* f = _fdopen(fd, mode);
    if (f == nullptr) { _close(fd); return nullptr; }
    return f;
#else
    return std::fopen(path, mode);
#endif
}

}  // namespace hyper::platform
