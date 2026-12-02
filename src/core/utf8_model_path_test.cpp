// src/core/utf8_model_path_test.cpp - the reader opens a model path that is UTF-8 and past MAX_PATH.
//
// The engine names a model file with the UTF-8 string the lab wrote.  On Windows the ANSI call reads the
// active code page and stops at 260 characters, so a GGUF under a folder with a name outside that code
// page, or one nested deep enough, failed to open while the file was there.  The fix routes the open
// through strata::platform::path_wide_utf8 and CreateFileW; this test proves the reader's own path helper
// opens such a file and returns the same bytes.
//
//   1. a folder whose name holds a non-ASCII character, then nested folders until the full path is past
//      260 characters;
//   2. a known 64-byte pattern written to model.gguf there;
//   3. strata::map_file_readonly (what GgufFile::open calls) maps it: the size and the first bytes must
//      match, byte for byte;
//   4. the same for a short path whose CJK name no single-byte ANSI code page can represent, so a
//      regression to the ANSI open is caught by the code page alone and not only by the length.
//
// The file is opened and unmapped through the same helper as a model, so a return to CreateFileA fails
// here rather than in a user's run.  No model, no GPU, no server.
#include "strata/artifact/gguf_reader.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

#ifdef _WIN32
// A UTF-8 path as the wide, extended-length form, for the test's own folder creation and cleanup.
// CreateDirectoryW refuses a directory path well before MAX_PATH (it needs room for the short name), so
// the test asks for the extended form from the first nested segment, not only from 260.
std::wstring wide_extended(const std::string& p) {
    std::wstring w;
    if (!strata::platform::path_wide_utf8(p, w)) return std::wstring();
    if (w.compare(0, 4, L"\\\\?\\") != 0 && w.size() >= 3 && w[1] == L':' &&
        (w[2] == L'\\' || w[2] == L'/'))
        w = L"\\\\?\\" + w;
    for (wchar_t& c : w)
        if (c == L'/') c = L'\\';
    return w;
}
#endif

// One directory component, with no separator: "deep-folder-100000-padding-padding-padding".  Several of
// these put the file well past MAX_PATH without any single component nearing it.
std::string segment(int i) {
    return "deep-folder-" + std::to_string(100000 + i) + "-padding-padding-padding";
}

bool make_dir(const std::string& p) {
#ifdef _WIN32
    const std::wstring w = wide_extended(p);
    return !w.empty() && CreateDirectoryW(w.c_str(), nullptr) != 0;
#else
    std::error_code ec;
    std::filesystem::create_directory(std::filesystem::path(p), ec);
    return !ec || std::filesystem::is_directory(std::filesystem::path(p));
#endif
}

void remove_file(const std::string& p) {
#ifdef _WIN32
    const std::wstring w = wide_extended(p);
    if (!w.empty() && !DeleteFileW(w.c_str())) std::printf("  (DeleteFileW error %lu)\n", GetLastError());
#else
    std::error_code ec;
    std::filesystem::remove(std::filesystem::path(p), ec);
#endif
}

void remove_dir(const std::string& p) {
#ifdef _WIN32
    const std::wstring w = wide_extended(p);
    if (!w.empty() && !RemoveDirectoryW(w.c_str())) std::printf("  (RemoveDirectoryW error %lu)\n", GetLastError());
#else
    std::error_code ec;
    std::filesystem::remove(std::filesystem::path(p), ec);
#endif
}

// Write the pattern to `p` (UTF-8) through the platform's own fopen, so the test does not need a second
// Windows path helper of its own.
bool write_pattern(const std::string& p, const std::vector<uint8_t>& bytes) {
    std::FILE* f = strata::platform::fopen_utf8(p.c_str(), "wb");
    if (!f) return false;
    const size_t n = std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    return n == bytes.size();
}

// The reader's own open: GgufFile::open is a call to this helper, so this is the path a model takes.
bool open_and_match(const std::string& path, const std::vector<uint8_t>& expected, std::string& err) {
    bool ok = false;
    try {
        strata::MappedFile f = strata::map_file_readonly(path);
        ok = f.base != nullptr && f.size == expected.size() &&
             std::memcmp(f.base, expected.data(), expected.size()) == 0;
        strata::unmap_file(f);
    } catch (const std::exception& e) {
        err = e.what();
    }
    return ok;
}

}  // namespace

int main() {
    std::printf("utf8_model_path_test\n");

    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    // filesystem joins the temp folder without doubling its trailing separator: an extended-length path
    // treats a double separator as an invalid name.
    const auto root_path = std::filesystem::temp_directory_path() /
                           ("strata_utf8_path_" + std::to_string((long long)tick));
    const std::string root = root_path.string();

    // A non-ASCII name in UTF-8: "modele" with an accented e (U+00E9).  The bytes are written as escapes
    // so this file stays ASCII.  The long path below is what makes the ANSI open fail on this machine; the
    // short CJK file at the end is what makes the code page fail on its own.
    std::vector<std::string> made;
    std::string dir = root + "/mod\xC3\xA9le-utf8";

    if (!make_dir(root)) {
        std::printf("  (the temp root could not be created)\n");
        check(false, "the temp root is created");
        std::printf("utf8_model_path_test: %d FAILED\n", g_fail);
        return 1;
    }
    made.push_back(root);
    if (!make_dir(dir)) {
        check(false, "the non-ASCII folder is created");
        remove_dir(root);
        std::printf("utf8_model_path_test: %d FAILED\n", g_fail);
        return 1;
    }
    made.push_back(dir);

    // Nest folders until the file path itself is past MAX_PATH (260): the check is on the whole path, the
    // way the open sees it.
    std::string file_path = dir + "/model.gguf";
    for (int i = 0; file_path.size() < 300; ++i) {
        dir += "/" + segment(i);
        if (!make_dir(dir)) {
            check(false, "a nested folder is created");
            for (auto it = made.rbegin(); it != made.rend(); ++it) remove_dir(*it);
            std::printf("utf8_model_path_test: %d FAILED\n", g_fail);
            return 1;
        }
        made.push_back(dir);
        file_path = dir + "/model.gguf";
    }
    check(file_path.size() > 260, "the file path is longer than MAX_PATH");

    std::vector<uint8_t> pattern(64);
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = (uint8_t)(i * 37u + 11u);
    const bool wrote = write_pattern(file_path, pattern);
    check(wrote, "the pattern is written at that path");

    std::string err;
    const bool mapped = wrote && open_and_match(file_path, pattern, err);
    check(mapped, "the reader's path helper opens a UTF-8, 260+ character path");
    if (!err.empty()) std::printf("  (%s, path %zu bytes)\n", err.c_str(), file_path.size());

    // The code-page half on its own: a short path whose CJK name no single-byte ANSI code page can hold.
    const std::string short_path = root + "/\xE6\xA8\xA1\xE5\x9E\x8B.gguf";   // "model" in Chinese, UTF-8
    const std::vector<uint8_t> magic = {'G', 'G', 'U', 'F'};
    std::string short_err;
    const bool short_ok = write_pattern(short_path, magic) && open_and_match(short_path, magic, short_err);
    check(short_ok, "a short non-ASCII name opens through the same helper");
    if (!short_err.empty()) std::printf("  (%s)\n", short_err.c_str());

    // Delete deepest first, through the same extended-length form: a plain remove_all cannot reach a path
    // past MAX_PATH on Windows.
    remove_file(file_path);
    remove_file(short_path);
    for (auto it = made.rbegin(); it != made.rend(); ++it) remove_dir(*it);

    std::printf(g_fail ? "utf8_model_path_test: %d FAILED\n" : "utf8_model_path_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
