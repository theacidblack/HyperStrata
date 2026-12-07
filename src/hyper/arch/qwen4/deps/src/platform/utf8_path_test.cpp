// src/platform/utf8_path_test.cpp - fixes-engine-runtime item 4 (non-ASCII paths): a path whose
// bytes are UTF-8 opens, writes and reads back through fopen_utf8 on Windows and Linux.
//
// The directory name below carries bytes outside ASCII on purpose.  On Windows std::fopen reads
// the ANSI code page, so the same path through it does not open; fopen_utf8 widens the UTF-8
// itself (CreateFileW).  On Linux the path already is UTF-8 and the helper is std::fopen.
#include "strata/platform/utf8_path.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
    std::printf("ok   %s\n", what);
}

// the path's own bytes, which is what the engine's pack and profile paths carry
std::string utf8_of(const fs::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}
}  // namespace

int main() {
    // "strata-utf8-<e acute><sharp s>-<CJK sun>" and a file name with a u umlaut, as escapes so
    // this file stays ASCII.
    const std::string dir_name = std::string("strata-utf8-") + "\xC3\xA9" + "\xC3\x9F" + "-" + "\xE6\x97\xA5";
    const fs::path dir = fs::temp_directory_path() / fs::u8path(dir_name);
    std::error_code ec;
    fs::remove_all(dir, ec);
    ec.clear();
    fs::create_directories(dir, ec);
    check(!ec, "a non-ASCII directory is created under the temp folder");

    const fs::path file = dir / fs::u8path(std::string("pack-") + "\xC3\xBC" + ".bin");
    const std::string path = utf8_of(file);
    bool non_ascii = false;
    for (unsigned char c : path)
        if (c >= 0x80) non_ascii = true;
    check(non_ascii, "the path is not ASCII");

    // bytes 0..255 cycling, with a NUL inside, so a text-mode or truncated transfer shows up
    std::string payload;
    for (int i = 0; i < 300; ++i) payload.push_back((char) (i * 37 + 11));
    payload.insert(payload.begin() + 100, '\0');

    std::FILE* f = strata::platform::fopen_utf8(path.c_str(), "wb");
    check(f != nullptr, "fopen_utf8 opens the path for writing");
    check(std::fwrite(payload.data(), 1, payload.size(), f) == payload.size(), "the payload is written");
    check(std::fclose(f) == 0, "the file is closed");
    check(fs::file_size(file) == payload.size(), "the file has the payload's size");

    f = strata::platform::fopen_utf8(path.c_str(), "rb");
    check(f != nullptr, "fopen_utf8 opens the path for reading");
    std::vector<char> back(payload.size() + 1);
    const size_t n = std::fread(back.data(), 1, back.size(), f);
    std::fclose(f);
    check(n == payload.size(), "the payload's size is read back");
    check(std::memcmp(back.data(), payload.data(), payload.size()) == 0, "the bytes read back are the bytes written");

    fs::remove_all(dir, ec);
    std::printf("utf8_path_test: %d checks passed\n", checks);
    return 0;
}
