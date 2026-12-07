// src/core/conversation_share_test.cpp - fixes-engine-runtime item 3 (session publish race): a
// session file that this process still holds open for reading can be replaced by a new publish.
//
// The replacement runs from the read's admission step, while the reader's handle is open.  On
// Windows, MoveFileExW(REPLACE_EXISTING) needs every open handle on the target to allow delete:
// before the FILE_SHARE_DELETE fix this publish failed with a sharing violation.  POSIX rename
// already replaced an open name, so the test holds there too.
#include "hyper/host/conversation_file.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

using namespace hyper::core;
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

SavedConversation image(std::initializer_list<int32_t> ids) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(50 + i);
    s.layer_lo = 0;
    s.layer_hi = 2;
    s.live.ids.assign(ids.begin(), ids.end());
    s.live.gdn.assign(1024, 0x5a);
    s.live.used = 7;
    return s;
}
}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("hyper-share-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const fs::path path = dir / "session.bin";
    const SessionFileIdentity id{0x1111222233334444ull, 0x5555666677778888ull};

    const SavedConversation older = image({1, 2, 3});
    const SavedConversation newer = image({4, 5, 6, 7});
    size_t bytes = 0;
    std::string error;
    check(session_file_write(path.string(), older, id, bytes, error), "the first session is written");

    // The new version is published from inside the read, so the reader's handle is open when the
    // rename replaces the name it is reading.
    bool published_from_read = false;
    bool published = false;
    size_t published_bytes = 0;
    std::string published_error;
    SessionStatus published_status;
    SessionReadLimits limits;
    limits.admit = [&](uint64_t, std::string&) {
        published = session_file_write(path.string(), newer, id, published_bytes, published_error, {},
                                       &published_status);
        published_from_read = true;
        return true;
    };

    SavedConversation back;
    size_t read_bytes = 0;
    check(session_file_read(path.string(), id, back, read_bytes, error, limits),
          "the reader finishes while the name is replaced under it");
    check(published_from_read, "the publish ran inside the open read");
    if (!published) std::fprintf(stderr, "  publish error: %s\n", published_error.c_str());
    check(published && published_status.published,
          "publishing a new version over an open session succeeds");
    check(back.live.ids == older.live.ids, "the reader kept reading the file it opened");

    SavedConversation after;
    size_t after_bytes = 0;
    check(session_file_read(path.string(), id, after, after_bytes, error), "the published version reads back");
    check(after.live.ids == newer.live.ids, "the name now holds the new version");

    fs::remove_all(dir);
    std::printf("conversation_share_test: %d checks passed\n", checks);
    return 0;
}
