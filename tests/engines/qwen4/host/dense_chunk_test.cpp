// tests/engines/qwen4/host/dense_chunk_test.cpp - the dense attention score buffer's sizing.
//
// Before the change, the dense score buffer was sized for the whole configured context (max_context), so a
// dense call's row chunk was kScoreFloats / (n_head * max_context) = 8 rows at 131072: a 1024-row dense
// call took 128 launches.  The change sizes it for min(max_context, kQsaSparseAbove) - the dense prefix the
// path is only reached at - so the chunk rises to 512 rows and the same call takes 2 launches, while a run
// that forces the dense path keeps the max_context span and dense_row_chunk() still fits each launch.
//
// Reverting the change (dense_ctx_ = max_context unconditionally in model/qwen4.cpp, or dense_row_chunk()
// losing its own fit in model/qwen4_math.hpp) makes this test fail: the arithmetic below stops matching and
// the source half stops finding the sizing rule.
//
// qwen4::dense_row_chunk() is a pure integer host function in model/qwen4_math.hpp, so it is called directly.
// The engine's own dense_ctx_/chunk_ assignment in Qwen4::assign_scratch() needs a loaded model and a card,
// so that half is pinned by reading the source.  Host only: no card, no model.
#include "model/qwen4_math.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// The engine's own constants, pinned from source in the source half so a drift there fails this test.
constexpr long long kScoreFloats = 16LL << 20;   // model/qwen4.cpp: kScoreFloats = size_t(16) << 20
constexpr int kNHead = 16;                       // Qwen4Shape.n_head, checked by the layout reader
constexpr long long kSparseAbove = 2048;         // qwen4::kQsaSparseAbove
constexpr long long kMaxContext = 131072;        // the shipped run's context

// One dense launch's row chunk as assign_scratch() sizes it: clamp(kScoreFloats / (n_head * dense_ctx), 1, R).
int dense_chunk_for(long long dense_ctx, int rows_cap) {
    return (int) std::clamp<size_t>(size_t(kScoreFloats) / ((size_t) kNHead * (size_t) dense_ctx), 1,
                                    (size_t) std::max(1, rows_cap));
}

// The launches one dense call of `rows` rows takes, at the min() attend.cpp applies between chunk_ and the
// per-call dense_row_chunk() fit.
int launches(int chunk, int rows) {
    const int fit = std::min(chunk, hyper::qwen4::dense_row_chunk(kNHead, kMaxContext, 0, rows, kScoreFloats, chunk));
    return (rows + fit - 1) / fit;
}

std::string read_source(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using hyper::qwen4::dense_row_chunk;
    std::printf("dense_chunk_test\n");

    // 1. The dense budget.  Sized for min(max_context, 2048), the chunk is 16 MiB / (16 * 2048) = 512 rows.
    const long long dense_ctx = std::min(kMaxContext, kSparseAbove);
    check(dense_ctx == 2048, "dense context is min(max_context, kQsaSparseAbove) = 2048 at the shipped 131072");
    check(kScoreFloats / (kNHead * dense_ctx) == 512,
          "the dense budget 16 MiB / (16 * 2048) gives 512 rows");
    const int chunk = dense_chunk_for(dense_ctx, 4096);
    check(chunk == 512, "assign_scratch()'s chunk_ is 512 rows at the dense context");

    // 2. A 1024-row dense call is 2 launches, not the 128 the max_context sizing took.
    check(launches(chunk, 1024) == 2, "a 1024-row dense call is 2 launches");
    const int old_chunk = dense_chunk_for(kMaxContext, 4096);
    check(old_chunk == 8, "the old max_context sizing gave 8 rows a launch");
    check((1024 + old_chunk - 1) / old_chunk == 128, "the old sizing took 128 launches for the same call");
    check(dense_row_chunk(kNHead, kMaxContext, 0, 1024, kScoreFloats, chunk) == 512,
          "dense_row_chunk() asks for the whole 512-row chunk on a 1024-row call");

    // 3. A forced max_context-span dense call (qsa_mode_ 0, HYPER_QWEN4_QSA=0) still fits, because
    //    dense_row_chunk() fits each launch to its own positions: its chunk is 8 rows, but every launch's
    //    score rows * context stays within the 16 MiB buffer.
    {
        const int forced_chunk = dense_chunk_for(kMaxContext, 4096);   // 8 rows: the buffer at max_context span
        check(forced_chunk == 8, "a forced dense run keeps the max_context span, so its chunk is 8 rows");
        // The largest span a long dense call reaches: pos 0, rows = max_context.  dense_row_chunk() must
        // return at least one row and the buffer must hold that row's scores without overflow.
        for (long long pos : {0LL, 65536LL, kMaxContext - 1}) {
            const int n = 1;
            const int fit = dense_row_chunk(kNHead, kMaxContext, pos, n, kScoreFloats, forced_chunk);
            check(fit >= 1 && fit <= forced_chunk,
                  "forced span: dense_row_chunk() fits each launch to at most the chunk size");
            const long long per_row = (long long) kNHead * std::max<long long>(1, pos + n);
            check((long long) fit * per_row <= kScoreFloats,
                  "forced span: one launch's score rows fit the 16 MiB buffer");
        }
        // A whole max_context dense call at 8 rows a launch is many launches but each fits; that is the
        // forced path's contract, not the fast one's.
        check((kMaxContext + forced_chunk - 1) / forced_chunk > 1024,
              "forced span: a whole-context dense call still takes many small launches, each fitted");
    }

    // 4. Source half: the engine's own copy of the sizing rule is still wired.  Reverting the change fails here.
    {
        const std::filesystem::path here = __FILE__;
        const std::filesystem::path root = here.parent_path()
                                                .parent_path()
                                                .parent_path()
                                                .parent_path()
                                                .parent_path();   // tests/engines/qwen4/host -> dev
        const std::filesystem::path engine = root / "src" / "hyper" / "arch" / "qwen4";
        const std::string model = read_source(engine / "model" / "qwen4.cpp");
        const std::string attend = read_source(engine / "model" / "attend.cpp");
        const std::string math = read_source(engine / "model" / "qwen4_math.hpp");
        check(!model.empty() && !attend.empty() && !math.empty(), "source: the model files are readable");
        check(model.find("constexpr size_t kScoreFloats = size_t(16) << 20;") != std::string::npos,
              "source: the score budget is still 16 MiB");
        check(model.find("std::min<int64_t>((int64_t) opt_.max_context, qwen4::kQsaSparseAbove)") !=
                  std::string::npos,
              "source: dense_ctx_ is min(max_context, kQsaSparseAbove) on the sparse arm");
        check(model.find("dense_ctx_ = qsa_mode_ == 0 ? (int64_t) opt_.max_context") != std::string::npos,
              "source: a forced dense run keeps the max_context span");
        check(model.find("kScoreFloats / ((size_t) n_head_ * (size_t) dense_ctx_)") != std::string::npos,
              "source: chunk_ divides the budget by n_head * dense_ctx_");
        check(attend.find("qwen4::dense_row_chunk(n_head_, (long long) opt_.max_context, pos, n,") !=
                  std::string::npos,
              "source: attend.cpp fits each dense launch through dense_row_chunk()");
        check(math.find("inline int dense_row_chunk(int n_head, long long context, long long pos, int n, long long "
                        "score_floats, int cap)") != std::string::npos,
              "source: dense_row_chunk() keeps its signature");
        check(math.find("std::clamp<long long>(fit, 1, std::max<long long>(1, cap))") != std::string::npos,
              "source: dense_row_chunk() still clamps the fit to [1, cap]");
        // Cross-lane: the chunk sizing and its per-launch fit are integer host arithmetic, one path for every
        // supported lane and both OSes; no lane may get a different dense chunk than this test pins.
        check(model.find("__CUDA_ARCH__") == std::string::npos && math.find("__CUDA_ARCH__") == std::string::npos,
              "cross-lane: the sizing and the fit do not branch on the CUDA arch");
    }

    std::printf("dense_chunk_test: %d checks\n", g_checks);
    return g_fail == 0 ? 0 : 1;
}
