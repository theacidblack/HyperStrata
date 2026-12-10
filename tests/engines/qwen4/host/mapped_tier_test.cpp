// dev/tests/engines/qwen4/host/mapped_tier_test.cpp - the mapped CPU-tier result buffer's byte
// arithmetic, arm, refusals and generation rule.
//
// What this pins.  The CPU experts' summed rows today wait in h_cpu_ and moe_add() copies them
// host-to-device behind an event (moe.cpp:1327-1350).  runtime/engine/experts/mapped_tier.{hpp,cpp}
// is the mapped form: page-locked, device-mapped slots, one per layer, the CPU result written
// straight in and one generation (fence) word rung after the rows.  This test holds, with no
// card and no sleep:
//
//   1. the per-layer bytes: one Qwen4 expert is IQ4_XS gate/up (557,056 B each) + Q5_K down
//      (720,896 B) = 1,835,008 B, so a slot is 1,835,008 B at one row and 7,340,032 B at four,
//      and the payload it carries is 8,192 B a row;
//   2. the arm HYPER_QWEN4_MAPPED_TIER is off unless it explicitly says on;
//   3. the three refusals by name - no pinned-mapped support, size over the stated cap, null
//      buffer - each with its exact text, and nothing allocated or rung on a refusal;
//   4. the publish-then-wait ordering as source text: rows stored before the release word in
//      the .cpp, the device's nanosleep poll before its one system fence in the .hpp, no CUDA
//      in the .cpp, and moe.cpp not wired to any of it;
//   5. the pure generation rule: a fresh wait passes, a stale or future one is refused.
//
// Host only: no card, no model, no engine.  The allocator is a malloc fake standing in for the
// pinned-mapped adapter a CUDA-side TU will supply later.
//
//   g++ -std=c++20 -I src/hyper -I src/hyper/arch/qwen4 \
//       tests/engines/qwen4/host/mapped_tier_test.cpp \
//       src/hyper/arch/qwen4/runtime/engine/experts/mapped_tier.cpp -o mapped_tier_test
//   ./mapped_tier_test
//
// CMake target: qwen4_mapped_tier_test (registered by one add_executable line in dev/CMakeLists.txt).

#include "runtime/engine/experts/mapped_tier.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace hyper::qwen4::mapped_tier;

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

bool has(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

std::string read_source(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ---- the fake pinned-mapped adapter: malloc, device alias = the same bytes ----------------------------

struct FakeAlloc {
    int calls = 0;
    std::size_t last_bytes = 0;
    bool fail = false;
};

void* fake_allocate(void* ctx, std::size_t bytes, void** device_alias, const char** refusal) {
    FakeAlloc& f = *static_cast<FakeAlloc*>(ctx);
    ++f.calls;
    f.last_bytes = bytes;
    if (f.fail) {
        *refusal = kRefuseNoMapped;
        return nullptr;
    }
    void* p = std::malloc(bytes);
    if (p != nullptr && device_alias != nullptr) *device_alias = p;
    return p;
}

void fake_release(void*, void* host) { std::free(host); }

Allocator fake_allocator(FakeAlloc& f) {
    Allocator a;
    a.ctx = &f;
    a.allocate = &fake_allocate;
    a.release = &fake_release;
    a.supported = true;
    return a;
}

}  // namespace

int main() {
    // ---- 1. the exact bytes, computed independently of the header -------------------------------------
    // IQ4_XS 136 B and Q5_K 176 B a 256-element block; every expert matrix is 2048 x 512 elements.
    const std::size_t elems = 2048ull * 512ull;
    const std::size_t blocks = elems / 256;                       // 4,096 blocks a matrix
    const std::size_t gate_up = blocks * 136;                     // 557,056 B
    const std::size_t down = blocks * 176;                        // 720,896 B
    const std::size_t expert = 2 * gate_up + down;                // 1,835,008 B

    check(gate_up == 557056, "one IQ4_XS gate/up matrix is 557,056 bytes");
    check(down == 720896, "the Q5_K down matrix is 720,896 bytes");
    check(expert == 1835008, "one Qwen4 expert is 1,835,008 bytes (1.75 MiB)");
    check(kGateUpMatrixBytes == gate_up && kDownMatrixBytes == down && kExpertBytes == expert,
          "the header's matrix and expert constants carry those bytes");
    check(expert_bytes() == 1835008, "expert_bytes() is 1,835,008");

    check(mapped_tier_bytes(1) == 1835008, "one layer at 1 row is 1,835,008 bytes");
    check(mapped_tier_bytes(4) == 7340032, "one layer at 4 rows is 7,340,032 bytes (7 MiB)");
    check(mapped_tier_bytes(0) == 0, "zero rows is zero bytes");
    check(result_bytes(1) == 8192 && result_bytes(4) == 32768,
          "the payload is 8,192 bytes a row (2048 floats), 32,768 at four rows");
    check(result_bytes(4) < mapped_tier_bytes(4), "the payload sits inside the expert-sized slot");
    check(mapped_tier_total_bytes(1, 40) == 73400320, "40 layers at 1 row is 73,400,320 bytes");
    check(mapped_tier_total_bytes(4, 40) == 293601280, "40 layers at 4 rows is 293,601,280 bytes");

    // ---- 2. the arm is off unless the word arms it -----------------------------------------------------
    check(!parse_armed(nullptr), "arm: unset (null) is off");
    check(!parse_armed(""), "arm: empty is off");
    check(!parse_armed("0"), "arm: 0 is off");
    check(!parse_armed("off"), "arm: off is off");
    check(!parse_armed("2"), "arm: an unlisted word is off, not on by accident");
    check(parse_armed("1"), "arm: 1 is on");
    check(parse_armed("on"), "arm: on is on");

    // ---- 3. the refusals, by name and by text ----------------------------------------------------------
    check(std::strcmp(kRefuseNoMapped,
                      "hyper: qwen4 mapped tier: no pinned-mapped support on this platform") == 0,
          "refusal text: no pinned-mapped support");
    check(std::strcmp(kRefuseTooLarge, "hyper: qwen4 mapped tier: size over the cap") == 0,
          "refusal text: size over the cap");
    check(std::strcmp(kRefuseNull, "hyper: qwen4 mapped tier: null buffer") == 0,
          "refusal text: null buffer");

    {
        MappedTier t;
        check(!t.allocate(40, 1, Allocator{}), "no adapter at all is refused");
        check(t.refusal() != nullptr && std::strcmp(t.refusal(), kRefuseNoMapped) == 0,
              "no adapter refuses as no pinned-mapped support");
        check(!t.ok(), "a refused allocate leaves no buffer");
    }
    {
        FakeAlloc f;
        Allocator a = fake_allocator(f);
        a.supported = false;   // the resolver's answer, carried in: this platform cannot map
        MappedTier t;
        check(!t.allocate(40, 1, a), "supported=false is refused");
        check(t.refusal() != nullptr && std::strcmp(t.refusal(), kRefuseNoMapped) == 0,
              "supported=false refuses as no pinned-mapped support");
        check(f.calls == 0, "supported=false never reaches the allocator");
    }
    {
        FakeAlloc f;
        MappedTier t;
        check(!t.allocate(40, 1000, fake_allocator(f)), "1,000 rows a layer is over the cap, refused");
        check(t.refusal() != nullptr && std::strcmp(t.refusal(), kRefuseTooLarge) == 0,
              "over the cap refuses as size over the cap");
        check(f.calls == 0, "over the cap is refused before any allocation");
        check(!t.allocate(10000, 1, fake_allocator(f)), "10,000 layers at 1 row is over the cap, refused");
        check(f.calls == 0, "the layer count is capped before any allocation too");
    }
    {
        FakeAlloc f;
        f.fail = true;
        MappedTier t;
        check(!t.allocate(2, 2, fake_allocator(f)), "a failing adapter is refused");
        check(t.refusal() != nullptr && std::strcmp(t.refusal(), kRefuseNoMapped) == 0,
              "the adapter's refusal is the one reported");
        check(!t.ok(), "a failed allocation leaves no buffer");
    }
    {
        std::vector<float> values(2048, 1.0f);
        MappedTier t;
        check(t.publish(0, 1, values.data()) == 0, "publish into no buffer returns no generation");
        check(t.refusal() != nullptr && std::strcmp(t.refusal(), kRefuseNull) == 0,
              "publish into no buffer refuses as null buffer");
        check(!t.wait(0, 1), "wait on no buffer is refused");
    }

    // ---- 5. publish, then the generation rule (kept ahead of the source pins: it is the behaviour) -----
    {
        FakeAlloc f;
        MappedTier t;
        check(t.allocate(2, 2, fake_allocator(f)), "the fake adapter allocates 2 layers x 2 rows");
        check(t.ok() && t.layers() == 2 && t.rows() == 2, "the tier reports its shape");
        check(t.stride_bytes() == mapped_tier_bytes(2), "the stride is the per-layer byte count");
        check(f.last_bytes == mapped_tier_total_bytes(2, 2), "the adapter was asked for the total bytes");
        const LayerView v0 = t.view(0);
        check(v0.host_rows != nullptr && v0.device_rows == (void*) v0.host_rows,
              "the fake's device alias is the host bytes (the mapped promise, faked)");
        check(v0.host_generation != nullptr && v0.stride_bytes == t.stride_bytes(),
              "layer 0's view carries its rows and its generation word");
        check(t.generation(0) == 0 && t.generation(1) == 0, "both generations start unpublished (0)");

        std::vector<float> first(2 * 2048), second(2 * 2048);
        for (std::size_t i = 0; i < first.size(); ++i) first[i] = (float) i * 0.5f;
        for (std::size_t i = 0; i < second.size(); ++i) second[i] = -(float) i;

        const uint32_t g1 = t.publish(0, 2, first.data());
        check(g1 != 0, "the first publish rings a generation");
        check(std::memcmp(t.host_rows(0), first.data(), first.size() * sizeof(float)) == 0,
              "the published rows are the values, at the slot's start");
        check(t.generation(0) == g1, "the slot's word carries the rung generation");
        check(t.wait(0, g1), "a fresh wait passes");
        check(!t.wait(0, g1 + 1), "a future generation is refused");
        check(!t.wait(0, 0), "generation 0 is refused");
        check(t.generation(1) == 0 && !t.wait(1, g1), "layer 1 is untouched by layer 0's publish");

        const uint32_t g2 = t.publish(0, 2, second.data());
        check(g2 == g1 + 1, "the second publish rings the next generation");
        check(!t.wait(0, g1), "a stale wait is refused after the next publish");
        check(t.wait(0, g2), "the fresh wait passes after the next publish");
        check(std::memcmp(t.host_rows(0), second.data(), second.size() * sizeof(float)) == 0,
              "the second publish's rows replaced the first");

        const uint32_t h1 = t.publish(1, 1, first.data());
        check(h1 == g1, "layer 1's generations count independently, from 1");
        check(t.wait(1, h1) && t.wait(0, g2), "both layers' fresh generations pass together");

        check(t.publish(0, 1, nullptr) == 0, "null values publish returns no generation");
        check(t.refusal() != nullptr && std::strcmp(t.refusal(), kRefuseNull) == 0,
              "null values refuse as null buffer");
        check(t.wait(0, g2), "a refused publish rings nothing: the last generation still waits true");
        check(t.publish(0, 3, first.data()) == 0, "more rows than the slot holds is refused");
        check(t.refusal() != nullptr && std::strcmp(t.refusal(), kRefuseTooLarge) == 0,
              "too many rows refuses as size over the cap");
        check(t.publish(7, 1, first.data()) == 0, "a layer outside the allocation is refused");
        check(!t.wait(7, g2) && !t.wait(-1, g2), "waits outside the allocation are refused");

        t.free_all();
        check(!t.ok() && t.host_rows(0) == nullptr && t.generation(0) == 0,
              "free_all leaves no buffer and no generation");
        t.free_all();
        check(!t.ok(), "free_all twice is safe");
    }
    check(generation_ready(3, 3) && !generation_ready(2, 3) && !generation_ready(3, 0),
          "the pure rule: exact generation only, 0 never");

    // ---- 4. the source this test protects ---------------------------------------------------------------
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string hpp = read_source(dev + "/src/hyper/arch/qwen4/runtime/engine/experts/mapped_tier.hpp");
    const std::string cpp = read_source(dev + "/src/hyper/arch/qwen4/runtime/engine/experts/mapped_tier.cpp");
    const std::string moe = read_source(dev + "/src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp");

    check(!hpp.empty() && !cpp.empty() && !moe.empty(), "all three sources were read");
    check(has(hpp, "HYPER_QWEN4_MAPPED_TIER"), "source: the header names its arm");
    check(has(hpp, "rows * kExpertBytes"), "source: a slot is rows times one expert, in the header's own words");
    check(has(hpp, "host round trip"), "source: the header names the host round trip it replaces");
    check(has(hpp, "__threadfence_system"), "source: the header states the one system fence");
    check(has(hpp, "__nanosleep(32)"), "source: the header states the consumer's nanosleep poll");

    const size_t poll_at = hpp.find("__nanosleep(32)");
    const size_t fence_at = hpp.find("__threadfence_system");
    check(poll_at != std::string::npos && fence_at != std::string::npos && poll_at < fence_at,
          "source: the device polls first, then fences once (the header's order)");

    const size_t rows_at = cpp.find("std::memcpy(dst, values");
    const size_t word_at = cpp.find("memory_order_release");
    check(rows_at != std::string::npos && word_at != std::string::npos && rows_at < word_at,
          "source: publish stores the rows before the release word, in that order");
    check(has(cpp, "std::atomic_thread_fence(std::memory_order_seq_cst)"),
          "source: publish takes its one host fence before the word");
    check(has(cpp, "memory_order_acquire"), "source: the host wait reads the word acquire");
    check(!has(cpp, "#include <cuda"), "source: the .cpp carries no CUDA include");
    check(!has(cpp, "cudaHostAlloc"), "source: the .cpp makes no device allocation call");
    check(!has(moe, "mapped_tier") && !has(moe, "MappedTier"),
          "source: moe.cpp is not wired to the mapped tier yet");

    std::printf("mapped_tier_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
