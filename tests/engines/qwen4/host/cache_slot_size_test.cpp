// dev/tests/engines/qwen4/host/cache_slot_size_test.cpp - the expert cache's slot arithmetic, per layer
// against uniform.
//
// What this pins.  A slot is one expert of one layer, and its stride is that layer's own bytes:
//
//   bytes = (gu2() + d_bytes + kTail + unit - 1) / unit * unit        (load/experts_fill.cpp)
//
// so a trunk expert (gate|up IQ4_XS, down Q5_K) and block 40's expert (all Q5_K) get different slots, and the
// fill admits each candidate with its own `c.bytes`.  A cache sized from one uniform blob - the largest layer,
// or the mean - would either over-promise slots to the small layers or under-count capacity; the reference
// engine (Strata 202b7c6f25) had to move from a max/mean blob to per-layer sized slots for exactly that reason.
// This test holds our arithmetic to the per-layer law and shows the numbers each policy yields on MODEL.md's
// layer table, plus today's measured 1,553 slots as the mean-slot control.
//
// Host only: no card, no model, no engine.
//
//   g++ -std=c++20 tests/engines/qwen4/host/cache_slot_size_test.cpp -o cache_slot_size_test
//   ./cache_slot_size_test
//
// CMake target: qwen4_cache_slot_size_test (registered by one add_executable line in dev/CMakeLists.txt).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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

// ---- the model's expert bytes, from MODEL.md section 4 ------------------------------------------------
//
// IQ4_XS is 136 bytes a 256-element block, Q5_K 176.  An expert's gate and up are 2048 x 512, its down
// 512 x 2048, so every expert is 1,048,576 elements a matrix.
constexpr uint64_t kIq4xsBlock = 136;
constexpr uint64_t kQ5kBlock = 176;
constexpr uint64_t kQ6kBlock = 210;
constexpr uint64_t kBlockElems = 256;
constexpr uint64_t kExpertElems = 2048ull * 512ull;   // one matrix of an expert

uint64_t matrix_bytes(uint64_t type_block_bytes) { return kExpertElems / kBlockElems * type_block_bytes; }

constexpr uint64_t kTail = 256;   // runtime.hpp: the zero bytes behind every matrix a kernel may read past

uint64_t gcd(uint64_t a, uint64_t b) {
    while (b != 0) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}
uint64_t lcm(uint64_t a, uint64_t b) { return a / gcd(a, b) * b; }

// experts_fill.cpp: unit = lcm(lcm(lcm(type_size(gu), type_size(u)), type_size(d)), 16)  (ebd4158aee)
uint64_t slot_unit(uint64_t gu, uint64_t u, uint64_t d) { return lcm(lcm(lcm(gu, u), d), 16ull); }

uint64_t slot_stride(uint64_t raw_expert_bytes, uint64_t unit) {
    return (raw_expert_bytes + kTail + unit - 1) / unit * unit;
}

// ---- the two policies, as pure functions of a layer table --------------------------------------------

struct LayerRow {
    uint64_t slot_bytes;
    int experts;
};

// Per layer: every candidate carries its own layer's stride.  Greedy in the given order, which is what the
// fill's value order does when every layer's experts rank alike.
uint64_t slots_per_layer(const std::vector<LayerRow>& table, uint64_t budget) {
    uint64_t room = budget, n = 0;
    for (const LayerRow& L : table)
        for (int e = 0; e < L.experts; ++e) {
            if (L.slot_bytes > room) continue;   // a smaller slot of another layer may still fit
            room -= L.slot_bytes;
            ++n;
        }
    return n;
}

// Uniform: every slot is `blob`.  This is the max-blob (and, with the mean in `blob`, the mean-blob) policy.
uint64_t slots_uniform(uint64_t budget, uint64_t blob) { return blob ? budget / blob : 0; }

uint64_t bytes_per_layer(const std::vector<LayerRow>& table) {
    uint64_t all = 0;
    for (const LayerRow& L : table) all += L.slot_bytes * (uint64_t) L.experts;
    return all;
}

std::string read_source(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

int main() {
    // The two slot classes MODEL.md's UD-Q4_K_M table produces.
    const uint64_t gate_up = matrix_bytes(kIq4xsBlock);   // 557,056 B each
    const uint64_t down_k = matrix_bytes(kQ5kBlock);      // 720,896 B
    check(gate_up == 557056, "IQ4_XS gate/up is 557,056 bytes an expert");
    check(down_k == 720896, "Q5_K down is 720,896 bytes an expert");

    const uint64_t trunk_raw = 2 * gate_up + down_k;             // 1,835,008 B = 1.75 MiB
    const uint64_t mtp_raw = 3 * down_k;                         // 2,162,688 B = 2.0625 MiB (block 40 is Q5_K)
    const uint64_t trunk_unit = slot_unit(kIq4xsBlock, kIq4xsBlock, kQ5kBlock);   // 2,992
    const uint64_t mtp_unit = slot_unit(kQ5kBlock, kQ5kBlock, kQ5kBlock);         // 176
    const uint64_t trunk_slot = slot_stride(trunk_raw, trunk_unit);
    const uint64_t mtp_slot = slot_stride(mtp_raw, mtp_unit);

    check(trunk_raw == 1835008, "a trunk expert is 1.75 MiB of file bytes");
    check(mtp_raw == 2162688, "block 40's expert is 2.0625 MiB of file bytes");
    check(trunk_unit == 2992, "the trunk layer's slot unit is lcm(136,176,16) = 2,992");
    check(mtp_unit == 176, "block 40's slot unit is lcm(176,176,176,16) = 176");
    check(trunk_slot == 1837088, "a trunk slot is 1,837,088 bytes with kTail and rounding");
    check(mtp_slot == 2163040, "a block-40 slot is 2,163,040 bytes with kTail and rounding");

    // Alignment law (ebd4158aee, Strata 2026-12-06): the unit floor is 16 B, so every slot stride is a
    // multiple of 16 and the 16-byte cp.async/mul_at/gather copies are legal on every slot.  For this
    // file raising the floor from 8 rounded nothing (both units were already multiples of 16).
    check(trunk_slot % 16 == 0, "trunk slots are 16-byte aligned");
    check(mtp_slot % 16 == 0, "block-40 slots are 16-byte aligned");
    check(trunk_unit % 16 == 0 && mtp_unit % 16 == 0, "both slot units are multiples of 16 for this file");

    // ---- a Q6_K-mixed layer, the latent case TODO D4 named ----------------------------------------------
    // A staged expert's gate|up region has the same shape as a slot (gate and up back to back, the downs
    // after them), so its stride (weights.cpp `L.gu_step`) takes the same 16-byte floor.  Q6_K + IQ4_XS lcm
    // to 14,280: a multiple of 8 and not of 16, so an 8-byte floor leaves every other staged expert 8 bytes
    // off the 16-byte copies (mul_at/cp.async).
    const uint64_t q6k_blocks = lcm(kQ6kBlock, kIq4xsBlock);
    const uint64_t q6k_unit = lcm(q6k_blocks, 16ull);
    check(q6k_blocks == 14280, "Q6_K and IQ4_XS blocks lcm to 14,280 bytes");
    check(q6k_blocks % 8 == 0 && q6k_blocks % 16 != 0, "14,280 is an 8-only multiple, not a multiple of 16");
    check(q6k_unit == 28560, "the 16-byte floor makes a Q6_K-mixed stride 28,560, not 14,280");
    check(q6k_unit % 16 == 0, "a Q6_K-mixed stride is 16-byte aligned");

    // 40 trunk layers (30 GDN + 10 QSA, the same expert tensors) and block 40.
    std::vector<LayerRow> trunk_first;   // 40 trunk layers, then block 40
    for (int i = 0; i < 40; ++i) trunk_first.push_back({trunk_slot, 256});
    trunk_first.push_back({mtp_slot, 256});
    std::vector<LayerRow> mtp_first;     // block 40 admitted first, then the trunk
    mtp_first.push_back({mtp_slot, 256});
    for (int i = 0; i < 40; ++i) mtp_first.push_back({trunk_slot, 256});

    const uint64_t budget = 2904ull << 20;   // 2,904 MiB, the measured cache

    // Uniform at the largest layer: the max-blob policy.
    const uint64_t uniform_max = slots_uniform(budget, mtp_slot);
    check(uniform_max == 1407, "max-blob uniform sizing yields 1,407 slots at 2,904 MiB");

    // Per layer, block 40 kept: 256 block-40 experts, then trunk experts into the room left.
    const uint64_t per_layer = slots_per_layer(mtp_first, budget);
    check(per_layer == 1612, "per-layer sizing yields 1,612 slots at 2,904 MiB (block 40 whole)");
    check(per_layer > uniform_max, "per-layer sizing holds more experts than max-blob uniform sizing");

    // The ceiling, if block 40 were left out: trunk slots only.
    const uint64_t ceiling = slots_per_layer(trunk_first, budget);
    check(ceiling == 1657, "trunk-only per-layer sizing yields 1,657 slots at 2,904 MiB");
    check(ceiling > per_layer, "the ceiling is the trunk-only fill");

    // The control arm: a uniform slot at the mean the run reported (2,904 MiB / 1,553 slots) reproduces
    // today's number exactly.  1,553 is therefore a mean-slot count, between the max (1,407) and the
    // per-layer ceiling (1,657) - not a max and not our per-layer total.
    const uint64_t mean_blob = budget / 1553;
    check(slots_uniform(budget, mean_blob) == 1553, "the mean-slot control reproduces today's 1,553 exactly");
    check(1553 > uniform_max && 1553 < ceiling, "today's 1,553 sits between the max and the per-layer ceiling");

    // Whole-model arithmetic: per layer against one blob for every slot.
    const uint64_t all_per_layer = bytes_per_layer(trunk_first);
    const uint64_t all_uniform = (uint64_t) trunk_first.size() * 256ull * mtp_slot;
    check(all_per_layer == 19365519360ull, "every slot, per layer, is 19,365,519,360 bytes");
    check(all_uniform == 22703267840ull, "every slot at the max blob is 22,703,267,840 bytes");
    check(all_uniform > all_per_layer + (3ull << 30), "per-layer sizing saves more than 3 GiB over the model");

    // ---- the source this test protects ---------------------------------------------------------------
    // The shadow of the tests/engines/qwen4/host folder: four parents up is dev/.
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string fill = read_source(dev + "/src/hyper/arch/qwen4/runtime/engine/load/experts_fill.cpp");
    const std::string wg = read_source(dev + "/src/hyper/arch/qwen4/runtime/engine/load/weights.cpp");
    const std::string rt = read_source(dev + "/src/hyper/arch/qwen4/runtime/runtime.hpp");

    check(!fill.empty(), "experts_fill.cpp was read");
    check(fill.find("const size_t bytes = (L.gu2() + L.d_bytes + kTail + unit - 1) / unit * unit;") !=
              std::string::npos,
          "source: a slot is its own layer's bytes, not one blob");
    check(fill.find("L.slot_bytes = bytes;") != std::string::npos, "source: the layer keeps its own slot stride");
    check(fill.find("room -= c.bytes;") != std::string::npos,
          "source: the fill spends each candidate's own bytes, so a smaller layer's slot still fits");
    check(fill.find("size_t(16)") != std::string::npos, "source: the slot unit's alignment floor is 16 bytes");
    check(!rt.empty() && rt.find("constexpr size_t kTail = 256;") != std::string::npos,
          "source: kTail is 256, the constant this test's arithmetic pins");

    // The staged stride itself: the Q6_K-mixed step must take 16, not the 8-only 14,280 the TODO named.
    check(!wg.empty(), "weights.cpp was read");
    const size_t step_at = wg.find("L.gu_step = L.gu2();");
    const std::string step_src = step_at == std::string::npos ? std::string() : wg.substr(step_at, 700);
    check(!step_src.empty(), "source: a mixed layer's staging step is where the stride is rounded");
    check(step_src.find("size_t(16)") != std::string::npos,
          "source: the mixed staging step takes the 16-byte floor");
    check(step_src.find("size_t(8))") == std::string::npos,
          "source: the mixed staging step is not an 8-only multiple");

    std::printf("cache_slot_size_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
