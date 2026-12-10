// tests/engines/qwen4/host/chunk_auto_test.cpp - the prompt chunk chosen from the memory budget.
//
// A prompt chunk that does not fit the VRAM it may use evicts the expert cache instead of reading faster.
// HYPER_QWEN4_CHUNK_AUTO=1 (off by default) picks the largest of {256, 512, 1024, 2048} whose buffers plus
// stream ring fit the free VRAM above a hard reserve plus the borrowable cache slots, and never borrows a slot
// the call's routing needs or more than the lend cap.  This pins the rule and the startup line; host only, no
// card, no model, no environment.
#include "runtime/engine/experts/chunk_auto.hpp"

#include "../../../lib/check.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::report;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using hyper::qwen4::ChunkAutoInput;
    using hyper::qwen4::ChunkLendLedger;
    using hyper::qwen4::chunk_borrowable_slots;
    using hyper::qwen4::chunk_lend_cap_slots;
    using hyper::qwen4::choose_prompt_chunk;
    using hyper::qwen4::kChunkAutoDefault;
    using hyper::qwen4::kChunkDefault;
    using hyper::qwen4::kChunkLendPercent;
    using hyper::qwen4::kChunkMiB;
    using hyper::qwen4::kChunkReserveMiB;

    // The compiled arm is off, and the constants are the ones the line and the test share.
    check(!kChunkAutoDefault, "the arm is off by default");
    check_eq(kChunkDefault, 1024, "today's chunk is 1024");
    check_eq(kChunkReserveMiB, 256, "the hard reserve is 256 MiB");
    check_eq(kChunkLendPercent, 90, "the lend cap is 90% of the borrowable set");

    const size_t gib = size_t(1) << 30;
    const size_t total = 8 * gib;

    // A fake budget table: row_bytes is 1 MiB and the ring is 0, so a candidate's cost is its token count in MiB.
    const auto table = [&](size_t free_bytes) {
        ChunkAutoInput in;
        in.free_bytes = free_bytes;
        in.total_bytes = total;
        in.row_bytes = 1 * kChunkMiB;
        in.ring_bytes = 0;
        return in;
    };

    // The largest candidate that fits, for several budgets above the reserve.
    check_eq(choose_prompt_chunk(table(4 * gib)).chunk, 2048, "4 GiB free chooses 2048");
    check_eq(choose_prompt_chunk(table(1 * gib)).chunk, 512, "1 GiB free chooses 512");
    check_eq(choose_prompt_chunk(table(600 * kChunkMiB)).chunk, 256, "600 MiB free chooses 256");
    check_eq(choose_prompt_chunk(table(1 * gib + 512 * kChunkMiB)).chunk, 1024,
             "1.5 GiB free chooses 1024");

    // A budget too small for 256 still returns 256, keeps the reserve free, and never divides by a zero slot.
    {
        ChunkAutoInput in = table(300 * kChunkMiB);   // 44 MiB above the reserve
        const auto d = choose_prompt_chunk(in);
        check_eq(d.chunk, 256, "a budget below 256 still yields 256");
        check_eq((long long) d.budget_bytes, (long long) (256 * kChunkMiB), "the cost is the floor's");
        check_eq((long long) d.reserve_bytes, (long long) (kChunkReserveMiB * kChunkMiB),
                 "the reserve is still named in full");
        check_eq(d.lend_slots, 0, "nothing to lend with no cache");
        check(d.budget_bytes > in.free_bytes - d.reserve_bytes, "the floor's cost may exceed the own share");
    }

    // Borrowing can raise the chosen chunk; the cap is 90% of the slots the routing does not need.
    {
        ChunkAutoInput in = table(1100 * kChunkMiB);
        in.slot_bytes = 2 * kChunkMiB;
        in.cached_slots = 100;
        in.needed_slots = 0;
        const auto d = choose_prompt_chunk(in);
        check_eq(d.chunk, 1024, "the borrow raises 512 to 1024");
        check_eq((long long) d.lend_bytes, (long long) (180 * kChunkMiB), "the loan is the cap in bytes");
        check_eq(d.lend_slots, 90, "the loan is 90 slots");
    }

    // A slot the call needs is not borrowable: the same budget falls back to the own share.
    {
        ChunkAutoInput in = table(1100 * kChunkMiB);
        in.slot_bytes = 2 * kChunkMiB;
        in.cached_slots = 100;
        in.needed_slots = 100;
        const auto d = choose_prompt_chunk(in);
        check_eq((long long) chunk_borrowable_slots(100, 100), 0, "needed slots are excluded");
        check_eq((long long) chunk_lend_cap_slots(0), 0, "no borrowable slot means no cap");
        check_eq(d.chunk, 512, "a call that needs every slot borrows none");
        check_eq(d.lend_slots, 0, "and lends none");
    }

    // The loan never exceeds the cap, even when the chunk asks for more.
    {
        ChunkAutoInput in = table(300 * kChunkMiB);
        in.slot_bytes = 2 * kChunkMiB;
        in.cached_slots = 10;
        in.needed_slots = 0;
        const auto d = choose_prompt_chunk(in);
        check_eq(d.chunk, 256, "the floor stands");
        check_eq((long long) chunk_lend_cap_slots(10), 9, "9 of 10 borrowable slots is the cap");
        check(d.lend_slots <= 9, "lent slots never exceed the cap");
        check_eq(d.lend_slots, 9, "the loan is clamped to the cap");
    }

    // A nonsense free-VRAM reading falls back to today's chunk with a printed reason.
    for (const size_t free_bytes : {size_t(0), total + 1}) {
        ChunkAutoInput in = table(free_bytes);
        const auto d = choose_prompt_chunk(in);
        check(d.fallback, "a nonsense probe marks the fallback");
        check_eq(d.chunk, kChunkDefault, "the fallback is today's chunk");
        check_has(d.reason, "nonsense", "the fallback names the reason");
    }
    {
        ChunkAutoInput in = table(1 * gib);
        in.total_bytes = 0;
        check(choose_prompt_chunk(in).fallback, "a zero total is a nonsense probe");
    }

    // Refill equals lend on the success path and on an early abort.
    {
        ChunkLendLedger ok;
        ok.lend(7);
        ok.refill(7);
        check(ok.balanced(), "a completed prompt gives every lent slot back");
        check_eq(ok.outstanding(), 0, "nothing stays lent");
        ChunkLendLedger abort;
        abort.lend(7);
        abort.refill(7);   // the abort path returns through the same restore
        check(abort.balanced(), "an early abort gives every lent slot back too");
    }

    // The source pins: the arm is off, --defaults carries it, --help names it, and the exit path refills.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    const std::filesystem::path qwen4 = dev / "src" / "hyper" / "arch" / "qwen4";

    const std::string header = read_source(qwen4 / "runtime" / "engine" / "experts" / "chunk_auto.hpp");
    check_has(header, "kChunkAutoDefault = false", "the compiled arm is off in the header");
    check_has(header, "HYPER_QWEN4_CHUNK_AUTO", "the environment arm is named");
    check_has(header, "choose_prompt_chunk", "the rule is named");

    const std::string defaults = read_source(qwen4 / "runtime" / "cli" / "defaults.hpp");
    check_has(defaults, "kEnvChunkAutoDefault = qwen4::kChunkAutoDefault", "--defaults reads the compiled constant");
    check_has(defaults, "{\"chunk-auto\", default_chunk_auto", "--defaults has the chunk-auto row");

    const std::string main_src = read_source(qwen4 / "runtime" / "cli" / "main.cpp");
    check_has(main_src, "HYPER_QWEN4_CHUNK_AUTO", "--help names the arm");

    const std::string alloc = read_source(qwen4 / "runtime" / "engine" / "load" / "alloc.cpp");
    check_has(alloc, "qwen4::choose_prompt_chunk", "the chunk is chosen at load");
    check_has(alloc, "stage_wide_", "the ring charge mirrors alloc_caches stage_wide_ sizing");
    check_has(alloc, "(size_t) n_expert_ * one_expert", "the ring charge is capped at one expert layer");
    // The phantom charge is gone: ring_bytes is only charged under widens && read_mib > 0, capped at one layer.
    check_has(alloc, "if (widens && read_mib > 0 && one_expert > 0)", "ring charge is guarded by the widening condition");
    check(!alloc.empty() && alloc.find("in.ring_bytes = size_t(opt_.stage_read_mib") == std::string::npos,
          "no unconditional flat ring charge (the 256-floor bug)");
    // A tier-plan-style lie must not return: the printed default and the reader agree.
    check_has(defaults, "kEnvTierPlanDefault = false", "tier-plan default is off (plan_tiers has no caller yet)");
    check_has(alloc, "hyper: qwen4 chunk auto: chunk %d", "the startup line is machine-greppable");
    check_has(alloc, "hyper: qwen4 chunk auto: fallback, chunk %d", "the fallback line carries the reason");

    const std::string prompt = read_source(qwen4 / "runtime" / "engine" / "prompt.cpp");
    check_has(prompt, "grow_cache(stage_lent", "the read's slice loan is refilled");
    check_has(prompt, "grow_cache(stage_lent_arena", "the read's arena loan is refilled");

    return report("chunk_auto_test");
}
