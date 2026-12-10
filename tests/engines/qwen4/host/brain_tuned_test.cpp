// dev/tests/engines/qwen4/host/brain_tuned_test.cpp - the HYPER_QWEN4_BRAIN_TUNED set, pinned per field.
//
// What this pins.  One arm, read once, compiled default OFF (experts/brain/brain_tuned.hpp), carries
// three tuned values beside the constants they replace:
//   adapt_every                256 -> 64     (Weights::adapt_every, tiers.hpp)
//   prec_hi                    0.8f -> 0.7f  (Conductor live-depth rise, conductor.cpp)
//   schedule_safety_fraction   0.10 -> 0.05  (Scheduler::safety_fraction_, runtime/net_load/schedule.hpp)
// Off must return the old literal for every field, so reverting any one tuned value, the arm wiring,
// or a TUNING.md row fails here.  The safety and prec_hi effects are re-derived as pure arithmetic
// (the cache_slot_size_test way) and the three wiring sites are pinned in source, so this file links
// no engine translation unit and runs on a host with no card, no model and no sleep.
//
//   g++ -std=c++20 tests/engines/qwen4/host/brain_tuned_test.cpp -o brain_tuned_test
//   ./brain_tuned_test
//
// CMake target: none yet (registration is an orchestrator line in dev/CMakeLists.txt, not added here).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "experts/brain/brain_tuned.hpp"
#include "experts/brain/tiers.hpp"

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

std::string read_source(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// The scheduler Guess safety drop, re-derived (schedule.cpp plan()): a Guess whose earliest done
// (now + duration + safety * window) passes its deadline is dropped. Here now=0, window=10 ms,
// duration=9.2 ms: safety 0.10 drops (10.2 > 10), safety 0.05 keeps (9.7 < 10).
bool guess_kept(double duration_ms, double window_ms, double safety) {
    return duration_ms + safety * window_ms <= window_ms;
}

}  // namespace

int main() {
    // The arm is read once, on first use: clear it before anything in this process reads it, so the
    // compiled default (OFF) is what every off assertion below sees.
#ifdef _WIN32
    _putenv_s("HYPER_QWEN4_BRAIN_TUNED", "");
#else
    unsetenv("HYPER_QWEN4_BRAIN_TUNED");
#endif

    using hyper::expert_brain::Weights;
    using hyper::expert_brain::brain_tuned;
    using hyper::expert_brain::brain_tuned_on;
    using hyper::expert_brain::brain_tuned_on_for;
    using hyper::expert_brain::brain_tuned_values_for;

    // The arm's compiled default is OFF, for unset/empty and for every off word.
    check(!brain_tuned_on(), "HYPER_QWEN4_BRAIN_TUNED unset: arm is off (compiled default)");
    check(!brain_tuned_on_for(nullptr), "null env value is off");
    check(!brain_tuned_on_for(""), "empty env value is off");
    check(!brain_tuned_on_for("0"), "\"0\" is off");
    check(!brain_tuned_on_for("off"), "\"off\" is off");
    check(!brain_tuned_on_for("no"), "\"no\" is off");
    check(!brain_tuned_on_for("false"), "\"false\" is off");
    check(brain_tuned_on_for("1"), "\"1\" is on");
    check(brain_tuned_on_for("on"), "\"on\" is on");

    // Off returns the old literal for every tuned constant; on returns the tuned literal.
    const auto off = brain_tuned_values_for(false);
    check(off.adapt_every == 256, "off: adapt_every is the old 256");
    check(off.prec_hi == 0.8f, "off: prec_hi is the old 0.8f");
    check(off.schedule_safety_fraction == 0.10, "off: schedule_safety_fraction is the old 0.10");

    const auto on = brain_tuned_values_for(true);
    check(on.adapt_every == 64, "on: adapt_every is tuned to 64");
    check(on.prec_hi == 0.7f, "on: prec_hi is tuned to 0.7f");
    check(on.schedule_safety_fraction == 0.05, "on: schedule_safety_fraction is tuned to 0.05");

    // The live set in this process (arm unset above) is the off set, field for field.
    const auto& live = brain_tuned();
    check(live.adapt_every == 256, "live (arm off): adapt_every 256");
    check(live.prec_hi == 0.8f, "live (arm off): prec_hi 0.8f");
    check(live.schedule_safety_fraction == 0.10, "live (arm off): schedule_safety_fraction 0.10");

    // The wiring site in tiers.hpp: a default-constructed Weights carries the off value today.
    const Weights w;
    check(w.adapt_every == 256, "Weights{} (arm off): adapt_every 256 at the tiers.hpp site");

    // Tuned effects, re-derived: prec_hi 0.70 admits a rise at precision 0.75 where 0.80 did not;
    // the safety reserve keeps the 9.2 ms Guess in a 10 ms window where 0.10 dropped it.
    check(!(0.75f > off.prec_hi), "prec 0.75 does not rise the live depth at the old 0.8f");
    check(0.75f > on.prec_hi, "prec 0.75 rises the live depth at the tuned 0.7f");
    check(!guess_kept(9.2, 10.0, off.schedule_safety_fraction), "old safety 0.10 drops the 9.2/10 Guess");
    check(guess_kept(9.2, 10.0, on.schedule_safety_fraction), "tuned safety 0.05 keeps the 9.2/10 Guess");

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
    const std::string tuned = read_source(dev + "/src/hyper/arch/qwen4/experts/brain/brain_tuned.hpp");
    const std::string tiers = read_source(dev + "/src/hyper/arch/qwen4/experts/brain/tiers.hpp");
    const std::string conductor = read_source(dev + "/src/hyper/arch/qwen4/experts/brain/conductor.cpp");
    const std::string schedule = read_source(dev + "/src/hyper/arch/qwen4/runtime/net_load/schedule.hpp");
    const std::string tuning = read_source(dev + "/src/hyper/arch/qwen4/experts/brain/TUNING.md");

    check(!tuned.empty(), "brain_tuned.hpp was read");
    check(tuned.find("HYPER_QWEN4_BRAIN_TUNED") != std::string::npos, "source: the one arm is named once");
    check(tuned.find("static const bool on") != std::string::npos, "source: the arm is read once");
    check(tuned.find("int adapt_every = 256;") != std::string::npos, "source: off adapt_every literal 256");
    check(tuned.find("float prec_hi = 0.8f;") != std::string::npos, "source: off prec_hi literal 0.8f");
    check(tuned.find("double schedule_safety_fraction = 0.10;") != std::string::npos,
          "source: off schedule_safety_fraction literal 0.10");
    check(tuned.find("v.adapt_every = 64;") != std::string::npos, "source: tuned adapt_every literal 64");
    check(tuned.find("v.prec_hi = 0.7f;") != std::string::npos, "source: tuned prec_hi literal 0.7f");
    check(tuned.find("v.schedule_safety_fraction = 0.05;") != std::string::npos,
          "source: tuned schedule_safety_fraction literal 0.05");

    check(!tiers.empty() && tiers.find("int adapt_every = brain_tuned().adapt_every;") != std::string::npos,
          "source: tiers.hpp Weights reads brain_tuned().adapt_every");
    check(!conductor.empty() && conductor.find("prec > brain_tuned().prec_hi") != std::string::npos,
          "source: conductor.cpp live-depth rise reads brain_tuned().prec_hi");
    check(!schedule.empty() &&
              schedule.find("hyper::expert_brain::brain_tuned().schedule_safety_fraction") != std::string::npos,
          "source: schedule.hpp safety default reads brain_tuned().schedule_safety_fraction");

    // TUNING.md names every constant it tunes, by the field name the code reads.
    check(!tuning.empty(), "TUNING.md was read");
    check(tuning.find("adapt_every") != std::string::npos, "TUNING.md names adapt_every");
    check(tuning.find("prec_hi") != std::string::npos, "TUNING.md names prec_hi");
    check(tuning.find("schedule_safety_fraction") != std::string::npos,
          "TUNING.md names schedule_safety_fraction");
    check(tuning.find("HYPER_QWEN4_BRAIN_TUNED") != std::string::npos, "TUNING.md names the arm");

    std::printf("brain_tuned_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
