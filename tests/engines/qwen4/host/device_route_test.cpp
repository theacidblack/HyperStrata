// tests/engines/qwen4/host/device_route_test.cpp - Qwen4's device-side grouped MoE lane.
//
// The decode pass used to fence every MoE layer on the router's scores, read the ids on the host, and only then
// decide what ran where.  HYPER_QWEN4_DEVICE_ROUTE makes the grouped lane the compiled default: a layer whose every
// expert has a VRAM slot keeps its picks and weights on the card (route_card()), dispatches the layer from the
// card's own slot table (moe_card()), and sums there (moe_sum()).  The resident/missing split is the slot table's,
// decided by card_route_layer() on the card, so no id is copied back to decide it.  A layer one slot short keeps
// today's host route and its fence, and =0 restores that host path byte for byte.
//
// Host only: the engine sources are read as text.  No card, no driver, no model.  Fails when the device lane stops
// being the default, when the fallback or its flag is removed, when the card path starts copying ids back inside
// the pass, or when moe_sum()'s accumulation order changes.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    // The sources are CRLF; the markers below are LF, so normalize once here.
    const std::string s = ss.str();
    out.clear();
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') continue;
        out.push_back(s[i]);
    }
    return true;
}

bool has(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

int count_of(const std::string& text, const std::string& what) {
    int n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

// From a definition marker to the end marker; empty when either is missing.
std::string span(const std::string& text, const std::string& start, const std::string& end) {
    const size_t a = text.find(start);
    if (a == std::string::npos) return {};
    const size_t b = text.find(end, a + start.size());
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

}  // namespace

int main() {
    std::printf("device_route_test\n");
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path eng = dev / "src/hyper/arch/qwen4";

    std::string moe, graphs, kernels, defaults;
    check(read_file(eng / "runtime/engine/experts/moe.cpp", moe), "moe.cpp is readable");
    check(read_file(eng / "runtime/engine/graphs.cpp", graphs), "graphs.cpp is readable");
    check(read_file(eng / "kernels/misc/kernels.cu", kernels), "kernels.cu is readable");
    check(read_file(eng / "runtime/cli/defaults.hpp", defaults), "defaults.hpp is readable");
    if (moe.empty() || graphs.empty() || kernels.empty() || defaults.empty()) {
        std::printf("device_route_test: %d checks, %d FAIL\n", g_checks, g_fail);
        return 1;
    }

    // 1. The compiled default and the one flag that restores the host path.
    check(has(defaults, "kEnvDeviceRouteDefault = true;"),
          "kEnvDeviceRouteDefault is one bool constant, on, in runtime/cli/defaults.hpp");
    check(has(moe, "HYPER_QWEN4_DEVICE_ROUTE"), "the lane reads HYPER_QWEN4_DEVICE_ROUTE");
    check(has(moe, "v[0] == '0' && v[1] == '\\0'"), "=0 is the exact off form");
    check(has(moe, "return cli::kEnvDeviceRouteDefault;"), "unset returns the shared compiled default");
    check(has(moe, "bool device_route_arm()") && has(moe, "static const bool on = []"),
          "the arm is read once through one function");
    check(has(moe, "bool card_route_arm() { return device_route_arm() || legacy_card_route(); }"),
          "card_route_arm() is the device lane, with the old explicit flag as an alias");

    // 2. The decode loop hands a layer whose slots are all full to the card lane; the rest keep the host route.
    check(has(graphs, "const bool card = n < kStageRows && card_moe(n);"),
          "a few-token call asks card_moe() before its layer loop");
    check(has(graphs, "else if (card && moe_card(L, il, R))"),
          "a step's layer takes moe_card() when the lane may route it");
    check(has(graphs, "else if (!on_card(il, n, (size_t) n - 1) && moe(L, il, n)) moe_add(n);"),
          "a layer the lane cannot take falls back to moe() and its fence");
    check(has(moe, "const bool arm = card_route_arm();"),
          "card_moe() reads the device lane's arm");
    check(has(moe, "(!all_cached() && !arm)"),
          "card_moe()'s old all_cached() gate is the arm-off path, byte for byte");
    check(has(moe, "qwen4::card_route_layer(card_route_arm(), n_expert_, L.slot.data(), n, n_used_,"),
          "moe_card() asks the slot-table rule before it launches anything");

    // 3. The device path dispatches from the slot table and sums on the card; the host gets no id inside the pass.
    // HYPER_QWEN4_GRAPH_SPLIT: the body lives in moe_card_pre(), the host half in moe_card_plan(), and today's
    // whole function stays as moe_card_eager() (the fallback) byte for byte.
    check(has(moe, "bool Engine::moe_card_eager(Layer& L, int il, int n) {"),
          "today's moe_card() is retained as the eager fallback");
    const std::string plan = span(moe, "Engine::CardCut Engine::moe_card_plan(", "\n}\n");
    check(!plan.empty(), "moe_card_plan() is found");
    check(has(plan, "qwen4::mixed_route_layer(true, d_slots_ != nullptr, n_expert_, n, n_used_,"),
          "moe_card_plan() asks the mixed gate");
    const std::string c = span(moe, "void Engine::moe_card_pre(", "\n}\n");
    check(!c.empty(), "moe_card_pre() is found");
    check(has(c, "const void* const* table = d_slots_ + (size_t) il * n_expert_;"),
          "moe_card_pre() reads each pick from the card's slot table");
    check(has(c, "kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_"),
          "the layer's card work is dispatched from the card's ids");
    check(has(c, "moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_)"),
          "a card-routed layer is summed on the card, weights from d_wts_");
    check(!has(c, "cudaMemcpy(h_rl_") && !has(c, "cudaEventSynchronize"),
          "the captured pre body takes no fence and reads no router scores on the host");
    const std::string disp = span(moe, "bool Engine::moe_card(Layer& L, int il, int n) {", "\n}\n");
    check(!disp.empty(), "moe_card() is found");
    check(count_of(disp, "h_card_ids_") == 2 && has(disp, "if (card_learn_now_ && h_card_ids_ && !recording_)"),
          "the only id copy back is the learn window, never the routing decision");

    // 4. The fallback is the host route and its fence, kept whole for a layer the lane cannot take.
    const std::string m = span(moe, "bool Engine::moe(Layer& L, int il, int n", "void Engine::moe_add(");
    check(!m.empty(), "moe() is found");
    check(has(m, "const auto fence = [&]()") && has(m, "static const bool router_spin"),
          "moe() keeps its fence, with the spin control arm");
    check(has(m, "const float* scores = h_rl_ + (size_t) (at + t) * n_expert_;") &&
              has(m, "route(il, opt_.cache_bias > 0.f ? biased(L, scores) : scores,"),
          "moe() keeps the host route that reads the ids from h_rl_");
    check(has(m, "cached[n_cached++] = {s, we, at + t, (int) e};") &&
              has(m, "host[n_host++] = {L.exp_gate + e * L.gu_stride"),
          "the fallback keeps both the resident and the CPU expert entries, unchanged");

    // 5. The sum order is moe_sum()'s: per token, k ascending, then one add onto the layer's row.
    check(has(kernels, "for (int k = 0; k < n_used; ++k) s += w[first + k] * x[(first + k) * n + i];"),
          "moe_sum() accumulates the picks in ascending place order");
    check(has(kernels, "acc[size_t(blockIdx.y) * n + i] += s;"),
          "moe_sum() adds the token's sum once onto the row (the shared expert stays in it)");
    check(count_of(moe, "moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_)") == 2,
          "two call sites: the split's pre body and the retained eager fallback, one each");

    if (g_fail) {
        std::printf("device_route_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("device_route_test: %d checks, all passed\n", g_checks);
    return 0;
}
