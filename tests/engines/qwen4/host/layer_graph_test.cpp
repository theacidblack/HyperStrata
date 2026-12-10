// tests/engines/qwen4/host/layer_graph_test.cpp - a decode layer's groups are recorded one by one, and every
// case a recording cannot carry keeps the submission it had.
//
// The whole-pass graph (graphs.cpp, run()) needs every layer's experts wholly in VRAM (L.card == 1 for all of
// them), which the 8 GB cache never reaches; a step therefore launches a head, a shared expert, a card's
// experts and a tail as four groups.  HYPER_QWEN4_LAYER_GRAPH and its folded one-recording-a-layer path are
// gone from graphs.cpp (removed by 2026-12-10; step() at graphs.cpp:845-937 today): what remains is the
// per-group `replayed` launcher (graphs.cpp:846-850), recording a head, a shared expert, the card experts or
// a tail once per slot and replaying it with one launch.  Each recording's body is its single device call, so
// no host value from the recorded token is replayed; the routing is written on the card.
//
// The one-call head of HYPER_QWEN4_BATCH_HEADS is the second kind of recording since S2 (design
// RAW/ref/qwen4-upstream-2026-12-10/verify-window-graph-design.md): keyed in Layer::rows_heads by its row list
// and band, recorded once and replayed, and only where the per-row head's capture law already allowed a
// recording.  A step whose rows carry a snapshot, a layer that is not fixed, or an unarmed/QSA!=2 run keeps the
// eager head this test pinned before.
//
// Host only: the engine source is read as text.  No card, no driver, no model.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool has(const std::string& text, const std::string& what) {
    return text.find(what) != std::string::npos;
}

// The body of a function, from its definition to `end`; empty when either marker is missing.
std::string body(const std::string& text, const std::string& start, const std::string& end) {
    const size_t a = text.find(start);
    if (a == std::string::npos) return {};
    const size_t b = text.find(end, a + start.size());
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

int count_of(const std::string& text, const std::string& what) {
    int n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

// `after` appears somewhere past `before` in `text`.
bool ordered(const std::string& text, const std::string& before, const std::string& after) {
    const size_t a = text.find(before);
    if (a == std::string::npos) return false;
    return text.find(after, a + before.size()) != std::string::npos;
}

}  // namespace

int main() {
    std::printf("layer_graph_test\n");
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path engine_dir = dev / "src/hyper/arch/qwen4/runtime/engine";

    std::string graphs, defaults, load, kernels_cu, qwen4hpp, enginehpp, kv, gdnhpp, gdncu, blockcpp;
    std::string moe, probehpp;
    check(read_file(engine_dir / "kv.cpp", kv), "kv.cpp is readable");
    check(read_file(engine_dir / "graphs.cpp", graphs), "graphs.cpp is readable");
    check(read_file(dev / "src/hyper/arch/qwen4/runtime/cli/defaults.hpp", defaults), "defaults.hpp is readable");
    check(read_file(engine_dir / "load.cpp", load), "load.cpp is readable");
    check(read_file(dev / "src/hyper/arch/qwen4/kernels/misc/kernels.cu", kernels_cu), "kernels.cu is readable");
    check(read_file(dev / "src/hyper/arch/qwen4/qwen4.hpp", qwen4hpp), "qwen4.hpp is readable");
    check(read_file(dev / "src/hyper/arch/qwen4/runtime/engine.hpp", enginehpp), "engine.hpp is readable");
    check(read_file(dev / "src/hyper/arch/qwen4/gdn/qwen4_gdn.hpp", gdnhpp), "qwen4_gdn.hpp is readable");
    check(read_file(dev / "src/hyper/arch/qwen4/gdn/qwen4_gdn.cu", gdncu), "qwen4_gdn.cu is readable");
    check(read_file(dev / "src/hyper/arch/qwen4/model/block.cpp", blockcpp), "block.cpp is readable");
    check(read_file(engine_dir / "experts/moe.cpp", moe), "moe.cpp is readable");
    check(read_file(engine_dir / "capture_probe.hpp", probehpp), "capture_probe.hpp is readable");
    if (graphs.empty() || defaults.empty() || load.empty() || kernels_cu.empty() || qwen4hpp.empty() ||
        enginehpp.empty() || kv.empty() || gdnhpp.empty() || gdncu.empty() || blockcpp.empty() || moe.empty() ||
        probehpp.empty()) {
        std::printf("layer_graph_test: %d checks, %d FAIL\n", g_checks, g_fail);
        return 1;
    }

    // The arm is gone (2026-12-10): graphs.cpp contains neither its env name nor its reader nor the shared
    // default's return.  step()'s recording gate is pinned with the fallbacks below (graphs.cpp:845 today).
    check(!has(graphs, "HYPER_QWEN4_LAYER_GRAPH") && !has(graphs, "layer_graph_on()"),
          "HYPER_QWEN4_LAYER_GRAPH and layer_graph_on() are gone from graphs.cpp");
    check(!has(graphs, "kEnvLayerGraphDefault"), "graphs.cpp no longer takes the layer-graph compiled default");

    const std::string step = body(graphs,
                                  "void Engine::step(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {",
                                  "void Engine::eval(const int32_t* tokens, int n, bool want_logits) {");
    check(!step.empty(), "step() is found");

    // Per group, one recording: the group's own slot vector, recorded once, launched from then on.  The
    // folded whole-layer launcher and its replayed_row map are gone from step() (graphs.cpp:846-850 today).
    check(has(step, "const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {"),
          "a group graph is kept in the group's own slot vector, keyed by slot");
    check(has(step, "if (!made[key]) made[key] = record(work);"), "a group's recording is captured once");
    check(has(step, "ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), \"layer graph\");"),
          "and replayed with one launch after that");
    check(count_of(step, "\"layer graph\"") == 2,
          "the per-group launcher and the batched head's replay are the only layer-graph launches step() names");
    check(!has(step, "replayed_row"), "replayed_row is gone from step()");

    // The four groups are separate recordings, issued in the order the published path runs them.
    check(ordered(step, "replayed(L.heads, head, [&] { layer_head(L, il, 1); })",
                         "replayed(L.shared, rec, [&] { moe_shared(L, il, R); })"),
          "the head group is issued before the shared expert's");
    check(ordered(step, "moe_shared(L, il, R);", "moe_card(L, il, R);"),
          "the card's routed experts follow the shared expert");
    check(ordered(step, "moe_card(L, il, R);", "layer_tail(L, il, R);"),
          "the tail closes the layer");

    // The head slot names the head's room band and the row, so a graph is never replayed for a position the
    // head was not sized for; the sequence itself is bound with use() and shift_rows(i) before the recording,
    // not carried in a map key (graphs.cpp:894-906 today).
    check(has(step, "const size_t head = (size_t) head_key(il, 1) * recs + 3 * wn + (size_t) i;"),
          "the head slot carries the head's room band and the row");
    check(ordered(step, "shift_rows(i);", "replayed(L.heads, head, [&] { layer_head(L, il, 1); })"),
          "the row's sequence is bound and shifted before its head is recorded");
    check(!has(step, "replayed(L.rows_heads"), "the batched head's slot is not filled through the per-group launcher");

    // S2: the batched one-call head (HYPER_QWEN4_BATCH_HEADS) is a recording of its own, keyed in the layer's
    // rows_heads map, and only where the per-row head's capture law already allowed one.  Its four gates are
    // pinned by their cause: the arm is step()'s batch_heads() branch, that branch is QSA=2 only, the record needs
    // replay() && L.fixed, and no row may carry a snapshot.
    const std::string batched = body(step, "if (batch_heads() && R > 1 && !s4b_cross) {", "// One row at a time");
    check(!batched.empty(), "the one-call head's branch is found");
    check(has(batched, "bool rows_capture = replay && L.fixed && !recording_;"),
          "the batched head records only under the per-row head's own law (replay, a fixed layer, no capture in one)");
    check(has(batched, "for (int i = 0; i < R && rows_capture; ++i) {") &&
              has(batched, "rows_capture = rsnap[(size_t) i] == nullptr;"),
          "any row carrying a snapshot keeps the head eager (design S2's first cut)");
    check(has(batched, "key.push_back(R);") && has(batched, "key.push_back(s4b ? (int) (uint32_t) h_rowtab_[(size_t) i].seq : rseq[(size_t) i]);") &&
              has(batched, "key.push_back(head_key(il, R));") && has(batched, "key.push_back(0);"),
          "the key is {R, sequence, head_key(il, R), snap id} a row, the shape rows_band() reads");
    // S2/S4: with the S4 gate on (arm and the device row table live, mirroring S4a's armed read) the row key
    // also carries the published snap words, so a snap change forces recapture instead of replaying a head
    // whose GDN read the old snap from the device table.  Gate off is today's key, byte for byte.
    check(has(batched, "const bool snap_key = qwen4::graph_split::armed() && d_rowtab_ != nullptr && h_rowtab_ != nullptr;"),
          "S2's snap-key gate mirrors S4a's armed read: the arm on and the device row table live");
    check(ordered(batched, "key.push_back(0);", "key.push_back((int) (uint32_t) h_rowtab_[(size_t) i].snap);") &&
              ordered(batched, "key.push_back((int) (uint32_t) h_rowtab_[(size_t) i].snap);",
                      "key.push_back((int) (uint32_t) h_rowtab_[(size_t) i].packed);"),
          "under the gate the key appends the row's published snap word2 (offset) and word3 (bit|seq)");
    check(has(batched, "if (snap_key) {") &&
              has(batched, "key.push_back(0);   // the snap id: a row carrying one never reaches the slot"),
          "gate off keeps today's row key - seq, head_key and the single 0 snap id - byte for byte");
    check(has(batched, "void*& made = L.rows_heads[key];") &&
              has(batched, "if (!made) made = record([&] { layer_head(L, il, R); });"),
          "the one-call head is recorded once into the layer's rows_heads slot");
    check(has(batched, "ck(cudaGraphLaunch((cudaGraphExec_t) made, cs(st_)), \"layer graph\");"),
          "and replayed from that slot with one launch");
    check(ordered(batched, "bool rows_capture = replay && L.fixed && !recording_;",
                  "void*& made = L.rows_heads[key];"),
          "the gate decides before the slot is recorded");
    check(has(batched, "eager_head();"), "every refused case runs today's eager batched head");
    check(count_of(step, "L.rows_heads") == 1, "only the one-call head keys a rows_heads recording in step()");
    const std::string per_row =
        body(step, "// One row at a time, each with its own sequence bound", "if (!L.moe) continue;");
    check(!per_row.empty() && !has(per_row, "rows_heads"),
          "the per-row path keeps its L.heads slots and keys no rows_heads recording");
    // QSA!=2, the arm off and a one-row step never reach the branch at all: batch_heads() is the arm's own gate.
    const std::string bh = body(qwen4hpp, "inline bool Qwen4::batch_heads() const", "// The raw indexer bytes");
    check(has(bh, "if (!arm || qsa_mode_ != 2) return false;"),
          "the one-call head exists only under HYPER_QWEN4_QSA=2, so its recording does too");
    check(has(bh, "if (qwen4::Profile::get().decode_armed()) return false;"),
          "an armed decode profile keeps the one-call head off, so nothing records while its events are illegal");

    // Nothing host-side from the recorded token is inside a recording: each group's body is its single device
    // call, closed by the lambda's own `});`, so no copy or wait can hide inside it.
    check(has(step, "replayed(L.heads, head, [&] { layer_head(L, il, 1); });"),
          "the head recording is the head call alone");
    check(has(step, "replayed(L.shared, rec, [&] { moe_shared(L, il, R); });"),
          "the shared recording is the shared call alone");
    check(has(step, "replayed(L.card_moe, rec, [&] { moe_card(L, il, R); });"),
          "the card recording is the card call alone");
    check(has(step, "replayed(L.tail, rec, [&] { layer_tail(L, il, R); });"),
          "the tail recording is the tail call alone");

    // The fallbacks: every case a recording cannot carry keeps today's submission.  There is no folded arm
    // any more (graphs.cpp:845, 865, 902-906, 914-936 today): the replay gate is opt_.graphs alone, a batched
    // step records its one-call head only inside the S2 gate and runs it eager outside it, a snapshotted row
    // runs its head eager, and the routing learn copy follows the replayed card launch on the stream instead of
    // withholding the recording.
    check(has(step, "const bool replay = opt_.graphs && !qwen4::Profile::get().decode_armed() && !opt_.dump;"),
          "only opt_.graphs, a disarmed profile and no dump record at all");
    check(has(step, "if (batch_heads() && R > 1 && !s4b_cross) {"),
          "a batched step takes the one-call head branch: recorded under its gate, eager otherwise");
    check(has(step, "if (batched(L, R)) {") && has(step, "moe_rows(L, il, R);"),
          "the MMQ row path stays on the submission");
    check(has(step, "float* snap = rsnap[(size_t) i];") && has(step, "if (replay && L.fixed && !snap)"),
          "a row with a recurrent snapshot runs its head eager");
    check(has(step, "if (card && L.card == 1 && replay) {"),
          "only a layer the card routes wholly takes the card recording");
    check(ordered(step, "replayed(L.card_moe, rec, [&] { moe_card(L, il, R); })", "cudaMemcpyAsync(h_card_ids_"),
          "the routing learn copy follows the replayed card launch on the stream");
    check(has(step, "stats_.gpu_experts += R * n_used_;"), "the replayed card layer still counts its experts");

    // Behind each recording stands its eager submission, unchanged (graphs.cpp:918-937 today).
    check(has(step, "if (replay) replayed(L.shared, rec, [&] { moe_shared(L, il, R); })"),
          "the shared expert's own recording is still there");
    check(has(step, "replayed(L.card_moe, rec, [&] { moe_card(L, il, R); })"),
          "the card group's own recording is still there");
    check(has(step, "else if (card && moe_card(L, il, R))"), "the eager card path is still the fallback");
    check(has(step, "else if (moe(L, il, R))"), "the host expert path is still the fallback");
    check(has(step, "if (replay && L.fixed) replayed(L.tail, rec, [&] { layer_tail(L, il, R); })"),
          "the tail's own recording is still there");

    // S3 (design: "one whole-window graph, all-resident lane only"): a step whose every layer can be recorded and
    // whose every MoE layer has all its routed experts in VRAM is two graphs, cut around layer 1's eager PLE
    // gather.  The gate reuses run()'s whole-pass predicate (Layer::fixed, L.card == 1, card_moe(), the learn
    // copy) rather than inventing a second residency rule, and adds the two things a step has that run() does not:
    // one sequence's rows (a recording bakes that sequence's KV and state bases) and its snapshot place.
    check(has(step, "bool window_whole = qwen4::graph_split::armed() && replay && !recording_ && !block_pass_ && card &&"),
          "the whole-window gate reuses the arm, the replay law, the capture law and card_moe()'s residency");
    check(has(step, "!card_learn_now_ && R > 1 && rsnap[0] != nullptr;"),
          "and run()'s no-learn-copy law, a window's two or more rows, and the one sequence's snapshot place");
    check(has(step, "if (rseq[(size_t) i] != rseq[0]) window_whole = false;"),
          "rows of more than one sequence keep today's path: a recording bakes the bound sequence's bases");
    check(has(step, "if (il == 1 && window_split < 0) window_split = il;") &&
              has(step, "if (L.moe && L.card != 1) window_whole = false;"),
          "layer 1 is the one layer a recording cannot hold; every other layer must be fixed and every MoE layer all-resident");
    check(has(step, "window_whole = window_whole && window_split > lo_;"),
          "a split with no layer below it (no pre graph) keeps today's path");
    check(has(graphs, "constexpr int kStepWindowPre = -(1 << 24);") &&
              has(graphs, "constexpr int kStepWindowPost = -(1 << 25);"),
          "both graphs' keys carry a marker no run() pass key can hold, so a pass is never replayed as a step graph");
    check(has(step, "void*& pre = passes_[key];") && has(step, "void*& post = passes_[key];") &&
              !has(graphs, "step_passes_"),
          "the two graphs live in the bound sequence's passes_ map, as run()'s whole pass does - no second map");
    check(ordered(step, "key.push_back(kStepWindowPre - R);", "key.push_back(kStepWindowPost - R);"),
          "the pre graph is every layer below layer 1, and the post graph starts at layer 1");
    check(has(step, "for (int il = lo_; il < window_split; ++il) key.push_back(head_key(il, R));") &&
              has(step, "for (int il = window_split; il < hi_; ++il) key.push_back(head_key(il, R));"),
          "each graph's key is its own layers' head keys, so pass_band() reads the band it was sized for");
    check(has(step, "if (il != window_split) layer_head(L, il, R);"),
          "the split layer's head is not in the post graph: it runs eager between the launches");
    check(ordered(step, "snap_bits_ = 1u;", "pre = record("),
          "the snapshot place and bit are set before either graph is recorded, because a recording bakes them");
    check(has(step, "ck(cudaGraphLaunch((cudaGraphExec_t) pre, cs(st_)), \"step window graph\");") &&
              has(step, "ck(cudaGraphLaunch((cudaGraphExec_t) post, cs(st_)), \"step window graph\");"),
          "the two segments are launched with one call each");
    check(ordered(step, "ck(cudaGraphLaunch((cudaGraphExec_t) pre, cs(st_)), \"step window graph\");",
                  "layer_head(layers_[(size_t) window_split], window_split, R);"),
          "the eager layer-1 head lands on the stream between the pre and the post launch");
    check(ordered(step, "layer_head(layers_[(size_t) window_split], window_split, R);",
                  "ck(cudaGraphLaunch((cudaGraphExec_t) post, cs(st_)), \"step window graph\");"),
          "the post graph is launched after the gather that layer 1's head performed");
    check(ordered(step, "ck(cudaGraphLaunch((cudaGraphExec_t) post, cs(st_)), \"step window graph\");",
                  "snap_bits_ = 0;"),
          "the snapshot bit is cleared after the segment, as today's paths leave it");
    check(has(step, "for (int il = lo_; il < hi_; ++il) stats_.gpu_experts += layers_[(size_t) il].moe ? R * n_used_ : 0;"),
          "every recorded card layer still counts its experts");
    check(has(step, "// Today's per-group path: unchanged, and the only path unless the arm above took the whole window.") &&
              ordered(step, "if (!window_whole)", "for (int il = lo_; il < hi_; ++il) {"),
          "the per-group path still runs whenever the gate refuses, so every fallback is today's step()");
    check(count_of(step, "\"step window graph\"") == 2 && count_of(step, "\"layer graph\"") == 2,
          "the two new launches are named for the census, and the per-group and one-call launches are not renamed");
    check(count_of(step, "qwen4::graph_split::armed()") == 5,
          "the step consults the one graph arm five times - the pass cut, S4a's fill, S4b's consumer gate, "
          "the whole window and S2's snap key - and reads no new arm (the S4a/S4b pins below)");
    check(!has(graphs, "HYPER_QWEN4_STEP_WINDOW"),
          "S3 adds no environment name of its own: the documented HYPER_QWEN4_GRAPH_SPLIT is the arm");
    // S1 and S2 keep their own sites: the whole-window block adds no card_pre/card_post slot and no rows_heads slot.
    check(count_of(step, "L.card_pre") == 3 && count_of(step, "L.card_post") == 3,
          "S1's two-graph cut sites are untouched by the whole-window block");
    check(count_of(step, "L.rows_heads") == 1 && has(step, "if (batch_heads() && R > 1 && !s4b_cross) {"),
          "S2's one-call head site is untouched by the whole-window block");

    // S4a (design RAW/ref/qwen4-upstream-2026-12-10/verify-s4-device-tables-design.md sections 2-3): the
    // device row table, filled per step() from the host Row state and dead until S4b.  Layout is the
    // design's "4xuint64 = 32B/row" (word1 pos, word0 seq_id low 32); sizing bounds by rows_, not verify
    // width ("4096 rows *32B=128KiB row_table ... allocate rows_-sized once, upload R rows/step"), and
    // the base is immortal ("load-time dmalloc, never realloc"): dmalloc()'d once at the first armed
    // step, sized by the load-final rows_, never grown.  S4b below is its gated consumer.  Arm off is the
    // existing HYPER_QWEN4_GRAPH_SPLIT gate on the whole block: zero alloc, zero fill.
    const std::string s4a = body(step,
                                 "// S4a (RAW/ref/qwen4-upstream-2026-12-10/verify-s4-device-tables-design.md sections 2-3): fill the",
                                 "// S3 (RAW/ref/qwen4-upstream-2026-12-10/verify-window-graph-design.md): one whole-window graph, the");
    check(!s4a.empty(), "S4a's fill block sits between the published rows and S3's whole-window gate");
    check(has(enginehpp, "struct RowTabRow {") && has(enginehpp, "uint64_t seq = 0;") &&
              has(enginehpp, "uint64_t pos = 0;") && has(enginehpp, "uint64_t snap = 0;") &&
              has(enginehpp, "uint64_t packed = 0;") &&
              has(enginehpp, "static_assert(sizeof(RowTabRow) == 32"),
          "the row table is the design's 4xuint64 = 32B/row, pinned in engine.hpp");
    check(has(enginehpp, "RowTabRow* d_rowtab_ = nullptr;") && has(enginehpp, "RowTabRow* h_rowtab_ = nullptr;") &&
              has(enginehpp, "int rowtab_rows_ = 0;"),
          "the device table, its pinned staging and its row count are engine members");
    check(has(s4a, "if (qwen4::graph_split::armed()) {") &&
              ordered(s4a, "if (qwen4::graph_split::armed()) {",
                      "d_rowtab_ = (RowTabRow*) dmalloc((size_t) rows_ * sizeof(RowTabRow), \"step row table\");"),
          "arm off (HYPER_QWEN4_GRAPH_SPLIT) is zero alloc and zero fill: the gate opens the one block that allocates");
    check(has(step, "h_rowtab_ = (RowTabRow*) hmalloc((size_t) rows_ * sizeof(RowTabRow), \"pinned memory\");") &&
              count_of(step, "(size_t) rows_ * sizeof(RowTabRow)") == 2,
          "both allocations are sized rows_ rows - the design's bound, not the verify width");
    check(has(s4a, "if (d_rowtab_ == nullptr) {") && count_of(step, "d_rowtab_ = (RowTabRow*) dmalloc") == 1 &&
              has(s4a, "if (rowtab_rows_ < R)"),
          "allocated once and never grown: a step wider than the table refuses by name instead of reallocating the base");
    check(has(s4a, "t.seq = (uint64_t) (uint32_t) row.seq;") &&
              has(s4a, "t.pos = (uint64_t) row.pos;") &&
              has(s4a, "t.snap = row.snap != nullptr ? (uint64_t) (uint32_t) row.seq : ~0ull;") &&
              has(s4a, "t.packed = (row.snap != nullptr ? 1ull : 0ull) | ((uint64_t) (uint32_t) row.seq << 1);"),
          "filled per step from the published host Row state: seq_id, pos, and S4c's snap_offset + snap_bit");
    check(has(s4a, "copy2(h_rowtab_, d_rowtab_, R * (int) (sizeof(RowTabRow) / sizeof(uint32_t)), nullptr, nullptr, 0, st_);"),
          "one H2D copy2 on st_ uploads R rows (32B a row = 8 uint32 words), like h_at_");
    check(ordered(step, "n_rows_of_ = R;", "t.seq = (uint64_t) (uint32_t) rows[(size_t) i].seq;") &&
              ordered(step, "copy2(h_rowtab_, d_rowtab_,", "pre = record(") &&
              ordered(step, "copy2(h_rowtab_, d_rowtab_,", "if (batch_heads() && R > 1 && !s4b_cross) {") &&
              ordered(step, "copy2(h_rowtab_, d_rowtab_,", "L.card_pre[rec]"),
          "the fill lands after the rows publish and before every capture site S4b will read from (S3, S2, S1)");
    check(count_of(step, "d_rowtab_") == 5 && count_of(graphs, "d_rowtab_") == 5,
          "S4b's consumer is present: the S4a null-check/alloc/copy2, S4b's gate read (d_rowtab_ != nullptr) "
          "and S2's snap-key gate only");
    check(!has(graphs, "HYPER_QWEN4_ROW_TABLE") && !has(graphs, "HYPER_QWEN4_S4"),
          "S4a adds no environment name: HYPER_QWEN4_GRAPH_SPLIT is the arm, as S3 pinned");

    // S4b (design section 4, verbatim: "seq_table (state/KV base per seq) for GDN+attention; removes B1.
    // Fallback if seq_buf offset not buffer-uniform: refuse rows_cross / multi-seq steps to per-row head."):
    // producer seqtab_publish() in kv.cpp at bind()/hold() (park_bound()/take_bound()), consumer in the
    // captured heads below.  Snap stays host (S4b carries no snap words; words 2-3 reserved for S4c).
    const std::string s4bpub = body(kv, "void Engine::seqtab_publish(int s) {", "// The bound sequence's members");
    check(!s4bpub.empty(), "S4b's producer is seqtab_publish() in kv.cpp, beside park_bound()");
    check(has(s4bpub, "if (!qwen4::graph_split::armed()) return;") &&
              ordered(s4bpub, "if (!qwen4::graph_split::armed()) return;", "d_seqtab_ = (SeqTabRow*) dmalloc"),
          "arm off (HYPER_QWEN4_GRAPH_SPLIT) is zero alloc and zero fill in the producer too");
    check(has(enginehpp, "static_assert(sizeof(SeqTabRow) == 24") &&
              has(enginehpp, "SeqTabRow* d_seqtab_ = nullptr;") && has(enginehpp, "int seqtab_seqs_ = 0;") &&
              has(enginehpp, "uint64_t seqtab_gen_ = 0;") && has(enginehpp, "void seqtab_publish(int s);"),
          "the seq table is the design's 3xuint64 = 24B/seq, pinned in engine.hpp with its generation");
    check(has(s4bpub, "++seqtab_gen_;") &&
              has(s4bpub, "cudaMemcpyAsync(h_seqtab_ + s, d_seqtab_ + s, sizeof(SeqTabRow)"),
          "version++ a publish, one entry uploaded on st_ (design section 3)");
    check(has(s4bpub, "t.state = (uint64_t) (uintptr_t)") && has(s4bpub, "t.kv = (uint64_t)") && has(s4bpub, "t.idx = 0;"),
          "state/KV bases are published; idx_base stays 0 reserved (no named field, never guessed)");
    check(count_of(kv, "seqtab_publish(bound_);") == 1 && count_of(kv, "seqtab_publish(s);") == 1 &&
              ordered(kv, "void Engine::park_bound() {", "seqtab_publish(bound_);") &&
              ordered(kv, "void Engine::take_bound(int s) {", "seqtab_publish(s);"),
          "producer sites are bind()/hold()'s two halves: park_bound() and take_bound(), nowhere else in kv.cpp");
    check(has(step, "const bool s4b = qwen4::graph_split::armed() && d_rowtab_ != nullptr && d_seqtab_ != nullptr && h_rowtab_ != nullptr;") &&
              has(step, "if (h_rowtab_[(size_t) i].seq != h_rowtab_[0].seq) s4b_cross = true;"),
          "the consumer gate is the S4a arm plus both tables live; rows_cross is read from the table's seq words");
    check(has(step, "bool window_whole =") && has(step, "rsnap[0] != nullptr && !s4b_cross;") &&
              has(step, "if (batch_heads() && R > 1 && !s4b_cross) {"),
          "S3 and S2 refuse a rows_cross/multi-seq step under S4b (design fallback), to today's per-row head");
    check(has(step, "use(s4b ? (int) (uint32_t) h_rowtab_[(size_t) i].seq : rseq[(size_t) i]);") &&
              count_of(step, "pos_ = s4b ? (int64_t) h_rowtab_[(size_t) i].pos : at[(size_t) i];") == 2 &&
              has(step, "key.push_back(s4b ? (int) (uint32_t) h_rowtab_[(size_t) i].seq : rseq[(size_t) i]);"),
          "captured-head seq/pos reads come from the row table under the gate, host rseq/at in every fallback");
    check(has(step, "snap_at_ = one_seq ? rsnap[0] : nullptr;") && has(step, "float* snap = rsnap[(size_t) i];") &&
              has(s4a, "t.snap = row.snap != nullptr") && has(s4a, "t.packed = (row.snap != nullptr"),
          "S4c fills the snap words; S4b's host snap reads stay beside them for every ungated path");
    check(!has(kv, "HYPER_QWEN4_SEQ_TABLE") && !has(kv, "HYPER_QWEN4_S4") && !has(graphs, "HYPER_QWEN4_SEQ_TABLE"),
          "S4b adds no environment name: HYPER_QWEN4_GRAPH_SPLIT is the arm, as S4a pinned");

    // S4c (design section 4: "snap_offset+bit in row_table, gdn reads per-row; removes B3"): the GDN family
    // reads each row's snapshot bit and step_snap_ slot from the device row table (gdn_fused_tab), and only
    // under S4b's gate - the arm that allocates the table, the table live, and this call's rows being the
    // published one-sequence Row list.  Any gate fail, and rows outside the table, keep today's pointer-arg
    // kernels: the old entry points and the null-table kernel path are untouched.  idx_base is never read.
    const std::string tab = body(blockcpp, "} else if (gdn_fused_ && qwen4::gdn_use_fused(n)) {",
                                 "        // A prompt call that asks for no snapshot");
    check(!tab.empty(), "S4c's GDN consumer branch is found");
    check(has(tab, "const bool tab = d_rowtab_ != nullptr && rows_of_ != nullptr && n_rows_of_ == n;"),
          "the device-read gate is the row table live and this call's rows exactly its published Row list");
    check(ordered(tab, "if (tab)", "qwen4::gdn_fused_tab(") && ordered(tab, "qwen4::gdn_fused_tab(", "else"),
          "the gate picks the table entry, and its else keeps today's call");
    check(has(tab, "snap ? step_snap_ + (B.past - state_) : nullptr") &&
              has(tab, "snap ? step_snap_ + (B.s - state_) : nullptr") && has(tab, "rec_n_, bits, d_rowtab_, 0);"),
          "the table arm passes the layer base in step_snap_, the slot stride and the row table at row 0");
    check(has(tab, "snap ? snap + (B.past - state_) : nullptr") &&
              has(tab, "snap ? snap + (B.s - state_) : nullptr"),
          "the fallback still passes a sequence's slot base, today's pointer arguments");
    check(has(gdnhpp, "void gdn_fused_tab(") && has(gdnhpp, "const void* snap_rows = nullptr, int snap_row0 = 0"),
          "gdn_fused_tab() is declared beside gdn_fused(), defaulting to no table");
    check(has(gdnhpp, "void gdn_fused(const float* proj") && has(gdnhpp, "void gdn_fused_generic(const float* proj"),
          "the old GDN entry points are kept, so every fallback is today's kernel");
    check(has(gdncu, "snap_row_slot(const uint64_t* rows, int row0, unsigned snaps, int row)"),
          "the device helper reads the row's snap bit (word3) and slot (word2) when a table is handed");
    check(has(gdncu, "return (w[3] & 1ull) != 0 ? int((int64_t) w[2]) : -1;") &&
              has(gdncu, "return snap_slot(snaps, row);"),
          "the table path returns word2 as the slot; the null path is today's bitmask slot");
    check(count_of(gdncu, "snap_row_slot(snap_rows, snap_row0, snaps,") == 3,
          "the row-loop and one-row kernels take the table slot, and the one-row body's single slot0 too");
    check(has(gdncu, "state_snap, stride, snaps, nullptr, 0);"),
          "gdn_fused's one-row launch hands no table: today's pointer-arg kernel byte for byte");
    check(has(gdncu, "float* state_snap, size_t stride, unsigned snaps, const uint64_t* __restrict__ snap_rows, int snap_row0)"),
          "the kernel's table arguments are the row table and its first row");
    check(has(gdncu, "void gdn_fused_tab(") && has(gdncu, "if (snap_rows == nullptr) {") &&
              ordered(gdncu, "if (snap_rows == nullptr) {", "gdn_fused(proj, past, conv_w"),
          "gdn_fused_tab with no table is gdn_fused() itself, not a second arithmetic path");
    check(has(s4a, "t.snap = row.snap != nullptr ? (uint64_t) (uint32_t) row.seq : ~0ull;") &&
              has(s4a, "t.packed = (row.snap != nullptr ? 1ull : 0ull) | ((uint64_t) (uint32_t) row.seq << 1);"),
          "the producer writes snap_offset (-1 none) and the snap bit, the two words the GDN table read needs");
    check(!has(graphs, "d_seqtab_[(size_t)") && !has(kv, "t.idx = (uint64_t)"),
          "S4c reads no idx_base_ptr: the unresolved field stays reserved 0");

    // C-1 capture legality probe (RAW/ref/qwen4-upstream-2026-12-10/c1-capture-legality-probe.md section 2): one
    // arm, one site, one invariant.  HYPER_QWEN4_CAPTURE_PROBE=1 exactly, read once and compiled off; the site is
    // the seam's first statements, before its own poll; the invariant is landed set => probe set, from a probe event
    // recorded outside any capture after the whole pre launch; the first armed mixed call also compares the graph's
    // copied routing with a direct D2H, bit for bit.  A finding prints one line, poisons the lane and reruns this
    // layer through moe_card_eager(): the captured post is never launched on state the graph did not write.
    check(has(probehpp, "namespace hyper::qwen4::capture_probe"), "capture_probe.hpp is the CUDA-free reader");
    check(has(probehpp, "inline constexpr bool kCaptureProbeDefault = false;"), "the probe is compiled off");
    check(has(probehpp, "return value[0] == '1' && value[1] == '\\0';"), "the arm is exact-1, as S10's is");
    check(has(probehpp, "static const bool on = parse_armed(std::getenv(\"HYPER_QWEN4_CAPTURE_PROBE\"));"),
          "the arm is read once and cached, the shape graph_split::armed() has");
    check(has(probehpp, "inline bool fresh(bool landed_set, bool probe_set)") &&
              has(probehpp, "return !landed_set || probe_set;"),
          "the one invariant: a landed record with an unset probe is the stale pick");
    check(!has(probehpp, "cuda"), "the reader stays CUDA-free, as graph_split.hpp is");
    check(has(moe, "#include \"runtime/engine/capture_probe.hpp\""), "moe.cpp includes the probe reader");
    check(count_of(moe, "qwen4::capture_probe::armed()") == 1,
          "the seam is the one site that consults the probe arm");

    const std::string seam = body(moe, "int Engine::moe_card_seam(Layer& L, int il, int n) {",
                                  "qwen4::MixedMiss miss[kMaxUsed];");
    check(!seam.empty(), "the seam body is found, up to its miss compaction");
    check(has(seam, "const bool probe_on = qwen4::capture_probe::armed();"),
          "off, the site costs one cached bool read");
    check(ordered(seam, "ck(cudaEventRecord(probe->ev, cs(st_)), \"capture probe\");",
                  "for (unsigned long spins = 0; cudaEventQuery(g_mixed.landed)"),
          "the probe event is recorded on st_ before the seam's own poll, outside any capture");
    check(has(seam, "for (unsigned long spins = 0; cudaEventQuery(g_mixed.landed) == cudaErrorNotReady; ++spins) {") &&
              has(seam, "(void) cudaGetLastError();   // cudaErrorNotReady from a poll is not an error"),
          "the seam's poll and its error clear are today's text, unchanged");
    check(has(seam, "if (!qwen4::capture_probe::fresh(landed_set, probe_set)) {"),
          "the landed-set => probe-set invariant is checked right after the poll");
    check(ordered(seam, "if (!qwen4::capture_probe::fresh(landed_set, probe_set)) {",
                  "moe_card_eager(L, il, n);") &&
              ordered(seam, "card_split_poisoned_ = true;", "moe_card_eager(L, il, n);"),
          "a stale pick poisons the lane and reruns this layer through moe_card_eager()");
    check(count_of(seam, "return 0;   // the eager rerun carried the layer") == 2,
          "both findings return 0, so the caller launches no post graph on state the graph did not write");
    check(has(seam, "cudaMemcpyAsync(probe->ids.data(), d_ids_,") && has(seam, "probe->wts.data(), d_wts_,") &&
              has(seam, "ck(cudaStreamSynchronize(cs(st_)), \"capture probe\");"),
          "the first armed mixed call compares a direct D2H of d_ids_/d_wts_ with the graph's copy");
    check(has(seam, "std::memcpy(&a, &g_mixed.h_w[i], sizeof a);") &&
              has(seam, "std::memcpy(&b, &probe->wts[(size_t) i], sizeof b);"),
          "the weights are compared bit for bit, not by value");
    check(has(seam, "probe->first && rr > 0 && rr <= kMaxUsed") && has(seam, "probe->first = false;"),
          "the content compare runs on the first armed mixed call only");
    check(has(seam, "hyper: qwen4 capture probe: stale pick at layer %d (landed set, probe not) - ") &&
              has(seam, "hyper: qwen4 capture probe: content mismatch at layer %d") &&
              has(seam, "refusing the graph split"),
          "both findings print one line a process, naming the refusal");
    check(!has(seam, "qwen4::graph_split::armed()"), "the seam adds no second arm read");
    check(!has(graphs, "HYPER_QWEN4_CAPTURE_PROBE") && !has(kv, "HYPER_QWEN4_CAPTURE_PROBE") &&
              count_of(moe, "HYPER_QWEN4_CAPTURE_PROBE") == 0,
          "the probe's env name lives in its reader alone: moe.cpp reads it through armed()");

    // stream in note_graphs(); the cap dies with HYPER_QWEN4_TRIM_STACK=0.  The cuBLAS workspace is 4 MiB
    // explicit with the :16:8 config, attached in load() after blas_create.
    check(has(graphs, "void Engine::evict_pass_graphs(size_t max_keep)"),
          "TRIM_STACK: pass graphs have an LRU eviction");
    check(has(graphs, "if (trim_stack_) evict_pass_graphs(pass_graph_cap_);"),
          "TRIM_STACK: the cap is enforced in note_graphs(), before the log/prune gate");
    check(has(graphs, "pass_used_[key] = ++pass_clock_;"),
          "TRIM_STACK: a whole-pass launch stamps its LRU clock");
    check(has(load, "HYPER_QWEN4_TRIM_STACK"), "the pack reads HYPER_QWEN4_TRIM_STACK");
    check(has(load, "blas_workspace_alloc(size_t(4) << 20)"),
          "TRIM_STACK: the cuBLAS workspace is an explicit 4 MiB");
    check(has(kernels_cu, "CUBLAS_WORKSPACE_CONFIG\", \":16:8\""),
          "TRIM_STACK: the workspace config is :16:8");

    std::printf("layer_graph_test: %d checks, %d FAIL\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
