// src/hyper/arch/qwen4/ple/prefetch/ple_ahead.cpp - see ple_ahead.hpp. The issue/collect split
// over the existing mapped reader: issue queues the pages and the warm copies on the table's own
// pool (the same pair ple_prefetch() queues in model/qwen4.cpp), collect gathers on the caller
// thread. Nothing here copies the table anywhere; the handle carries row ids and page ids only.
#include "ple_ahead.hpp"

#include <cctype>
#include <cstdlib>

namespace hyper::qwen4 {

namespace {

bool word_is(const char* value, const char* word) {
    if (value == nullptr) return false;
    while (*value != '\0' && *word != '\0') {
        if (std::tolower((unsigned char) *value) != std::tolower((unsigned char) *word))
            return false;
        ++value;
        ++word;
    }
    return *value == '\0' && *word == '\0';
}

}  // namespace

bool ple_ahead_arm_enabled(const char* value) {
    // Default OFF: only an explicit truthy word arms. Unset and empty land here as false, so a
    // run that never heard of HYPER_QWEN4_PLE_AHEAD keeps today's path exactly.
    if (value == nullptr || value[0] == '\0') return false;
    return word_is(value, "1") || word_is(value, "on") || word_is(value, "yes") ||
           word_is(value, "true");
}

bool ple_ahead_armed() { return ple_ahead_arm_enabled(std::getenv("HYPER_QWEN4_PLE_AHEAD")); }

bool ple_ahead_rows_for(const PleTableMeta& meta, const int32_t* tokens, int rows, int64_t pos,
                        std::vector<uint32_t>& out_rows) {
    out_rows.clear();
    if (tokens == nullptr || rows <= 0 || pos < 0 || meta.n_head <= 0 ||
        meta.n_head > kPleMaxHeads)
        return false;
    out_rows.resize((size_t) rows * (size_t) meta.n_head);
    for (int i = 0; i < rows; ++i) {
        const int64_t p = pos + i;
        const int32_t tok = tokens[(size_t) p];
        const int32_t prev1 = p >= 1 ? tokens[(size_t) (p - 1)] : -1;
        const int32_t prev2 = p >= 2 ? tokens[(size_t) (p - 2)] : -1;
        ple_rows_for_context(meta, tok, prev1, prev2,
                             out_rows.data() + (size_t) i * (size_t) meta.n_head);
    }
    return true;
}

PleAheadIssue ple_ahead_issue(PleTable& table, const int32_t* tokens, int rows, int64_t pos) {
    PleAheadIssue h;
    h.table = &table;
    h.pos = pos;
    h.positions = rows > 0 ? rows : 0;
    h.armed = ple_ahead_armed();  // read once, at issue, into the handle; never per row
    if (!table.is_open()) {
        h.failed = true;
        h.error = "qwen4 ple ahead: the table is not open";
        return h;
    }
    if (!table.is_mapped()) {
        h.failed = true;
        h.error = "qwen4 ple ahead: the table is not mapped (streaming read-only mapping required)";
        return h;
    }
    if (!h.armed) {
        h.failed = true;
        h.error = "qwen4 ple ahead: HYPER_QWEN4_PLE_AHEAD is off (streaming is off; default OFF)";
        return h;
    }
    if (tokens == nullptr || rows <= 0 || pos < 0) {
        h.failed = true;
        h.error = "qwen4 ple ahead: the issue arguments are invalid";
        return h;
    }
    const PleTableMeta& meta = table.meta();
    h.n_head = meta.n_head;
    h.head_dim = meta.head_dim;
    if (meta.n_head <= 0 || meta.n_head > kPleMaxHeads || meta.head_dim <= 0) {
        h.failed = true;
        h.error = "qwen4 ple ahead: the table geometry is invalid";
        return h;
    }
    if (!ple_ahead_rows_for(meta, tokens, rows, pos, h.rows)) {
        h.failed = true;
        h.error = "qwen4 ple ahead: the issue arguments are invalid";
        return h;
    }
    // The unique pages in first-touch order, so a caller (and the test) can see the exact list
    // the pool is asked to fault, in the order the gather first needs them.
    ple_first_touch_pages(meta, h.rows.data(), h.rows.size(), h.pages);
    // Queue, do not wait: the page touches and the row-cache warm copies run on the table's pool
    // while the caller does its embedding and layer 0 work. Both queue calls are advisory and
    // mapped-only inside the reader; collect()'s gather reads whatever they have not landed.
    table.prefault_async(h.rows.data(), h.rows.size());
    table.warm_rows_async(h.rows.data(), h.rows.size());
    h.issued = true;
    h.queued = true;
    return h;
}

bool ple_ahead_collect(PleAheadIssue& issue, float* out) {
    if (!issue.issued) {
        issue.error = "qwen4 ple ahead: collect() with no issue() outstanding";
        return false;
    }
    if (issue.collected) {
        issue.error = "qwen4 ple ahead: collect() called twice (already collected)";
        return false;
    }
    if (issue.table == nullptr) {
        issue.failed = true;
        issue.error = "qwen4 ple ahead: the table is not open";
        return false;
    }
    if (out == nullptr) {
        issue.error = "qwen4 ple ahead: collect() needs a destination";
        return false;
    }
    // The completion point, on the caller's thread and in the handle's own token order: gather()
    // writes row i at out + i * head_dim, so position pos lands first and no row moves.
    if (!issue.table->gather(issue.rows.data(), (int) issue.rows.size(), out)) {
        issue.failed = true;
        issue.error = issue.table->last_error().empty()
                          ? std::string("qwen4 ple ahead: the gather failed")
                          : "qwen4 ple ahead: " + issue.table->last_error();
        return false;
    }
    issue.collected = true;
    issue.error.clear();
    return true;
}

PleAheadPoll ple_ahead_ready(const PleAheadIssue& issue) {
    if (issue.failed || !issue.issued || issue.collected) return PleAheadPoll::kEmpty;
    return issue.queued ? PleAheadPoll::kReady : PleAheadPoll::kPending;
}

}  // namespace hyper::qwen4
