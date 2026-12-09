// runtime/net_load/report.hpp - the net-load report formatter.
//
// Pure formatting over a Table: no Engine, no CUDA, no model.  Three shapes decided
// here so the log line never drifts between callers:
//
//   line()      one compact line for the request log and the lab status strip;
//   detail()    the -v 2 block, one line a class, sorted by (tier, class_name);
//   counters()  the -v 2 header's totals over every class.
//
// Bytes print in MiB, floored, so a report is deterministic and locale-free.
#pragma once

#include <string>

#include "runtime/net_load/classes.hpp"

namespace hyper::net_load {

struct Report {
    // One line, no trailing newline:
    //   NETLOAD vram=2048/8192MiB ram=6144/16384MiB nvme=0/0MiB classes=12 pinned=512MiB
    std::string line(const Table& table) const;

    // One header line, one line a class in (tier, class_name) order with the
    // class's counters, one totals line.  No trailing newline.
    std::string detail(const Table& table) const;

    // One compact line summing every class's counters, for the -v 2 header:
    //   NETLOAD counters hits=10 misses=7 copy_ms=4 saved_ms=12 pinned=10MiB
    // No trailing newline.
    std::string counters(const Table& table) const;

    // A fragment to append to a request's own timing line, with a leading space and no
    // trailing newline: the three tier totals in MiB and the top three classes by bytes.
    //   " vram=2048MiB ram=6144MiB nvme=0MiB top=routed_expert:1024,kv_main:512,dense:256"
    // A class with no bytes is left out; a table with no non-zero class appends only the
    // three tier totals and "top=-".  Appended after every existing field, never before.
    std::string request_tail(const Table& table) const;
};

}  // namespace hyper::net_load
