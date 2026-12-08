// runtime/net_load/report.hpp - the net-load report formatter.
//
// Pure formatting over a Table: no Engine, no CUDA, no model.  Two shapes decided
// here so the log line never drifts between callers:
//
//   line()    one compact line for the request log and the lab status strip;
//   detail()  the -v 2 block, one line a class, sorted by (tier, class_name).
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

    // One header line, one line a class in (tier, class_name) order, one totals
    // line.  No trailing newline.
    std::string detail(const Table& table) const;
};

}  // namespace hyper::net_load
