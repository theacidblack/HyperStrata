// runtime/net_load/probe.cpp - see probe.hpp.
//
// Two runs a lane, keep the fastest, leave a failure at zero and name it.  The
// clock is std::chrono::steady_clock; nothing here reads a wall clock, a locale
// or the environment.  The host lanes (RAM, NVMe) are measured with the C++
// standard library only, so this file links without a card.
#include "runtime/net_load/probe.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <system_error>
#include <vector>

namespace hyper::net_load {
namespace {

constexpr double kBytesPerGb = 1e9;
constexpr double kBytesPerMib = 1048576.0;
constexpr std::uint64_t kStepBytes = 1ull << 20;  // one MiB moved over a lane
constexpr std::uint64_t kRamChunkBytes = 4ull << 20;
constexpr std::uint64_t kNvmeChunkBytes = 1ull << 20;

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Best of two timed copies, in bytes/second.  Returns 0 when both runs fail.
double best_copy_bps(const TimedCopy& fn, std::uint64_t bytes) {
    if (!fn || bytes == 0) return 0.0;
    double best = 0.0;
    for (int run = 0; run < 2; ++run) {
        double seconds = 0.0;
        if (!fn(bytes, seconds)) continue;
        if (!(seconds > 0.0)) continue;
        const double rate = static_cast<double>(bytes) / seconds;
        if (rate > best) best = rate;
    }
    return best;
}

// A blocked copy of bytes of source into a small destination, best of two.
// The block keeps the resident cost near the source size instead of twice it.
double best_ram_bps() {
    const std::size_t src_bytes = static_cast<std::size_t>(kRamProbeBytes);
    const std::size_t chunk = static_cast<std::size_t>(kRamChunkBytes);
    std::unique_ptr<unsigned char[]> src(new (std::nothrow) unsigned char[src_bytes]);
    std::unique_ptr<unsigned char[]> dst(new (std::nothrow) unsigned char[chunk]);
    if (!src || !dst) return 0.0;

    // Touch every page so the measurement is of a resident buffer, not of the
    // first fault.  One byte a page is enough to commit it.
    for (std::size_t i = 0; i < src_bytes; i += 4096) src[i] = static_cast<unsigned char>(i);

    double best = 0.0;
    for (int run = 0; run < 2; ++run) {
        const double t0 = now_seconds();
        for (std::size_t off = 0; off + chunk <= src_bytes; off += chunk) {
            std::memcpy(dst.get(), src.get() + off, chunk);
        }
        const double t1 = now_seconds();
        // Keep the copy alive so the compiler cannot drop it.
        volatile unsigned char sink = dst[chunk / 2];
        (void)sink;
        const double seconds = t1 - t0;
        if (!(seconds > 0.0)) continue;
        const double rate = static_cast<double>(kRamProbeBytes) / seconds;
        if (rate > best) best = rate;
    }
    return best;
}

// Free bytes on the volume that holds path.  A failure is 0; it is information,
// not a lane, so it never marks the record incomplete.
std::uint64_t free_bytes_at(const std::string& path) {
    if (path.empty()) return 0;
    std::error_code ec;
    std::filesystem::path p(path);
    std::filesystem::path dir = p.parent_path();
    if (dir.empty()) dir = ".";
    const std::filesystem::space_info info = std::filesystem::space(dir, ec);
    if (ec) return 0;
    return static_cast<std::uint64_t>(info.available);
}

// Best of two timed reads of a file the probe wrote.  Fills bps and
// disk_ms_per_mib; returns false when the file could not be written or read.
bool best_nvme(std::string path, std::uint64_t bytes, double& bps, double& ms_per_mib) {
    bps = 0.0;
    ms_per_mib = 0.0;
    if (path.empty() || bytes == 0) return false;

    const std::size_t chunk = static_cast<std::size_t>(kNvmeChunkBytes);
    std::vector<char> buffer(chunk, static_cast<char>(0x5a));

    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        std::uint64_t left = bytes;
        while (left > 0) {
            const std::size_t n = static_cast<std::size_t>(left < chunk ? left : chunk);
            out.write(buffer.data(), static_cast<std::streamsize>(n));
            if (!out) return false;
            left -= n;
        }
    }

    double best = 0.0;
    for (int run = 0; run < 2; ++run) {
        std::ifstream in(path, std::ios::binary);
        if (!in) break;
        std::uint64_t left = bytes;
        const double t0 = now_seconds();
        while (left > 0) {
            const std::size_t n = static_cast<std::size_t>(left < chunk ? left : chunk);
            in.read(buffer.data(), static_cast<std::streamsize>(n));
            if (static_cast<std::size_t>(in.gcount()) != n) break;
            left -= n;
        }
        const double t1 = now_seconds();
        const double seconds = t1 - t0;
        if (!(seconds > 0.0)) continue;
        const double rate = static_cast<double>(bytes) / seconds;
        if (rate > best) best = rate;
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);

    if (!(best > 0.0)) return false;
    bps = best;
    ms_per_mib = (kBytesPerMib / best) * 1000.0;
    return true;
}

void mark_missing(Measured& m, const char* field) {
    if (m.complete) {
        m.complete = false;
        m.missing = field;
    }
}

}  // namespace

Measured measure(const ProbeInputs& in) {
    Measured m;
    m.vram_bytes = in.vram_total_bytes;
    m.ram_bytes = in.ram_total_bytes;
    m.cores = in.cores;
    m.nvme_free_bytes = free_bytes_at(in.nvme_temp_path);

    m.pcie_h2d_bps = best_copy_bps(in.pcie_h2d, kPcieProbeBytes);
    if (!(m.pcie_h2d_bps > 0.0)) mark_missing(m, "pcie_h2d_bps");

    m.pcie_d2h_bps = best_copy_bps(in.pcie_d2h, kPcieProbeBytes);
    if (!(m.pcie_d2h_bps > 0.0)) mark_missing(m, "pcie_d2h_bps");

    m.ram_bps = best_ram_bps();
    if (!(m.ram_bps > 0.0)) mark_missing(m, "ram_bps");

    double nvme_bps = 0.0, nvme_ms = 0.0;
    if (!best_nvme(in.nvme_temp_path, kNvmeProbeBytes, nvme_bps, nvme_ms)) {
        mark_missing(m, "nvme_read_bps");
    } else {
        m.nvme_read_bps = nvme_bps;
        m.disk_ms_per_mib = nvme_ms;
    }

    return m;
}

const Measured& cached_measure(ProbeCache& cache, const ProbeInputs& in) {
    if (!cache.valid) {
        cache.measured = measure(in);
        cache.valid = true;
    }
    return cache.measured;
}

double effective_step_ms(const Measured& m, double base_ms) {
    double base = base_ms > 0.0 ? base_ms : 0.0;
    double slowest = 0.0;
    const double lanes[4] = {m.pcie_h2d_bps, m.pcie_d2h_bps, m.ram_bps, m.nvme_read_bps};
    for (double rate : lanes) {
        if (rate > 0.0 && (slowest == 0.0 || rate < slowest)) slowest = rate;
    }
    if (!(slowest > 0.0)) return base;  // nothing measured: no guess, no infinity
    return base + (static_cast<double>(kStepBytes) / slowest) * 1000.0;
}

std::string report_line(const Measured& m) {
    if (!m.complete) {
        std::string out = "hyper: net-load probe: incomplete, missing ";
        out += (m.missing != nullptr && m.missing[0] != '\0') ? m.missing : "unknown";
        return out;
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "hyper: net-load probe: pcie %.1f GB/s up, %.1f GB/s down, "
                  "ram %.1f GB/s, nvme %.1f GB/s, cores %d",
                  m.pcie_h2d_bps / kBytesPerGb, m.pcie_d2h_bps / kBytesPerGb,
                  m.ram_bps / kBytesPerGb, m.nvme_read_bps / kBytesPerGb, m.cores);
    return std::string(buf);
}

}  // namespace hyper::net_load
