// runtime/net_load/autotune.cpp - see autotune.hpp.
//
// One solve, one assess, then a field a derived rule.  Nothing here reads a clock,
// an environment variable or a global; the same Measured, ModelWork and need list
// give the same Tuning on every run.  The cache is a small ordered text file so an
// operator can read it and a diff can see it; it is validated whole before a single
// field is applied, so a stale or foreign file can never leak a value into a run.
#include "runtime/net_load/autotune.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace hyper::net_load {
namespace {

constexpr unsigned long long kMib = 1024ull * 1024ull;

double clean(double v) { return (v == v && v > 0.0) ? v : 0.0; }

unsigned long long mib_ceil(unsigned long long bytes) {
    return (bytes + kMib - 1ull) / kMib;
}

// Bytes of a class that sit in one non-VRAM tier.  vram_bytes and ram_bytes are the
// solver's split; whatever is left is on disk.
unsigned long long nvme_bytes_of(const Place& p) {
    const unsigned long long on_host = p.vram_bytes + p.ram_bytes;
    return p.bytes > on_host ? p.bytes - on_host : 0ull;
}

const ClassNeed* need_of(const ClassNeed* needs, int n, ClassId id) {
    if (needs == nullptr) return nullptr;
    for (int i = 0; i < n; ++i) {
        if (needs[i].id == id) return &needs[i];
    }
    return nullptr;
}

const Place* place_of(const Placement& p, ClassId id) {
    for (int i = 0; i < p.n; ++i) {
        if (p.places[i].id == id) return &p.places[i];
    }
    return nullptr;
}

// The fit's reading of a need: a class that must be resident whole prefers VRAM,
// a class that streams by design prefers RAM.  Same rule as fit.cpp.
Tier preferred_tier(const ClassNeed& c) {
    return c.min_bytes >= c.total_bytes ? Tier::Vram : Tier::Ram;
}

// True when a class landed below the tier its need prefers.
bool demoted(const ClassNeed& c, const Place& p) {
    return static_cast<int>(p.tier) > static_cast<int>(preferred_tier(c));
}

// Sum one tier split over a set of class ids.  A class the caller did not pass is
// skipped; an explicit RoutedExpert row and a RoutedExpertRam row are both counted,
// which is the caller's choice of list.
struct Split {
    unsigned long long vram = 0;
    unsigned long long ram = 0;
    unsigned long long nvme = 0;
    bool present = false;
};

void add_class(const Placement& p, ClassId id, Split& s) {
    const Place* row = place_of(p, id);
    if (row == nullptr) return;
    s.present = true;
    s.vram += row->vram_bytes;
    s.ram += row->ram_bytes;
    s.nvme += nvme_bytes_of(*row);
}

Split split_of(const Placement& p, const ClassId* ids, int n_ids) {
    Split s;
    for (int i = 0; i < n_ids; ++i) add_class(p, ids[i], s);
    return s;
}

// True when any class in the set had to leave its preferred tier.
bool any_demoted(const Placement& p, const ClassNeed* needs, int n, const ClassId* ids,
                 int n_ids) {
    for (int i = 0; i < n_ids; ++i) {
        const ClassNeed* need = need_of(needs, n, ids[i]);
        if (need == nullptr) continue;
        const Place* row = place_of(p, ids[i]);
        if (row == nullptr || !row->fits) continue;
        if (demoted(*need, *row)) return true;
    }
    return false;
}

Machine machine_of(const Measured& m, const ModelWork& work) {
    Machine mach;
    mach.vram_bytes = m.vram_bytes;
    mach.ram_bytes = m.ram_bytes;
    mach.nvme_bytes = m.nvme_free_bytes;
    mach.pcie_bps = clean(m.pcie_h2d_bps) > 0.0 ? m.pcie_h2d_bps : clean(m.pcie_d2h_bps);
    mach.ram_bps = clean(m.ram_bps);
    mach.nvme_bps = clean(m.nvme_read_bps);
    mach.cores = m.cores;
    // VRAM bandwidth is not one of the probe's lanes.  A caller that measured it
    // passes it in ModelWork; otherwise the copy lane is the conservative floor.
    double device = clean(work.device_bps);
    if (!(device > 0.0)) {
        device = clean(m.pcie_h2d_bps);
        if (!(device > 0.0)) device = clean(m.pcie_d2h_bps);
        if (!(device > 0.0)) device = clean(m.ram_bps);
    }
    mach.vram_bps = device;
    // The step is never a caller constant: the solver derives it from the read set
    // and the placement.  A live run may override it here and that value wins; a
    // zero derives, which is the norm.
    // carried on Machine: the model read set has no step of its own (solver.hpp owns it).
    mach.measured_step_ms = 0.0;
    return mach;
}

Tuning refused() {
    // Every field zero, fit Refused.  Nothing usable, so the caller refuses.
    Tuning t;
    t.fit = Fit::Refused;
    return t;
}

bool parse_int(const std::string& s, long long& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == nullptr || *end != '\0') return false;
    out = v;
    return true;
}

bool parse_bool(const std::string& s, bool& out) {
    if (s == "0") { out = false; return true; }
    if (s == "1") { out = true; return true; }
    return false;
}

bool parse_fit(const std::string& s, Fit& out) {
    if (s == "roomy") { out = Fit::Roomy; return true; }
    if (s == "tight") { out = Fit::Tight; return true; }
    if (s == "degraded") { out = Fit::Degraded; return true; }
    if (s == "refused") { out = Fit::Refused; return true; }
    return false;
}

// One line to stderr and, when asked, to the caller.  Never more than one line.
void note_line(const std::string& text, std::string* note) {
    std::fprintf(stderr, "hyper: autotune cache: %s\n", text.c_str());
    if (note != nullptr) *note = text;
}

void apply_limits(Tuning& t, const TuningLimits& in) {
    if (in.ram_experts_mib >= 0) t.ram_experts_mib = static_cast<std::uint64_t>(in.ram_experts_mib);
    if (in.prefetch_depth >= 0) t.prefetch_depth = in.prefetch_depth;
    if (in.kv_host >= 0) {
        t.kv_host = in.kv_host != 0;
        if (!t.kv_host && in.kv_host_mib < 0) t.kv_host_mib = 0;
    }
    if (in.kv_host_mib >= 0) t.kv_host_mib = in.kv_host_mib;
    if (in.idx_tier >= 0) {
        t.idx_tier = in.idx_tier != 0;
        if (!t.idx_tier) {
            if (in.idx_tier_ram_mib < 0) t.idx_tier_ram_mib = 0;
            if (in.idx_tier_nvme_mib < 0) t.idx_tier_nvme_mib = 0;
        }
    }
    if (in.idx_tier_ram_mib >= 0) t.idx_tier_ram_mib = in.idx_tier_ram_mib;
    if (in.idx_tier_nvme_mib >= 0) t.idx_tier_nvme_mib = in.idx_tier_nvme_mib;
    if (in.draft_depth >= 0) t.draft_depth = in.draft_depth;
    if (in.prompt_batch >= 0) t.prompt_batch = in.prompt_batch;
    if (in.decode_batch >= 0) t.decode_batch = in.decode_batch;
}

}  // namespace

Tuning autotune(const Measured& m, const ModelWork& work, const ClassNeed* needs, int n,
                const TuningLimits& limits) {
    const Machine mach = machine_of(m, work);
    Tier tiers[Placement::kMax] = {};
    const Placement p = solve(mach, work, needs, n, tiers);
    const FitReport report = assess(m, p, needs, n);

    if (report.fit == Fit::Refused) return refused();

    const ClassId expert_ids[] = {ClassId::RoutedExpert, ClassId::RoutedExpertRam};
    const ClassId kv_ids[] = {ClassId::KvMain};
    const ClassId idx_ids[] = {ClassId::KvIndexerRaw, ClassId::KvIndexerPooled};
    const ClassId draft_ids[] = {ClassId::KvDraft};

    const Split experts = split_of(p, expert_ids, 2);
    const Split kv = split_of(p, kv_ids, 1);
    const Split idx = split_of(p, idx_ids, 2);
    const Split draft = split_of(p, draft_ids, 1);

    Tuning t;
    // Experts: a class in VRAM frees its RAM budget, so only RAM bytes size the
    // pool.  Nothing outside VRAM means there is nothing to prefetch.
    t.ram_experts_mib = mib_ceil(experts.ram);
    const bool experts_off_card = (experts.ram + experts.nvme) > 0;
    t.prefetch_depth =
        experts_off_card ? recommended_prefetch_depth(report.fit, work.configured_prefetch) : 0;

    // KV: anything not in VRAM goes to the host arena; its size is the host share.
    t.kv_host = (kv.ram + kv.nvme) > 0;
    t.kv_host_mib = t.kv_host ? static_cast<int>(mib_ceil(kv.ram + kv.nvme)) : 0;

    // Indexer tier: on only when the index has bytes outside VRAM and none of its
    // classes was demoted.  A demoted arm is turned off rather than left gasping.
    t.idx_tier = (idx.ram + idx.nvme) > 0 && !any_demoted(p, needs, n, idx_ids, 2);
    if (t.idx_tier) {
        t.idx_tier_ram_mib = static_cast<int>(mib_ceil(idx.ram));
        t.idx_tier_nvme_mib = static_cast<int>(mib_ceil(idx.nvme));
    }

    // Drafter: present only when its KV class was passed; off when that class was
    // demoted, otherwise the fit's recommended guess depth.
    if (draft.present) {
        t.draft_depth = any_demoted(p, needs, n, draft_ids, 1)
                            ? 0
                            : recommended_guess_depth(report.fit, work.configured_draft);
    }

    // Batches: a fully resident expert set buys the roomy prefill batch; a degraded
    // fit already carries the copies, so decode drops to the smaller window.
    const bool experts_all_vram = experts.present && (experts.ram + experts.nvme) == 0;
    t.prompt_batch = experts_all_vram ? 2048 : work.prompt_batch;
    t.decode_batch = work.decode_batch;
    if (report.fit == Fit::Degraded && (t.decode_batch <= 0 || t.decode_batch > 64)) {
        t.decode_batch = 64;  // the smaller window the copies can still feed
    }

    t.fit = report.fit;

    // Hand values win, applied last so a dependent size follows an explicit switch.
    apply_limits(t, limits);
    return t;
}

bool load_cache(const std::string& path, const CacheKey& key, Tuning& out, std::string* note) {
    std::ifstream in(path);
    if (!in) return false;  // absent is normal on a first run; no note.

    std::string magic;
    if (!std::getline(in, magic)) return false;
    if (!magic.empty() && magic.back() == '\r') magic.pop_back();
    if (magic != "hyper-autotune-cache") {
        note_line("not a cache file; ignored", note);
        return false;
    }

    std::string line;
    std::string device, driver;
    long long version = -1;
    std::uint64_t vram_mib = 0, model_hash = 0;
    bool have_version = false, have_device = false, have_vram = false;
    bool have_driver = false, have_hash = false;
    bool have_tuning = false;

    Tuning t;
    bool have[10] = {false};
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::size_t at = line.find('=');
        if (at == std::string::npos) continue;
        const std::string k = line.substr(0, at);
        const std::string v = line.substr(at + 1);
        long long iv = 0;
        if (k == "version") {
            if (!parse_int(v, iv)) continue;
            version = iv;
            have_version = true;
        } else if (k == "device") {
            device = v;
            have_device = true;
        } else if (k == "vram_mib") {
            if (!parse_int(v, iv) || iv < 0) continue;
            vram_mib = static_cast<std::uint64_t>(iv);
            have_vram = true;
        } else if (k == "driver") {
            driver = v;
            have_driver = true;
        } else if (k == "model_hash") {
            if (!parse_int(v, iv) || iv < 0) continue;
            model_hash = static_cast<std::uint64_t>(iv);
            have_hash = true;
        } else if (k == "ram_experts_mib") {
            if (!parse_int(v, iv) || iv < 0) continue;
            t.ram_experts_mib = static_cast<std::uint64_t>(iv);
            have[0] = true;
        } else if (k == "prefetch_depth") {
            if (!parse_int(v, iv)) continue;
            t.prefetch_depth = static_cast<int>(iv);
            have[1] = true;
        } else if (k == "kv_host") {
            if (!parse_bool(v, t.kv_host)) continue;
            have[2] = true;
        } else if (k == "kv_host_mib") {
            if (!parse_int(v, iv)) continue;
            t.kv_host_mib = static_cast<int>(iv);
            have[3] = true;
        } else if (k == "idx_tier") {
            if (!parse_bool(v, t.idx_tier)) continue;
            have[4] = true;
        } else if (k == "idx_tier_ram_mib") {
            if (!parse_int(v, iv)) continue;
            t.idx_tier_ram_mib = static_cast<int>(iv);
            have[5] = true;
        } else if (k == "idx_tier_nvme_mib") {
            if (!parse_int(v, iv)) continue;
            t.idx_tier_nvme_mib = static_cast<int>(iv);
            have[6] = true;
        } else if (k == "draft_depth") {
            if (!parse_int(v, iv)) continue;
            t.draft_depth = static_cast<int>(iv);
            have[7] = true;
        } else if (k == "prompt_batch") {
            if (!parse_int(v, iv)) continue;
            t.prompt_batch = static_cast<int>(iv);
            have[8] = true;
        } else if (k == "decode_batch") {
            if (!parse_int(v, iv)) continue;
            t.decode_batch = static_cast<int>(iv);
            have[9] = true;
        } else if (k == "fit") {
            if (!parse_fit(v, t.fit)) continue;
            have_tuning = true;
        }
    }

    if (!have_version) {
        note_line("cache has no version; ignored", note);
        return false;
    }
    if (version != kAutotuneCacheVersion) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "version %lld != %d; ignored", version,
                      kAutotuneCacheVersion);
        note_line(buf, note);
        return false;
    }
    if (!have_device || !have_vram || !have_driver || !have_hash) {
        note_line("cache key incomplete; ignored", note);
        return false;
    }
    if (device != key.device || vram_mib != key.vram_mib || driver != key.driver ||
        model_hash != key.model_hash) {
        note_line("cache key mismatch; ignored", note);
        return false;
    }

    bool fields_ok = have_tuning;
    for (int i = 0; i < 10; ++i) fields_ok = fields_ok && have[i];
    if (!fields_ok) {
        note_line("cache is incomplete; ignored", note);
        return false;
    }

    out = t;  // applied whole, only after every check passed
    return true;
}

bool save_cache(const std::string& path, const CacheKey& key, const Tuning& t) {
    std::ofstream out(path, std::ios::trunc);
    if (!out) return false;
    out << "hyper-autotune-cache\n";
    out << "version=" << kAutotuneCacheVersion << "\n";
    out << "device=" << key.device << "\n";
    out << "vram_mib=" << key.vram_mib << "\n";
    out << "driver=" << key.driver << "\n";
    out << "model_hash=" << key.model_hash << "\n";
    out << "ram_experts_mib=" << t.ram_experts_mib << "\n";
    out << "prefetch_depth=" << t.prefetch_depth << "\n";
    out << "kv_host=" << (t.kv_host ? 1 : 0) << "\n";
    out << "kv_host_mib=" << t.kv_host_mib << "\n";
    out << "idx_tier=" << (t.idx_tier ? 1 : 0) << "\n";
    out << "idx_tier_ram_mib=" << t.idx_tier_ram_mib << "\n";
    out << "idx_tier_nvme_mib=" << t.idx_tier_nvme_mib << "\n";
    out << "draft_depth=" << t.draft_depth << "\n";
    out << "prompt_batch=" << t.prompt_batch << "\n";
    out << "decode_batch=" << t.decode_batch << "\n";
    out << "fit=" << fit_name(t.fit) << "\n";
    return out.good();
}

std::string explain(const Tuning& t, const FitReport& fit) {
    std::ostringstream os;
    os << "auto: fit=" << fit_name(t.fit) << " ceiling=" << fit.decode_ceiling_tps
       << "t/s copies=" << fit.copies_per_step_ms << "ms shortfall=" << fit.shortfall_bytes
       << "B\n";
    os << "auto: experts ram=" << t.ram_experts_mib << "MiB prefetch=" << t.prefetch_depth
       << "\n";
    os << "auto: kv host=" << (t.kv_host ? 1 : 0) << " ram=" << t.kv_host_mib << "MiB\n";
    os << "auto: index tier=" << (t.idx_tier ? 1 : 0) << " ram=" << t.idx_tier_ram_mib
       << "MiB nvme=" << t.idx_tier_nvme_mib << "MiB\n";
    os << "auto: drafter depth=" << t.draft_depth << "\n";
    os << "auto: batches prompt=" << t.prompt_batch << " decode=" << t.decode_batch;
    return os.str();
}

}  // namespace hyper::net_load
