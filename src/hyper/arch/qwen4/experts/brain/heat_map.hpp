// src/hyper/arch/qwen4/experts/brain/heat_map.hpp - the tiered brain's persisted expert heat map.
//
// The engine's expert profile (format "hyper-expert-profile 2") is a cache order: a count and a hot share a
// row.  The tiered brain needs more than an order - a decayed heat, the token clock it was last seen at, the
// visits behind it and the tier it earned - and the two files are separate on purpose, so a profile reader
// never has to understand a tier and this reader never edits the profile.
//
// The file is a versioned text form, one record a line, so a person can read it and a diff shows what moved.
// Encoding and decoding stay pure string work.  The one place this module touches disk is save(), which writes
// a temp file and renames it over the target so a crash mid-write never leaves half a map; load() reads no file
// either.  Nothing here asks the card or knows the model.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_HEAT_MAP_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_HEAT_MAP_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hyper::expert_brain {

/// One expert's persisted record.  `heat` is a decayed score, finite and >= 0; `last_seen` is the engine's
/// written-token clock, not a wall time; `tier` is a Tier value stored as its small integer.
struct Entry {
    int layer = 0;
    int expert = 0;
    float heat = 0.f;                 // decayed score, finite, >= 0
    unsigned long long last_seen = 0; // written-token clock
    unsigned int visits = 0;
    unsigned char tier = 0;           // 0=out,1=P,2=B,3=W,4=C
};

enum class Tier : unsigned char { Out = 0, Predict = 1, Buffer = 2, Working = 3, Corpus = 4 };

/// The (layer, expert) pair a preload hook asks for, without the scoring fields around it.
struct Key {
    int layer = 0;
    int expert = 0;
    bool operator<(const Key& o) const { return layer != o.layer ? layer < o.layer : expert < o.expert; }
    bool operator==(const Key& o) const { return layer == o.layer && expert == o.expert; }
};

/// Why a text form was refused.  `verdict_line()` is the one line a caller may print; the engine starts cold on
/// any value but Ok, so a file it cannot trust never seeds the cache.
enum class Verdict {
    Ok = 0,
    Malformed = 1,    // not this shape, a bad field, or a record past the cap
    NewerSchema = 2,  // written by a later build whose schema this one does not know
    OtherModel = 3,   // a different GGUF (bytes, arch or sample)
    NoRows = 4,       // readable and this model, but nothing survivable in it
};

const char* verdict_line(Verdict v);

struct Map {
    static constexpr int kSchema = 1;
    static constexpr int kMaxEntries = 10240;
    static constexpr int kTopOverlap = 256;
    // Decay rows a heat is halved by, the file's own half-life.  A policy constant, not a measurement: a row
    // not routed for this many written rows keeps half its heat.
    static constexpr double kHalfLifeRows = 16384.0;
    int version = kSchema;  // the schema the text declares; encode refuses a value this build does not know
    // identity, so a file for another GGUF is ignored rather than trusted
    unsigned long long model_bytes = 0;
    int n_layer = 0, n_expert = 0, n_routed = 0;
    std::string model_sample;  // the engine's 12 MiB sample hash, text
    std::string model_arch;    // e.g. "qwen4exp"
    unsigned long long runs = 0;       // how many launches wrote this file
    unsigned long long updated = 0;    // unix seconds
    unsigned long long rows_seen = 0;  // the written-token clock when this map was written (0 = unknown, old file)
    std::vector<Entry> entries;        // at most kMaxEntries, sorted by (layer, expert)

    /// How many (layer, expert) pairs both this map's top kTopOverlap and other's top kTopOverlap hold, the
    /// "second launch" measurement hook: a stable map keeps most of its hot set, a cold one shares little.
    std::size_t top_256_overlap(const Map& other) const;
};

/// Serialise to the versioned text form.  False when the map cannot be written: more than kMaxEntries rows,
/// a negative shape number, a negative layer or expert, a tier outside 0-4, a heat that is not finite or is
/// negative, or a model arch or sample carrying a space, a newline or other byte the line cannot hold.
/// `out` is untouched on false.
bool encode(const Map& m, std::string& out);

/// Parse the text form.  False on any line it cannot parse, on an unknown schema, on a missing identity key,
/// on a bad identity number, on a tier outside 0-4, and on a file naming more than kMaxEntries records (a
/// refusal, never a silent truncation).  Blank lines are skipped.  A decoded map is sanitized.  A missing
/// `model-sample` line and a missing `rows-seen` line are accepted, so a file from before those keys existed
/// stays readable.
bool decode(const std::string& text, Map& out);

/// The same parse, naming the refusal for the caller's one log line.  decode() is this with Verdict::Ok only.
Verdict decode_why(const std::string& text, Map& out);

/// Read a text form for this exact GGUF, then decay every heat by the rows seen since the file was written
/// (rows_now - rows_seen).  Returns OtherModel when the sample, arch or byte count differs; out is untouched
/// on any refusal.  The caller prints verdict_line() once and starts cold.
Verdict load(const std::string& text, unsigned long long model_bytes, const std::string& arch,
             const std::string& sample, unsigned long long rows_now, Map& out);

/// True when the map was written for this GGUF: bytes and arch must match; the sample must match when the
/// file carries one (an old file with no sample line is accepted).
bool same_model(const Map& m, unsigned long long model_bytes, const std::string& arch,
                const std::string& sample);

/// The n highest-heat (layer, expert) pairs, hottest first.  Ties on heat keep the lower (layer, expert), so the
/// order is the same on every run; fewer than n when the map is smaller.  The engine seeds its cache from this.
std::vector<Key> top_entries(const Map& m, std::size_t n);

/// One decay step: heat *= exp(-rows / half_life_rows), in double and clamped back to a finite float.  Zero rows
/// or a non-positive half-life leaves every heat exactly as it was.
void decay(Map& m, unsigned long long rows, double half_life_rows = Map::kHalfLifeRows);

/// Merge src into dst and return how many rows dst gained.  Both sides decay by `rows` first, then one row per
/// (layer, expert): the hotter heat wins, and an equal heat goes to the row with more visits; visits add, the
/// later last_seen wins, and the winner's tier survives.  The result is sorted by (layer, expert).
int merge(Map& dst, const Map& src, unsigned long long rows, double half_life_rows = Map::kHalfLifeRows);

/// Fold one session's routed-use counts into a map: every entry decays by `rows` first, exactly as load() and
/// merge() decay by the rows seen since a file was written, then each (layer, expert) whose count is non-zero
/// gains `count * heat_per_use` heat (clamped back to a finite float), `count` visits (saturating at the unsigned
/// int range; `count_visits = false` leaves visits alone for a caller that already counted the same picks) and the
/// later of its last_seen and `clock` (the written-token clock).  A counted pair with no row is created at tier
/// Out.  A pair outside `layers` x `n_expert` is ignored, a null `counts` adds nothing, and a zero count adds
/// nothing.  The map is left sorted by (layer, expert).  Returns how many rows the fold added.
int fold_session(Map& m, const std::uint32_t* counts, std::size_t layers, std::size_t n_expert,
                 unsigned long long rows, unsigned long long clock, double heat_per_use = 1.0,
                 double half_life_rows = Map::kHalfLifeRows, bool count_visits = true);

/// Write the map atomically: `<path>.tmp`, flush and close, then rename over the target.  Never throws; a
/// failure prints one line to stderr, removes the temp file and returns false.
bool save(const std::string& path, const Map& m);

/// Sanitize, sort by (layer, expert) and drop the lowest-heat rows beyond kMaxEntries.  Ties in heat keep the
/// lower (layer, expert).  Returns how many rows were dropped.
int trim(Map& m);

/// The same trim against an explicit cap, for a caller that keeps fewer rows than the format allows (the file
/// still accepts up to kMaxEntries; a cap above kMaxEntries is clamped to it, below zero to zero).
int trim(Map& m, int max_entries);

/// Drop a non-finite or negative heat, clamp tier to 0-4, and drop duplicate (layer, expert) rows keeping the
/// higher heat (a tie keeps the first seen).  Returns how many rows were dropped.  Called by decode() and
/// trim().  Visits are unsigned, so a text claiming more than that range is clamped by decode()'s parse, not
/// here.
int sanitize(Map& m);

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_HEAT_MAP_HPP
