// src/hyper/arch/qwen4/ple/block/qwen4_ple_block.cpp - see qwen4_ple.hpp.  The table's own maths: the block
// geometry, the row dequantiser in nine formats, the 64-bit n-gram hash, the per-token row lookup, and the
// open-time structural check.  This is the host glue the per-token path feeds the kernels; the streaming
// reader lives under ../reader/ and the prefetch ring under ../prefetch/.  No I/O and no state here.
#include "../qwen4_ple.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace hyper::qwen4 {

namespace {

/// IQ4_NL's 16 signed codes.  Low nibble of qs[j] is element j, high nibble is element j+16.
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

/// Exact fp16 bits -> f32, including the subnormals (a quant scale may land there).  Local copy: this
/// module is self-contained and must not depend on the inherited PLE reader or its kernel headers.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++s;
            }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

/// Exact bf16 bits -> f32.
float bf16_to_f32(uint16_t h) {
    const uint32_t out = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

/// E4M3FN (as ggml's F8_E4M3 carries): 1 sign, 4 exponent bits biased 7, 3 mantissa bits.  The all-ones
/// exponent with a nonzero mantissa is NaN.  A byte of 0x7F/0xFF is the only NaN the format has.
float f8_e4m3_to_f32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.f : 1.f;
    const int ex = (b >> 3) & 0x0F;
    const int man = b & 0x07;
    if (ex == 0) return sign * (float) man * (1.f / 1024.f);  // subnormal: man * 2^-9
    if (ex == 0x0F) return man == 7 ? NAN : sign * (1.f + (float) man * (1.f / 8.f)) * 256.f;
    const float m = 1.f + (float) man * (1.f / 8.f);
    return sign * m * std::ldexp(1.f, ex - 7);
}

uint16_t read_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

}  // namespace

// -------------------------------------------------------------------------------------------------- formats
const char* ple_type_name(int type) {
    switch (type) {
        case kPleF32: return "F32";
        case kPleF16: return "F16";
        case kPleQ4_0: return "Q4_0";
        case kPleQ5_0: return "Q5_0";
        case kPleQ5_1: return "Q5_1";
        case kPleQ8_0: return "Q8_0";
        case kPleIQ4_NL: return "IQ4_NL";
        case kPleBF16: return "BF16";
        case kPleTQ1_0: return "TQ1_0";
        case kPleTQ2_0: return "TQ2_0";
        case kPleF8_E4M3: return "F8_E4M3";
        default: return "unknown";
    }
}

int ple_block_values(int type) {
    switch (type) {
        case kPleF32:
        case kPleF16:
        case kPleBF16:
        case kPleF8_E4M3: return 1;
        case kPleQ4_0:
        case kPleQ5_0:
        case kPleQ5_1:
        case kPleQ8_0:
        case kPleIQ4_NL: return 32;
        default: return 0;
    }
}

int ple_block_bytes(int type) {
    switch (type) {
        case kPleF32: return 4;
        case kPleF16: return 2;
        case kPleBF16: return 2;
        case kPleF8_E4M3: return 1;
        case kPleQ4_0: return 18;
        case kPleQ5_0: return 22;
        case kPleQ5_1: return 24;
        case kPleQ8_0: return 34;
        case kPleIQ4_NL: return 18;
        default: return 0;
    }
}

std::string ple_type_refusal(int type, const char* tensor_name) {
    const std::string where =
        tensor_name != nullptr && tensor_name[0] != '\0' ? std::string(tensor_name) + ": " : std::string();
    if (type == kPleTQ1_0 || type == kPleTQ2_0) {
        return "qwen4 ple: " + where + "tensor type " + std::to_string(type) + " (" + ple_type_name(type) +
               ") is a ternary block type; the engine refuses ternary rows and cannot serve this table";
    }
    if (ple_block_values(type) == 0) {
        return "qwen4 ple: " + where + "tensor type " + std::to_string(type) + " (" + ple_type_name(type) +
               ") is not a row format this reader decodes (F32 F16 BF16 F8_E4M3 Q4_0 Q5_0 Q5_1 Q8_0 IQ4_NL)";
    }
    return {};
}

int64_t ple_row_bytes_for(int type, int64_t dim) {
    const int bv = ple_block_values(type);
    if (bv <= 0 || dim <= 0 || dim % bv != 0) return 0;
    return dim / bv * (int64_t) ple_block_bytes(type);
}

bool ple_dequant_row(int type, const uint8_t* row, int dim, float* out) {
    const int bv = ple_block_values(type);
    if (bv <= 0 || row == nullptr || out == nullptr || dim <= 0 || dim % bv != 0) return false;
    if (type == kPleF32) {
        std::memcpy(out, row, (size_t) dim * 4);
        return true;
    }
    const int blocks = dim / bv;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* blk = row + (size_t) b * (size_t) ple_block_bytes(type);
        float* o = out + (size_t) b * (size_t) bv;
        switch (type) {
            case kPleF16:
                o[0] = f16_to_f32(read_u16(blk));
                break;
            case kPleBF16:
                o[0] = bf16_to_f32(read_u16(blk));
                break;
            case kPleF8_E4M3:
                o[0] = f8_e4m3_to_f32(blk[0]);
                break;
            case kPleQ8_0: {
                const float d = f16_to_f32(read_u16(blk));
                const int8_t* qs = (const int8_t*) (blk + 2);
                for (int j = 0; j < 32; ++j) o[j] = (float) qs[j] * d;
                break;
            }
            case kPleQ4_0: {
                const float d = f16_to_f32(read_u16(blk));
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    o[j] = (float) ((int) (qs[j] & 0x0F) - 8) * d;
                    o[j + 16] = (float) ((int) (qs[j] >> 4) - 8) * d;
                }
                break;
            }
            case kPleQ5_0: {
                const float d = f16_to_f32(read_u16(blk));
                const uint8_t* qh = blk + 2;
                const uint8_t* qs = blk + 6;
                const uint32_t h = (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) |
                                   ((uint32_t) qh[3] << 24);
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int) (qs[j] & 0x0F) | (int) (((h >> j) & 1u) << 4);
                    const int x1 = (int) (qs[j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4);
                    o[j] = (float) (x0 - 16) * d;
                    o[j + 16] = (float) (x1 - 16) * d;
                }
                break;
            }
            case kPleQ5_1: {
                const float d = f16_to_f32(read_u16(blk));
                const float m = f16_to_f32(read_u16(blk + 2));
                const uint8_t* qh = blk + 4;
                const uint8_t* qs = blk + 8;
                const uint32_t h = (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) |
                                   ((uint32_t) qh[3] << 24);
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int) (qs[j] & 0x0F) | (int) (((h >> j) & 1u) << 4);
                    const int x1 = (int) (qs[j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4);
                    o[j] = (float) x0 * d + m;
                    o[j + 16] = (float) x1 * d + m;
                }
                break;
            }
            case kPleIQ4_NL: {
                const float d = f16_to_f32(read_u16(blk));
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    o[j] = d * (float) kIq4Nl[qs[j] & 0x0F];
                    o[j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
                }
                break;
            }
            default:
                return false;
        }
    }
    return true;
}

// --------------------------------------------------------------------------------------------------- hash
uint64_t ple_hash(const int64_t* ctx, const uint64_t* mult, int n) {
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ple_rows_for_context(const PleTableMeta& meta, int32_t tok, int32_t prev1, int32_t prev2, uint32_t* out) {
    int64_t ctx[kPleMaxNgram];
    ctx[0] = tok;
    const int32_t prev[2] = {prev1, prev2};
    bool cut = false;
    for (int s = 1; s < meta.ngram; ++s) {
        // Both the value and the cut are evaluated against the same predecessor, and the cut is evaluated
        // first, so an EOS at t-1 replaces t-1 AND t-2 with EOS.  Store, then cut, is one token too much.
        const int32_t p = cut ? -1 : (s <= 2 ? prev[s - 1] : -1);
        cut = cut || p < 0 || p == meta.eos;
        ctx[s] = cut ? meta.eos : p;
    }
    for (int n = 2; n <= meta.ngram; ++n) {
        const uint64_t mixed = ple_hash(ctx, meta.mult, n);
        const int base = (n - 2) * meta.heads_per_ngram;
        for (int g = 0; g < meta.heads_per_ngram; ++g) {
            const int h = base + g;
            if (h >= meta.n_head) break;
            const int64_t v = meta.head_vocab[h] > 0 ? meta.head_vocab[h] : 1;
            out[h] = (uint32_t) ((int64_t) (mixed % (uint64_t) v) + meta.head_offset[h]);
        }
    }
}

// ------------------------------------------------------------------------------------------------- decode
void ple_decode_iq4_nl_row(const uint8_t row[kPleRowBytes], float out[kPleHeadDim]) {    ple_dequant_row(kPleIQ4_NL, row, kPleHeadDim, out);
}

// --------------------------------------------------------------------------------------------------- meta
PleTableMeta::PleTableMeta() {
    for (int i = 0; i < kPleHeads; ++i) {
        head_offset[i] = kPleHeadOffsets[i];
        head_vocab[i] = kPleHeadVocabs[i];
    }
    for (int i = kPleHeads; i < kPleMaxHeads; ++i) {
        head_offset[i] = 0;
        head_vocab[i] = 0;
    }
}

PleTableMeta PleTableMeta::facts() { return PleTableMeta(); }

/// Structural checks every open must pass.  `production` adds the FACTS comparison, which only sets a note:
/// a different but valid table still loads.  Each refusal names the field and the value found.
bool ple_validate_meta(PleTableMeta& m, bool production, std::string& err) {
    const std::string type_err = ple_type_refusal(m.type, m.tensor_name.c_str());
    if (!type_err.empty()) {
        err = type_err;
        return false;
    }
    if (m.head_dim <= 0) {
        err = "qwen4 ple: head width " + std::to_string(m.head_dim) + " is not positive";
        return false;
    }
    if (m.head_dim != kPleHeadDim) {
        err = "qwen4 ple: head width " + std::to_string(m.head_dim) + " is not the " +
              std::to_string(kPleHeadDim) + " values this unit gathers";
        return false;
    }
    const int64_t stride = m.stride();
    if (stride <= 0) {
        err = "qwen4 ple: a row of " + std::to_string(m.head_dim) + " values in " + ple_type_name(m.type) +
              " is not a whole number of blocks";
        return false;
    }
    if (stride > kPleMaxRowBytes) {
        err = "qwen4 ple: a row is " + std::to_string(stride) + " bytes in " + ple_type_name(m.type) +
              ", past the " + std::to_string(kPleMaxRowBytes) + "-byte page this reader serves";
        return false;
    }
    // A caller that read the stride from the tensor (`row_bytes`) must agree with what this row format
    // gives for the tensor's width: a stale trunk-quant stride would slice every row wrongly.
    if (m.row_bytes > 0) {
        const int64_t derived = ple_row_bytes_for(m.type, m.head_dim);
        if (derived > 0 && m.row_bytes != derived) {
            err = "qwen4 ple: " + m.tensor_name + " declares a " + std::to_string(m.row_bytes) + "-byte row in " +
                  ple_type_name(m.type) + ", but " + std::to_string(m.head_dim) + " values are " +
                  std::to_string(derived) + " bytes";
            return false;
        }
    }
    if (m.n_head < 1 || m.n_head > kPleMaxHeads) {
        err = "qwen4 ple: " + std::to_string(m.n_head) + " heads, not 1 to " + std::to_string(kPleMaxHeads);
        return false;
    }
    if (m.ngram < 2 || m.ngram > kPleMaxNgram) {
        err = "qwen4 ple: n-gram size " + std::to_string(m.ngram) + " is not 2 to " +
              std::to_string(kPleMaxNgram);
        return false;
    }
    if (m.heads_per_ngram < 1 || (int64_t) (m.ngram - 1) * m.heads_per_ngram != m.n_head) {
        const int64_t expected = (int64_t) (m.ngram - 1) * m.heads_per_ngram;
        err = "qwen4 ple: " + std::to_string(m.n_head) + " heads declared, but " +
              std::to_string(m.ngram) + " n-grams of " + std::to_string(m.heads_per_ngram) + " heads is " +
              std::to_string(expected);
        return false;
    }
    if (m.rows <= 0) {
        err = "qwen4 ple: table row count " + std::to_string(m.rows) + " is not positive";
        return false;
    }
    if (m.eos < 0) {
        err = "qwen4 ple: EOS token id " + std::to_string(m.eos) + " is negative";
        return false;
    }
    for (int i = 0; i < m.ngram; ++i) {
        if (m.mult[i] == 0) {
            err = "qwen4 ple: layer multiplier " + std::to_string(i) + " is zero";
            return false;
        }
    }
    int64_t running = 0;
    for (int h = 0; h < m.n_head; ++h) {
        if (m.head_vocab[h] <= 0) {
            err = "qwen4 ple: head " + std::to_string(h) + " vocab size " + std::to_string(m.head_vocab[h]) +
                  " is not positive";
            return false;
        }
        if (m.head_offset[h] != running) {
            err = "qwen4 ple: head_offset[" + std::to_string(h) + "] is " + std::to_string(m.head_offset[h]) +
                  ", not the running sum " + std::to_string(running);
            return false;
        }
        running += m.head_vocab[h];
        if (running > m.rows) {
            err = "qwen4 ple: head " + std::to_string(h) + " ends at row " + std::to_string(running) +
                  ", past the table's " + std::to_string(m.rows) + " rows";
            return false;
        }
    }
    if (m.rows > (std::numeric_limits<int64_t>::max() - m.file_offset()) / stride) {
        err = "qwen4 ple: " + std::to_string(m.rows) + " rows of " + std::to_string(stride) +
              " bytes overflow the file offset";
        return false;
    }
    if (production) {
        // The FACTS shape is only an expectation.  A valid table of another shape loads, and the note is
        // what the caller logs.  Nothing here refuses on a literal.
        std::string& note = m.note;
        note.clear();
        auto differ = [&](const std::string& what) {
            if (!note.empty()) note += "; ";
            note += what;
        };
        if (m.rows != kPleRows) differ("table rows " + std::to_string(m.rows) + " (FACTS " + std::to_string(kPleRows) + ")");
        if (m.type != kPleIQ4_NL) differ(std::string("row type ") + ple_type_name(m.type) + " (FACTS IQ4_NL)");
        if (stride != kPleRowBytes) differ("row stride " + std::to_string(stride) + " bytes (FACTS 72)");
        if (m.n_head != kPleHeads) differ(std::to_string(m.n_head) + " heads (FACTS 16)");
    }
    return true;
}

}  // namespace hyper::qwen4
