// src/hyper/arch/qwen4/runtime/cli/args.cpp - the host's command line, argv in its order.
//
// One pass over argv, split out of main() whole: the same if / else-if chain, in the same order,
// with the same messages and the same exit codes.  It stops the process for --version, --warm and
// --help, and writes everything else into Args.  main() reads the environment after this returns,
// so an env read that backs a flag keeps its place after the parse.
#include "runtime/cli/cli.hpp"
#include "runtime/cli/defaults.hpp"

#include "platform/device.hpp"
#include "kernels/misc/kernels.hpp"
#include "runtime/main_cli_env.hpp"

#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#ifndef HYPER_VERSION
#define HYPER_VERSION "dev"
#endif
#if __has_include("hyper_build_stamp.hpp")
#include "hyper_build_stamp.hpp"
#endif
#ifndef HYPER_BUILD_ID
#define HYPER_BUILD_ID "unstamped"
#endif

namespace hyper::cli {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// A --tokens, --eos-ids or --follow value: decimal ids separated by commas.  main.cpp keeps its
// own copy for the serve protocol's GEN line (parse_gen), which parses the same text.
bool parse_ids(const char* s, std::vector<int32_t>& out) {
    out.clear();
    while (*s == ' ') ++s;
    while (*s != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v < 0 || v > INT32_MAX) return false;
        out.push_back((int32_t) v);
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') ++s;
        else if (*s != '\0') return false;
    }
    return !out.empty();
}

}  // namespace

int parse_args(int argc, char** argv, Args& out) {
    Options& o = out.o;
    CacheFlags& cache = out.cache;
    Sampling& s = out.sampling;
    bool& want_serve = out.want_serve;
    long long& max_new = out.max_new;
    int& top_probs = out.top_probs;
    int& ngram_match = out.ngram_match;
    int& mtp_guesses = out.mtp_guesses;
    int& ngram_guesses = out.ngram_guesses;
    int& image_pad = out.image_pad;
    int& check = out.check;
    bool& mtp_on = out.mtp_on;
    bool& draft_head_on = out.draft_head_on;
    bool& ngram_on = out.ngram_on;
    std::string& images = out.images;
    std::string& pinned = out.pinned;
    std::string& cpu_cores = out.cpu_cores;
    std::string& cpu_threads = out.cpu_threads;
    std::vector<int32_t>& ids = out.ids;
    std::vector<int32_t>& eos = out.eos;
    std::vector<int32_t>& follow = out.follow;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "hyper: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--version" || a == "-V") {
            std::printf("hyper %s\nbuild %s\ncuda arch %s\n", HYPER_VERSION, HYPER_BUILD_ID, hyper::core::compiled_gpu_archs());
            return 0;
        }
        // --defaults: print the run defaults this binary was built with, one row a line, then exit.  A lab
        // newer than the binary reads them here instead of its own tables, so an older engine still starts.
        if (a == "--defaults") {
            print_defaults();
            return 0;
        }
        // --warm: bring up the CUDA driver, the card's primary context and cuBLAS, then exit.  The lab runs it once at
        // boot: on a laptop the first CUDA context of a Windows session wakes the discrete card and loads the driver
        // libraries, which the first model otherwise pays for as a long stall on the load screen.
        if (a == "--warm") {
            const auto t0 = Clock::now();
            const cudaError_t up = cudaFree(0);
            if (up != cudaSuccess) {
                std::fprintf(stderr, "hyper: warm: the card did not start (%s)\n", cudaGetErrorString(up));
                return 1;
            }
            cudaStream_t stream = nullptr;
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess || !stream) {
                std::fprintf(stderr, "hyper: warm: no stream for the card\n");
                return 1;
            }
            void* blas = hyper::blas_create(stream);
            if (blas) hyper::blas_destroy(blas);
            cudaDeviceSynchronize();
            cudaStreamDestroy(stream);
            std::fprintf(stderr, "hyper: warm: card and cuBLAS ready in %.1f s\n", ms_since(t0) / 1000.0);
            return 0;
        }
        if (a == "--model") o.model = val();
        else if (a == "--mmproj") o.mmproj = val();
        else if (a == "--serve") want_serve = true;
        else if (a == "--max-context") o.max_context = std::atoi(val());
        else if (a == "--threads") o.threads = std::atoi(val());
        else if (a == "--cpu-cores") cpu_cores = val();
        else if (a == "--cpu-threads") cpu_threads = val();
        else if (a == "--vram-reserve-mib") o.vram_reserve_mib = std::atoi(val());
        else if (a == "--phase-swap") {   // P,D: free VRAM a prompt read keeps, and one an answer keeps
            const std::string v = val();
            const size_t c = v.find(',');
            if (c == std::string::npos) {
                std::fprintf(stderr, "hyper: --phase-swap takes P,D: MiB free for a prompt read and for an answer\n");
                return 2;
            }
            o.phase_prefill_mib = std::atoi(v.substr(0, c).c_str());
            o.phase_decode_mib = std::atoi(v.c_str() + c + 1);
            if (o.phase_prefill_mib < 0 || o.phase_decode_mib < 0) {
                std::fprintf(stderr, "hyper: --phase-swap: both numbers are 0 or more\n");
                return 2;
            }
        }
        else if (a == "--vram-pool") o.vram_pool = true;
        else if (a == "--expert-profile") o.profile = val();
        else if (a == "--pinned-session") pinned = val();
        else if (a == "--no-gpu-experts") o.gpu_experts = false;
        else if (a == "--any-node") o.stay_near = false;
        else if (a == "--lock-experts") o.lock_experts = true;
        else if (a == "--no-graphs") o.graphs = false;
        else if (a == "--kv-whole") o.kv_grow = false;
        else if (a == "--kv-rotate") o.kv_rotate = true;
        else if (a == "--kv-host") o.kv_host_mib = o.kv_host_mib < 1 ? 1 : o.kv_host_mib;
        else if (a.rfind("--kv-host-mib=", 0) == 0) o.kv_host_mib = std::max(1, std::atoi(a.c_str() + 14));
        // --kv-slab-mib sizes the VRAM slab a runner gets when the host tier is already on; 0 keeps the
        // built-in 256.  It is a separate setting from --kv-host-mib and never turns the tier on.
        else if (a == "--kv-slab-mib") o.kv_slab_mib = std::atoi(val());
        else if (a == "--kv") {
            const std::string fmt = val();
            o.kv_given = true;
            if (fmt == "fp16") o.kv_format = KvFmt::kFp16;
            else if (fmt == "q8_0") o.kv_format = KvFmt::kQ8_0;
            else if (fmt == "q4_0") o.kv_format = KvFmt::kQ4_0;
            else if (fmt == "int8") o.kv_format = KvFmt::kInt8;
            else if (fmt == "int8k") o.kv_format = KvFmt::kInt8K;
            else {
                std::fprintf(stderr, "hyper: --kv %s: unknown format (use fp16, q8_0, q4_0, int8 or int8k)\n",
                             fmt.c_str());
                std::exit(2);
            }
        }
        // Qwen4's two knobs.  The unit reads them from the environment when it loads; a flag writes the
        // same variable before the engine is created, and the other units ignore it.  A repeat wins.
        else if (a == "--ple-cache-mb" || a == "--qsa-top") {
            const char* key = a == "--ple-cache-mb" ? "HYPER_QWEN4_PLE_CACHE_MB" : "HYPER_QWEN4_QSA_TOP";
            std::string err;
            if (const int rc = hyper::hostcli::apply_count_env(a.c_str(), val(), key, &err); rc != 0) {
                std::fprintf(stderr, "hyper: %s\n", err.c_str());
                return rc;
            }
        }
        // The indexer cache's storage.  A Qwen4 knob, so the flag writes the unit's own environment variable and
        // the other units never read it.  q4_0 is the unit's default; q8_0 and f16 stay selectable.
        else if (a == "--idx-kv") {
            static const char* const kFmts[] = {"q4_0", "q8_0", "f16", nullptr};
            std::string err;
            if (const int rc = hyper::hostcli::apply_text_env("--idx-kv", val(), "HYPER_QWEN4_IDX_KV", kFmts, &err);
                rc != 0) {
                std::fprintf(stderr, "hyper: %s\n", err.c_str());
                return rc;
            }
        }
        else if (a == "--window") o.window = std::atoi(val());
        // Three separate drafters: --mtp is the model's block, --draft is a separate head (needs --draft-model),
        // --ngram is the suffix lookup.  A model runs one block at most, so the two block sources are exclusive.
        else if (a == "--mtp") {
            const std::string v = val();
            mtp_on = !(v == "off" || v == "0" || v == "no");
        } else if (a == "--draft") {
            const std::string v = val();
            draft_head_on = !(v == "off" || v == "0" || v == "no");
        } else if (a == "--ngram") {
            const std::string v = val();
            ngram_on = !(v == "off" || v == "0" || v == "no");
        } else if (a == "--mtp-guesses") {
            // auto: the adaptive gear (HYPER_QWEN4_ADAPT_WINDOW), a 1-2-3 depth decided on a 2-second clock.
            // A number pins that many guesses, exactly as asked; 0 turns the block's guessing off.
            const std::string g = val();
            if (g == "auto") {
                mtp_guesses = -1;
            } else {
                mtp_guesses = std::atoi(g.c_str());
                if (mtp_guesses < 0 || mtp_guesses > 7) {
                    std::fprintf(stderr, "hyper: --mtp-guesses is 0 to 7, or auto\n");
                    return 2;
                }
            }
        } else if (a == "--mtp-min-p") {
            // The drafter's own sampling, not the target's: a guess under this share of the draft distribution is
            // dropped, because it is rarely accepted and still costs a row.
            o.mtp_min_p = std::strtof(val(), nullptr);
            if (o.mtp_min_p < 0.f || o.mtp_min_p > 1.f) {
                std::fprintf(stderr, "hyper: --mtp-min-p is 0 to 1\n");
                return 2;
            }
        } else if (a == "--mtp-top-p") {
            o.mtp_top_p = std::strtof(val(), nullptr);
            if (o.mtp_top_p < 0.f || o.mtp_top_p > 1.f) {
                std::fprintf(stderr, "hyper: --mtp-top-p is 0 to 1\n");
                return 2;
            }
        } else if (a == "--mtp-temperature") {
            // Under 1 sharpens a guess; 0 is greed, the same pick as any temperature on an argmax.
            o.mtp_temperature = std::strtof(val(), nullptr);
            if (o.mtp_temperature < 0.f || o.mtp_temperature > 4.f) {
                std::fprintf(stderr, "hyper: --mtp-temperature is 0 to 4\n");
                return 2;
            }
        } else if (a == "--mtp-max-depth") {
            // The adaptive gear's ceiling, 1..8: the verify window is at most 8 rows (kWindowMax), and the gear
            // climbs one step a 2-second period only while acceptance stays high at a steady rate, so a ceiling
            // of 8 is earned, never jumped to.  The compiled default stays 3.
            o.mtp_max_depth = std::atoi(val());
            if (o.mtp_max_depth < 1 || o.mtp_max_depth > 8) {
                std::fprintf(stderr, "hyper: --mtp-max-depth is 1 to 8\n");
                return 2;
            }
        } else if (a == "--ngram-guesses") {
            // 0..7 is a fixed depth; "auto" lets the lookup size itself from the measured
            // acceptance between the two ends, which is the default a launcher shows.
            const std::string g = val();
            if (g == "auto") {
                ngram_guesses = -1;   // the lookup's own choice; 0..7 are explicit
            } else {
                ngram_guesses = std::atoi(g.c_str());
                if (ngram_guesses < 0 || ngram_guesses > 7) {
                    std::fprintf(stderr, "hyper: --ngram-guesses is 0 to 7, or auto\n");
                    return 2;
                }
            }
        } else if (a == "--ngram-match" || a == "--lookup") {
            ngram_match = std::atoi(val());
            if (ngram_match < 0) {
                std::fprintf(stderr, "hyper: --ngram-match is 0 or more\n");
                return 2;
            }
        } else if (a == "--no-draft") {
            mtp_on = false;
            draft_head_on = false;
        }
        else if (a == "--draft-model") o.draft_model = val();
        else if (a == "--dflash2-model") o.dflash2_model = val();
        else if (a == "--expert-swaps") o.expert_swaps = std::atoi(val());
        else if (a == "--expert-policy") {
            const std::string v = val();
            if (v == "adaptive" || v == "1") o.expert_policy = 1;
            else if (v == "classic" || v == "0") o.expert_policy = 0;
            else {
                std::fprintf(stderr, "hyper: --expert-policy is classic or adaptive\n");
                return 2;
            }
        }
        else if (a == "--expert-stage-mib") {
            o.expert_stage_mib = std::atoi(val());
            if (o.expert_stage_mib < 0) {
                std::fprintf(stderr, "hyper: --expert-stage-mib is 0 or more\n");
                return 2;
            }
        }
        else if (a == "--expert-admit") {
            const std::string v = val();
            if (v == "v2" || v == "2" || v == "adaptive") o.expert_admit = 1;
            else if (v == "v1" || v == "1" || v == "classic") o.expert_admit = 0;
            else {
                std::fprintf(stderr, "hyper: --expert-admit is v1 or v2\n");
                return 2;
            }
        }
        else if (a == "--ram-experts-mib") o.ram_experts_mib = std::atoll(val());
        else if (a == "--expert-half-min") o.expert_half_min = (float) std::atof(val());
        else if (a == "--expert-half-max") o.expert_half_max = (float) std::atof(val());
        else if (a == "--expert-half-step") o.expert_half_step = (float) std::atof(val());
        else if (a == "--expert-adapt-every") o.expert_adapt_every = std::atoll(val());
        else if (a == "--expert-admit-margin") o.expert_admit_margin = (float) std::atof(val());
        else if (a == "--expert-margin") o.expert_margin = (float) std::atof(val());
        else if (a == "--expert-hit-target") o.expert_hit_target = (float) std::atof(val());
        else if (a == "--expert-stage-min-share") o.expert_stage_min_share = std::atoi(val());
        else if (a == "--tail-skip") {
            const std::string v = val();
            if (v == "auto") {
                o.tail_skip_auto = true;
                o.tail_skip = 0;
            } else {
                o.tail_skip_auto = false;
                o.tail_skip = std::atoi(v.c_str());
            }
        }
        else if (a == "--skip-weight") o.skip_weight = (float) std::atof(val());
        else if (a == "--cache-bias") o.cache_bias = (float) std::atof(val());
        else if (a == "--layer-split") o.layer_split = val();
        // --concurrency N is the worker count the owner asks for; o.batch is the number of extra
        // sequences, so N workers is --batch (N-1).  --batch/--slots keep their old meaning for
        // presets written before the name existed.
        else if (a == "--concurrency" || a == "--parallel") {
            const int workers = std::atoi(val());
            o.batch = workers > 0 ? workers - 1 : 0;
        }
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(val());
        else if (a == "--batch-mtp") o.batch_mtp = true;
        else if (a == "--check-batch") check = std::atoi(val());
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(val());
        else if (a == "--prompt-batch") o.prompt_batch = std::atoi(val());
        else if (a == "--stage-mib") o.stage_mib = std::atoi(val());
        else if (a == "--stage-ahead") o.stage_ahead = std::atoi(val());
        else if (a == "--stage-read-mib") o.stage_read_mib = std::atoi(val());
        else if (a == "--cpu-share") o.cpu_share = (float) std::atof(val());
        else if (a == "--prompt-cache") cache.o.checkpoints = std::atoi(val());
        else if (a == "--prompt-cache-every") cache.o.every = std::atoll(val());
        else if (a == "--conversation-cache-mib") {
            const std::string v = val();
            cache.park_auto = v == "auto";
            cache.o.park_mib = cache.park_auto ? 0 : std::atoll(v.c_str());
        }
        else if (a == "--conversation-cache-slots") cache.o.park_slots = std::atoi(val());
        else if (a == "--conversation-cache-min-tokens") cache.o.park_min = std::atoll(val());
        else if (a == "--conversation-cache-min-free-mib") cache.min_free_mib = std::atoll(val());
        // The conversation disk tier (HYPER_QWEN4_CONV_DISK, off by default): the directory and the
        // byte budget the RAM-admission point reads.  Both are held in conv_disk_setting() beside the
        // arm's compiled default; no directory or no budget is no disk write, today's path.
        else if (a == "--conversation-cache-disk-dir") conv_disk_setting().dir = val();
        else if (a == "--conversation-cache-disk-mib") conv_disk_setting().mib = std::atoll(val());
        else if (a == "--dump-layers") o.dump = true;
        else if (a == "--images") images = val();
        else if (a == "--image-pad") image_pad = std::atoi(val());
        else if (a == "--top-probs") top_probs = std::atoi(val());
        else if (a == "--max-new") max_new = std::atoll(val());
        else if (a == "--temperature") s.temperature = std::strtof(val(), nullptr);
        else if (a == "--top-k") s.top_k = std::atoi(val());
        else if (a == "--top-p") s.top_p = std::strtof(val(), nullptr);
        else if (a == "--min-p") s.min_p = std::strtof(val(), nullptr);
        else if (a == "--seed") s.seed = std::strtoull(val(), nullptr, 10);
        else if (a == "--tokens" || a == "--eos-ids" || a == "--follow") {
            if (!parse_ids(val(), a == "--tokens" ? ids : a == "--eos-ids" ? eos : follow)) {
                std::fprintf(stderr, "hyper: %s takes token ids separated by commas\n", a.c_str());
                return 2;
            }
        } else {
            if (a != "--help" && a != "-h") { std::fprintf(stderr, "hyper: unknown option %s\n", a.c_str()); usage(); return 2; }
            usage();
            return 0;
        }
    }
    return kParseContinue;
}

}  // namespace hyper::cli
