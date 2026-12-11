#!/usr/bin/env bash
# tests/run/hyper-tests.sh - the control panel for tests/, on Linux and macOS.
#
#   tests/run/hyper-tests.sh              run the fast suite
#   tests/run/hyper-tests.sh -l           list the catalogue
#   tests/run/hyper-tests.sh gpu          run one folder
#   tests/run/hyper-tests.sh -p           precommit: the suite plus the repository checks
#
# Exit 0 when every test passed, 1 when one failed, 2 on a usage error.  No test needs a GPU, a
# model, a network or a server.
set -u

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tests_root="$(dirname "$here")"
dev_root="$(dirname "$tests_root")"
folders=(core gpu isa arch quality speed overload edge prod)
compiled=(autotune_test fit_test disk_page_io_test probe_test qwen4_raw_store_test disk_tier_test balancer_test arbiter_test traffic_test kv_park_store_test qwen4_idx_tier_test gpu_lane_test cuda_arch_test lane_occupancy_test kv_footprint_test quant_roundtrip_test numerics_test capacity_guard_test tdr_budget_test hold_quota_test qwen4_profile_test vision_registry_test qwen4_geometry_test qwen4_gdn_math_test qwen4_shexp_test cpu_pin_list_test workers_pipeline_test qwen4_replay_test qwen4_block_batch_test stage_plan_test dev_log_test dev_env_test halves_policy_test dev_steps_test qwen4_prefill_rules_test read_policy_test cache_policy_test env_policy_test net_load_classes_test net_load_report_test heat_map_test expert_tiers_test draft_prefetch_test kv_page_table_test kv_prefix_test kv_lru_test kv_draft_ring_test kv_arena_test net_load_schedule_test qwen4_moe_count_parity_test activation_test qwen4_activation_matrix_test qwen4_layer_complete_test qwen4_dense_chunk_test qwen4_ple_split_test doorbell_test qwen4_lane_tier_test head_subset_test cache_decay_test latency_census_test sel_doorbell_test ple_latency_test output_lin_draft_test mtp_gear_test keepwarm_test launcher_defaults_test phase_warm_test kv_append_ring_test portability_hygiene_test stage_chunk_plan_test kv_ring_guard_test prefill_room_test cpu_pipe_test cpu_down_test step_drain_test attn_fast_plan_test capture_miss_test miss_promote_test cpu_spin_placement_test layer_graph_test cpu_pool_budget_test cpu_run_tile_test cpu_path_layout_test host_path_test policy_v3_test device_route_test mmvq_slots_wide_stride_test tier_plan_test netload_executor_test expert_predictor_test mixed_route_test qwen4_low_residency_rules_test qwen4_steps_guesses_gate_test qwen4_qsa_window_test qwen4_cpu_share_test mixed_tail_test cpu_join_map_test cache_plan_bind_test ple_row_dispatch_test qwen4_ple_row_ring_test qwen4_cpu_q5k_test qwen4_cpu_silu_test qwen4_cpu_quant_test moe_fused_iq_test moe_persistent_test hc_gr_fused_test attend_two_cells_test gdn_wide64_test prefill_mmq_down_test fat_build_lanes_test qsa_select_radix_test qwen4_seq_state_test hc_merge1_test qwen4_ple_ahead_test qwen4_mapped_tier_test qwen4_video_frames_test)
search=(build-check build-check/Release build/Release build build-hyper/Release build-hyper)

list=0
precommit=0
filter=""
for arg in "$@"; do
    case "$arg" in
        -l|--list) list=1 ;;
        -p|--precommit) precommit=1 ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) filter="$arg" ;;
    esac
done

find_exe() {
    local name="$1"
    for dir in "${search[@]}"; do
        if [ -x "$dev_root/$dir/$name" ]; then echo "$dev_root/$dir/$name"; return 0; fi
    done
    return 1
}

collect() {
    for folder in "${folders[@]}"; do
        [ -d "$tests_root/$folder" ] || continue
        for f in "$tests_root/$folder"/*_test.py; do
            [ -e "$f" ] || continue
            echo "$folder/$(basename "$f")|py|$f"
        done
        for f in "$tests_root/$folder"/*_test.ps1; do
            [ -e "$f" ] || continue
            echo "$folder/$(basename "$f")|ps1|$f"
        done
    done
    for name in "${compiled[@]}"; do
        home="compiled"
        for folder in "${folders[@]}"; do
            if [ -f "$tests_root/$folder/$name.cpp" ]; then home="$folder"; break; fi
        done
        if exe=$(find_exe "$name"); then echo "$home/$name|exe|$exe"; else echo "$home/$name|missing|"; fi
    done
}

entries=()
while IFS= read -r line; do entries+=("$line"); done < <(collect)

if [ "$list" = 1 ]; then
    echo
    echo "tests/ catalogue"
    last=""
    for e in "${entries[@]}"; do
        name="${e%%|*}"
        folder="${name%%/*}"
        if [ "$folder" != "$last" ]; then echo; echo "  [$folder]"; last="$folder"; fi
        echo "   $name"
    done
    echo
    exit 0
fi

ran=0; failed=0; skipped=0; total="0.0"; fails=()
for e in "${entries[@]}"; do
    name="${e%%|*}"; rest="${e#*|}"; kind="${rest%%|*}"; path="${rest#*|}"
    if [ -n "$filter" ] && [[ "$name" != *"$filter"* ]]; then continue; fi
    if [ "$kind" = "missing" ]; then
        skipped=$((skipped+1)); printf "  %-5s %6s  %-46s %s\n" "SKIP" "-" "$name" "not built"; continue
    fi
    start=$(date +%s%N)
    out=""
    case "$kind" in
        py) out=$(python3 "$path" 2>&1) ;;
        ps1) out=$(pwsh -NoProfile -File "$path" 2>&1) ;;
        exe) out=$("$path" 2>&1) ;;
    esac
    code=$?
    end=$(date +%s%N)
    secs=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.2f",(b-a)/1e9}')
    total=$(awk -v a="$total" -v b="$secs" 'BEGIN{printf "%.2f",a+b}')
    tail=$(echo "$out" | grep -v '^$' | tail -n 1)
    ran=$((ran+1))
    if [ "$code" -eq 0 ]; then
        printf "  %-5s %6ss  %-46s %s\n" "ok" "$secs" "$name" "$tail"
    else
        failed=$((failed+1)); fails+=("$name")
        printf "  %-5s %6ss  %-46s %s\n" "FAIL" "$secs" "$name" "$tail"
    fi
done

if [ "$precommit" = 1 ]; then
    echo
    echo "repository checks"
    if git -C "$dev_root" -c core.whitespace=cr-at-eol diff --check >/dev/null 2>&1; then
        echo "  ok    git diff --check"
    else
        echo "  FAIL  git diff --check"; failed=$((failed+1)); fails+=("git diff --check")
    fi
    staged=$(git -C "$dev_root" diff --cached --name-only 2>/dev/null | grep -E '(^|/)build[^/]*/|\.(gguf|exe|dll|so|dylib|o|obj|lib)$' || true)
    if [ -n "$staged" ]; then
        echo "  FAIL  build output or a binary is staged"; failed=$((failed+1)); fails+=("staged")
    else
        echo "  ok    no build output staged"
    fi
fi

echo
printf "%s ran, %s failed, %s skipped, %ss\n" "$ran" "$failed" "$skipped" "$total"
if [ "$failed" -gt 0 ]; then
    echo "FAILED:"
    for f in "${fails[@]}"; do echo "  $f"; done
    exit 1
fi
exit 0
