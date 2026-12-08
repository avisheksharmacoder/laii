#!/usr/bin/env bash
# ==============================================================================
# lfm-audio v1.0.0-rc1 / v1.0.0 Pre-Flight Verification Harness
#
# Gates:
#   1. Source hygiene (zero legacy global threadpool singleton references + Makefile)
#   2. GCC   scalar         (std + --wrap=malloc + ASan+UBSan + TSan across all 13 suites)
#   3. GCC   avx2-native    (std + --wrap=malloc + ASan+UBSan + TSan across all 13 suites)
#   4. Clang scalar         (std + --wrap=malloc + ASan+UBSan + TSan if clang present)
#   5. Clang avx2-native    (std + --wrap=malloc + ASan+UBSan + TSan if clang present)
#   6. Release artifacts    (lib, cli/cli-offline, example, bench-bin, test-bridges)
#   7. Static symbol audit  (0 heap alloc refs in build/obj/*.o + V1 API exports)
#   8. Dynamic dep hygiene  (ldd allowlist check on CLI, bridge & benchmark)
#   9. Roofline smoke test  (compact FP32 + Raw vs AoSoA Q4_0/Q8_0)
#  10. Android ARM64/I8MM   (cross-compile + ELF/bionic check if NDK present)
#  11. GOLDEN=1 parity      (optional real GGUF + mmproj + .rpack + CLI checks)
# ==============================================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TOTAL_CPUS="$(nproc 2>/dev/null || echo 2)"
JOBS=$(( TOTAL_CPUS > 1 ? TOTAL_CPUS - 1 : 1 ))

LOG_DIR="${LFM_RC_LOG_DIR:-/tmp/lfm_audio_v1_rc_logs}"
BACKBONE_GGUF="${LFM_BACKBONE_GGUF:-}"
MMPROJ_GGUF="${LFM_MMPROJ_GGUF:-}"
FIXTURES_DIR="${LFM_FIXTURES_DIR:-tests/fixtures}"
STRICT_MODE=0
SKIP_CLANG=0
SKIP_ANDROID=0

usage() {
    cat <<EOF
Usage: $0 [options]
  --backbone <file.gguf>   Enable Gate 11 (GOLDEN=1) with backbone GGUF
  --mmproj <file.gguf>     Enable Gate 11 (GOLDEN=1) with mmproj GGUF
  --fixtures <dir>         Golden .bin fixture directory (default: tests/fixtures)
  --jobs <N>               Parallel make jobs (default: N-1 = ${JOBS})
  --log-dir <dir>          Log directory outside build/ (default: ${LOG_DIR})
  --skip-clang             Skip Clang scalar/native gates
  --skip-android           Skip Android NDK cross-compile gate
  --strict                 Treat any SKIP (Clang, Android, GOLDEN=1) as NO-GO
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backbone)     BACKBONE_GGUF="${2:-}"; shift 2 ;;
        --mmproj)       MMPROJ_GGUF="${2:-}"; shift 2 ;;
        --fixtures)     FIXTURES_DIR="${2:-}"; shift 2 ;;
        --jobs)         JOBS="${2:-1}"; shift 2 ;;
        --log-dir)      LOG_DIR="${2:-$LOG_DIR}"; shift 2 ;;
        --skip-clang)   SKIP_CLANG=1; shift ;;
        --skip-android) SKIP_ANDROID=1; shift ;;
        --strict)       STRICT_MODE=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

rm -rf "$LOG_DIR"
mkdir -p "$LOG_DIR"

export ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
export TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1"

if [[ -t 1 ]]; then
    C_GREEN=$'\033[32m'; C_RED=$'\033[31m'; C_YELLOW=$'\033[33m'
    C_CYAN=$'\033[36m';  C_BOLD=$'\033[1m'; C_RESET=$'\033[0m'
else
    C_GREEN=""; C_RED=""; C_YELLOW=""; C_CYAN=""; C_BOLD=""; C_RESET=""
fi

declare -a GATE_NAMES=()
declare -a GATE_STATUS=()
declare -a GATE_SECS=()
declare -a GATE_NOTES=()

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0

record_gate() {
    local name="$1" status="$2" secs="$3" note="$4"
    GATE_NAMES+=("$name")
    GATE_STATUS+=("$status")
    GATE_SECS+=("$secs")
    GATE_NOTES+=("$note")
    case "$status" in
        PASS) PASS_COUNT=$(( PASS_COUNT + 1 )) ;;
        FAIL) FAIL_COUNT=$(( FAIL_COUNT + 1 )) ;;
        SKIP) SKIP_COUNT=$(( SKIP_COUNT + 1 )) ;;
    esac
}

run_gate() {
    local id="$1" name="$2"
    shift 2
    local log_file="${LOG_DIR}/${id}.log"

    printf "%s[RUN ]%s %-46s ... " "$C_CYAN" "$C_RESET" "$name"
    local t0 t1 elapsed rc
    t0="$(date +%s)"
    "$@" >"$log_file" 2>&1
    rc=$?
    t1="$(date +%s)"
    elapsed=$(( t1 - t0 ))

    if [[ $rc -eq 0 ]]; then
        printf "%sPASS%s (%ds)\n" "$C_GREEN" "$C_RESET" "$elapsed"
        record_gate "$name" "PASS" "${elapsed}s" "$log_file"
    else
        printf "%sFAIL%s (%ds, rc=%d)\n" "$C_RED" "$C_RESET" "$elapsed" "$rc"
        echo "  --- Tail of $log_file ---"
        tail -n 25 "$log_file" | sed 's/^/    /'
        echo "  -------------------------"
        record_gate "$name" "FAIL" "${elapsed}s" "rc=${rc} (${log_file})"
    fi
}

skip_gate() {
    local name="$1" reason="$2"
    printf "%s[SKIP]%s %-46s (%s)\n" "$C_YELLOW" "$C_RESET" "$name" "$reason"
    record_gate "$name" "SKIP" "-" "$reason"
}

HAS_ALSA=0
if echo "" | gcc -E -include alsa/asoundlib.h - >/dev/null 2>&1; then
    HAS_ALSA=1
fi

echo "${C_BOLD}=== lfm-audio v1.0.0-rc1 Pre-Flight Verification ===${C_RESET}"
echo "  Repo     : $REPO_ROOT"
echo "  Host     : $(uname -srm) | CPUs=${TOTAL_CPUS} | make -j${JOBS} | HAS_ALSA=${HAS_ALSA}"
echo "  Logs     : $LOG_DIR"
if [[ -r /proc/sys/vm/mmap_rnd_bits ]]; then
    RND_BITS="$(cat /proc/sys/vm/mmap_rnd_bits)"
    echo "  ASLR     : vm.mmap_rnd_bits=${RND_BITS}"
fi
echo ""

# ------------------------------------------------------------------------------
# Gate 1: Source Hygiene & Removed Singleton Regression Check
# ------------------------------------------------------------------------------
check_source_hygiene() {
    local bad
    bad="$(grep -rnE 'lfm_mmproj_(set|get)_threadpool|g_mmproj_default_tp' \
           include src tools examples tests 2>/dev/null || true)"
    if [[ -n "$bad" ]]; then
        echo "ERROR: Found removed global threadpool singleton references:"
        echo "$bad"
        return 1
    fi

    for req in test-everything test-rpack test-cpu-governor test-s2s test-audio-io test-bridges lib cli cli-offline example bench-bin android-all; do
        if ! grep -qE "(^|[[:space:]])${req}(:|[[:space:]].*:)" Makefile; then
            echo "ERROR: Missing Makefile target '${req}'"
            return 1
        fi
    done

    echo "Zero legacy singleton references; all required Makefile targets present."
    return 0
}
run_gate "01_hygiene" "Source hygiene & Makefile targets" check_source_hygiene

# ------------------------------------------------------------------------------
# Gates 2 & 3: GCC Scalar + Native AVX2/FMA/F16C (4-Profile)
# ------------------------------------------------------------------------------
run_make_suite() {
    local cc="$1" opt="$2" extra="$3"
    make clean
    make -j"$JOBS" CC="$cc" OPT="$opt" EXTRA_CFLAGS="$extra" test-everything
}

if command -v gcc >/dev/null 2>&1; then
    run_gate "02_gcc_scalar" "GCC scalar 4-profile (all 13 suites)" \
        run_make_suite gcc "-O2 -g" ""
    run_gate "03_gcc_native" "GCC avx2-native 4-profile (all 13 suites)" \
        run_make_suite gcc "-O3 -g" "-march=native"
else
    skip_gate "GCC scalar 4-profile (all 13 suites)" "gcc not installed"
    skip_gate "GCC avx2-native 4-profile (all 13 suites)" "gcc not installed"
fi

# ------------------------------------------------------------------------------
# Gates 4 & 5: Clang Scalar + Native AVX2/FMA/F16C (4-Profile)
# ------------------------------------------------------------------------------
if [[ $SKIP_CLANG -eq 1 ]]; then
    skip_gate "Clang scalar 4-profile (all 13 suites)" "--skip-clang"
    skip_gate "Clang avx2-native 4-profile (all 13 suites)" "--skip-clang"
elif command -v clang >/dev/null 2>&1; then
    run_gate "04_clang_scalar" "Clang scalar 4-profile (all 13 suites)" \
        run_make_suite clang "-O2 -g" ""
    run_gate "05_clang_native" "Clang avx2-native 4-profile (all 13 suites)" \
        run_make_suite clang "-O3 -g" "-march=native"
else
    skip_gate "Clang scalar 4-profile (all 13 suites)" "clang not installed"
    skip_gate "Clang avx2-native 4-profile (all 13 suites)" "clang not installed"
fi

# ------------------------------------------------------------------------------
# Gate 6: Build Release Artifacts & Bridge Tests
# ------------------------------------------------------------------------------
build_release_artifacts() {
    make clean
    if (( HAS_ALSA == 1 )) || [[ "$(uname -s)" == "Linux" ]]; then
        make -j"$JOBS" lib cli cli-offline cli-asan example bench-bin test-bridges
        ls -lh build/liblfm_audio.a build/lfm_audio_cli build/lfm_audio_cli_offline \
               build/asan/lfm_audio_cli build/lfm3_backbone_bridge build/bench_audio_stages
    else
        make -j"$JOBS" lib cli-offline example bench-bin test-bridges
        ls -lh build/liblfm_audio.a build/lfm_audio_cli_offline \
               build/lfm3_backbone_bridge build/bench_audio_stages
    fi
}
run_gate "06_artifacts" "Release artifacts (lib/cli/example/bench/bridges)" build_release_artifacts

# ------------------------------------------------------------------------------
# Gate 7: Static Zero-Malloc Symbol Check & V1 Public API Export Audit
# ------------------------------------------------------------------------------
check_static_symbols() {
    if [[ ! -f build/liblfm_audio.a ]]; then
        echo "ERROR: build/liblfm_audio.a missing"
        return 1
    fi

    local heap_refs
    heap_refs="$(nm -u build/obj/*.o 2>/dev/null | grep -E '^[[:space:]]*U (malloc|calloc|realloc|free)(@.*)?$' || true)"
    if [[ -n "$heap_refs" ]]; then
        echo "ERROR: Core library objects reference heap allocator symbols:"
        echo "$heap_refs"
        return 1
    fi
    echo "[OK] Zero undefined malloc/calloc/realloc/free references in build/obj/*.o"

    local defined_syms
    defined_syms="$(nm -g --defined-only build/liblfm_audio.a | awk '{print $3}')"
    local required_syms=(
        lfm_dual_gguf_open
        lfm_mmap_prewarm
        lfm_resample_sinc_f32
        lfm_vad_push_pcm
        lfm_audio_enc_init_lfm3
        lfm_audio_enc_flush
        lfm_depth_init
        lfm_depth_decode_frame
        lfm_vocoder_init
        lfm_fsq_decode_indices
        lfm_spec_head_to_complex
        lfm_istft_1280_flush
        lfm_rt_pipeline_init
        lfm_rt_bind_threadpool
        lfm_rt_get_telemetry
        lfm_underrun_ramp_process
        lfm_cpu_gov_discover
        lfm_tp_init
        lfm_dequant_q4_k_row
        lfm_dequant_q6_k_row
        lfm_mmproj_kv_find
        lfm_rpack_open_or_build
        lfm_s2s_engine_init
        lfm_s2s_sample_logits
    )

    local missing=0
    for sym in "${required_syms[@]}"; do
        if ! grep -qx "$sym" <<<"$defined_syms"; then
            echo "ERROR: Missing V1 API symbol in liblfm_audio.a: $sym"
            missing=1
        fi
    done
    if [[ $missing -ne 0 ]]; then
        return 1
    fi
    echo "[OK] All ${#required_syms[@]} V1 public API symbols exported by liblfm_audio.a"

    for banned in lfm_mmproj_set_threadpool lfm_mmproj_get_threadpool; do
        if grep -qx "$banned" <<<"$defined_syms"; then
            echo "ERROR: Legacy banned symbol still exported: $banned"
            return 1
        fi
    done
    echo "[OK] Zero banned legacy singleton symbols exported."
    return 0
}
run_gate "07_symbols" "Static zero-malloc & V1 API symbol audit" check_static_symbols

# ------------------------------------------------------------------------------
# Gate 8: Dynamic Dependency Hygiene (Zero Third-Party Library Bloat)
# ------------------------------------------------------------------------------
check_dynamic_deps() {
    local core_allow='^(linux-vdso|ld-linux|libc\.so|libm\.so|libmvec\.so|libpthread\.so|librt\.so|libdl\.so|libgcc_s\.so)'
    local cli_allow='^(linux-vdso|ld-linux|libc\.so|libm\.so|libmvec\.so|libpthread\.so|librt\.so|libdl\.so|libgcc_s\.so|libasound\.so)'

    for bin in build/bench_audio_stages build/lfm3_backbone_bridge build/lfm_audio_cli_offline; do
        local bad
        bad="$(ldd "$bin" | awk '{print $1}' | sed 's|.*/||' | grep -Ev "$core_allow" || true)"
        if [[ -n "$bad" ]]; then
            echo "ERROR: Unexpected shared library dependencies in $bin:"
            echo "$bad"
            return 1
        fi
        echo "[OK] $bin links only minimal system libs"
    done

    if (( HAS_ALSA == 1 )) || [[ "$(uname -s)" == "Linux" ]]; then
        local bad_cli
        bad_cli="$(ldd build/lfm_audio_cli | awk '{print $1}' | sed 's|.*/||' | grep -Ev "$cli_allow" || true)"
        if [[ -n "$bad_cli" ]]; then
            echo "ERROR: Unexpected shared library dependencies in build/lfm_audio_cli:"
            echo "$bad_cli"
            return 1
        fi
        echo "[OK] build/lfm_audio_cli links only minimal system libs (+ optional dlopen libasound)"
    fi
    return 0
}
run_gate "08_deps" "Dynamic dependency hygiene (ldd allowlist)" check_dynamic_deps

# ------------------------------------------------------------------------------
# Gate 9: Roofline Benchmark Smoke Test (Compact FP32 + Raw vs AoSoA Q4_0/Q8_0)
# ------------------------------------------------------------------------------
run_roofline_smoke() {
    ./build/bench_audio_stages --compact --iters 5 --warmup 1
    ./build/bench_audio_stages --aosoa-only --iters 6 --warmup 1
}
run_gate "09_bench" "Roofline benchmark smoke (compact + AoSoA)" run_roofline_smoke

# ------------------------------------------------------------------------------
# Gate 10: Android ARM64 (NEON+DotProd) & ARMv8.6 I8MM Cross-Compile
# ------------------------------------------------------------------------------
NDK_DIR="${ANDROID_NDK_HOME:-${ANDROID_NDK:-${ANDROID_NDK_ROOT:-${ANDROID_NDK_LATEST_HOME:-}}}}"

check_android_build() {
    make -j"$JOBS" ANDROID_NDK_HOME="$NDK_DIR" android-all
    for elf in build/android/liblfm_audio.so build/android/liblfm_audio_i8mm.so \
               build/android/bench_audio_stages build/android/lfm_audio_cli; do
        if [[ ! -f "$elf" ]]; then
            echo "ERROR: Missing Android artifact $elf"
            return 1
        fi
        if ! readelf -h "$elf" | grep -qi "AArch64"; then
            echo "ERROR: $elf is not AArch64 ELF"
            return 1
        fi
        if readelf -d "$elf" | grep -q "libpthread"; then
            echo "ERROR: $elf unexpectedly links libpthread (must use bionic libc)"
            return 1
        fi
    done
    readelf -d build/android/liblfm_audio.so | grep NEEDED
    readelf -d build/android/liblfm_audio_i8mm.so | grep NEEDED
    return 0
}

if [[ $SKIP_ANDROID -eq 1 ]]; then
    skip_gate "Android ARM64 & I8MM cross-compile" "--skip-android"
elif [[ -n "$NDK_DIR" && -d "$NDK_DIR" ]]; then
    run_gate "10_android" "Android ARM64 & I8MM cross-compile" check_android_build
else
    skip_gate "Android ARM64 & I8MM cross-compile" "ANDROID_NDK_HOME not set"
fi

# ------------------------------------------------------------------------------
# Gate 11: Optional GOLDEN=1 Real LFM3-Audio-2B Checkpoint Parity
# ------------------------------------------------------------------------------
run_golden_parity() {
    if [[ ! -f "$MMPROJ_GGUF" ]]; then
        echo "ERROR: mmproj GGUF not found: $MMPROJ_GGUF"
        return 1
    fi
    local bb_eff="${BACKBONE_GGUF:-$MMPROJ_GGUF}"
    if [[ ! -f "$bb_eff" ]]; then
        echo "ERROR: backbone GGUF not found: $bb_eff"
        return 1
    fi

    local cli_bin="./build/lfm_audio_cli_offline"
    [[ -x ./build/lfm_audio_cli ]] && cli_bin="./build/lfm_audio_cli"

    "$cli_bin" inspect --mmproj "$MMPROJ_GGUF" --backbone "$bb_eff" --limit 25

    local tmp_rp="/tmp/lfm_rc_verify_$$.rpack"
    local tmp_wav="/tmp/lfm_rc_verify_out_24k.wav"
    rm -f "$tmp_rp" "$tmp_wav" "${tmp_wav}.reply.wav"
    "$cli_bin" repack --mmproj "$MMPROJ_GGUF" --out "$tmp_rp" --force --verify
    "$cli_bin" repack --mmproj "$MMPROJ_GGUF" --out "$tmp_rp" --verify-only

    local rc=0
    if [[ -x ./build/test_backbone_bridges ]]; then
        LFM_BACKBONE_GGUF="$bb_eff" LFM_MMPROJ_GGUF="$MMPROJ_GGUF" \
            ./build/test_backbone_bridges || rc=$?
    fi
    if [[ $rc -eq 0 && "$bb_eff" != "$MMPROJ_GGUF" ]]; then
        "$cli_bin" s2s-wav --backbone "$bb_eff" --mmproj "$MMPROJ_GGUF" --rpack "$tmp_rp" \
            --mode tts --prompt "Capital of France?" --max-steps 96 --out-wav "$tmp_wav" || rc=$?
        if [[ $rc -eq 0 && -s "$tmp_wav" ]]; then
            "$cli_bin" s2s-wav --wav "$tmp_wav" --backbone "$bb_eff" --mmproj "$MMPROJ_GGUF" \
                --rpack "$tmp_rp" --mode s2s --max-steps 64 --out-wav "${tmp_wav}.reply.wav" || rc=$?
        fi
    fi

    if [[ -d "$FIXTURES_DIR" ]]; then
        LFM_BACKBONE_GGUF="$bb_eff" LFM_MMPROJ_GGUF="$MMPROJ_GGUF" \
            make -j"$JOBS" OPT="-O3 -march=native -g" GOLDEN=1 test-all || rc=$?

        if [[ $rc -eq 0 && -f "${FIXTURES_DIR}/input_3s_16k.wav" && -f "${FIXTURES_DIR}/phase1_log_mel.bin" ]]; then
            local enc_args=(--wav "${FIXTURES_DIR}/input_3s_16k.wav" --mmproj "$MMPROJ_GGUF"
                            --rpack "$tmp_rp" --ref-mel "${FIXTURES_DIR}/phase1_log_mel.bin")
            [[ -f "${FIXTURES_DIR}/phase2_enc_projected.bin" ]] && \
                enc_args+=(--ref-embd "${FIXTURES_DIR}/phase2_enc_projected.bin")
            "$cli_bin" encode "${enc_args[@]}" || rc=$?
        fi

        if [[ $rc -eq 0 && -f "${FIXTURES_DIR}/phase4_codec_in_codes.bin" ]]; then
            local dec_args=(--codes "${FIXTURES_DIR}/phase4_codec_in_codes.bin" --mmproj "$MMPROJ_GGUF"
                            --rpack "$tmp_rp" --out-wav "$tmp_wav")
            [[ -f "${FIXTURES_DIR}/phase4_pcm_24k.bin" ]] && \
                dec_args+=(--ref-pcm "${FIXTURES_DIR}/phase4_pcm_24k.bin")
            "$cli_bin" decode "${dec_args[@]}" || rc=$?
        fi
    else
        echo "[INFO] Fixtures directory '${FIXTURES_DIR}' absent; verified inspect + .rpack only."
    fi
    rm -f "$tmp_rp" "$tmp_wav" "${tmp_wav}.reply.wav"
    return "$rc"
}

GOLDEN_PASSED=0
if [[ -n "$MMPROJ_GGUF" ]]; then
    run_gate "11_golden" "GOLDEN=1 real checkpoint & .rpack parity" run_golden_parity
    if [[ "${GATE_STATUS[${#GATE_STATUS[@]}-1]}" == "PASS" ]]; then
        GOLDEN_PASSED=1
    fi
else
    skip_gate "GOLDEN=1 real checkpoint & .rpack parity" "pass --mmproj <file.gguf> to enable"
fi

echo ""
echo "${C_BOLD}==============================================================================${C_RESET}"
echo "${C_BOLD}  lfm-audio Release Gate Checklist${C_RESET}"
echo "${C_BOLD}==============================================================================${C_RESET}"
printf "  %-46s %-6s %-6s %s\n" "GATE" "STATUS" "TIME" "DETAILS"
printf "  %-46s %-6s %-6s %s\n" "----------------------------------------------" "------" "------" "------------------------------"

for i in "${!GATE_NAMES[@]}"; do
    st="${GATE_STATUS[$i]}"
    col="$C_GREEN"
    [[ "$st" == "FAIL" ]] && col="$C_RED"
    [[ "$st" == "SKIP" ]] && col="$C_YELLOW"
    printf "  %-46s %s%-6s%s %-6s %s\n" \
        "${GATE_NAMES[$i]}" "$col" "$st" "$C_RESET" "${GATE_SECS[$i]}" "${GATE_NOTES[$i]}"
done

echo "------------------------------------------------------------------------------"
echo "  Summary: PASS=${PASS_COUNT} | FAIL=${FAIL_COUNT} | SKIP=${SKIP_COUNT} | Logs=${LOG_DIR}"
echo "------------------------------------------------------------------------------"

if (( FAIL_COUNT > 0 )); then
    echo "${C_RED}${C_BOLD}  VERDICT: NO-GO (${FAIL_COUNT} gate(s) failed — inspect logs above)${C_RESET}"
    exit 1
elif (( STRICT_MODE == 1 && SKIP_COUNT > 0 )); then
    echo "${C_RED}${C_BOLD}  VERDICT: NO-GO (--strict mode forbids ${SKIP_COUNT} skipped gate(s))${C_RESET}"
    exit 1
elif (( GOLDEN_PASSED == 1 )); then
    echo "${C_GREEN}${C_BOLD}  VERDICT: GO FOR v1.0.0 RELEASE${C_RESET}"
    exit 0
else
    echo "${C_GREEN}${C_BOLD}  VERDICT: GO FOR v1.0.0-rc1${C_RESET} ${C_YELLOW}(run Gate 11 with --mmproj/--backbone before final v1.0.0 tag)${C_RESET}"
    exit 0
fi
