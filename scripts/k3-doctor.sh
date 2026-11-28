#!/usr/bin/env bash
# k3-doctor, check whether this machine can run Kimi K3, and how fast.
#
# Answers three questions before you spend an hour finding out the hard way:
#   1. Is the toolchain present (compiler, make, OpenMP) and does the engine build?
#   2. How much memory is there (via src/cli/k3_sysmem.h: Linux cgroup caps, macOS
#      host_statistics64, Windows GlobalMemoryStatusEx), and which preset fits?
#   3. How fast is the storage the weights will stream from?
#
# Exits non-zero if the machine has a blocking problem (missing compiler/make/OpenMP,
# malformed cgroup limit, or unsupported shell environment).
#
# Supports Linux, macOS (Darwin), and Windows under MSYS2 MinGW64.

set -u
export LC_NUMERIC=C

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNAME_S=$(uname -s)
UNAME_M=$(uname -m)

case "$UNAME_S" in
    Linux|Darwin|*MINGW*) ;;
    *MSYS*|*CYGWIN*)
        echo "k3-doctor: run from the 'MSYS2 MinGW x64' shell, not plain MSYS/Cygwin ($UNAME_S)." >&2
        exit 1 ;;
    *)
        echo "k3-doctor: unsupported platform '$UNAME_S' (expected Linux, Darwin, or MSYS2 MinGW)." >&2
        exit 1 ;;
esac

WORK_TMP=""
TMPF=""
cleanup() {
    [ -n "$TMPF" ]     && rm -f -- "$TMPF"
    [ -n "$WORK_TMP" ] && rm -rf -- "$WORK_TMP"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

RED=$'\033[31m'; GRN=$'\033[32m'; YLW=$'\033[33m'; DIM=$'\033[2m'; RST=$'\033[0m'
[ -t 1 ] || { RED=""; GRN=""; YLW=""; DIM=""; RST=""; }

ok()   { printf '  %sok%s    %s\n'   "$GRN" "$RST" "$*"; }
warn() { printf '  %swarn%s  %s\n'   "$YLW" "$RST" "$*"; }
bad()  { printf '  %sFAIL%s  %s\n'   "$RED" "$RST" "$*"; FAILED=1; }
hdr()  { printf '\n%s\n' "$*"; }

FAILED=0
MODEL_DIR="${1:-}"

printf '%s\n' "Kimi K3, environment check"

# ------------------------------------------------------------------ toolchain --
hdr "toolchain"
CCBIN=""
if [ -n "${CC:-}" ] && command -v "$CC" >/dev/null 2>&1; then
    CCBIN=$(command -v "$CC")
elif command -v cc >/dev/null 2>&1; then
    CCBIN=$(command -v cc)
elif command -v gcc >/dev/null 2>&1; then
    CCBIN=$(command -v gcc)
elif command -v clang >/dev/null 2>&1; then
    CCBIN=$(command -v clang)
fi

if [ -n "$CCBIN" ]; then
    ok "C compiler: $($CCBIN --version 2>&1 | head -1)"
else
    bad "no C compiler found (install build-essential, Xcode Command Line Tools, or MinGW-w64 GCC)"
fi
command -v make >/dev/null 2>&1 && ok "make: $(make --version | head -1)" || bad "make not found"

WORK_TMP=$(mktemp -d "${TMPDIR:-/tmp}/k3_doctor.XXXXXX" 2>/dev/null || true)
if [ -n "$CCBIN" ] && [ -n "$WORK_TMP" ]; then
    cat > "$WORK_TMP/omp_probe.c" <<'EOF'
#include <omp.h>
int main(void) { return omp_get_max_threads() > 0 ? 0 : 1; }
EOF
    case "$UNAME_S" in
        Darwin)
            # Apple Clang ships no OpenMP runtime; Makefile wires up Homebrew's libomp via
            # OMP_PREFIX (defaulting to `brew --prefix libomp`, or /opt/homebrew/opt/libomp).
            OMP_CHECK="${OMP_PREFIX:-$(brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)}"
            if [ ! -f "$OMP_CHECK/include/omp.h" ]; then
                bad "libomp not found at $OMP_CHECK (install with 'brew install libomp' or set OMP_PREFIX)"
            elif "$CCBIN" -Xpreprocessor -fopenmp -I"$OMP_CHECK/include" \
                          "$WORK_TMP/omp_probe.c" -L"$OMP_CHECK/lib" -lomp \
                          -o "$WORK_TMP/omp_probe" >/dev/null 2>&1; then
                ok "OpenMP: $OMP_CHECK"
            else
                bad "OpenMP compile/link failed with libomp at $OMP_CHECK"
            fi
            ;;
        *MINGW*)
            # mingw-w64-x86_64-libgomp is optional in MSYS2 and -static needs libgomp.a.
            if "$CCBIN" -fopenmp "$WORK_TMP/omp_probe.c" \
                        -o "$WORK_TMP/omp_probe.exe" -fopenmp -static -lpsapi >/dev/null 2>&1; then
                ok "OpenMP: present"
            else
                bad "OpenMP static link failed (install mingw-w64-x86_64-libgomp)"
            fi
            ;;
        *)
            if "$CCBIN" -fopenmp "$WORK_TMP/omp_probe.c" \
                        -o "$WORK_TMP/omp_probe" >/dev/null 2>&1; then
                ok "OpenMP: present"
            else
                bad "OpenMP compile/link failed (install libomp-dev or libgomp)"
            fi
            ;;
    esac
fi

if command -v python3 >/dev/null 2>&1; then
    ok "python3: $(python3 --version 2>&1)"
else
    warn "python3 not found, the trunk packer and reference tools need it"
fi

# ------------------------------------------------------------------------ cpu --
hdr "cpu"
NCPU=$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || printf '%s\n' "${NUMBER_OF_PROCESSORS:-1}")
case "$NCPU" in
    ''|*[!0-9]*) NCPU=1 ;;
esac
[ "$NCPU" -gt 0 ] 2>/dev/null || NCPU=1
ok "cores: $NCPU"

case "$UNAME_M" in
    arm64|aarch64)
        ok "NEON: present ($UNAME_M baseline)"
        ;;
    *)
        if [ "$UNAME_S" = Darwin ]; then
            if [ "$(sysctl -n hw.optional.avx2_0 2>/dev/null || echo 0)" = 1 ]; then
                ok "AVX2: present"
            else
                warn "AVX2 not detected, the engine will run but the expert matmuls lose their fast path"
            fi
            if [ "$(sysctl -n hw.optional.avx512f 2>/dev/null || echo 0)" = 1 ]; then
                ok "AVX-512: present"
            else
                printf '  %sinfo  AVX-512 absent (not required)%s\n' "$DIM" "$RST"
            fi
        else
            if grep -qim1 avx2 /proc/cpuinfo 2>/dev/null; then
                ok "AVX2: present"
            else
                warn "AVX2 not detected, the engine will run but the expert matmuls lose their fast path"
            fi
            if grep -qim1 avx512f /proc/cpuinfo 2>/dev/null; then
                ok "AVX-512: present"
            else
                printf '  %sinfo  AVX-512 absent (not required)%s\n' "$DIM" "$RST"
            fi
        fi
        ;;
esac

# --------------------------------------------------------------------- memory --
# Reuse src/cli/k3_sysmem.h directly when a C compiler is available so Linux cgroups,
# macOS host_statistics64, and Windows GlobalMemoryStatusEx match bin/k3 exactly.
hdr "memory"
MEM_TOTAL_B=0
MEM_AVAIL_B=0
MEM_HOST_B=-1
MEM_CGROUP_B=-1
MEM_CG_V=0
MEM_LIMIT_PATH=""
MEM_MALFORMED=0
MEM_DETAIL=""
MEM_NOTE=""
PROBE_RAN=0

if [ -n "$CCBIN" ] && [ -n "$WORK_TMP" ] && [ -f "$ROOT/src/cli/k3_sysmem.h" ]; then
    cat > "$WORK_TMP/mem_probe.c" <<'EOF'
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#include <stdio.h>
#include "k3_sysmem.h"

int main(void)
{
    K3MemAvail m;
    double avail = k3_mem_probe(&m);
    double total = k3_mem_total_bytes();
    printf("known=%d\nmalformed=%d\ntotal=%.0f\navail=%.0f\nhost=%.0f\n"
           "cgroup=%.0f\ncgroup_v=%d\nlimit_path=%s\ndetail=%s\n",
           m.known, m.malformed, total, avail, m.host, m.cgroup,
           m.cgroup_v, m.limit_path, m.detail);
    return 0;
}
EOF
    MEM_FLAGS=()
    case "$UNAME_S" in
        *MINGW*) MEM_FLAGS=("-static") ;;
    esac
    if "$CCBIN" -std=gnu99 -I"$ROOT/src/cli" "${MEM_FLAGS[@]+"${MEM_FLAGS[@]}"}" \
                "$WORK_TMP/mem_probe.c" -o "$WORK_TMP/mem_probe" >/dev/null 2>&1; then
        MEM_BIN="$WORK_TMP/mem_probe"
        [ -x "$MEM_BIN.exe" ] && MEM_BIN="$MEM_BIN.exe"
        if [ -x "$MEM_BIN" ] && MEM_OUT=$("$MEM_BIN" 2>/dev/null); then
            PROBE_RAN=1
            while IFS='=' read -r k v; do
                case "$k" in
                    malformed)  MEM_MALFORMED="$v" ;;
                    total)      MEM_TOTAL_B="$v" ;;
                    avail)      MEM_AVAIL_B="$v" ;;
                    host)       MEM_HOST_B="$v" ;;
                    cgroup)     MEM_CGROUP_B="$v" ;;
                    cgroup_v)   MEM_CG_V="$v" ;;
                    limit_path) MEM_LIMIT_PATH="$v" ;;
                    detail)     MEM_DETAIL="$v" ;;
                esac
            done <<EOF
$MEM_OUT
EOF
            if [ "$MEM_MALFORMED" -eq 0 ] && [ "$MEM_CG_V" -gt 0 ] 2>/dev/null && \
               awk -v c="$MEM_CGROUP_B" -v h="$MEM_HOST_B" \
                   'BEGIN { exit !(c + 0.0 >= 0.0 && (h + 0.0 < 0.0 || c + 0.0 < h + 0.0)) }'; then
                if [ "$MEM_HOST_B" != "-1" ]; then
                    HOST_GB=$(awk -v b="$MEM_HOST_B" 'BEGIN { printf "%d\n", int((b + 0.0) / 1073741824) }')
                    MEM_NOTE=" (capped by cgroup v${MEM_CG_V} at ${MEM_LIMIT_PATH}; host ${HOST_GB} GB)"
                else
                    MEM_NOTE=" (capped by cgroup v${MEM_CG_V} at ${MEM_LIMIT_PATH})"
                fi
            fi
        fi
    fi
fi

if [ -n "$WORK_TMP" ]; then
    rm -rf -- "$WORK_TMP"
    WORK_TMP=""
fi

if [ "$PROBE_RAN" -eq 0 ]; then
    case "$UNAME_S" in
        Darwin)
            MEM_TOTAL_B=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
            case "$MEM_TOTAL_B" in ''|*[!0-9]*) MEM_TOTAL_B=0 ;; esac
            # host_statistics64()'s free_count includes speculative pages, whereas vm_stat
            # subtracts them from "Pages free" and reports them on "Pages speculative".
            MEM_AVAIL_B=$(vm_stat 2>/dev/null | awk '
                BEGIN { ps = 4096; sum = 0 }
                /page size of [0-9]+ bytes/ {
                    for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]+$/) { ps = $i + 0; break }
                }
                /^Pages (free|speculative|inactive|purgeable):/ {
                    val = $NF; gsub(/\./, "", val)
                    if (val ~ /^[0-9]+$/) sum += val + 0
                }
                END { printf "%.0f\n", sum * ps }
            ')
            case "$MEM_AVAIL_B" in ''|*[!0-9]*) MEM_AVAIL_B=0 ;; esac
            ;;
        *)
            if [ -r /proc/meminfo ]; then
                read -r MEM_TOTAL_B MEM_AVAIL_B < <(awk '
                    /^MemTotal:/     && $2 ~ /^[0-9]+$/ { total = $2 * 1024 }
                    /^MemAvailable:/ && $2 ~ /^[0-9]+$/ { avail = $2 * 1024; has_avail = 1 }
                    /^MemFree:/      && $2 ~ /^[0-9]+$/ { mfree = $2 * 1024; has_free = 1 }
                    END {
                        a = has_avail ? avail : (has_free ? mfree : 0)
                        printf "%.0f %.0f\n", total + 0, a + 0
                    }
                ' /proc/meminfo)
            fi
            ;;
    esac
fi

PRESET=""
if [ "$MEM_MALFORMED" -eq 1 ]; then
    bad "malformed memory cgroup control: $MEM_DETAIL"
else
    MEM_GB=$(awk -v b="$MEM_TOTAL_B" 'BEGIN { printf "%d\n", int((b + 0.0) / 1073741824) }')
    AVAIL_GB=$(awk -v b="$MEM_AVAIL_B" 'BEGIN { printf "%d\n", int((b + 0.0) / 1073741824) }')
    ok "total: ${MEM_GB} GB, available: ${AVAIL_GB} GB${MEM_NOTE}"

    # Boundaries follow the measured memory ladder (docs/PERFORMANCE.md). Expectations
    # are order-of-magnitude anchors; streaming presets scale with disk bandwidth while
    # server/max keep the trunk resident and scale with cores.
    if   [ "$AVAIL_GB" -ge 192 ]; then PRESET=server;      EXPECT="~6 s/token"
    elif [ "$AVAIL_GB" -ge  96 ]; then PRESET=workstation; EXPECT="~6-20 s/token"
    elif [ "$AVAIL_GB" -ge  32 ]; then PRESET=desktop;     EXPECT="~24 s/token"
    elif [ "$AVAIL_GB" -ge  10 ]; then PRESET=laptop;      EXPECT="~27 s/token"
    elif [ "$AVAIL_GB" -ge   6 ]; then PRESET=ultra;       EXPECT="slow; streamed model tables, 1 state slot"
    else PRESET=""; fi

    if [ -n "$PRESET" ]; then
        ok "recommended preset: --preset $PRESET   (expect $EXPECT)"
    else
        # A warning, not a failure. This threshold is about RUNNING the checkpoint; it
        # says nothing about building the engine or running the test suite, both of which
        # need no weights and pass comfortably here. `make test`'s own ceiling is the
        # ~1.7 GB single allocation in tests/unit/scale_test.c.
        warn "under 6 GB available, below the floor for --preset ultra (~6 GB peak RSS)"
        printf '  %s      the build and "make test" need no weights and work fine here%s\n' \
            "$DIM" "$RST"
    fi
fi

# -------------------------------------------------------------------- storage --
hdr "storage"
TARGET="${MODEL_DIR:-$PWD}"
if [ -d "$TARGET" ]; then
    AVAIL_DISK=$(df -Pk "$TARGET" 2>/dev/null | awk 'NR==2 && $4 ~ /^[0-9]+$/ { printf "%d\n", int($4 / 1048576) }')
    ok "free space at $TARGET: ${AVAIL_DISK:-?} GB"
    # 1.56 TB checkpoint + ~109 GB packed trunk.
    if [ -n "${AVAIL_DISK:-}" ] && [ "$AVAIL_DISK" -lt 1700 ]; then
        warn "the full checkpoint needs ~1.56 TB plus ~109 GB for the packed trunk"
    fi

    printf '  %smeasuring sequential read (2 GB, this takes a moment)…%s\n' "$DIM" "$RST"
    # Reserve a private path; a fixed probe name can overwrite caller data.
    if TMPF=$(mktemp "$TARGET/.k3_doctor_probe.XXXXXX"); then
        if LC_ALL=C dd if=/dev/zero of="$TMPF" bs=1M count=2048 conv=fsync 2>/dev/null; then
            sync
            if READ_OUT=$(LC_ALL=C dd if="$TMPF" of=/dev/null bs=4M 2>&1); then
                RATE=$(printf '%s\n' "$READ_OUT" | awk '
                    /copied/ && NF >= 2 { print $(NF-1) " " $NF; exit }
                    /bytes\/sec\)/ {
                        for (i = 2; i <= NF; i++) {
                            if ($i ~ /^bytes\/sec/) {
                                bps = $(i - 1)
                                gsub(/[^0-9.]/, "", bps)
                                if (bps ~ /^[0-9]+(\.[0-9]+)?$/) {
                                    bps += 0
                                    if (bps >= 1e9)      printf "%.2f GB/s\n", bps / 1e9
                                    else if (bps >= 1e6) printf "%.0f MB/s\n", bps / 1e6
                                    else                 printf "%.0f B/s\n", bps
                                    exit
                                }
                            }
                        }
                    }
                ')
                if [ -n "$RATE" ]; then
                    ok "sequential read: $RATE"
                    printf '  %sthe engine streams ~135 GB per token; storage is usually the ceiling%s\n' "$DIM" "$RST"
                else
                    warn "could not parse the probe read rate"
                fi
            else
                warn "could not read the probe file at $TARGET"
            fi
        else
            warn "could not write a probe file to $TARGET"
        fi
        rm -f -- "$TMPF"
        TMPF=""
    else
        warn "could not reserve a private probe file in $TARGET"
    fi
else
    warn "no model directory given; pass one as the first argument to check its storage"
fi

# ---------------------------------------------------------------- model files --
if [ -n "$MODEL_DIR" ]; then
    hdr "model"
    # find, not `ls | wc -l`: a glob matching nothing would abort the script under
    # `set -euo pipefail` instead of reporting zero shards.
    N=$(find "$MODEL_DIR" -maxdepth 1 -name '*.safetensors' | wc -l)
    if [ "$N" -eq 0 ]; then
        warn "no .safetensors shards in $MODEL_DIR, run scripts/download-model.sh"
    else
        ok "shards present: $N"
        [ "$N" -eq 96 ] || warn "expected 96 shards for the full checkpoint"
    fi
    for f in config.json tiktoken.model tokenizer_config.json; do
        [ -f "$MODEL_DIR/$f" ] && ok "$f" || warn "$f missing (needed for text in/out)"
    done
fi

hdr "result"
if [ "$FAILED" -eq 0 ]; then
    if [ -n "$PRESET" ]; then
        printf '  %sthis machine can run Kimi K3%s\n' "$GRN" "$RST"
    else
        printf '  %sthis machine can build and test the engine, but not run the checkpoint%s\n' \
            "$YLW" "$RST"
    fi

    # The command printed here is the one a user is most likely to copy, so every part
    # of it has to work as written:
    #   --tok    is REQUIRED by --prompt. Without it the engine exits 2 rather than
    #            guessing where the tokenizer lives.
    #   --trunk  is what makes the preset mean anything. Omit it and the trunk loads
    #            fully resident at ~110 GB, which is the opposite of the budget just
    #            recommended.
    #   ultra    omits --incremental, which would allocate all 93 recurrent states and
    #            the MLA KV cache instead of reusing one state slot.
    # MODEL_DIR is substituted when one was given, so the line can be pasted verbatim.
    if [ -n "$PRESET" ]; then
        M="${MODEL_DIR:-<model_dir>}"
        printf '\n  next:\n'
        printf '    %smake -j%s\n' "$DIM" "$RST"
        printf '    %s./scripts/pack-trunk.sh %s ~/k3trunk%s\n' "$DIM" "$M" "$RST"
        printf '    %s./bin/k3 %s --trunk ~/k3trunk --preset %s \\%s\n' "$DIM" "$M" "$PRESET" "$RST"
        if [ "$PRESET" = ultra ]; then
            printf '    %s         --tok %s --prompt "Hello" --gen 1%s\n' "$DIM" "$M" "$RST"
        else
            printf '    %s         --tok %s --prompt "Hello" --gen 8 --incremental%s\n' "$DIM" "$M" "$RST"
        fi
    else
        # No preset fits, but the weightless path always does, and it is the whole of
        # the README's Quick start. Printing nothing here was what made the old FAIL
        # read as "give up".
        printf '\n  next:\n'
        printf '    %smake -j%s\n' "$DIM" "$RST"
        printf '    %smake test%s\n' "$DIM" "$RST"
        printf '  %sboth need no checkpoint. Running the model needs ~6 GB of RAM and%s\n' \
            "$DIM" "$RST"
        printf '  %s~1.7 TB of disk; come back with those and re-run this check.%s\n' \
            "$DIM" "$RST"
    fi
    exit 0
else
    printf '  %sblocking problems above%s\n' "$RED" "$RST"
    exit 1
fi
