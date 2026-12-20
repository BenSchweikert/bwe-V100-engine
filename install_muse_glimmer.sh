#!/usr/bin/env bash
# Install Muse-Glimmer-1.5-30B (UD-Q4_K_XL, or UD-Q5_K_XL with --quality) and its DFlash2 Q4_K_M drafter for the BWE V100 engine.
#
# Downloads the two GGUF files from unsloth/Muse-Glimmer-1.5-30B-GGUF, verifies size and SHA-256,
# and builds build/bin/llama-server when it is missing (or when --build is given).
#
# Usage:
#   ./install_muse_glimmer.sh [options]
#
# Options:
#   --models-dir DIR   where the GGUF files go (default: ./models, or $BWE_MODELS_DIR)
#   --quality          install UD-Q5_K_XL instead of UD-Q4_K_XL (bwe_run_muse_quality.sh, 262K context)
#   --vision           also download mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
#   --build            always (re)configure and build llama-server
#   --no-build         do not build the engine
#   --no-verify        skip the SHA-256 checks (file sizes are always checked)
#   --jobs N           build jobs (default: nproc)
#   -h, --help         show this help
#
# Environment: HF_TOKEN (optional, for gated/rate-limited downloads), CUDA_COMPILER, CC, CXX, BWE_MODELS_DIR.
set -euo pipefail
cd "$(dirname "$0")"
REPO=$(pwd)

HF_REPO="unsloth/Muse-Glimmer-1.5-30B-GGUF"
TARGET_FILE="Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
TARGET_SIZE=15686273120
TARGET_SHA="638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"
Q5_FILE="Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf"
Q5_SIZE=21777060128
Q5_SHA="875403b2b9fa8764ad62953b323f196814361ef3067f50e645f329f31869cb54"
DRAFT_FILE="dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
DRAFT_SIZE=1883987232
DRAFT_SHA="06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9"
MMPROJ_FILE="mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
MMPROJ_SIZE=1664293824
MMPROJ_SHA="117d56155de6e58119cc05d29ec1a7a9870c27430ec519648c3323bd3179a629"

MODELS_DIR=${BWE_MODELS_DIR:-"$REPO/models"}
QUALITY=0
WITH_VISION=0
DO_VERIFY=1
BUILD_MODE=auto
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 8)}

while [ $# -gt 0 ]; do
    case "$1" in
        --models-dir) MODELS_DIR=$2; shift 2 ;;
        --models-dir=*) MODELS_DIR=${1#*=}; shift ;;
        --quality) QUALITY=1; shift ;;
        --vision) WITH_VISION=1; shift ;;
        --build) BUILD_MODE=force; shift ;;
        --no-build) BUILD_MODE=never; shift ;;
        --no-verify) DO_VERIFY=0; shift ;;
        --jobs) JOBS=$2; shift 2 ;;
        --jobs=*) JOBS=${1#*=}; shift ;;
        -h|--help)
            sed -n '2,19p' "$0" | sed 's/^# \?//'
            exit 0 ;;
        *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
done

if [ "$QUALITY" = "1" ]; then
    TARGET_FILE=$Q5_FILE
    TARGET_SIZE=$Q5_SIZE
    TARGET_SHA=$Q5_SHA
fi

# Optional token/env like the root launcher: .env is gitignored.
if [ -f "$REPO/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$REPO/.env"
    set +a
fi

mkdir -p "$MODELS_DIR"
MODELS_DIR=$(cd "$MODELS_DIR" && pwd)

need_bytes=$((TARGET_SIZE + DRAFT_SIZE))
[ "$WITH_VISION" = "1" ] && need_bytes=$((need_bytes + MMPROJ_SIZE))
avail=$(df -PB1 "$MODELS_DIR" | awk 'NR==2 {print $4}')
if [ "${avail:-0}" -lt "$need_bytes" ]; then
    echo "warning: $MODELS_DIR has $(awk -v b="$avail" 'BEGIN{printf "%.1f", b/1073741824}') GiB free; need about $(awk -v b="$need_bytes" 'BEGIN{printf "%.1f", b/1073741824}') GiB" >&2
fi

fetch() {
    local file=$1 url="https://huggingface.co/$HF_REPO/resolve/main/$1"
    local dest="$MODELS_DIR/$file"
    if [ -s "$dest" ]; then
        echo "  $file: exists"
        return 0
    fi
    echo "  $file: downloading ..."
    if command -v aria2c >/dev/null 2>&1; then
        local args=(-c -x 16 -s 16 -k 4M --file-allocation=none --console-log-level=warn --summary-interval=30
                    --dir "$MODELS_DIR" --out "$file")
        [ -n "${HF_TOKEN:-}" ] && args+=(--header "Authorization: Bearer $HF_TOKEN")
        aria2c "${args[@]}" "$url"
    elif command -v hf >/dev/null 2>&1; then
        hf download "$HF_REPO" "$file" --local-dir "$MODELS_DIR"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$HF_REPO" "$file" --local-dir "$MODELS_DIR"
    elif command -v curl >/dev/null 2>&1; then
        local cargs=(-L --fail --retry 5 --retry-delay 5 -C - -o "$dest")
        [ -n "${HF_TOKEN:-}" ] && cargs+=(-H "Authorization: Bearer $HF_TOKEN")
        curl "${cargs[@]}" "$url"
    else
        echo "error: install aria2c, the huggingface 'hf' CLI, or curl to download $file" >&2
        exit 1
    fi
}

verify() {
    local file=$1 want_size=$2 want_sha=$3
    local dest="$MODELS_DIR/$file"
    [ -f "$dest" ] || { echo "error: $dest is missing" >&2; exit 1; }
    local got_size
    got_size=$(stat -c %s "$dest")
    if [ "$got_size" != "$want_size" ]; then
        echo "error: $file has $got_size bytes, expected $want_size - incomplete download?" >&2
        exit 1
    fi
    if [ "$DO_VERIFY" = "1" ]; then
        echo "  $file: sha256 ..."
        local got_sha
        got_sha=$(sha256sum "$dest" | awk '{print $1}')
        if [ "$got_sha" != "$want_sha" ]; then
            echo "error: $file sha256 mismatch: $got_sha != $want_sha" >&2
            exit 1
        fi
    fi
    echo "  $file: ok ($(awk -v b="$got_size" 'BEGIN{printf "%.2f", b/1073741824}') GiB)"
}

echo "Muse-Glimmer-1.5-30B -> $MODELS_DIR"
fetch "$TARGET_FILE"
fetch "$DRAFT_FILE"
if [ "$WITH_VISION" = "1" ]; then
    fetch "$MMPROJ_FILE"
fi

echo "Verifying files:"
verify "$TARGET_FILE" "$TARGET_SIZE" "$TARGET_SHA"
verify "$DRAFT_FILE"  "$DRAFT_SIZE"  "$DRAFT_SHA"
if [ "$WITH_VISION" = "1" ]; then
    verify "$MMPROJ_FILE" "$MMPROJ_SIZE" "$MMPROJ_SHA"
fi

# Build the engine when needed (same configuration as README.md / README-27B.md).
engine_ok=0
if [ -x "$REPO/build/bin/llama-server" ]; then
    engine_ok=1
fi
case "$BUILD_MODE" in
    force) build_now=1 ;;
    never) build_now=0 ;;
    auto)  build_now=$((1 - engine_ok)) ;;
esac
if [ "$build_now" = "1" ]; then
    CUDA_COMPILER=${CUDA_COMPILER:-/usr/local/cuda-12.8/bin/nvcc}
    [ -x "$CUDA_COMPILER" ] || CUDA_COMPILER=$(command -v nvcc 2>/dev/null || true)
    if [ -z "$CUDA_COMPILER" ] || [ ! -x "$CUDA_COMPILER" ]; then
        echo "warning: nvcc not found (CUDA 12.x for sm_70 is required); skipping build" >&2
        echo "         set CUDA_COMPILER=/path/to/nvcc and rerun with --build" >&2
    else
        CC=${CC:-gcc-14}; command -v "$CC" >/dev/null 2>&1 || CC=gcc
        CXX=${CXX:-g++-14}; command -v "$CXX" >/dev/null 2>&1 || CXX=g++
        gen=()
        command -v ninja >/dev/null 2>&1 && gen=(-G Ninja)
        echo "Building build/bin/llama-server with $CUDA_COMPILER ($CC, $CXX, -j $JOBS) ..."
        cmake -B "$REPO/build" ${gen[@]+"${gen[@]}"} -DCMAKE_BUILD_TYPE=Release \
            -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70-real -DGGML_NATIVE=OFF -DGGML_CUDA_CUB_3DOT2=ON \
            -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CCACHE=ON \
            -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
            -DCMAKE_CUDA_COMPILER="$CUDA_COMPILER"
        cmake --build "$REPO/build" --target llama-server -j "$JOBS"
        engine_ok=1
    fi
elif [ "$BUILD_MODE" = "never" ] && [ "$engine_ok" = "0" ]; then
    echo "note: build/bin/llama-server is not built; run with --build or see README.md Build"
fi

echo
if [ "$engine_ok" = "1" ]; then
    echo "Done. Start the engine with:"
else
    echo "Models installed. Build the engine first (or rerun with --build), then start it with:"
fi
LAUNCHER="./bwe_run_muse.sh"
[ "$QUALITY" = "1" ] && LAUNCHER="./bwe_run_muse_quality.sh"
if [ "$MODELS_DIR" = "$REPO/models" ]; then
    echo "  $LAUNCHER"
else
    echo "  BWE_MODELS_DIR=\"$MODELS_DIR\" $LAUNCHER"
fi
