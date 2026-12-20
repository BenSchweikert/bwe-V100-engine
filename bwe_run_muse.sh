#!/usr/bin/env bash
# BWE engine launcher: Muse-Glimmer-1.5-30B (UD-Q4_K_XL) + DFlash2 Q4_K_M on one V100 32 GB.
#
# 524,288-token context, four slots on one unified pool, f16 KV (26.5 GiB at start, 26.8 GiB after a
# request), DFlash2 n-max 7, Volta QPN tensor-core routes for target and draft. -fit off is passed: the
# memory-fit probe fails loading the draft above 262144; 262144 remains available via BWE_CTX=262144
# (22.7 GiB start, 24.0 GiB under load).
#
# Measured on a V100-SXM2-32GB (WSL2, CUDA 12.8, greedy):
#   2737-token prompt, 16K/1 slot: prefill 1236 tok/s, decode 94.8 tok/s (accept 0.41)
#   2737-token prompt, 262K/4 slots: prefill 1185 tok/s, decode 93.4 tok/s
#   4919-token prompt: prefill 1224 tok/s, decode 107.9 tok/s (accept 0.50)
#   19100-token prompt: prefill 1212 tok/s
#   chat 169-token prompt: decode 105.9 tok/s (accept 0.50)
#   4 slots, 524288 ctx: 26.5 GiB at start, 26.8 GiB after a request (~5.3 GiB spare)
#
# Environment:
#   BWE_MODELS_DIR  model directory        (default: models)
#   BWE_BIN         llama-server binary    (default: build/bin/llama-server)
#   BWE_PORT        HTTP port              (default: 8084)
#   BWE_CTX         context size           (default: 524288; 262144 for less VRAM)
#   BWE_UB          batch/ubatch size      (default: 2048)
#   BWE_NMAX        draft length           (default: 7)
#   BWE_MMPROJ      optional vision projector .gguf (adds --mmproj)
set -u
cd "$(dirname "$0")" || exit 1

MODELS=${BWE_MODELS_DIR:-models}
TARGET=${BWE_MUSE_TARGET:-"$MODELS/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"}
DRAFT=${BWE_MUSE_DRAFT:-"$MODELS/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"}
BIN=${BWE_BIN:-build/bin/llama-server}
CTX=${BWE_CTX:-524288}
UB=${BWE_UB:-2048}
NMAX=${BWE_NMAX:-7}
PORT=${BWE_PORT:-8084}

for f in "$BIN" "$TARGET" "$DRAFT"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

EXTRA=()
if [ -n "${BWE_MMPROJ:-}" ]; then
    [ -e "$BWE_MMPROJ" ] || { echo "missing: $BWE_MMPROJ" >&2; exit 1; }
    EXTRA+=(--mmproj "$BWE_MMPROJ")
fi

exec "$BIN" \
  -m "$TARGET" \
  -md "$DRAFT" \
  --spec-type draft-dflash --spec-draft-n-max "$NMAX" --spec-draft-ubatch 512 \
  -c "$CTX" --parallel 4 --kv-unified -fa on -ngl 99 \
  -ctk f16 -ctv f16 -ctkd f16 -ctvd f16 -t 12 -b "$UB" -ub "$UB" \
  --cache-ram 15360 --no-cache-idle-slots --ctx-checkpoints 16 \
  --jinja --metrics -fit off \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --host 0.0.0.0 --port "$PORT" \
  ${EXTRA[@]+"${EXTRA[@]}"} "$@"
