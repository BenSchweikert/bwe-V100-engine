#!/usr/bin/env bash
# BWE engine launcher: Muse-Glimmer-1.5-30B QUALITY (UD-Q5_K_XL) + DFlash2 Q4_K_M on one V100 32 GB.
#
# The larger Dynamic 5-bit checkpoint: 20.28 GiB, Q5_K/Q6_K/Q8_0 mix (vs 14.6 GiB UD-Q4_K_XL),
# lower KLD / higher Top-1 in the Unsloth comparison. The Muse QPN routes cover all three weight
# types, so decode stays fast and draft acceptance is higher than with UD-Q4_K_XL.
#
# 262,144-token context, four slots on one unified pool, f16 KV (27.5 GiB at start, 28.6 GiB under
# 4 concurrent requests, ~3.4 GiB spare). 262144 is the largest pool that fits UD-Q5_K_XL on 32 GB:
# the 524288 pool of bwe_run_muse.sh only fits UD-Q4_K_XL. DFlash2 n-max 7, -fit off as in the
# Q4 profile.
#
# Measured on a V100-SXM2-32GB (WSL2, CUDA 12.8, greedy, n-max 7):
#   1256-token prompt: prefill 1093 tok/s, decode 100.2 tok/s (accept 0.57)
#   4460-token prompt: prefill 1200 tok/s, decode 104.1 tok/s (accept 0.61)
#   4 concurrent 720-token prompts: 54.3 tok/s aggregate, ~78.8 tok/s per slot, prefill 1038 tok/s
#   chat 169-token prompt (tool call): decode 89.4 tok/s
#   QPN benchmarks: Q5_K 19968x6656 139.9 us (653 GB/s), Q6_K 166.6 us (655 GB/s),
#   Q8_0 205.8 us (686 GB/s), Q5_K output head 202048x6656 1409 us at T=1 (656 GB/s)
#   LLAMA_MMVQ_QPN=0 (no QPN): decode drops to 43-72 tok/s
#
# Environment:
#   BWE_MODELS_DIR  model directory        (default: models)
#   BWE_BIN         llama-server binary    (default: build/bin/llama-server)
#   BWE_PORT        HTTP port              (default: 8084)
#   BWE_CTX         context size           (default: 262144)
#   BWE_UB          batch/ubatch size      (default: 2048)
#   BWE_NMAX        draft length           (default: 7)
#   BWE_MMPROJ      optional vision projector .gguf (adds --mmproj)
set -u
cd "$(dirname "$0")" || exit 1

MODELS=${BWE_MODELS_DIR:-models}
TARGET=${BWE_MUSE_TARGET:-"$MODELS/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf"}
DRAFT=${BWE_MUSE_DRAFT:-"$MODELS/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"}
BIN=${BWE_BIN:-build/bin/llama-server}
CTX=${BWE_CTX:-262144}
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
