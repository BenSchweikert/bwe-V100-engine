#!/usr/bin/env bash
# EXPERIMENTAL: Muse-Glimmer-1.5-30B (UD-Q4_K_XL) + DFlash2 Q4_K_M + RidgeFill on one V100 32 GB.
#
# RidgeFill speed mode for long prompts; default in all other launchers is OFF. The engine clamps the minimum
# prompt to 60000 tokens for muse-glimmer, exact tail 20480 tokens. The projector is attached to the
# build-2026-12-20-ridgefill release: ridgefill-projector-muse-q5-kv-S16.gguf (31 MB).
#
# Usage: bwe_run_muse_ridgefill.sh
# Environment: BWE_MODELS_DIR (default models), BWE_BIN (default build/bin/llama-server),
#   BWE_PORT (8084), BWE_CTX (524288), BWE_UB (2048), BWE_NMAX (7), BWE_RIDGEFILL_PROJECTOR.
set -u
cd "$(dirname "$0")" || exit 1

MODELS=${BWE_MODELS_DIR:-models}
TARGET=${BWE_MUSE_TARGET:-"$MODELS/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"}
DRAFT=${BWE_MUSE_DRAFT:-"$MODELS/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"}
PROJ=${BWE_RIDGEFILL_PROJECTOR:-"$MODELS/ridgefill-projector-muse-q5-kv-S16.gguf"}
BIN=${BWE_BIN:-build/bin/llama-server}
CTX=${BWE_CTX:-524288}
UB=${BWE_UB:-2048}
NMAX=${BWE_NMAX:-7}
PORT=${BWE_PORT:-8084}

for f in "$BIN" "$TARGET" "$DRAFT" "$PROJ"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

exec "$BIN" \
  -m "$TARGET" \
  -md "$DRAFT" \
  --spec-type draft-dflash --spec-draft-n-max "$NMAX" --spec-draft-ubatch 512 \
  -c "$CTX" --parallel 4 --kv-unified -fa on -ngl 99 \
  -ctk f16 -ctv f16 -ctkd f16 -ctvd f16 -t 12 -b "$UB" -ub "$UB" \
  --cache-ram 15360 --no-cache-idle-slots --ctx-checkpoints 16 \
  --jinja --metrics -fit off \
  --ridgefill "$PROJ" --ridgefill-mode speed --ridgefill-tail 20480 --ridgefill-min-prompt 60000 \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --host 0.0.0.0 --port "$PORT" "$@"
