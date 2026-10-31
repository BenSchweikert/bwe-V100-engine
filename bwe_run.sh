#!/usr/bin/env bash
# BWE engine launcher: one V100 32 GB, four slots on a unified 262,144-token KV cache,
# DFlash2 speculative draft. Built and run under WSL2 with CUDA 12.8, sm_70.
#
#   ./bwe_run.sh                                                   Swift 1.5 Q4_K_M (default)
#   BWE_TARGET=models/Qwen3.8-27B-UD-Q4_K_XL.gguf ./bwe_run.sh     the base checkpoint
#
# Swift 1.5 is the recommended primary checkpoint, see RECOMMENDATION-SWIFT.md.
#
# Environment:
#   BWE_TARGET  target .gguf          (default: models/Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf)
#   BWE_DRAFT   DFlash2 draft .gguf   (default: models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf)
#   BWE_PORT    HTTP port             (default: 8084)
#   BWE_BIN     llama-server binary   (default: build/bin/llama-server)
set -u
cd "$(dirname "$0")" || exit 1

TARGET=${BWE_TARGET:-models/Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf}
DRAFT=${BWE_DRAFT:-models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf}
PORT=${BWE_PORT:-8084}
BIN=${BWE_BIN:-build/bin/llama-server}

# the DFlash2 head reads the draft-vocabulary rows out of the MTP head file
export LLAMA_DFLASH2_HEAD_FILE=models/mtp-Qwen3.8-27B-Q4_0.gguf
export LLAMA_SPEC_DRAFT_VOCAB_FILE=models/draft-vocab-qwen3.8-27b.txt

for f in "$BIN" "$TARGET" "$DRAFT" "$LLAMA_DFLASH2_HEAD_FILE" "$LLAMA_SPEC_DRAFT_VOCAB_FILE"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

# Swift 1.5 is sampled the way UkisAI's model card prescribes (repetition_penalty 1, no thinking
# budget: the model already keeps its reasoning short). The base checkpoint keeps the repeat
# penalty and the reasoning budget the fork ships with.
case "$TARGET" in
    *Swift*) SAMPLING=(--temp 1.0 --top-p 0.95 --top-k 20) ;;
    *)       SAMPLING=(--temp 1.0 --top-p 0.95 --top-k 20 --reasoning-budget 32768 \
                       --repeat-penalty 1.15 --repeat-last-n 512) ;;
esac

exec "$BIN" \
  -m "$TARGET" \
  -md "$DRAFT" \
  --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-ubatch 512 \
  -c 262144 --parallel 4 --kv-unified -fa on -ngl 99 \
  -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 -t 12 -b 2048 -ub 2048 \
  --cache-ram 8192 --ctx-checkpoints 16 --jinja --metrics \
  "${SAMPLING[@]}" \
  --host 0.0.0.0 --port "$PORT"
