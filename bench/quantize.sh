#!/usr/bin/env bash
# Quantize an HF checkpoint with NVIDIA ModelOpt into a quantized checkpoint that
# the TRT-LLM *pytorch backend* can load directly (embeds hf_quant_config.json).
# This is the offline step the pytorch backend needs — it does not quantize in-flight.
#
# Usage:
#   ./bench/quantize.sh <model_hf_id> <quant> [calib_size]
#
# <quant> -> ModelOpt qformat:
#   W4A16_AWQ -> int4_awq   (the Ampere/SM86 default; W4 weights, A16)
#   W4A8_AWQ  -> w4a8_awq    (Hopper+; not useful on a 3090)
#   FP8       -> fp8         (no HW accel on Ampere)
#   INT8_SQ   -> int8_sq
#   INT4_WO   -> int4_wo
#
# Optional env:
#   KV_QUANT=int8|fp8   bake KV-cache quantization into the checkpoint
#                       (this is how to get int8 KV — the tensorrt *runtime* rejects it)
#
# Output: workspace/quantized/<slug>_<quant>/  (point run_bench.sh at it; the
# pytorch path uses this dir automatically for quant != bf16).
set -euo pipefail

MODEL_HF_ID="${1:?model HF id required, e.g. google/gemma-4-E4B-it}"
QUANT="${2:?quant required, e.g. W4A16_AWQ}"
CALIB="${3:-512}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_SLUG="${MODEL_HF_ID##*/}"

case "$QUANT" in
  W4A16_AWQ) QFORMAT=int4_awq ;;
  W4A8_AWQ)  QFORMAT=w4a8_awq ;;
  FP8)       QFORMAT=fp8 ;;
  INT8_SQ)   QFORMAT=int8_sq ;;
  INT4_WO)   QFORMAT=int4_wo ;;
  *) echo "FATAL: unknown quant '$QUANT'" >&2; exit 1 ;;
esac

SRC_CTR="/workspace/models/${MODEL_SLUG}"
OUT_CTR="/workspace/quantized/${MODEL_SLUG}_${QUANT}"
SRC_HOST="${PROJECT_DIR}/workspace/models/${MODEL_SLUG}"
OUT_HOST="${PROJECT_DIR}/workspace/quantized/${MODEL_SLUG}_${QUANT}"
LOG_HOST="${PROJECT_DIR}/workspace/quantized/${MODEL_SLUG}_${QUANT}.quantize.log"

[[ -d "$SRC_HOST" ]] || { echo "FATAL: no weights at $SRC_HOST (download first)" >&2; exit 1; }
mkdir -p "${PROJECT_DIR}/workspace/quantized"

if [[ -f "$OUT_HOST/hf_quant_config.json" || -f "$OUT_HOST/config.json" ]]; then
  echo "[quantize] already present: $OUT_HOST ($(du -sh "$OUT_HOST" | awk '{print $1}'))"
  exit 0
fi

KV_FLAG=""
[[ -n "${KV_QUANT:-}" ]] && KV_FLAG="--kv_cache_dtype ${KV_QUANT}"

echo "[quantize] $MODEL_SLUG -> $QUANT (qformat=$QFORMAT calib=$CALIB)${KV_QUANT:+ KV=$KV_QUANT}"
echo "[quantize] out -> $OUT_HOST"
"${PROJECT_DIR}/docker/run.sh" bash -c "
  set -e
  python3 /app/tensorrt_llm/examples/quantization/quantize.py \
    --model_dir '$SRC_CTR' \
    --output_dir '$OUT_CTR' \
    --qformat $QFORMAT \
    --calib_size $CALIB \
    --dtype bfloat16 \
    $KV_FLAG
" 2>&1 | tee "$LOG_HOST"

echo
echo "[quantize] DONE -> $OUT_HOST ($(du -sh "$OUT_HOST" 2>/dev/null | awk '{print $1}'))"
