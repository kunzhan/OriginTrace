#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
DATA_PATH="${DATA_PATH:-PATH/LMUData/MMMU_DEV_VAL.tsv}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/qwen35_mmmu_full_block_no_layer0_30tasks}"
TOP_K="${TOP_K:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"

python run.py \
  --model-family qwen3_5 \
  --model-path "${MODEL_PATH}" \
  --data-path "${DATA_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --split validation \
  --task-field l2-category \
  --intervention full_block \
  --layers all \
  --exclude-layers 0 \
  --top-k "${TOP_K}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --dtype bfloat16 \
  --attn-implementation sdpa \
  "$@"

