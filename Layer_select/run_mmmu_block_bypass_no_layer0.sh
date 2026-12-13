#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2-VL-2B-Instruct}"
DATA_PATH="${DATA_PATH:-PATH/LMUData/MMMU_DEV_VAL.tsv}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/qwen2vl_mmmu_full_block_no_layer0_30tasks}"
TOP_K="${TOP_K:-8}"

python run.py \
  --model-path "${MODEL_PATH}" \
  --data-path "${DATA_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --split validation \
  --task-field l2-category \
  --intervention full_block \
  --layers all \
  --exclude-layers 0,1 \
  --top-k "${TOP_K}" \
  --dtype bfloat16 \
  --attn-implementation sdpa \
  "$@"
