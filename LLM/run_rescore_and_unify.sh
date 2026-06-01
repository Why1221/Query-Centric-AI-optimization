#!/usr/bin/env bash
# Re-score math (qwen3_32b_nothink) + all 8 code files with
# Skywork-Reward-V2-Qwen3-8B, then rebuild the unified data layout.
#
# Behavior:
#   * NEVER regenerates candidates (only reads existing scored_n32.json files,
#     calls the new RM, overwrites the rm_score field).
#   * Backs up each file to *.bak before first overwrite (kept on subsequent
#     runs).
#   * Files NOT listed below are untouched, so existing math RM scores
#     (Skywork-Reward-V2-Qwen3-8B already on Qwen3-8B / Llama / Mistral) and
#     general scores (UltraRM-13b in ultraRM_score field) stay as-is.
#   * After scoring, regenerates data_unified/<model>/{math,code,general}.json.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY="${PY:-/home/dev_admin/miniforge3/envs/db_ml/bin/python}"
RM_MODEL="${RM_MODEL:-Skywork/Skywork-Reward-V2-Qwen3-8B}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EXTRA_FLAGS="${EXTRA_FLAGS:---no-flash-attn}"

LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs/rescore_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"
echo "[run_rescore] PY=${PY}  RM=${RM_MODEL}  batch=${BATCH_SIZE}  log=${LOG_DIR}"

INPUTS=(
  "results/qwen3_32b_nothink/math/data/gsm8k_scored_n32.json"
  "results/qwen3_8b_nothink/code/data/code_mbpp_scored_n32.json"
  "results/qwen3_8b_nothink/code/data/code_humaneval_plus_scored_n32.json"
  "results/llama31_8b/code/data/code_mbpp_scored_n32.json"
  "results/llama31_8b/code/data/code_humaneval_plus_scored_n32.json"
  "results/mistral7b_v03/code/data/code_mbpp_scored_n32.json"
  "results/mistral7b_v03/code/data/code_humaneval_plus_scored_n32.json"
  "results/qwen3_32b_nothink/code/data/code_mbpp_scored_n32.json"
  "results/qwen3_32b_nothink/code/data/code_humaneval_plus_scored_n32.json"
)

echo
echo "=========================================="
echo " STEP 1/2: Rescore ${#INPUTS[@]} files"
echo "=========================================="
date
"${PY}" src/rescore_with_rm.py \
  --rm-model "${RM_MODEL}" \
  --inputs "${INPUTS[@]}" \
  --batch-size "${BATCH_SIZE}" \
  ${EXTRA_FLAGS} \
  2>&1 | tee "${LOG_DIR}/rescore.log"

echo
echo "=========================================="
echo " STEP 2/2: Rebuild data_unified/"
echo "=========================================="
date
"${PY}" src/build_unified_dataset.py 2>&1 | tee "${LOG_DIR}/unify.log"

echo
echo "[run_rescore] DONE at $(date)"
echo "[run_rescore] log dir: ${LOG_DIR}"
