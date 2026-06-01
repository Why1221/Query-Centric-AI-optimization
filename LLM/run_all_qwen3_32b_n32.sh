#!/usr/bin/env bash
# Qwen3-32B. Runs math + HumanEval+ + MBPP + General at n=32 strictly in series.
# Unified params with the Qwen3-8B no-thinking / Llama-3.1 / Mistral-v0.3 runs
# for apples-to-apples comparison.
#
# Notes for cloud deployment:
#   * Qwen3-32B bf16 weights ~ 64 GB. Target hardware: 8× A100-80G → TP=8
#     (per-GPU weight shard 8 GB, leaves ~72 GB for KV cache — very comfortable).
#   * math step uses SKIP_RM=1 (no math-suitable RM chosen yet).
#   * enable_thinking=False is applied by build scripts for apples-to-apples with
#     Qwen3-8B-nothink.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

export CONDA_ENV_NAME="${CONDA_ENV_NAME:-db_ml}"
export GENERATOR_MODEL_ID="${GENERATOR_MODEL_ID:-Qwen/Qwen3-32B}"
export NUM_SAMPLES="${NUM_SAMPLES:-32}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-8}"
export RM_MODEL="${RM_MODEL:-Skywork/Skywork-Reward-V2-Llama-3.1-8B}"
export RM_DTYPE="${RM_DTYPE:-bfloat16}"
export GENERATOR_DTYPE="${GENERATOR_DTYPE:-bfloat16}"
export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"

MODEL_TAG="${MODEL_TAG:-qwen3_32b_nothink}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs/run_all_${MODEL_TAG}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"
echo "[run_all] model=${GENERATOR_MODEL_ID}  tag=${MODEL_TAG}  tp=${TENSOR_PARALLEL_SIZE}  logs -> ${LOG_DIR}"

run_step () {
  local name="$1"; shift
  local script="$1"; shift
  local log="${LOG_DIR}/${name}.log"
  echo
  echo "============================================================"
  echo "[run_all] STEP: ${name} (log: ${log})"
  echo "[run_all] $(date)"
  echo "============================================================"
  ( bash "${script}" "$@" ) 2>&1 | tee "${log}"
  local status="${PIPESTATUS[0]}"
  if [[ "${status}" -ne 0 ]]; then
    echo "[run_all] STEP FAILED: ${name} (exit=${status}). Aborting chain." >&2
    exit "${status}"
  fi
  echo "[run_all] STEP DONE: ${name}"
  sleep 5
}

( export OUTPUT_FILE="results/${MODEL_TAG}/math/data/gsm8k_scored_n32.json"
  export SKIP_RM="${SKIP_RM_MATH:-1}"   # math RM 暂未选定，先 skip；后续用 rescore 脚本补 rm_score
  run_step "math_n32" "${ROOT_DIR}/run_math_build.sh" )

( export OUTPUT_FILE="results/${MODEL_TAG}/code/data/code_humaneval_plus_scored_n32.json"
  run_step "humaneval_plus_n32" "${ROOT_DIR}/run_humaneval_plus_build.sh" )

( export OUTPUT_FILE="results/${MODEL_TAG}/code/data/code_mbpp_scored_n32.json"
  export NUM_SAMPLES=32
  run_step "mbpp_n32" "${ROOT_DIR}/run_code_build.sh" )

( export OUTPUT_FILE="results/${MODEL_TAG}/general/data/general_ultrafeedback_scored_n32.json"
  run_step "general_n32" "${ROOT_DIR}/run_general_build.sh" )

echo
echo "============================================================"
echo "[run_all] ALL STEPS COMPLETED at $(date)"
echo "[run_all] outputs under results/${MODEL_TAG}/"
echo "[run_all] logs in ${LOG_DIR}"
echo "============================================================"
