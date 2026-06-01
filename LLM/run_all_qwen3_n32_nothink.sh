#!/usr/bin/env bash
# Qwen3-8B, thinking disabled. Runs math + HumanEval+ + MBPP + General at n=32
# strictly in series (each step waits for the previous to fully release VRAM).
#
# Output goes under results/qwen3_8b_nothink/ to preserve the original
# thinking-on datasets under results/qwen3_8b/.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

export CONDA_ENV_NAME="${CONDA_ENV_NAME:-db_ml}"
export GENERATOR_MODEL_ID="${GENERATOR_MODEL_ID:-Qwen/Qwen3-8B}"
export NUM_SAMPLES="${NUM_SAMPLES:-32}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
export RM_MODEL="${RM_MODEL:-Skywork/Skywork-Reward-V2-Llama-3.1-8B}"
export RM_DTYPE="${RM_DTYPE:-bfloat16}"
export GENERATOR_DTYPE="${GENERATOR_DTYPE:-bfloat16}"

MODEL_TAG="${MODEL_TAG:-qwen3_8b_nothink}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs/run_all_${MODEL_TAG}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"
echo "[run_all] model=${GENERATOR_MODEL_ID}  tag=${MODEL_TAG}  logs -> ${LOG_DIR}"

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

# Step 1: Math GSM8K n=32 (~1000 prompts × 32)
( export OUTPUT_FILE="results/${MODEL_TAG}/math/data/gsm8k_scored_n32.json"
  run_step "math_n32" "${ROOT_DIR}/run_math_build.sh" )

# Step 2: HumanEval+ n=32 (164 prompts × 32)
( export OUTPUT_FILE="results/${MODEL_TAG}/code/data/code_humaneval_plus_scored_n32.json"
  run_step "humaneval_plus_n32" "${ROOT_DIR}/run_humaneval_plus_build.sh" )

# Step 3: MBPP n=32 (427 prompts × 32)
( export OUTPUT_FILE="results/${MODEL_TAG}/code/data/code_mbpp_scored_n32.json"
  export NUM_SAMPLES=32
  run_step "mbpp_n32" "${ROOT_DIR}/run_code_build.sh" )

# Step 4: General UltraFeedback n=32 (2000 prompts × 32)
( export OUTPUT_FILE="results/${MODEL_TAG}/general/data/general_ultrafeedback_scored_n32.json"
  run_step "general_n32" "${ROOT_DIR}/run_general_build.sh" )

echo
echo "============================================================"
echo "[run_all] ALL STEPS COMPLETED at $(date)"
echo "[run_all] outputs under results/${MODEL_TAG}/"
echo "[run_all] logs in ${LOG_DIR}"
echo "============================================================"
