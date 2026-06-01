#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-}"
if [[ -n "${CONDA_ENV_NAME}" ]]; then
  PYTHON_CMD=(conda run --no-capture-output -n "${CONDA_ENV_NAME}" python)
else
  PYTHON_CMD=("${PYTHON_BIN}")
fi

INPUT_FILE="${INPUT_FILE:-data/benchmarks/general_ultrafeedback_test.json}"
OUTPUT_FILE="${OUTPUT_FILE:-results/qwen3_8b/general/data/general_ultrafeedback_scored_n32.json}"
GENERATOR_MODEL_ID="${GENERATOR_MODEL_ID:-Qwen/Qwen3-8B}"
RM_MODEL="${RM_MODEL:-Skywork/Skywork-Reward-V2-Llama-3.1-8B}"
GENERATOR_DTYPE="${GENERATOR_DTYPE:-bfloat16}"
RM_DTYPE="${RM_DTYPE:-bfloat16}"
MAX_PROMPTS="${MAX_PROMPTS:-2000}"
NUM_SAMPLES="${NUM_SAMPLES:-32}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
FORCE_RESCORE="${FORCE_RESCORE:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"

EVAL_RM_MODEL="${EVAL_RM_MODEL:-openbmb/UltraRM-13b}"
EVAL_SCORE_KEY="${EVAL_SCORE_KEY:-ultraRM_score}"
EVAL_RM_DTYPE="${EVAL_RM_DTYPE:-bfloat16}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-2048}"

echo "[step] build general scored dataset"
"${PYTHON_CMD[@]}" src/build_general_scored_data.py \
  --input-file "${INPUT_FILE}" \
  --output-file "${OUTPUT_FILE}" \
  --generator-model-id "${GENERATOR_MODEL_ID}" \
  --rm-model "${RM_MODEL}" \
  --generator-dtype "${GENERATOR_DTYPE}" \
  --rm-dtype "${RM_DTYPE}" \
  --max-prompts "${MAX_PROMPTS}" \
  --num-samples "${NUM_SAMPLES}" \
  --temperature "${TEMPERATURE}" \
  --top-p "${TOP_P}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --force-rescore "${FORCE_RESCORE}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --eval-rm-model "${EVAL_RM_MODEL}" \
  --eval-score-key "${EVAL_SCORE_KEY}" \
  --eval-rm-dtype "${EVAL_RM_DTYPE}" \
  --eval-batch-size "${EVAL_BATCH_SIZE}" \
  --eval-max-length "${EVAL_MAX_LENGTH}"

echo "[step] print dataset summary"
"${PYTHON_CMD[@]}" -c '
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(f"Missing dataset file: {path}")

data = json.loads(path.read_text(encoding="utf-8"))
prompt_count = len(data)
candidate_count = 0
scores = []
eval_scores = []
for item in data:
    for resp in item.get("responses", []):
        if isinstance(resp, dict):
            candidate_count += 1
            if "rm_score" in resp:
                scores.append(float(resp["rm_score"]))
            if "ultraRM_score" in resp:
                eval_scores.append(float(resp["ultraRM_score"]))

print("\n=== General Scored Dataset ===")
print(f"path: {path}")
print(f"prompts: {prompt_count}")
print(f"candidates: {candidate_count}")
if scores:
    print(f"rm_score_min:      {min(scores):.6f}")
    print(f"rm_score_max:      {max(scores):.6f}")
    print(f"rm_score_mean:     {sum(scores) / len(scores):.6f}")
if eval_scores:
    print(f"ultraRM_score_min:   {min(eval_scores):.6f}")
    print(f"ultraRM_score_max:   {max(eval_scores):.6f}")
    print(f"ultraRM_score_mean:  {sum(eval_scores) / len(eval_scores):.6f}")
    print(f"ultraRM_coverage:    {len(eval_scores)}/{candidate_count}")
print("")
' "${OUTPUT_FILE}"

echo "[done] ${OUTPUT_FILE}"
