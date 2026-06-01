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

OUTPUT_FILE="${OUTPUT_FILE:-results/qwen3_8b/math/data/gsm8k_scored_n32.json}"
GENERATOR_MODEL_ID="${GENERATOR_MODEL_ID:-Qwen/Qwen3-8B}"
RM_MODEL="${RM_MODEL:-Skywork/Skywork-Reward-V2-Llama-3.1-8B}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
GENERATOR_DTYPE="${GENERATOR_DTYPE:-bfloat16}"
RM_DTYPE="${RM_DTYPE:-bfloat16}"
MAX_PROMPTS="${MAX_PROMPTS:-1000}"
NUM_SAMPLES="${NUM_SAMPLES:-32}"
TEMPERATURE="${TEMPERATURE:-0.80}"
TOP_P="${TOP_P:-0.95}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
SEED="${SEED:-42}"
SKIP_RM="${SKIP_RM:-0}"

SKIP_RM_FLAG=()
if [[ "${SKIP_RM}" == "1" || "${SKIP_RM}" == "true" ]]; then
  SKIP_RM_FLAG=(--skip-rm)
  echo "[step] SKIP_RM=1 — RM scoring will be skipped (rm_score=None)"
fi

echo "[step] build math scored dataset"
"${PYTHON_CMD[@]}" src/build_math_scored_data.py \
  --output-file "${OUTPUT_FILE}" \
  --generator-model-id "${GENERATOR_MODEL_ID}" \
  --rm-model "${RM_MODEL}" \
  --dataset-split "${DATASET_SPLIT}" \
  --generator-dtype "${GENERATOR_DTYPE}" \
  --rm-dtype "${RM_DTYPE}" \
  --max-prompts "${MAX_PROMPTS}" \
  --num-samples "${NUM_SAMPLES}" \
  --temperature "${TEMPERATURE}" \
  --top-p "${TOP_P}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --seed "${SEED}" \
  "${SKIP_RM_FLAG[@]}"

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
rm_scores = []
correct = 0
for item in data:
    for resp in item.get("responses", []):
        candidate_count += 1
        rs = resp.get("rm_score", None)
        if rs is not None:
            rm_scores.append(float(rs))
        correct += int(resp.get("correctness", 0))

print("\n=== Math Scored Dataset ===")
print(f"path: {path}")
print(f"prompts: {prompt_count}")
print(f"candidates: {candidate_count}")
if rm_scores:
    print(f"rm_score_min: {min(rm_scores):.6f}")
    print(f"rm_score_max: {max(rm_scores):.6f}")
    print(f"rm_score_mean: {sum(rm_scores)/len(rm_scores):.6f}")
print(f"correct_candidates: {correct}")
print("")
' "${OUTPUT_FILE}"

echo "[done] ${OUTPUT_FILE}"
