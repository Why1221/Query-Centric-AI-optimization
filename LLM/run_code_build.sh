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

INPUT_FILE="${INPUT_FILE:-data/benchmarks/code_mbpp_full.json}"
OUTPUT_FILE="${OUTPUT_FILE:-results/qwen3_8b/code/data/code_mbpp_scored.json}"
GENERATOR_MODEL_ID="${GENERATOR_MODEL_ID:-Qwen/Qwen3-8B}"
RM_MODEL="${RM_MODEL:-OpenAssistant/reward-model-deberta-v3-large-v2}"
GENERATOR_DTYPE="${GENERATOR_DTYPE:-bfloat16}"
RM_DTYPE="${RM_DTYPE:-float16}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-8}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TOP_P="${TOP_P:-0.95}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
EXEC_TIMEOUT="${EXEC_TIMEOUT:-3.0}"
FORCE_RESCORE="${FORCE_RESCORE:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"

# Ensure the MBPP source file exists (fetch once, 974 items).
if [[ ! -f "${INPUT_FILE}" ]]; then
  echo "[step] fetching MBPP sanitized -> ${INPUT_FILE}"
  "${PYTHON_CMD[@]}" src/fetch_mbpp.py --output-file "${INPUT_FILE}"
fi

echo "[step] build code scored dataset"
"${PYTHON_CMD[@]}" src/build_code_scored_data.py \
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
  --exec-timeout "${EXEC_TIMEOUT}" \
  --force-rescore "${FORCE_RESCORE}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"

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
cand = 0
correct = 0
any_correct_prompts = 0
scores = []
for item in data:
    has_any = False
    for resp in item.get("responses", []):
        if not isinstance(resp, dict):
            continue
        cand += 1
        if resp.get("correctness"):
            correct += 1
            has_any = True
        if "rm_score" in resp:
            scores.append(float(resp["rm_score"]))
    if has_any:
        any_correct_prompts += 1

print("\n=== Code (MBPP) Scored Dataset ===")
print(f"path: {path}")
print(f"prompts: {prompt_count}")
print(f"candidates: {cand}")
if cand:
    print(f"candidate_pass_rate: {correct}/{cand} = {correct/cand:.4f}")
if prompt_count:
    print(f"solvable_prompts (>=1 correct): {any_correct_prompts}/{prompt_count} = {any_correct_prompts/prompt_count:.4f}")
if scores:
    print(f"rm_score_min:  {min(scores):.6f}")
    print(f"rm_score_max:  {max(scores):.6f}")
    print(f"rm_score_mean: {sum(scores)/len(scores):.6f}")
print("")
' "${OUTPUT_FILE}"

echo "[done] ${OUTPUT_FILE}"
