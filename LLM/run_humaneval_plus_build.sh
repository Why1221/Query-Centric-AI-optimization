#!/usr/bin/env bash
# Fetch HumanEval+ (164 problems) and generate + RM-score + correctness-test
# candidates via the shared code pipeline. Output schema matches MBPP's.
#
# Safe operations only: creates new files under data/benchmarks/ and
# results/qwen3_8b/code/data/. Does not delete or overwrite existing MBPP / BCB
# artifacts.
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

INPUT_FILE="${INPUT_FILE:-data/benchmarks/code_humaneval_plus.json}"
OUTPUT_FILE="${OUTPUT_FILE:-results/qwen3_8b/code/data/code_humaneval_plus_scored_n32.json}"
GENERATOR_MODEL_ID="${GENERATOR_MODEL_ID:-Qwen/Qwen3-8B}"
RM_MODEL="${RM_MODEL:-OpenAssistant/reward-model-deberta-v3-large-v2}"
GENERATOR_DTYPE="${GENERATOR_DTYPE:-bfloat16}"
RM_DTYPE="${RM_DTYPE:-float16}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-32}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TOP_P="${TOP_P:-0.95}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
EXEC_TIMEOUT="${EXEC_TIMEOUT:-6.0}"
FORCE_RESCORE="${FORCE_RESCORE:-0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"

if [[ ! -f "${INPUT_FILE}" ]]; then
  echo "[step] fetching HumanEval+ -> ${INPUT_FILE}"
  "${PYTHON_CMD[@]}" src/fetch_humaneval_plus.py --output-file "${INPUT_FILE}"
fi

echo "[step] build HumanEval+ scored dataset (n=${NUM_SAMPLES})"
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
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
data = json.loads(p.read_text(encoding="utf-8"))
n_prompts = len(data)
cand = correct = any_correct = 0
scores = []
for it in data:
    has = False
    for r in it.get("responses", []):
        if not isinstance(r, dict): continue
        cand += 1
        if r.get("correctness"):
            correct += 1; has = True
        if "rm_score" in r:
            scores.append(float(r["rm_score"]))
    if has: any_correct += 1
print("\n=== HumanEval+ Scored Dataset ===")
print(f"path: {p}")
print(f"prompts: {n_prompts}  candidates: {cand}")
if cand: print(f"candidate_pass_rate: {correct}/{cand} = {correct/cand:.4f}")
if n_prompts: print(f"solvable_prompts (>=1 correct): {any_correct}/{n_prompts} = {any_correct/n_prompts:.4f}")
if scores:
    print(f"rm_score min/max/mean: {min(scores):.3f} / {max(scores):.3f} / {sum(scores)/len(scores):.3f}")
' "${OUTPUT_FILE}"

echo "[done] ${OUTPUT_FILE}"
