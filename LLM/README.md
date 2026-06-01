# Adaptive Layer

A train-only, RM-score-only method to reduce reward-model (RM) calls in
best-of-N selection while preserving accuracy.

For each prompt with N=32 candidates, instead of scoring all 32 with the RM and
taking argmax, we train a small decision tree on text features to predict the
RM score, then apply a **dual-threshold** policy:

1. **Variance gate** — if the per-prompt tree-prediction std is small
   (candidates look equivalent), skip the RM entirely and pick randomly.
2. **Candidate filter** — otherwise, drop candidates with tree-prediction below
   a threshold and only RM-score the survivors.

Strategy (B = both thresholds, A = filter only) is chosen automatically per cell
by the training-set mean RM score (strong generator → B, weak → A, continuous-
eval pipeline like `general` → always A). All thresholds are computed from
training predictions only. The eval `accuracy` field is never used to fit or
to choose hyperparameters. Full details in `docs/pipeline_spec.md`.

---

## Repo layout

```
src/
  auto_adaptive_layer.py      Canonical implementation (run this)
  fast_feature_extractor.py   23-dim text features
  compute_rmk.py              rm@k random-sampling baseline
  build_unified_dataset.py    Raw scored_n32.json -> data_unified/
  rescore_with_rm.py          Re-score existing data with a different RM
  score_extra_rm.py           UltraRM-13b loader (custom LlamaRewardModel)
  reward_scorer.py            Generic AutoModelForSequenceClassification scorer
  build_{math,code,general}_scored_data.py    Generation + scoring (vLLM)
  code_executor.py, *_pipeline_core.py, fetch_*.py    Eval helpers / datasets

run_all_{qwen3_8b,qwen3_32b,llama31_8b,mistral7b_v03}_n32.sh
run_rescore_and_unify.sh

figures/
  gen_plot.ipynb              Plots (reads CSVs from figures/final_results/)

docs/
  pipeline_spec.md            Detailed spec + parameter table
```

---

## Input data layout

Each cell is one JSON at `data_unified/<model>/<pipeline>.json`:

```json
[
  {
    "prompt": "...",
    "responses": [
      { "text": "...", "score": <float>, "accuracy": <float> },
      ... 32 total
    ]
  }
]
```

- `score`: operational RM score (math/code → Skywork-Reward-V2-Qwen3-8B;
  general → UltraRM-13b). **The only signal used for fitting and config selection.**
- `accuracy`: eval value (correctness 0/1 for math/code; ultraRM_score
  continuous for general). **Used only to report final metrics.**

Cells: `{qwen3_8b_nothink, llama31_8b, mistral7b_v03, qwen3_32b_nothink}` ×
`{math, code, general}`. The unified data is ~650 MB total; this repo ships only
the code to (a) build it from raw `*_scored_n32.json` files via
`build_unified_dataset.py`, or (b) generate from scratch via `run_all_*_n32.sh`.

---

## Reproduce the adaptive-layer results

```bash
# 1. install
pip install -r requirements.txt
# (the bare-minimum to run only auto_adaptive_layer.py + compute_rmk.py:
#  pip install numpy scikit-learn pandas matplotlib jupyter)

# 2. obtain data_unified/ (see "Input data" above)

# 3. run the adaptive layer
python src/auto_adaptive_layer.py
# writes figures/final_results/adaptive_layer_auto.csv

# 4. rm@k baselines (1000 seeds, k=1..32)
for m in qwen3_8b_nothink llama31_8b mistral7b_v03 qwen3_32b_nothink; do
  for p in math code general; do
    python src/compute_rmk.py \
      --input data_unified/$m/$p.json \
      --eval-key accuracy --score-key score --seeds 1000 \
      --output figures/final_results/rmk_${m}_${p}.csv
  done
done

# 5. plots
cd figures && jupyter nbconvert --to notebook --execute --inplace gen_plot.ipynb
```

`auto_adaptive_layer.py` reads `figures/final_results/adaptive_layer_final.csv`
to look up per-cell `train_ratio` / `max_depth` / general `tau_q`. Override path
with `--config`.

---

## Generate data from scratch (optional)

```bash
# generate + score for each of the 4 generator models
bash run_all_qwen3_8b_n32.sh        # produces results/qwen3_8b_nothink/.../*.json
bash run_all_llama31_8b_n32.sh
bash run_all_mistral7b_n32.sh
bash run_all_qwen3_32b_n32.sh

# rescore math/code with Skywork-Reward-V2-Qwen3-8B and unify
bash run_rescore_and_unify.sh

# now data_unified/<model>/<pipeline>.json is ready
```

Requires vLLM, transformers, sufficient GPU memory (≥24 GB for 8B generators,
multi-GPU for Qwen3-32B).
