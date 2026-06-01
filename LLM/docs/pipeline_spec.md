# Adaptive Layer — Pipeline Spec (v8)

Canonical implementation: `src/auto_adaptive_layer.py`
Run: `python src/auto_adaptive_layer.py` → writes `figures/final_results/adaptive_layer_auto.csv`

---

## 0. Data
`data_unified/<model>/<pipeline>.json`, each prompt:
```
{ "prompt": ..., "responses": [ {"text", "score", "accuracy"}, ... 32 ] }
```
- **`score`** — operational reward-model score. THE ONLY signal used by the method.
  math/code → Skywork-Reward-V2-Qwen3-8B; general → UltraRM-13b.
- **`accuracy`** — eval value (math/code: correctness 0/1; general: ultraRM_score).
  Used ONLY to report final metrics. Never read during training or config selection.

## 1. Features
23 generic text features (`FastFeatureExtractor`): length, compression_ratio,
symbol_ratio, unique_ratio, avg_word_length, ends_properly, digit/math-kw/eq
densities, brace_balance, unfinished_code, code_kw_density, line_count,
repeated/bullet line ratios, last_line_has_digit, step_marker_density,
paragraph/sentence counts, punctuation_density, uppercase_ratio, unique_bigram_ratio.
Task/model-agnostic. Forms the tree input X (per candidate, 23-dim).

## 2. Train/test split
`perm = rng(42).permutation(n_prompts)`; train = first `train_ratio`, test = rest.
- **train_ratio** — fraction of prompts used to train the tree. These prompts'
  32 candidates each need one RM call to get the training `score` label → this is
  the one-time training RM cost in the E2E budget. (per-cell: 0.05 or 0.10)

## 3. Tree
`DecisionTreeRegressor(max_depth, random_state=42).fit(X_train, score_train)`
- Target = **`score`** (RM score), NOT accuracy. The tree learns "predict the RM
  score from text features".
- **max_depth** — tree depth (per-cell: 5/10/20/unlimited).

## 4. Auto strategy (train-only, rm_score)
```
rm_mean = mean(score_train)
general                         -> A
math/code & rm_mean >= 6.5      -> B   (strong generator)
math/code & rm_mean <  6.5      -> A   (weak generator, e.g. Mistral)
```
- **rm_mean** — mean training RM score; reflects how well the generator answers
  this task (strong models score high). Train-only signal.
- **6.5** — global constant separating strong vs weak on the Skywork scale
  (Mistral 4.6–5.4 vs Qwen/Llama 7.5–11). Re-calibrate if RM changes.

## 5. Thresholds (from TRAIN tree-predictions, no accuracy)
```
std_th = quantile(per-prompt pred-std on train, std_q)   # variance gate
tau    = quantile(all train pred, tau_q)                 # candidate filter
B: std_q=0.99, tau_q=0.50    A: std_q=0 (gate off), tau_q=0.60
general A: std_q=0, tau_q = its own value (default 0.90)
```
- **std_q** — variance-gate quantile. B=0.99 (high std_th → most prompts skipped).
  A=0 → gate off.
- **std_th** — variance-gate value; prompt whose candidate pred-spread < std_th is
  deemed "candidates all similar" → skip.
- **tau_q** — candidate-filter quantile. B=0.5, A=0.6.
- **tau** — filter value; candidates with pred < tau are dropped (no RM call).

## 6. Online dual-threshold policy (per test prompt)
```
pred = tree.predict(32 candidates)                  # 0 RM calls
if gate_on and std(pred) < std_th:
    pick = random candidate                          # SKIP, 0 RM calls   [variance gate]
else:
    survivors = {c | pred[c] >= tau}  (all if empty)
    pick = argmax over RM(survivors)                 # len(survivors) RM calls [filter]
```
- **Strategy B** = variance gate (std_q=0.99) + candidate filter (tau_q=0.5)
- **Strategy A** = candidate filter only (gate off, tau_q=0.6) = B with gate disabled
- A is the special case of B with the variance gate turned off; ONE mechanism.

## 7. Metrics (only place `accuracy` is read)
- **our_acc** = mean accuracy of finally-picked candidate over test prompts
- **full_rm_acc** = mean accuracy of "RM all 32, argmax" over test (baseline)
- **rm_per_prompt** = mean RM calls per test prompt
- **e2e_savings_pct** = 1 − (train_ratio·32 + (1−train_ratio)·rm_per_prompt)/32
- **vs_knee** = our_acc − knee_acc (knee from rm_score curve, `knee_points.csv`)

---

## Parameter table

| Param | Meaning | Value | Set by |
|---|---|---|---|
| train_ratio | train prompt fraction (= train RM cost) | 0.05/0.10 per-cell | manual (data budget) |
| max_depth | tree depth | 5/10/20/unlimited per-cell | manual |
| tree target | what tree predicts | `score` (RM) | fixed (never accuracy) |
| rm_mean | mean train RM score | computed | auto (train) |
| 6.5 | strong/weak gate | 6.5 | global constant |
| strategy | A or B | auto | rm_mean gate + eval type |
| std_q | variance-gate quantile | B=0.99, A=0 | fixed standard |
| tau_q | candidate-filter quantile | B=0.5, A=0.6 | fixed standard |
| std_th, tau | actual threshold values | computed | auto (train quantiles) |
| seed | split / random pick | 42 / 0 | fixed |

**Auto (train-only, rm_score only):** strategy, std_th, tau.
**Manual:** train_ratio, max_depth (per-cell), 6.5 gate + std_q/tau_q standards (global).